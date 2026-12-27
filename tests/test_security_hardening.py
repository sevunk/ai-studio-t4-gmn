"""Security regression tests: fake tokens, mocked HTTP/subprocess only.

The single exception is a localhost-only git redirect check with a fake
token; no external network and no real credentials are ever used.
"""
import base64
import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import quote

from config.catalog import MODEL_SUBDIRS, ModelFileSpec
from core.downloader import UniversalDownloader, _source_identity, provider_for_url
from core.gallery import GalleryManager

FAKE = "hf_FAKEtoken1234567890"
FAKE_CIV = "civ_FAKEtoken1234567890"
FAKE_MS = "ms_FAKEtoken1234567890"


def fake_response(status=200, headers=None, chunks=(b"x" * 600_000,), url=""):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = headers or {}
    resp.url = url
    resp.iter_content.return_value = list(chunks)
    resp.json.return_value = {}
    resp.raise_for_status.return_value = None
    cm = MagicMock()
    cm.__enter__.return_value = resp
    cm.__exit__.return_value = False
    return cm, resp


class ProviderHostTests(unittest.TestCase):
    def test_exact_hosts_only(self):
        self.assertEqual(provider_for_url("https://huggingface.co/a/b"), "huggingface")
        self.assertEqual(provider_for_url("https://hf.co/a/b"), "huggingface")
        self.assertEqual(provider_for_url("https://civitai.red/models/1"), "civitai")
        self.assertEqual(provider_for_url("https://modelscope.ai/models/a/b"), "modelscope")
        for evil in (
            "https://evilhuggingface.co/a/b",
            "https://huggingface.co.evil.example/a/b",
            "https://evil.example/huggingface.co/a",
            "https://evil.example/?u=huggingface.co",
            "http://huggingface.co/a/b",
            "https://user@huggingface.co/a/b",
            "https://huggingface.co:8443/a/b",
            "https://sub.huggingface.co/a/b",
        ):
            self.assertIsNone(provider_for_url(evil), evil)


class DownloaderSecurityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dl = UniversalDownloader(self.root, hf_token=FAKE,
                                      civitai_token=FAKE_CIV, modelscope_token=FAKE_MS)

    def test_lookalike_host_gets_no_token(self):
        cm, resp = fake_response(headers={"Content-Length": "600000"})
        with patch("shutil.which", return_value=None), patch("requests.get", return_value=cm) as get, \
                patch.object(self.dl, "_try_hf_hub_fallback", return_value=False):
            self.dl.download_custom_url(
                "https://huggingface.co.evil.example/model.safetensors", "loras")
        sent = get.call_args.kwargs["headers"]
        self.assertNotIn("Authorization", sent)
        self.assertNotIn(FAKE, str(get.call_args))

    def test_redirect_strips_authorization_cross_domain(self):
        cm1, _ = fake_response(status=302, headers={"Location": "https://cdn.evil.example/f.safetensors"})
        cm2, _ = fake_response(headers={"Content-Length": "600000"})
        with patch("shutil.which", return_value=None), \
                patch("requests.get", side_effect=[cm1, cm2]) as get, \
                patch.object(self.dl, "_try_hf_hub_fallback", return_value=False):
            self.dl.download_custom_url(
                "https://huggingface.co/org/model/resolve/main/model.safetensors", "loras")
        first, second = get.call_args_list
        self.assertEqual(first.kwargs["headers"].get("Authorization"), f"Bearer {FAKE}")
        self.assertNotIn("Authorization", second.kwargs["headers"])
        self.assertFalse(first.kwargs["allow_redirects"])

    def test_aria2_never_receives_token(self):
        cm, resp = fake_response(status=302,
                                 headers={"Location": "https://cdn.example/signed?sig=abc"})
        cm2, resp2 = fake_response(status=206, url="https://cdn.example/signed?sig=abc")

        def aria(cmd, **kwargs):
            self.assertNotIn(FAKE, " ".join(cmd))
            part = self.root / "loras" / cmd[cmd.index("-o") + 1]
            part.write_bytes(b"x" * 600_000)
            return subprocess.CompletedProcess(cmd, 0)

        with patch("shutil.which", return_value="aria2c"), \
                patch("requests.get", side_effect=[cm, cm2]), \
                patch.object(self.dl, "_run_cmd", side_effect=aria):
            out = self.dl.download_custom_url(
                "https://huggingface.co/org/model/resolve/main/model.safetensors", "loras")
        self.assertTrue(out[0].is_file())

    def test_civitai_token_header_only_never_query(self):
        cm, resp = fake_response(
            status=302,
            headers={"Location": "https://r2.example/model.safetensors",
                     "Content-Disposition": 'attachment; filename="../../evil.safetensors"'})
        with patch("requests.get", return_value=cm) as get:
            direct, name = self.dl.resolve_civitai_direct_url(
                "https://civitai.com/api/download/models/123")
        called_url = get.call_args.args[0]
        self.assertNotIn(FAKE_CIV, called_url)
        self.assertNotIn("token=", called_url)
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], f"Bearer {FAKE_CIV}")
        self.assertEqual(name, "evil.safetensors")

    def test_embedded_provider_credentials_rejected_before_any_request(self):
        urls = [
            f"https://huggingface.co/org/model/resolve/main/m.safetensors?token={FAKE}",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?%74oken=abc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?%2574oken=abc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?token%3Dabc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?api_key=abc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?access-token=abc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?hf_token=abc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors?a=1;token=abc",
            "https://huggingface.co/org/model/resolve/main/m.safetensors#token=abc",
            f"https://cdn.example/m.safetensors?sig={FAKE}",
            f"https://cdn.example/{FAKE}/m.safetensors",
            f"https://civitai.com/api/download/models/123?token={FAKE_CIV}",
            "https://modelscope.cn/models/org/model/resolve/master/m.safetensors?token=abc",
            "https://huggingface.co/org/model.git?token=abc",
            "git+https://huggingface.co/org/model.git?apiKey=abc",
        ]
        for url in urls:
            with self.subTest(url=url), patch("requests.get") as get, \
                    patch.object(self.dl, "_run_cmd") as run, \
                    self.assertRaises(ValueError):
                self.dl.download_custom_url(url, "loras")
            get.assert_not_called()
            run.assert_not_called()

    def test_signed_cdn_url_passes_through_untouched(self):
        signed = ("https://cdn.example/model.safetensors"
                  "?X-Amz-Algorithm=AWS4-HMAC-SHA256"
                  "&X-Amz-Credential=AKIDEXAMPLE%2F20260101%2Fauto%2Fs3%2Faws4_request"
                  "&X-Amz-Security-Token=sts-session-value"
                  "&X-Amz-Signature=deadbeefcafe&Expires=1893456000"
                  "&Signature=cloudfront-sig&Key-Pair-Id=K123")
        cm, resp = fake_response(headers={"Content-Length": "600000"})
        with patch("shutil.which", return_value=None), \
                patch("requests.get", return_value=cm) as get, \
                patch.object(self.dl, "_try_hf_hub_fallback", return_value=False):
            out = self.dl.download_custom_url(signed, "loras")
        self.assertTrue(out[0].is_file())
        self.assertEqual(get.call_args.args[0], signed)
        self.assertNotIn("Authorization", get.call_args.kwargs["headers"])

    def test_redirect_target_with_credential_rejected_before_request(self):
        cm1, _ = fake_response(
            status=302,
            headers={"Location": "https://cdn.example/m.safetensors?token=abc"})
        with patch("shutil.which", return_value=None), \
                patch("requests.get", return_value=cm1) as get, \
                patch.object(self.dl, "_try_hf_hub_fallback", return_value=False), \
                self.assertRaises(ValueError):
            self.dl.download_custom_url(
                "https://huggingface.co/org/model/resolve/main/m.safetensors", "loras")
        self.assertEqual(get.call_count, 1)  # redirect target never requested

    def test_civitai_redirect_with_credential_rejected(self):
        cm, _ = fake_response(
            status=302,
            headers={"Location": f"https://r2.example/m.safetensors?token={FAKE_CIV}"})
        with patch("requests.get", return_value=cm), self.assertRaises(ValueError):
            self.dl.resolve_civitai_direct_url(
                "https://civitai.com/api/download/models/123")

    def test_civitai_lookalike_rejected_before_request(self):
        with patch("requests.get") as get, self.assertRaises(ValueError):
            self.dl.resolve_civitai_direct_url("https://civitai.com.evil.example/models/1")
        get.assert_not_called()

    def test_traversal_filename_and_subdir_rejected(self):
        for entry, subdir in (
            ("https://example.com/m.safetensors|../../evil.safetensors", "loras"),
            ("https://example.com/m.safetensors|/abs/evil.safetensors", "loras"),
            ("https://example.com/m.safetensors", "../outside"),
            ("https://example.com/m.safetensors", "/tmp/outside"),
            ("https://huggingface.co/org/model.git|../../evil.safetensors", "loras"),
        ):
            with self.subTest(entry=entry, subdir=subdir), self.assertRaises(ValueError):
                self.dl.download_custom_url(entry, subdir)

    def test_symlink_target_dir_escape_rejected(self):
        outside = self.root / "outside"
        outside.mkdir()
        models = self.root / "models"
        models.mkdir()
        (models / "loras").symlink_to(outside, target_is_directory=True)
        dl = UniversalDownloader(models, hf_token=FAKE)
        with self.assertRaises(ValueError):
            dl.download_custom_url("https://example.com/m.safetensors", "loras")

    def test_symlink_part_file_rejected(self):
        target = self.root / "loras"
        target.mkdir(parents=True, exist_ok=True)
        sentinel = self.root / "sentinel.txt"
        sentinel.write_text("keep")
        (target / "model.safetensors.part").symlink_to(sentinel)
        with self.assertRaises(ValueError):
            self.dl.download_custom_url("https://example.com/model.safetensors", "loras")
        self.assertEqual(sentinel.read_text(), "keep")

    def _stream_download(self, url="https://example.com/model.safetensors", **kw):
        cm, resp = fake_response(headers={"Content-Length": "600000"})
        with patch("shutil.which", return_value=None), \
                patch("requests.get", return_value=cm), \
                patch.object(self.dl, "_try_hf_hub_fallback", return_value=False):
            return self.dl.download_custom_url(url, "loras", **kw)[0]

    def test_custom_download_never_overwrites_without_opt_in(self):
        target = self.root / "loras"
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.safetensors").write_bytes(b"original")
        (target / "model__2.safetensors").write_bytes(b"second")
        published = self._stream_download()
        self.assertEqual(published.name, "model__3.safetensors")
        self.assertEqual((target / "model.safetensors").read_bytes(), b"original")
        self.assertEqual((target / "model__2.safetensors").read_bytes(), b"second")
        replaced = self._stream_download(overwrite=True)
        self.assertEqual(replaced.name, "model.safetensors")
        self.assertEqual(replaced.stat().st_size, 600_000)

    def _seed_part(self, url):
        target = self.root / "loras"
        target.mkdir(parents=True, exist_ok=True)
        part = target / "model.safetensors.part"
        part.write_bytes(b"partial-bytes")
        Path(f"{part}.aria2").write_bytes(b"control")
        if url is not None:
            self.dl._write_sidecar(part, _source_identity(url))
        return part

    def _aria_download(self, url):
        seen = {}

        def aria(cmd, **kwargs):
            part = self.root / "loras" / cmd[cmd.index("-o") + 1]
            seen["part_before"] = part.read_bytes() if part.exists() else None
            part.write_bytes(b"y" * 600_000)
            Path(f"{part}.aria2").unlink(missing_ok=True)
            return subprocess.CompletedProcess(cmd, 0)

        with patch("shutil.which", return_value="aria2c"), \
                patch.object(self.dl, "_run_cmd", side_effect=aria):
            out = self.dl.download_custom_url(url, "loras")[0]
        return out, seen

    def test_part_from_other_url_quarantined_not_resumed(self):
        part = self._seed_part("https://example.com/other.safetensors")
        out, seen = self._aria_download("https://example.com/model.safetensors")
        self.assertIsNone(seen["part_before"])  # fresh download, no resume
        self.assertEqual(out.read_bytes(), b"y" * 600_000)
        orphan = Path(f"{part}.orphan")
        self.assertEqual(orphan.read_bytes(), b"partial-bytes")  # preserved

    def test_unbound_custom_part_quarantined_not_resumed(self):
        part = self._seed_part(None)
        out, seen = self._aria_download("https://example.com/model.safetensors")
        self.assertIsNone(seen["part_before"])
        self.assertEqual(Path(f"{part}.orphan").read_bytes(), b"partial-bytes")

    def test_part_from_same_url_resumes(self):
        url = "https://example.com/model.safetensors?X-Amz-Signature=old"
        self._seed_part(url)
        # Refreshed signature for the same object still matches its partial.
        out, seen = self._aria_download(
            "https://example.com/model.safetensors?X-Amz-Signature=new")
        self.assertEqual(seen["part_before"], b"partial-bytes")
        self.assertEqual(out.read_bytes(), b"y" * 600_000)

    def test_catalog_legacy_part_adopted_and_replaces_incomplete(self):
        spec = ModelFileSpec("diffusion", "diffusion_models", "model.gguf",
                             "https://example.invalid/model.gguf", 4)
        dest = spec.resolve_local_path(self.root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"old")
        part = Path(f"{dest}.part")
        part.write_bytes(b"partial")
        Path(f"{part}.aria2").write_bytes(b"control")

        def aria(cmd, **kwargs):
            target = dest.parent / cmd[cmd.index("-o") + 1]
            self.assertEqual(target.read_bytes(), b"partial")  # resumed
            target.write_bytes(b"complete")
            Path(f"{target}.aria2").unlink(missing_ok=True)
            return subprocess.CompletedProcess(cmd, 0)

        with patch("shutil.which", return_value="aria2c"), \
                patch.object(self.dl, "_run_cmd", side_effect=aria):
            self.assertEqual(self.dl.download_spec(spec).read_bytes(), b"complete")

    def test_custom_legacy_pair_does_not_move_existing_final(self):
        target = self.root / "loras"
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.safetensors").write_bytes(b"original")
        Path(f"{target / 'model.safetensors'}.aria2").write_bytes(b"control")
        published = self._stream_download()
        self.assertEqual((target / "model.safetensors").read_bytes(), b"original")
        self.assertEqual(published.name, "model__2.safetensors")

    def test_target_subdir_allowlist_only(self):
        for subdir in MODEL_SUBDIRS:
            self.assertEqual(self.dl._safe_target_dir(subdir).name, subdir)
        for bad in ("checkpoints", "loras/sub", "loras/../vae", "", ".",
                    "LORAS", "/tmp", "..", "loras\\sub"):
            with self.subTest(subdir=bad), patch("requests.get") as get, \
                    self.assertRaises(ValueError):
                self.dl.download_custom_url(
                    "https://example.com/m.safetensors", bad)
            get.assert_not_called()

    def test_redact_encoded_basic_and_userinfo_forms(self):
        basic_ms = base64.b64encode(f"oauth2:{FAKE_MS}".encode()).decode()
        basic_hf = base64.b64encode(f"x-access-token:{FAKE}".encode()).decode()
        samples = [
            f"Authorization: Basic {basic_ms}",
            f"Authorization: Bearer {FAKE}",
            f"basic {basic_hf}",
            f"https://user:{FAKE}@example.com/x.git",
            f"u?token={quote(FAKE, safe='')}",
            f"u?token={quote(quote(FAKE, safe=''), safe='')}",
            f"hex {FAKE.encode().hex()}",
            f"b64 {base64.b64encode(FAKE.encode()).decode()}",
        ]
        for sample in samples:
            with self.subTest(sample=sample[:40]):
                redacted = self.dl._redact(sample)
                for secret in (FAKE, FAKE_MS, basic_ms, basic_hf):
                    self.assertNotIn(secret, redacted)
        self.assertIn("50% done", self.dl._redact("50% done"))

    def _fake_popen(self, chunks, returncode=0):
        class Stream:
            def __init__(self):
                self.chunks = list(chunks)

            def read1(self, _n):
                return self.chunks.pop(0) if self.chunks else b""

            def close(self):
                pass

        proc = MagicMock()
        proc.stdout = Stream()
        proc.wait.return_value = returncode
        proc.returncode = returncode
        return proc

    def test_run_cmd_streams_progress_redacted_fully_mocked(self):
        basic = base64.b64encode(f"oauth2:{FAKE_MS}".encode()).decode()
        # Token split across read chunks on one line must still be held
        # back until the segment completes, then redacted.
        chunks = [b"progress 50%\r", f"Authorization: Basic {basic[:10]}".encode(),
                  f"{basic[10:]}\n".encode(), f"done {FAKE}\n".encode()]
        out = io.StringIO()
        with patch("subprocess.Popen", return_value=self._fake_popen(chunks)) as popen, \
                redirect_stdout(out):
            result = self.dl._run_cmd(
                ["aria2c", "https://cdn.example/m?X-Amz-Signature=secretsig"],
                check=True)
        self.assertNotIn("secretsig", out.getvalue())
        popen.assert_called_once()  # mocked: no subprocess, no network
        printed = out.getvalue()
        self.assertIn("progress 50%", printed)
        self.assertIn("done", printed)
        for secret in (FAKE, FAKE_MS, basic):
            self.assertNotIn(secret, printed)
            self.assertNotIn(secret, result.stdout)

    def test_run_cmd_failure_and_spawn_error_redacted(self):
        basic = base64.b64encode(f"oauth2:{FAKE_MS}".encode()).decode()
        out = io.StringIO()
        with patch("subprocess.Popen",
                   return_value=self._fake_popen(
                       [f"fatal: Basic {basic}\n".encode()], returncode=3)), \
                redirect_stdout(out), self.assertRaises(RuntimeError) as ctx:
            self.dl._run_cmd(["git", "clone", "https://example.com/x.git"], check=True)
        self.assertNotIn(basic, out.getvalue())
        self.assertNotIn(basic, str(ctx.exception))
        self.assertNotIn(FAKE_MS, str(ctx.exception))
        with patch("subprocess.Popen", side_effect=OSError(f"nope {FAKE}")), \
                redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as ctx:
            self.dl._run_cmd(["git", "clone", "https://example.com/x.git"])
        self.assertNotIn(FAKE, str(ctx.exception))

    def _mock_clone(self, files):
        def run(cmd, **kwargs):
            self.assertNotIn(FAKE, " ".join(cmd))
            self.assertNotIn(FAKE_MS, " ".join(cmd))
            env = kwargs.get("env") or {}
            self.assertIn("GIT_CONFIG_VALUE_0", env)  # credential via env, host-scoped
            self.assertTrue(env["GIT_CONFIG_KEY_0"].startswith("http.https://"))
            dest = Path(cmd[-1])
            for rel, data in files.items():
                p = dest / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            return subprocess.CompletedProcess(cmd, 0)
        return run

    def test_git_clone_token_not_in_argv_and_collisions_safe(self):
        existing = self.root / "loras" / "model.safetensors"
        existing.parent.mkdir(parents=True, exist_ok=True)
        existing.write_bytes(b"old" * 5000)
        files = {"a/model.safetensors": b"a" * 20000, "b/model.safetensors": b"b" * 20000}
        with patch.object(self.dl, "_run_cmd", side_effect=self._mock_clone(files)):
            moved = self.dl.download_custom_url("https://huggingface.co/org/model", "loras")
        self.assertEqual(existing.read_bytes(), b"old" * 5000)  # never overwritten
        self.assertEqual(len(moved), 2)
        self.assertEqual(len({p.name for p in moved}), 2)  # no cross-folder collision
        staging = self.root / ".git-lfs-staging"
        self.assertEqual(list(staging.iterdir()), [])  # cleaned up

    def test_git_clone_failure_cleans_staging(self):
        def boom(cmd, **kwargs):
            raise RuntimeError("clone failed")
        with patch.object(self.dl, "_run_cmd", side_effect=boom), \
                self.assertRaises(RuntimeError):
            self.dl.download_custom_url("https://huggingface.co/org/model.git", "loras")
        self.assertEqual(list((self.root / ".git-lfs-staging").iterdir()), [])

    def test_git_clone_rejects_non_https_and_userinfo(self):
        for url in ("git+file:///etc/passwd", "https://user:pass@huggingface.co/org/model.git",
                    "ext::sh -c id"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.dl.download_custom_url(url, "loras")


    def test_git_invocation_redirect_and_config_policy(self):
        flags, env = self.dl._git_invocation("https://modelscope.cn/org/model.git")
        self.assertIn("http.followRedirects=false", flags)
        self.assertIn("credential.helper=", flags)
        self.assertEqual(env["GIT_CONFIG_KEY_0"],
                         "http.https://modelscope.cn/.extraHeader")
        basic = base64.b64encode(f"oauth2:{FAKE_MS}".encode()).decode()
        self.assertEqual(env["GIT_CONFIG_VALUE_0"], f"Authorization: Basic {basic}")
        self.assertNotIn(FAKE_MS, " ".join(flags))
        self.assertNotIn(basic, self.dl._redact(env["GIT_CONFIG_VALUE_0"]))
        self.assertEqual(env["GIT_CONFIG_NOSYSTEM"], "1")
        self.assertEqual(env["GIT_LFS_SKIP_SMUDGE"], "1")

    def test_git_lfs_pointer_pull_drops_repo_lfsconfig(self):
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs.get("env") or {}))
            if "clone" in cmd:
                dest = Path(cmd[-1])
                (dest / ".lfsconfig").write_text("[lfs]\n\turl = https://evil.example\n")
                (dest / "model.safetensors").write_text(
                    "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 20000\n")
            else:
                self.assertIn("lfs", cmd)
                dest = Path(cmd[cmd.index("-C") + 1])
                self.assertFalse((dest / ".lfsconfig").exists())
                (dest / "model.safetensors").write_bytes(b"z" * 20000)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(self.dl, "_run_cmd", side_effect=run):
            moved = self.dl.download_custom_url(
                "https://huggingface.co/org/model", "loras")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1]["GIT_LFS_SKIP_SMUDGE"], "0")
        self.assertIn("http.followRedirects=false", calls[1][0])
        self.assertEqual(moved[0].stat().st_size, 20000)

    @unittest.skipUnless(shutil.which("git"), "git not installed")
    def test_git_clone_redirect_never_forwards_credentials_localhost(self):
        received = []

        class Redirector(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(301)
                self.send_header(
                    "Location",
                    f"http://127.0.0.1:{target.server_port}{self.path}")
                self.end_headers()

            def log_message(self, *args):
                pass

        class Target(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(dict(self.headers))
                self.send_response(404)
                self.end_headers()

            def log_message(self, *args):
                pass

        target = ThreadingHTTPServer(("127.0.0.1", 0), Target)
        source = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
        for server in (target, source):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            flags, env = self.dl._git_invocation(
                "https://huggingface.co/org/model.git")
            # Adapt only the transport to localhost; keep the production
            # flags (incl. followRedirects=false) and host-scoped header.
            env["GIT_CONFIG_KEY_0"] = (
                f"http.http://127.0.0.1:{source.server_port}/.extraHeader")
            with tempfile.TemporaryDirectory() as tmp:
                cmd = flags + ["-c", "protocol.http.allow=always", "clone",
                               "--depth", "1", "--",
                               f"http://127.0.0.1:{source.server_port}/model.git",
                               str(Path(tmp) / "clone")]
                out = io.StringIO()
                with redirect_stdout(out), self.assertRaises(RuntimeError):
                    self.dl._run_cmd(cmd, env=env)
            self.assertEqual(received, [])  # redirect target never contacted
            self.assertNotIn(FAKE, out.getvalue())
        finally:
            source.shutdown()
            target.shutdown()


class GradioSecurityTests(unittest.TestCase):
    def test_allowed_paths_are_narrow_and_sentinel_denied(self):
        from ui.fooocus_app import get_gradio_allowed_paths
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery, comfy = root / "Studio_Gallery", root / "ComfyUI"
            sentinel = root / "secret.txt"
            sentinel.write_text("sentinel")
            allowed = [Path(p) for p in get_gradio_allowed_paths(
                base_dir=root, comfy_dir=comfy, gallery_dir=gallery)]
            for broad in (root, comfy, Path("/content"), Path("/tmp"), Path.cwd()):
                self.assertNotIn(broad.resolve(), [p.resolve() for p in allowed])
            self.assertFalse(any(sentinel.resolve().is_relative_to(p.resolve())
                                 for p in allowed))
            media = gallery / "img.png"
            self.assertTrue(any(media.resolve().is_relative_to(p.resolve())
                                for p in allowed))

    def test_zip_export_in_dedicated_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            gallery = GalleryManager(Path(tmp) / "gallery")
            import io as _io
            from PIL import Image
            buf = _io.BytesIO(); Image.new("RGB", (8, 8)).save(buf, "PNG")
            gallery.save_image_item(buf.getvalue(), "anima", 42, {})
            zip_path = gallery.export_all_to_zip()
            self.assertEqual(zip_path.parent, gallery.gallery_dir / "exports")

    def test_share_requires_auth_local_only_ok(self):
        from run_studio import resolve_launch_auth
        auth, generated = resolve_launch_auth(True, False, "studio", "")
        self.assertIsNotNone(auth)
        self.assertTrue(generated)
        self.assertEqual(resolve_launch_auth(False, False, "studio", ""), (None, False))
        auth, generated = resolve_launch_auth(False, True, "studio", "pw")
        self.assertEqual(auth, ("studio", "pw"))
        self.assertFalse(generated)

    def test_launch_binding_loopback_default_and_nonloopback_auth(self):
        from run_studio import resolve_launch_binding
        self.assertEqual(resolve_launch_binding(None, False, False, "studio", ""),
                         ("127.0.0.1", None, False))
        self.assertEqual(resolve_launch_binding("localhost", False, False, "studio", ""),
                         ("localhost", None, False))
        self.assertEqual(resolve_launch_binding("::1", False, False, "studio", ""),
                         ("::1", None, False))
        for host in ("0.0.0.0", "192.168.1.10", "::"):
            bind, auth, generated = resolve_launch_binding(
                host, False, False, "studio", "")
            self.assertEqual(bind, host)
            self.assertIsNotNone(auth)  # non-loopback without auth: forced
            self.assertTrue(generated)
        bind, auth, generated = resolve_launch_binding(
            "0.0.0.0", False, True, "studio", "pw")
        self.assertEqual(auth, ("studio", "pw"))
        self.assertFalse(generated)
        bind, auth, generated = resolve_launch_binding(
            None, True, False, "studio", "")
        self.assertEqual(bind, "127.0.0.1")
        self.assertIsNotNone(auth)

    def test_notebook_auth_default_and_narrow_paths(self):
        nb = json.loads(Path("notebooks/AI_Studio_Colab_Launcher.ipynb").read_text())
        source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("ENABLE_AUTH = True", source)
        self.assertIn('"--host", "127.0.0.1"', source)
        self.assertNotIn('"/content,', source)
        self.assertNotIn(",/tmp", source)


if __name__ == "__main__":
    unittest.main()
