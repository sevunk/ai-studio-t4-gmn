"""Security regression tests: fake tokens, mocked HTTP/subprocess only."""
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import quote

from core.downloader import UniversalDownloader, provider_for_url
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
                f"https://civitai.com/api/download/models/123?token={FAKE_CIV}")
        called_url = get.call_args.args[0]
        self.assertNotIn(FAKE_CIV, called_url)
        self.assertNotIn("token=", called_url)
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], f"Bearer {FAKE_CIV}")
        self.assertEqual(name, "evil.safetensors")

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

    def test_logs_and_exceptions_redacted(self):
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(RuntimeError) as ctx:
            self.dl._run_cmd(["git", "clone", f"https://user:{FAKE}@example.com/x.git"],
                             check=True)
        # git may not be the failure path in every env; redaction is the point.
        self.assertNotIn(FAKE, out.getvalue())
        self.assertNotIn(FAKE, str(ctx.exception))
        self.assertNotIn(quote(FAKE, safe=""), self.dl._redact(f"u?token={quote(FAKE, safe='')}"))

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

    def test_notebook_auth_default_and_narrow_paths(self):
        nb = json.loads(Path("notebooks/AI_Studio_Colab_Launcher.ipynb").read_text())
        source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("ENABLE_AUTH = True", source)
        self.assertNotIn('"/content,', source)
        self.assertNotIn(",/tmp", source)


if __name__ == "__main__":
    unittest.main()
