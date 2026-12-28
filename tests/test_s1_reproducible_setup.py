"""S1 reproducible setup: mocked git/pip, sentinel files must survive."""
import json, subprocess, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from core import reproducible_setup as rs

SHA = "a" * 40
SPEC = {"repository": "https://example.invalid/repo.git", "commit": SHA}

class FakeGit:
    def __init__(self, head=SHA, dirty="", fail_fetch=False):
        self.head, self.dirty, self.fail_fetch, self.calls = head, dirty, fail_fetch, []
    def __call__(self, cmd, check=True, text=True):
        self.calls.append(cmd)
        out, rc = "", 0
        if "rev-parse" in cmd: out = self.head + "\n"
        elif "show" in cmd:
            out = 'IMG_ARCH_LIST = {"wan"}\r\n'
            if not text: out = out.encode()
        elif "status" in cmd: out = self.dirty
        elif "fetch" in cmd and self.fail_fetch: rc = 1
        elif "checkout" in cmd:
            Path(cmd[2], "main.py").write_text("x")
            Path(cmd[2], "loader.py").write_bytes(b'IMG_ARCH_LIST = {"wan"}\r\n')
        if check and rc: raise subprocess.CalledProcessError(rc, cmd)
        return subprocess.CompletedProcess(cmd, rc, out, "")

class CheckoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.path = self.root / "ComfyUI"
    def fresh(self, git=None):
        return rs.ensure_managed_checkout(self.path, SPEC, required_file="main.py", runner=git or FakeGit())
    def test_fresh_and_repeat(self):
        self.fresh(); self.fresh()
        self.assertTrue((self.path / "main.py").exists())
    def test_foreign_sentinel_survives(self):
        self.path.mkdir(); (self.path / "sentinel.txt").write_text("mine")
        with self.assertRaises(RuntimeError): self.fresh()
        self.assertEqual((self.path / "sentinel.txt").read_text(), "mine")
    def test_sha_mismatch_and_dirty_fail_closed(self):
        self.fresh()
        with self.assertRaises(RuntimeError): self.fresh(FakeGit(head="b" * 40))
        with self.assertRaises(RuntimeError): self.fresh(FakeGit(dirty=" M main.py\n"))
    def test_fetch_failure_no_fallback(self):
        with self.assertRaises(RuntimeError): self.fresh(FakeGit(fail_fetch=True))
    def test_patch_idempotent_managed_only(self):
        self.fresh()
        self.assertTrue(rs.patch_krea2_allowlist(self.path, SPEC, runner=FakeGit()))
        self.assertFalse(rs.patch_krea2_allowlist(self.path, SPEC, runner=FakeGit()))
        self.assertIn('"krea2"', (self.path / "loader.py").read_text())
        other = self.root / "other"; other.mkdir(); (other / "loader.py").write_text("IMG_ARCH_LIST = {}\n")
        with self.assertRaises(RuntimeError): rs.patch_krea2_allowlist(other, SPEC)

class PipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
    def runner_factory(self, plan):
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            if "check" in cmd: return subprocess.CompletedProcess(cmd, 0, "No broken requirements found.\n", "")
            if "--report" in cmd:
                Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps({"install": plan}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return run, calls
    def test_protected_change_aborts_before_install(self):
        plan = [{"metadata": {"name": "torch", "version": "9.9"}}]
        run, calls = self.runner_factory(plan)
        with patch.object(rs, "protected_snapshot", return_value={"torch": "2.14.1+cu130"}):
            with self.assertRaises(RuntimeError):
                rs.guarded_pip_install(["spandrel==0.4.2"], constraints=[], work_dir=self.root, runner=run)
        installs = [c for c in calls if "install" in c and "--dry-run" not in c]
        self.assertEqual(installs, [])
    def test_mandatory_whole_optional_separate_same_constraints(self):
        run, calls = self.runner_factory([])
        orig = run
        def flaky(cmd, check=True):
            if "install" in cmd and "--dry-run" not in cmd and "hf-xet==1.8.2" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "")
            return orig(cmd, check)
        with patch.object(rs, "protected_snapshot", return_value={"torch": "2.14.1+cu130"}):
            out = rs.guarded_pip_install(["gradio==6.34.0", "hf-xet==1.8.2"], constraints=[self.root / "c.txt"],
                                         work_dir=self.root, runner=flaky, optional=("hf-xet",))
        self.assertEqual(out["skipped_optional"], ["hf-xet==1.8.2"])
        installs = [c for c in calls if "install" in c and "--dry-run" not in c]
        # Mandatory installed as one whole set, optional separately.
        self.assertTrue(any("gradio==6.34.0" in c and "hf-xet==1.8.2" not in c for c in installs))
        for c in calls:
            if "install" in c: self.assertIn("-c", c)
    def test_mandatory_resolution_failure_no_partial_install(self):
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            if "check" in cmd: return subprocess.CompletedProcess(cmd, 0, "No broken requirements found.\n", "")
            if "--dry-run" in cmd: return subprocess.CompletedProcess(cmd, 1, "", "conflict")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with patch.object(rs, "protected_snapshot", return_value={}):
            with self.assertRaises(RuntimeError):
                rs.guarded_pip_install(["gradio==6.34.0", "requests==2.34.2", "hf-xet==1.8.2"],
                                       constraints=[], work_dir=self.root, runner=run, optional=("hf-xet",))
        installs = [c for c in calls if "install" in c and "--dry-run" not in c]
        self.assertEqual(installs, [])
    def test_protected_same_version_reinstall_rejected(self):
        plan = [{"metadata": {"name": "torch", "version": "2.14.1+cu130"}}]
        run, calls = self.runner_factory(plan)
        with patch.object(rs, "protected_snapshot", return_value={"torch": "2.14.1+cu130"}):
            with self.assertRaises(RuntimeError):
                rs.guarded_pip_install(["spandrel==0.4.2"], constraints=[], work_dir=self.root, runner=run)
        self.assertEqual([c for c in calls if "install" in c and "--dry-run" not in c], [])
    def test_malformed_and_missing_report_rejected(self):
        for content in (None, "not json", "{}", '{"install": {}}',
                        '{"install": [{"metadata": {"name": "x"}}]}',
                        '{"install": [42]}'):
            report = self.root / "r.json"
            if content is None:
                report.unlink(missing_ok=True)
            else:
                report.write_text(content)
            with self.assertRaises(RuntimeError, msg=repr(content)):
                rs.audit_pip_report(report, {})
        # Dry-run success but no report written must abort before install.
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            if "check" in cmd: return subprocess.CompletedProcess(cmd, 0, "No broken requirements found.\n", "")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with patch.object(rs, "protected_snapshot", return_value={}):
            with self.assertRaises(RuntimeError):
                rs.guarded_pip_install(["gradio==6.34.0"], constraints=[], work_dir=self.root, runner=run)
        self.assertEqual([c for c in calls if "install" in c and "--dry-run" not in c], [])
    def test_mandatory_studio_dep_wins_over_upstream_optional(self):
        # kornia/spandrel are Studio direct deps also listed optional by
        # ComfyUI: failure must abort as mandatory, never skip as optional.
        run, calls = self.runner_factory([])
        orig = run
        def failing(cmd, check=True):
            if "install" in cmd and "--dry-run" not in cmd and any("kornia" in c for c in cmd):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 1, "", "boom")
            return orig(cmd, check)
        with patch.object(rs, "protected_snapshot", return_value={}):
            with self.assertRaises(RuntimeError):
                rs.guarded_pip_install(
                    ["kornia==0.9.2", "spandrel==0.4.2", "hf-xet==1.8.2"],
                    constraints=[], work_dir=self.root, runner=failing,
                    optional=("kornia", "spandrel", "hf-xet"),
                    mandatory=("kornia", "spandrel"))
        installs = [c for c in calls if "install" in c and "--dry-run" not in c]
        # Installed once as the mandatory whole set, not per-package optional.
        self.assertEqual(len(installs), 1)
        self.assertTrue(any("kornia==0.9.2" in c and "spandrel==0.4.2" in c
                            and "hf-xet==1.8.2" not in c for c in installs))
    def test_manifest_pins(self):
        root = Path(__file__).resolve().parents[1]
        m = rs.load_manifest(root)
        self.assertEqual(m["comfyui"]["commit"], "3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed")
        self.assertEqual(m["comfyui_gguf"]["status"], "candidate-gpu-untested")
        self.assertEqual(m["packages"]["comfy-kitchen"]["version"], "0.2.45")


class RealGitAndLegacyTests(unittest.TestCase):
    """Real local git checkout + sentinel files, not mocks only."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        src = self.root / "upstream"; src.mkdir()
        (src / "__init__.py").write_text("")
        (src / "loader.py").write_text('IMG_ARCH_LIST = {"wan"}\n')
        def git(*a, cwd=src):
            subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True, text=True)
        git("init", "-q"); git("config", "user.email", "t@t"); git("config", "user.name", "t")
        git("add", "."); git("commit", "-qm", "init")
        sha = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.spec = {"repository": str(src), "commit": sha}
        self.gguf = self.root / "custom_nodes" / "ComfyUI_GGUF"
        self.gguf.parent.mkdir(parents=True)
    def test_real_checkout_patch_exact_and_tamper_rejected(self):
        rs.ensure_managed_checkout(self.gguf, self.spec, required_file="__init__.py",
                                   allowed_dirty=("loader.py",))
        self.assertTrue(rs.patch_krea2_allowlist(self.gguf, self.spec))
        self.assertFalse(rs.patch_krea2_allowlist(self.gguf, self.spec))
        # Repeat setup reuses checkout with exact patched loader.
        rs.ensure_managed_checkout(self.gguf, self.spec, required_file="__init__.py",
                                   allowed_dirty=("loader.py",))
        # Any other loader change is rejected and left untouched.
        tampered = (self.gguf / "loader.py").read_text() + "# user tweak\n"
        (self.gguf / "loader.py").write_text(tampered)
        with self.assertRaises(RuntimeError):
            rs.patch_krea2_allowlist(self.gguf, self.spec)
        self.assertEqual((self.gguf / "loader.py").read_text(), tampered)
    def test_symlinked_loader_and_checkout_rejected_sentinel_safe(self):
        rs.ensure_managed_checkout(self.gguf, self.spec, required_file="__init__.py",
                                   allowed_dirty=("loader.py",))
        # Loader replaced by symlink to an outside file holding exact
        # upstream bytes: must be rejected, outside sentinel untouched.
        outside = self.root / "outside-loader.py"
        outside.write_text('IMG_ARCH_LIST = {"wan"}\n')
        (self.gguf / "loader.py").unlink()
        (self.gguf / "loader.py").symlink_to(outside)
        with self.assertRaises(RuntimeError):
            rs.patch_krea2_allowlist(self.gguf, self.spec)
        with self.assertRaises(RuntimeError):
            rs.ensure_managed_checkout(self.gguf, self.spec, required_file="__init__.py",
                                       allowed_dirty=("loader.py",))
        self.assertEqual(outside.read_text(), 'IMG_ARCH_LIST = {"wan"}\n')
        self.assertTrue((self.gguf / "loader.py").is_symlink())
        # Symlinked checkout directory itself is rejected outright.
        link = self.root / "linked-checkout"
        link.symlink_to(self.gguf, target_is_directory=True)
        with self.assertRaises(RuntimeError):
            rs.ensure_managed_checkout(link, self.spec, required_file="__init__.py",
                                       allowed_dirty=("loader.py",))
        self.assertEqual(outside.read_text(), 'IMG_ARCH_LIST = {"wan"}\n')
    def test_legacy_conflicts_and_moss_sentinel_untouched(self):
        cn = self.gguf.parent
        legacy_dir = cn / "ComfyUI-GGUF"; legacy_dir.mkdir()
        (legacy_dir / "sentinel.txt").write_text("mine")
        with self.assertRaises(RuntimeError):
            rs.check_legacy_gguf_link(legacy_dir, self.gguf)
        self.assertEqual((legacy_dir / "sentinel.txt").read_text(), "mine")
        legacy_dir.rename(cn / "moved")
        (cn / "ComfyUI-GGUF").symlink_to(cn / "moved", target_is_directory=True)
        with self.assertRaises(RuntimeError):
            rs.check_legacy_gguf_link(cn / "ComfyUI-GGUF", self.gguf)
        self.assertEqual((cn / "moved" / "sentinel.txt").read_text(), "mine")
        moss = cn / "moss-image"; moss.mkdir(); (moss / "sentinel.txt").write_text("keep")
        self.assertIn("NOT deleted", rs.legacy_moss_notice(cn))
        self.assertEqual((moss / "sentinel.txt").read_text(), "keep")

class BytePreservationTests(unittest.TestCase):
    """S1.1: CRLF loader blob must survive git show + patch byte-exact."""
    def make(self, loader_bytes):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = Path(tmp.name); src = root / "upstream"; src.mkdir()
        (src / "__init__.py").write_text("")
        (src / "loader.py").write_bytes(loader_bytes)
        def git(*a, cwd=src):
            subprocess.run(["git", "-C", str(cwd), *a], check=True,
                           capture_output=True)
        git("init", "-q"); git("config", "user.email", "t@t")
        git("config", "user.name", "t"); git("config", "core.autocrlf", "false")
        git("add", "."); git("commit", "-qm", "init")
        sha = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        spec = {"repository": str(src), "commit": sha}
        gguf = root / "custom_nodes" / "ComfyUI_GGUF"
        gguf.parent.mkdir(parents=True)
        rs.ensure_managed_checkout(gguf, spec, required_file="__init__.py",
                                   allowed_dirty=("loader.py",))
        return root, gguf, spec
    def test_crlf_and_lf_fresh_patch_rerun_foreign_rejected(self):
        for eol in (b"\r\n", b"\n"):
            with self.subTest(eol=eol):
                upstream = (b"# header" + eol +
                            b'IMG_ARCH_LIST = {"wan"}' + eol +
                            b"# tail" + eol)
                root, gguf, spec = self.make(upstream)
                self.assertEqual((gguf / "loader.py").read_bytes(), upstream)
                self.assertTrue(rs.patch_krea2_allowlist(gguf, spec))
                patched = (gguf / "loader.py").read_bytes()
                self.assertEqual(patched, upstream.replace(
                    b"IMG_ARCH_LIST = {", b'IMG_ARCH_LIST = {"krea2", ', 1))
                self.assertEqual(patched.count(b"\r\n"), upstream.count(b"\r\n"))
                self.assertFalse(rs.patch_krea2_allowlist(gguf, spec))
                self.assertEqual((gguf / "loader.py").read_bytes(), patched)
                foreign = patched + b"# user tweak" + eol
                (gguf / "loader.py").write_bytes(foreign)
                with self.assertRaises(RuntimeError):
                    rs.patch_krea2_allowlist(gguf, spec)
                self.assertEqual((gguf / "loader.py").read_bytes(), foreign)
    def test_git_show_failure_rejected_unchanged(self):
        upstream = b'IMG_ARCH_LIST = {"wan"}\r\n'
        root, gguf, spec = self.make(upstream)
        def failing(cmd, check=True, text=True):
            return subprocess.CompletedProcess(cmd, 1, b"" if not text else "", b"boom")
        with self.assertRaises(RuntimeError):
            rs.patch_krea2_allowlist(gguf, spec, runner=failing)
        self.assertEqual((gguf / "loader.py").read_bytes(), upstream)
    def test_symlink_crlf_sentinel_untouched(self):
        upstream = b'IMG_ARCH_LIST = {"wan"}\r\n'
        root, gguf, spec = self.make(upstream)
        outside = root / "outside.py"; outside.write_bytes(upstream)
        (gguf / "loader.py").unlink()
        (gguf / "loader.py").symlink_to(outside)
        with self.assertRaises(RuntimeError):
            rs.patch_krea2_allowlist(gguf, spec)
        self.assertEqual(outside.read_bytes(), upstream)

if __name__ == "__main__":
    unittest.main()
