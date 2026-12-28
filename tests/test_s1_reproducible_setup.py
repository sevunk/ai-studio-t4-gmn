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
    def __call__(self, cmd, check=True):
        self.calls.append(cmd)
        out, rc = "", 0
        if "rev-parse" in cmd: out = self.head + "\n"
        elif "status" in cmd: out = self.dirty
        elif "fetch" in cmd and self.fail_fetch: rc = 1
        elif "checkout" in cmd:
            Path(cmd[2], "main.py").write_text("x")
            Path(cmd[2], "loader.py").write_text('IMG_ARCH_LIST = {"wan"}\n')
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
        self.assertTrue(rs.patch_krea2_allowlist(self.path, SPEC))
        self.assertFalse(rs.patch_krea2_allowlist(self.path, SPEC))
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
    def test_same_constraints_batch_and_retry_optional_recorded(self):
        run, calls = self.runner_factory([])
        state = {"n": 0}
        orig = run
        def flaky(cmd, check=True):
            if "install" in cmd and "--dry-run" not in cmd and "hf-xet==1.8.2" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "")
            if "install" in cmd and "--dry-run" not in cmd and len([x for x in cmd if "==" in x]) > 1:
                return subprocess.CompletedProcess(cmd, 1, "", "")
            return orig(cmd, check)
        with patch.object(rs, "protected_snapshot", return_value={"torch": "2.14.1+cu130"}):
            out = rs.guarded_pip_install(["gradio==6.34.0", "hf-xet==1.8.2"], constraints=[self.root / "c.txt"],
                                         work_dir=self.root, runner=flaky, optional=("hf-xet",))
        self.assertEqual(out["skipped_optional"], ["hf-xet==1.8.2"])
        for c in calls:
            if "install" in c: self.assertIn("-c", c)
    def test_manifest_pins(self):
        root = Path(__file__).resolve().parents[1]
        m = rs.load_manifest(root)
        self.assertEqual(m["comfyui"]["commit"], "3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed")
        self.assertEqual(m["comfyui_gguf"]["status"], "candidate-gpu-untested")
        self.assertEqual(m["packages"]["comfy-kitchen"]["version"], "0.2.45")

if __name__ == "__main__":
    unittest.main()
