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
        state = {e["name"]: e for e in (rs._meta_entry(n, v, [], [])
                 for n, v in [("gradio", "6.34.0"), ("spandrel", "0.4.2"),
                              ("requests", "2.34.2"), ("kornia", "0.9.2")])}
        patcher = patch.object(rs, "installed_metadata", return_value=state)
        patcher.start(); self.addCleanup(patcher.stop)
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


class ProjectedGateTests(unittest.TestCase):
    """S1.2 projected dependency gate (installed overlay + dry-run)."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
    def state(self, *entries):
        return {e["name"]: e for e in
                (rs._meta_entry(n, v, r, x) for n, v, r, x in entries)}
    def colab_state(self):
        return self.state(
            ("datasets", "5.0.1", ["huggingface-hub<2.0,>=0.25.0"], []),
            ("numba", "0.64.0", ["numpy<2.5,>=1.22"], []),
            ("ydf", "0.15.0", ["protobuf<7.0.0,>=5.29.1"], []),
            ("huggingface-hub", "1.33.0", [], []),
            ("numpy", "2.4.6", [], []),
            ("protobuf", "6.33.6", [], []),
            ("transformers", "5.24.1", ["huggingface-hub>=0.34.0"], []),
            ("ipython", "9.0", ["jedi>=0.16"], []))
    def runner_factory(self, plan):
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            if "check" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, "ipython 9.0 requires jedi, which is not installed.\n", "")
            if "--report" in cmd:
                Path(cmd[cmd.index("--report") + 1]).write_text(
                    json.dumps({"install": plan}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return run, calls
    def guarded(self, reqs, plan, installed, **kw):
        run, calls = self.runner_factory(plan)
        with patch.object(rs, "protected_snapshot", return_value={}), \
             patch.object(rs, "installed_metadata", return_value=installed):
            out = rs.guarded_pip_install(reqs, constraints=[],
                                         work_dir=self.root, runner=run, **kw)
        return out, calls
    def test_three_s2_conflicts_abort_before_install(self):
        plan = [{"metadata": {"name": n, "version": v}} for n, v in
                [("huggingface-hub", "2.8.0"), ("numpy", "2.5.5"),
                 ("protobuf", "7.37.0")]]
        run, calls = self.runner_factory(plan)
        with patch.object(rs, "protected_snapshot", return_value={}), \
             patch.object(rs, "installed_metadata",
                          return_value=self.colab_state()):
            with self.assertRaises(RuntimeError) as ctx:
                rs.guarded_pip_install(
                    ["huggingface-hub==2.8.0", "numpy==2.5.5",
                     "protobuf==7.37.0"],
                    constraints=[], work_dir=self.root, runner=run)
        msg = str(ctx.exception)
        for name in ("datasets", "numba", "ydf"):
            self.assertIn(name, msg)
        self.assertEqual(
            [c for c in calls if "install" in c and "--dry-run" not in c], [])
    def test_clean_candidate_passes_jedi_baseline_separate(self):
        out, calls = self.guarded(
            ["huggingface-hub==1.33.0", "numpy==2.4.6",
             "protobuf==6.33.6", "transformers==5.24.1"],
            [], self.colab_state())
        self.assertEqual(out["skipped_optional"], [])
        self.assertTrue(any("jedi" in c for c in out["preexisting_conflicts"]))
        self.assertTrue([c for c in calls
                         if "install" in c and "--dry-run" not in c])
    def test_missing_dependency_and_marker_and_extra(self):
        installed = self.state(("lib", "1.0", [], []))
        report = self.root / "r.json"
        report.write_text(json.dumps({"install": [{"metadata": {
            "name": "app", "version": "1.0",
            "requires_dist": ['gone>=1; python_version >= "3.0"',
                              'gone2>=1; python_version < "2.0"',
                              'lib[feat]>=1; extra == "full"'],
            "provides_extra": ["full"]}}]}))
        conflicts = rs.projected_new_conflicts(report, [], installed=installed)
        self.assertTrue(any("gone>=" in c for c in conflicts))
        self.assertFalse(any("gone2" in c for c in conflicts))
        # extra-gated requirement activates only when the extra is demanded
        self.assertFalse(any("feat" in c for c in conflicts))
        conflicts = rs.projected_new_conflicts(report, ["app[full]"],
                                               installed=installed)
        self.assertTrue(any("feat" in c for c in conflicts))
        # missing top-level mandatory requirement is a conflict
        conflicts = rs.projected_new_conflicts(report, ["nope==1.0"],
                                               installed=installed)
        self.assertTrue(any("nope" in c for c in conflicts))
    def test_optional_conflict_skipped_with_reason_after_mandatory(self):
        installed = self.state(
            ("datasets", "5.0.1", ["huggingface-hub<2.0"], []),
            ("huggingface-hub", "1.33.0", [], []),
            ("gradio", "6.34.0", [], []))
        plans = [[], [{"metadata": {"name": "huggingface-hub",
                                     "version": "2.8.0"}}]]
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            if "check" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "No broken requirements found.\n", "")
            if "--report" in cmd:
                Path(cmd[cmd.index("--report") + 1]).write_text(
                    json.dumps({"install": plans.pop(0)}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with patch.object(rs, "protected_snapshot", return_value={}), \
             patch.object(rs, "installed_metadata", return_value=installed):
            out = rs.guarded_pip_install(
                ["gradio==6.34.0", "huggingface-hub==2.8.0"], constraints=[],
                work_dir=self.root, runner=run, optional=("huggingface-hub",))
        self.assertEqual(out["skipped_optional"], ["huggingface-hub==2.8.0"])
        self.assertIn("datasets",
                      out["optional_skip_reasons"]["huggingface-hub==2.8.0"])
        installs = [c for c in calls if "install" in c and "--dry-run" not in c]
        self.assertEqual(len(installs), 1)  # mandatory only
        self.assertIn("gradio==6.34.0", installs[0])
    def test_malformed_metadata_and_report_rejected(self):
        report = self.root / "r.json"
        for plan in ([{"metadata": {"name": "x", "version": "1.0",
                                     "requires_dist": "not-a-list"}}],
                     [{"metadata": {"name": "x", "version": "1.0",
                                     "requires_dist": ["!!!bad"]}}],
                     [{"metadata": {"name": "x", "version": "not a version!"}}],
                     [{"metadata": {"name": "x", "version": "1.0",
                                     "requires_dist": ['y; bogus_var == "1"']}}]):
            report.write_text(json.dumps({"install": plan}))
            with self.assertRaises(RuntimeError, msg=repr(plan)):
                rs.projected_new_conflicts(report, [], installed={})
    def test_shadowed_duplicate_first_wins(self):
        class Dist:
            def __init__(self, version):
                self.version = version; self.requires = []
                self.metadata = {"Name": "pyparsing"}
            def get_all(self, key): return []
        # metadata.get_all is used via dist.metadata.get_all
        dists = []
        for v in ("3.3.4", "3.1.1"):
            d = Dist(v)
            class Meta(dict):
                def get_all(self, key): return []
            d.metadata = Meta(Name="pyparsing")
            dists.append(d)
        with patch.object(rs.md, "distributions", return_value=dists):
            state = rs.installed_metadata()
        self.assertEqual(state["pyparsing"]["version"], "3.3.4")
    def test_colab_compatible_pins(self):
        root = Path(__file__).resolve().parents[1]
        colab = (root / "constraints-colab.txt").read_text()
        reqs = (root / "requirements.txt").read_text()
        ci = (root / "constraints-ci.txt").read_text()
        for pin in ("huggingface-hub==1.33.0", "transformers==5.24.1",
                    "numpy==2.4.6", "protobuf==6.33.6"):
            self.assertIn(pin, colab)
        for pin in ("huggingface-hub==1.33.0", "numpy==2.4.6",
                    "protobuf==6.33.6"):
            self.assertIn(pin, reqs)
        self.assertIn("numpy==2.4.6", ci)
        # S1.3: 0.2.3's pb2 binding needs protobuf gencode 7.36.1 and
        # refuses the pinned 6.33.6 runtime (ydf); 0.2.2 loads.
        self.assertIn("sentencepiece==0.2.2", colab)
        self.assertIn("sentencepiece==0.2.2", reqs)
        self.assertNotIn("sentencepiece==0.2.3", colab)
        self.assertNotIn("sentencepiece==0.2.3", reqs)

class PackagingGateTests(unittest.TestCase):
    """S1.2 follow-up: official packaging semantics, state-sensitive
    pre-existing conflicts, optional plans cannot break mandatory."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
    def state(self, *entries):
        return {e["name"]: e for e in
                (rs._meta_entry(n, v, r, x) for n, v, r, x in entries)}
    def conflicts(self, installed, plan, top=()):
        report = self.root / "r.json"
        report.write_text(json.dumps({"install": [
            {"metadata": {"name": n, "version": v,
                          "requires_dist": r, "provides_extra": x}}
            for n, v, r, x in plan]}))
        return rs.projected_new_conflicts(report, list(top), installed=installed)
    def test_exclusive_post_and_local_version_semantics(self):
        installed = self.state(("app", "1.0", ["lib>1.0"], []),
                               ("lib", "1.1", [], []))
        # PEP 440: 1.0.post1 does NOT satisfy >1.0 (pip check agrees).
        out = self.conflicts(installed, [("lib", "1.0.post1", [], [])])
        self.assertTrue(any("lib>1.0" in c for c in out), out)
        installed = self.state(("app", "1.0", ["lib!=1.0+cpu"], []),
                               ("lib", "0.9", [], []))
        self.assertEqual(
            self.conflicts(installed, [("lib", "1.0+cu130", [], [])]), [])
        out = self.conflicts(installed, [("lib", "1.0+cpu", [], [])])
        self.assertTrue(any("lib!=1.0+cpu" in c for c in out), out)
    def test_wildcard_and_compatible_release(self):
        installed = self.state(("app", "1.0", ["lib==1.0.*", "dep~=1.4.2"], []),
                               ("lib", "1.0.1", [], []), ("dep", "1.4.3", [], []))
        self.assertEqual(self.conflicts(
            installed, [("lib", "1.0.9", [], []), ("dep", "1.4.9", [], [])]), [])
        out = self.conflicts(
            installed, [("lib", "1.1", [], []), ("dep", "1.5", [], [])])
        self.assertEqual(len(out), 2, out)
    def test_marker_compatible_and_extras_marker_false(self):
        installed = self.state(("lib", "1.0", [], []))
        plan = [("app", "1.0",
                 ['gone; python_version ~= "3.0"',
                  'gone2; python_version ~= "2.0"',
                  'lib[feat]; extra == "full"',
                  'gone3; extra == "full" and python_version < "2.0"'],
                 ["full"])]
        out = self.conflicts(installed, plan)
        self.assertTrue(any("gone;" in c or "gone " in c or c.endswith("gone; python_version ~= \"3.0\" but it is not installed") for c in out), out)
        self.assertFalse(any("gone2" in c for c in out), out)
        # Extra not demanded: extra-gated requirements stay inactive.
        self.assertFalse(any("feat" in c or "gone3" in c for c in out), out)
        out = self.conflicts(installed, plan, top=["app[full]"])
        self.assertTrue(any("feat" in c for c in out), out)
        # Even with the extra demanded, a false environment marker wins.
        self.assertFalse(any("gone3" in c for c in out), out)
    def test_top_extra_with_false_marker_stays_inactive(self):
        # Gemini reproduction: extras from a top requirement whose
        # marker is false must not be noted before the marker check,
        # or they spuriously activate extra-gated requirements.
        installed = self.state(
            ("app", "1.0", ['gone; extra == "full"'], ["full"]))
        self.assertEqual(self.conflicts(
            installed, [], top=['app[full]; python_version < "2.0"']), [])
    def test_baseline_excludes_top_requirements(self):
        # Gemini reproduction: baseline is the installed graph alone.
        # Demanding an extra at top level that pulls a broken
        # dependency is a new conflict, not pre-existing, even though
        # nothing in the plan changes.
        installed = self.state(
            ("app", "1.0", ['gone; extra == "full"'], ["full"]))
        out = self.conflicts(installed, [], top=["app[full]"])
        self.assertTrue(any("gone" in c for c in out), out)
        # Without the top demand the same state is clean.
        self.assertEqual(self.conflicts(installed, []), [])
    def test_prerelease_installed_matches_pip_check(self):
        installed = self.state(("app", "1.0", ["lib>=1.0"], []),
                               ("lib", "0.9", [], []))
        self.assertEqual(
            self.conflicts(installed, [("lib", "2.0a1", [], [])]), [])
    def test_preexisting_conflict_exempt_only_unchanged_state(self):
        installed = self.state(
            ("datasets", "5.0.1", ["huggingface-hub<2.0"], []),
            ("huggingface-hub", "2.8.0", [], []))
        # Unchanged broken state: not attributed to the plan.
        self.assertEqual(self.conflicts(installed, []), [])
        # Same identity, changed state (2.8.0 -> 2.9.0): counts as new.
        out = self.conflicts(
            installed, [("huggingface-hub", "2.9.0", [], [])])
        self.assertTrue(any("datasets" in c for c in out), out)
        # Identical extra-missing conflict across a version bump is
        # the same conflict state, still pre-existing.
        installed = self.state(
            ("torchtune", "0.6.1", ["huggingface_hub[hf_transfer]"], []),
            ("huggingface-hub", "1.33.0", [], ["oauth"]))
        self.assertEqual(self.conflicts(
            installed, [("huggingface-hub", "2.8.0", [], ["oauth"])]), [])
        # Missing -> installed-but-wrong is also a changed state.
        installed = self.state(("app", "1.0", ["lib>=2.0"], []))
        self.assertEqual(self.conflicts(installed, []), [])
        out = self.conflicts(installed, [("lib", "1.0", [], [])])
        self.assertTrue(any("lib>=2.0" in c for c in out), out)
    def test_optional_plan_cannot_break_mandatory(self):
        installed = self.state(("gradio", "6.34.0", [], []))
        plans = [[], [{"metadata": {"name": "gradio", "version": "6.0.0"}}]]
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            if "check" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, "No broken requirements found.\n", "")
            if "--report" in cmd:
                Path(cmd[cmd.index("--report") + 1]).write_text(
                    json.dumps({"install": plans.pop(0)}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with patch.object(rs, "protected_snapshot", return_value={}), \
             patch.object(rs, "installed_metadata", return_value=installed):
            out = rs.guarded_pip_install(
                ["gradio==6.34.0", "hf-xet==1.8.2"], constraints=[],
                work_dir=self.root, runner=run, optional=("hf-xet",),
                mandatory=("gradio",))
        self.assertEqual(out["skipped_optional"], ["hf-xet==1.8.2"])
        self.assertIn("gradio==6.34.0",
                      out["optional_skip_reasons"]["hf-xet==1.8.2"])
        installs = [c for c in calls if "install" in c and "--dry-run" not in c]
        self.assertEqual(len(installs), 1)  # mandatory only
    def test_packaging_missing_fails_closed_before_any_install(self):
        calls = []
        def run(cmd, check=True):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with patch.object(rs, "_PACKAGING_ERROR",
                          ImportError("No module named packaging")):
            with self.assertRaises(RuntimeError) as ctx:
                rs.guarded_pip_install(["gradio==6.34.0"], constraints=[],
                                       work_dir=self.root, runner=run)
            report = self.root / "r.json"
            report.write_text('{"install": []}')
            with self.assertRaises(RuntimeError):
                rs.projected_new_conflicts(report, [], installed={})
        self.assertIn("packaging", str(ctx.exception))
        self.assertIn("not installing it silently", str(ctx.exception))
        self.assertEqual(calls, [])  # nothing ran, nothing installed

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

class SentencePiecePreflightTests(unittest.TestCase):
    """S1.3: binding must load/encode right after guarded install."""
    def test_preflight_script_exercises_pb2_and_processor(self):
        calls = []
        def runner(cmd, check=True, text=True):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        rs.sentencepiece_preflight(runner=runner)
        script = calls[0][-1]
        self.assertIn("sentencepiece_model_pb2", script)
        self.assertIn("ModelProto", script)
        self.assertIn("SerializeToString", script)
        self.assertIn("ParseFromString", script)
        self.assertIn("SentencePieceProcessor", script)
        self.assertIn("encode", script)
    def test_preflight_failure_fails_closed(self):
        def runner(cmd, check=True, text=True):
            raise subprocess.CalledProcessError(1, cmd)
        with self.assertRaises(RuntimeError):
            rs.sentencepiece_preflight(runner=runner)
