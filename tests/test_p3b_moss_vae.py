# -*- coding: utf-8 -*-
"""P3B CPU/mock tests: opt-in MOSS FP32 VAE loader, no GPU/weights."""
import copy
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import websocket

from core import moss_vae
from core.backend import HeadlessComfyManager

ROOT = Path(__file__).resolve().parent.parent
VAE_NAME = "flux2-vae.safetensors"
SUPPORTED = {"node_available": True, "supported": True,
             "vae_options": [VAE_NAME], "reason": None}
MISSING = {"node_available": False, "supported": False, "vae_options": [],
           "reason": "AIStudioMossFP32VAELoader node unavailable in /object_info"}


def moss_graph():
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "moss.safetensors"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "9": {"class_type": "KSampler", "inputs": {"seed": 42}},
        "10": {"class_type": "VAEDecode",
               "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0]}},
    }


def message(kind, node=None, **kwargs):
    return json.dumps({"type": kind,
                       "data": {"prompt_id": "p", "node": node, **kwargs}})


class PolicyTests(unittest.TestCase):
    def test_requested_loader_default_optin_invalid(self):
        self.assertEqual(moss_vae.requested_loader({}), ("legacy", None))
        self.assertEqual(
            moss_vae.requested_loader({moss_vae.ENV_VAR: "explicit_fp32"}),
            ("explicit_fp32", None))
        requested, reason = moss_vae.requested_loader({moss_vae.ENV_VAR: "fp16"})
        self.assertEqual(requested, "legacy")
        self.assertIn("not supported", reason)

    def test_schema_supported_both_combo_formats(self):
        for spec in ([[VAE_NAME], {}], ["COMBO", {"options": [VAE_NAME]}],
                     ["STRING", {}]):
            payload = {moss_vae.NODE_CLASS: {
                "input": {"required": {"vae_name": spec}}, "output": ["VAE"]}}
            schema = moss_vae.parse_loader_schema(payload)
            self.assertTrue(schema["supported"], spec)

    def test_schema_missing_and_mismatch(self):
        self.assertFalse(moss_vae.parse_loader_schema({})["supported"])
        self.assertFalse(moss_vae.parse_loader_schema(None)["supported"])
        no_input = {moss_vae.NODE_CLASS: {"input": {"required": {}},
                                          "output": ["VAE"]}}
        self.assertIn("vae_name", moss_vae.parse_loader_schema(no_input)["reason"])
        wrong_return = {moss_vae.NODE_CLASS: {
            "input": {"required": {"vae_name": [[VAE_NAME], {}]}},
            "output": ["MODEL"]}}
        self.assertIn("does not return VAE",
                      moss_vae.parse_loader_schema(wrong_return)["reason"])

    def test_patch_only_node3_original_unchanged(self):
        graph = moss_graph()
        patched = moss_vae.apply_loader_patch(graph)
        self.assertEqual(patched["3"], {"class_type": moss_vae.NODE_CLASS,
                                        "inputs": {"vae_name": VAE_NAME}})
        for node_id in ("1", "9", "10", "11"):
            self.assertEqual(patched[node_id], graph[node_id])
        self.assertEqual(graph["3"]["class_type"], "VAELoader")

    def test_patch_rejects_wrong_shapes(self):
        for mutate in (
            lambda g: g["3"].update(class_type="OtherLoader"),
            lambda g: g["10"].update(class_type="VAEDecodeTiled"),
            lambda g: g["10"]["inputs"].update(vae=["1", 0]),
            lambda g: g["3"]["inputs"].update(vae_name=""),
        ):
            graph = moss_graph()
            mutate(graph)
            with self.assertRaises(ValueError):
                moss_vae.apply_loader_patch(graph)

    def test_evidence_bound_cache_and_other_vae(self):
        line = "[AIStudioMossVAE] loaded vae_name=%s load_dtype=float32\n" % VAE_NAME
        proven = moss_vae.classify_runtime_evidence(line, VAE_NAME, True)
        self.assertEqual(proven["load_dtype_effective"], "float32")
        self.assertEqual(proven["compute_dtype_configured"], "float32")
        # Loader log proves load dtype only, never decode compute.
        self.assertEqual(proven["compute_dtype_effective"], "unverified")
        cached = moss_vae.classify_runtime_evidence(line, VAE_NAME, False)
        self.assertEqual(cached["load_dtype_effective"], "unverified")
        other = ("VAE load device: cuda:0, dtype: torch.float16\n"
                 "[AIStudioMossVAE] loaded vae_name=other.safetensors "
                 "load_dtype=float16\n")
        ignored = moss_vae.classify_runtime_evidence(other, VAE_NAME, True)
        self.assertEqual(ignored["load_dtype_effective"], "unverified")
        self.assertIsNone(ignored["mismatch"])
        bad = line.replace("float32", "float16")
        mismatch = moss_vae.classify_runtime_evidence(bad, VAE_NAME, True)
        self.assertIn("FP32 required", mismatch["mismatch"])


class InstallTests(unittest.TestCase):
    def test_install_update_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            comfy = Path(tmp)
            target = moss_vae.install_studio_node(comfy)
            self.assertTrue((target / "__init__.py").is_file())
            self.assertTrue((target / ".ai-studio-owned").is_file())
            # Update in place is allowed for our own directory.
            (target / "__init__.py").write_text("stale", encoding="utf-8")
            moss_vae.install_studio_node(comfy)
            self.assertIn("AIStudioMossFP32VAELoader",
                          (target / "__init__.py").read_text(encoding="utf-8"))
            leftovers = [p.name for p in (comfy / "custom_nodes").iterdir()
                         if "staging" in p.name]
            self.assertEqual(leftovers, [])

    def test_install_refuses_foreign_dir_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            comfy = Path(tmp)
            foreign = comfy / "custom_nodes" / moss_vae.NODE_DIR_NAME
            foreign.mkdir(parents=True)
            (foreign / "theirs.py").write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "ownership marker"):
                moss_vae.install_studio_node(comfy)
            self.assertEqual((foreign / "theirs.py").read_text(), "x")
        with tempfile.TemporaryDirectory() as tmp:
            comfy = Path(tmp)
            (comfy / "custom_nodes").mkdir()
            elsewhere = comfy / "elsewhere"
            elsewhere.mkdir()
            (comfy / "custom_nodes" / moss_vae.NODE_DIR_NAME).symlink_to(
                elsewhere, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                moss_vae.install_studio_node(comfy)


def load_node_module(fake_sd, load_torch_file):
    """Import the Studio node package against fake ComfyUI modules."""
    torch = types.SimpleNamespace(float32="float32", float16="float16")
    comfy = types.ModuleType("comfy")
    comfy_sd = types.ModuleType("comfy.sd")
    comfy_sd.VAE = fake_sd
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.load_torch_file = load_torch_file
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda kind: [VAE_NAME]
    folder_paths.get_full_path_or_raise = lambda kind, name: f"/models/vae/{name}"
    comfy.sd, comfy.utils = comfy_sd, comfy_utils
    fakes = {"torch": torch, "comfy": comfy, "comfy.sd": comfy_sd,
             "comfy.utils": comfy_utils, "folder_paths": folder_paths}
    spec = importlib.util.spec_from_file_location(
        "ai_studio_moss_vae_under_test",
        ROOT / "studio_nodes" / "ai_studio_moss_vae" / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fakes):
        spec.loader.exec_module(module)
    return module, comfy_sd


    def test_install_refuses_marker_symlink_and_keeps_user_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            comfy = Path(tmp)
            target = comfy / "custom_nodes" / moss_vae.NODE_DIR_NAME
            target.mkdir(parents=True)
            (target / "__init__.py").write_text("ours", encoding="utf-8")
            elsewhere = comfy / "marker-target"
            elsewhere.write_text(moss_vae._MARKER_TEXT, encoding="utf-8")
            (target / ".ai-studio-owned").symlink_to(elsewhere)
            with self.assertRaisesRegex(RuntimeError, "marker symlink"):
                moss_vae.install_studio_node(comfy)
            self.assertEqual((target / "__init__.py").read_text(), "ours")
        with tempfile.TemporaryDirectory() as tmp:
            comfy = Path(tmp)
            user_staging = comfy / "custom_nodes" / ".ai_studio_moss_vae.staging"
            user_staging.mkdir(parents=True)
            (user_staging / "keep.txt").write_text("keep", encoding="utf-8")
            moss_vae.install_studio_node(comfy)
            # Unique mkdtemp staging: fixed-name user folder untouched.
            self.assertEqual((user_staging / "keep.txt").read_text(), "keep")

    def test_schema_rejects_non_string_options(self):
        payload = {moss_vae.NODE_CLASS: {
            "input": {"required": {"vae_name": [[VAE_NAME, 42], {}]}},
            "output": ["VAE"]}}
        self.assertFalse(moss_vae.parse_loader_schema(payload)["supported"])
        payload = {moss_vae.NODE_CLASS: {
            "input": {"required": {"vae_name": [123, {}]}},
            "output": ["VAE"]}}
        self.assertFalse(moss_vae.parse_loader_schema(payload)["supported"])


class FakeTensor:
    def __init__(self, dtype):
        self.dtype = dtype

    def is_floating_point(self):
        return True


class FakeVAE:
    instances = []

    # Real upstream signature at 3640a9fa:
    # VAE(sd=None, device=None, config=None, dtype=None, metadata=None)
    def __init__(self, sd=None, device=None, config=None, dtype=None,
                 metadata=None):
        self.sd, self.metadata, self.vae_dtype = sd, metadata, dtype
        self.device = device
        self.patcher = types.SimpleNamespace(
            cached_patcher_init=None, load_device=device)
        param = FakeTensor(dtype)
        self.first_stage_model = types.SimpleNamespace(
            parameters=lambda: [param], buffers=lambda: [FakeTensor(dtype)])
        FakeVAE.instances.append(self)

    def throw_exception_if_invalid(self):
        if not self.sd:
            raise RuntimeError("invalid vae")


class NodePackageTests(unittest.TestCase):
    def setUp(self):
        FakeVAE.instances = []

    def test_node_load_explicit_fp32_metadata_and_reload_factory(self):
        calls = []

        def load_torch_file(path, return_metadata=False):
            calls.append(path)
            return {"w": 1}, {"author": "studio"}

        module, comfy_sd = load_node_module(FakeVAE, load_torch_file)
        vae = module.AIStudioMossFP32VAELoader().load_vae(VAE_NAME)[0]
        self.assertEqual(vae.vae_dtype, "float32")
        self.assertEqual(vae.metadata, {"author": "studio"})
        factory, args = vae.patcher.cached_patcher_init
        # Third positional is device (upstream), never dtype.
        self.assertEqual(args[1:], ({"author": "studio"}, None))
        patcher = factory(*args, disable_dynamic=True)
        self.assertIs(patcher, FakeVAE.instances[-1].patcher)
        self.assertEqual(FakeVAE.instances[-1].vae_dtype, "float32")
        self.assertEqual(FakeVAE.instances[-1].metadata, {"author": "studio"})
        self.assertEqual(len(calls), 2)

    def test_node_reload_never_forwards_dtype_to_native_factory(self):
        module, comfy_sd = load_node_module(
            FakeVAE, lambda p, return_metadata=False: ({"w": 1}, None))
        # Real upstream native signature: third positional is device.
        def native_load_vae_patcher(path, meta, device, disable_dynamic=False):
            raise AssertionError("native factory must not be used")
        comfy_sd.load_vae_patcher = native_load_vae_patcher
        vae = module.AIStudioMossFP32VAELoader().load_vae(VAE_NAME)[0]
        factory, args = vae.patcher.cached_patcher_init
        patcher = factory(*args, disable_dynamic=True)
        self.assertIs(patcher, FakeVAE.instances[-1].patcher)
        self.assertEqual(FakeVAE.instances[-1].vae_dtype, "float32")

    def test_node_rejects_non_fp32_state(self):
        class HalfVAE(FakeVAE):
            def __init__(self, sd=None, device=None, config=None,
                         dtype=None, metadata=None):
                super().__init__(sd, device, config, dtype, metadata)
                self.first_stage_model = types.SimpleNamespace(
                    parameters=lambda: [FakeTensor("float16")],
                    buffers=lambda: [])

        module, _ = load_node_module(
            HalfVAE, lambda p, return_metadata=False: ({"w": 1}, None))
        with self.assertRaisesRegex(RuntimeError, "non-float32"):
            module.AIStudioMossFP32VAELoader().load_vae(VAE_NAME)


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.backend = HeadlessComfyManager()
        self.mm = self.backend.memory_manager
        self.backend.is_ready = Mock(return_value=True)
        self.backend.stop = Mock()
        self.backend.free_memory = Mock(return_value="unloaded")
        self.backend.start = Mock(side_effect=self.launch)
        self.launch("anima")

    def launch(self, engine_id, **kwargs):
        self.backend._launched_cli_flags = self.mm.get_comfy_launch_flags(
            engine_id, moss_vae_loader=kwargs.get("moss_vae_loader"))

    def test_explicit_anima_moss_anima_no_restart(self):
        for engine in ("moss", "moss", "anima", "moss"):
            self.backend.start.reset_mock()
            self.backend.prepare_for_engine(
                engine, moss_vae_loader=moss_vae.EXPLICIT_FP32)
            self.assertEqual(self.backend.start.call_count, 0, engine)
            self.assertIn("--fp16-vae", self.backend._launched_cli_flags)

    def test_legacy_moss_still_restarts(self):
        self.backend.start.reset_mock()
        self.backend.prepare_for_engine("moss")
        self.assertEqual(self.backend.start.call_count, 1)
        self.assertIn("--fp32-vae", self.backend._launched_cli_flags)
        self.backend.start.reset_mock()
        self.backend.prepare_for_engine("moss")  # repeat: warm, no restart
        self.assertEqual(self.backend.start.call_count, 0)

    def test_profiles_and_wan(self):
        for profile in ("profile_1_speed", "profile_2_lowram"):
            self.mm.set_profile(profile)
            self.launch("anima")
            self.backend.start.reset_mock()
            self.backend.prepare_for_engine(
                "moss", moss_vae_loader=moss_vae.EXPLICIT_FP32)
            self.assertEqual(self.backend.start.call_count, 0, profile)
            self.assertEqual("--lowvram" in self.backend._launched_cli_flags,
                             profile == "profile_2_lowram")
        self.mm.set_profile("auto")
        self.launch("moss", moss_vae_loader=moss_vae.EXPLICIT_FP32)
        self.backend.start.reset_mock()
        self.backend.prepare_for_engine("wan21")  # profile change restarts
        self.assertEqual(self.backend.start.call_count, 1)
        self.assertIn("--lowvram", self.backend._launched_cli_flags)

    def test_unmanaged_daemon_guard(self):
        self.backend._launched_cli_flags = []
        argv = {"system": {"argv": ["main.py", "--fp16-vae"]}}
        with patch("urllib.request.urlopen") as http:
            http.return_value.__enter__.return_value.read.return_value = \
                json.dumps(argv).encode()
            # Unmanaged: mandatory legacy guard, opt-in never used,
            # even though the explicit policy was requested.
            with self.assertRaisesRegex(RuntimeError, "fp32-vae"):
                self.backend.prepare_for_engine(
                    "moss", moss_vae_loader=moss_vae.EXPLICIT_FP32)
            with self.assertRaisesRegex(RuntimeError, "fp32-vae"):
                self.backend.prepare_for_engine("moss")
            argv["system"]["argv"] = ["main.py", "--fp32-vae"]
            http.return_value.__enter__.return_value.read.return_value = \
                json.dumps(argv).encode()
            self.backend.prepare_for_engine(
                "moss", moss_vae_loader=moss_vae.EXPLICIT_FP32)
        self.backend.stop.assert_not_called()

    def test_cancel_before_restart(self):
        # Active anima makes the transition itself call free_memory,
        # independent of host RAM headroom (CI runners are not low-RAM).
        self.backend.active_engine_id = self.mm.active_engine_id = "anima"
        token = threading.Event()
        self.backend.free_memory.side_effect = lambda **kw: token.set()
        with self.assertRaises(InterruptedError):
            self.backend.prepare_for_engine("moss", cancelled=token)
        self.backend.stop.assert_not_called()


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.backend = HeadlessComfyManager()
        self.backend.is_ready = Mock(return_value=True)
        self.backend.prepare_for_engine = Mock()
        self.backend.start = Mock()
        self.backend.process = Mock()
        self.backend.process.poll.return_value = None
        self.backend._fetch_history_entry = Mock(return_value={
            "status": {"status_str": "success"},
            "outputs": {"11": {"images": [{"filename": "ok"}]}}})
        self.ws = self.enterContext(patch("websocket.WebSocket"))
        self.http = self.enterContext(patch("urllib.request.urlopen"))
        self.http.return_value.__enter__.return_value.read.return_value = \
            b'{"prompt_id":"p"}'
        self.enterContext(patch("core.backend.trim_native_memory"))
        self.enterContext(patch("core.backend.time.sleep"))
        self.enterContext(patch.dict(
            os.environ, {moss_vae.ENV_VAR: moss_vae.EXPLICIT_FP32}))
        self.log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "d.log"
        self.log.write_text("", encoding="utf-8")
        self.backend.log_file = self.log
        self.backend._launched_cli_flags = ["--fp16-vae"]  # managed daemon

    def run_moss(self, events, graph=None):
        queue = iter(events)
        self.ws.return_value.recv.side_effect = lambda: (
            (lambda e: e() if callable(e) else e)(next(queue)))
        return self.backend.execute_workflow("moss", graph or moss_graph())

    def submitted_graph(self):
        posts = [c.args[0] for c in self.http.call_args_list
                 if getattr(c.args[0], "selector", "") == "/prompt"]
        self.assertEqual(len(posts), 1)
        return json.loads(posts[0].data)["prompt"]

    def loader_line(self, dtype="float32", name=VAE_NAME):
        return f"[AIStudioMossVAE] loaded vae_name={name} load_dtype={dtype}\n"

    def test_supported_patches_node3_and_proves_effective(self):
        self.backend.moss_vae_schema = Mock(return_value=dict(SUPPORTED))

        def finish():
            with self.log.open("a") as fh:
                fh.write("VAE load device: cuda:0, dtype: torch.float16\n")
                fh.write(self.loader_line())
            return message("executing")

        _, timings = self.run_moss(
            [message("executing", "3"), message("executing", "10"), finish])
        graph = self.submitted_graph()
        self.assertEqual(graph["3"]["class_type"], moss_vae.NODE_CLASS)
        self.assertEqual(graph["10"]["class_type"], "VAEDecode")
        self.assertEqual(
            self.backend.prepare_for_engine.call_args.kwargs["moss_vae_loader"],
            moss_vae.EXPLICIT_FP32)
        self.assertEqual(timings["moss_vae_loader_requested"], "explicit_fp32")
        self.assertEqual(timings["moss_vae_loader_configured"], "explicit_fp32")
        self.assertEqual(timings["vae_load_dtype_effective"], "float32")
        self.assertEqual(timings["vae_compute_dtype_configured"], "float32")
        self.assertEqual(timings["vae_compute_dtype_effective"], "unverified")
        self.assertEqual(timings["vae_precision_effective"], "float32")
        self.assertIsNone(timings["moss_vae_loader_fallback_reason"])

    def test_cache_hit_stays_unverified_repeat(self):
        self.backend.moss_vae_schema = Mock(return_value=dict(SUPPORTED))
        for _ in range(2):  # MOSS repeat
            self.http.reset_mock()
            _, timings = self.run_moss([
                message("execution_cached", nodes=["3"]),
                message("executing", "10"), message("executing")])
            self.assertEqual(timings["vae_load_dtype_effective"], "unverified")
            self.assertIsNone(timings["vae_precision_effective"])

    def test_bound_non_fp32_rejected(self):
        self.backend.moss_vae_schema = Mock(return_value=dict(SUPPORTED))

        def finish():
            with self.log.open("a") as fh:
                fh.write(self.loader_line("float16"))
            return message("executing")

        with self.assertRaisesRegex(RuntimeError, "FP32 required"):
            self.run_moss([message("executing", "3"), finish])

    def test_missing_node_falls_back_before_submit(self):
        self.backend.moss_vae_schema = Mock(return_value=dict(MISSING))
        _, timings = self.run_moss(
            [message("executing", "3"), message("executing")])
        graph = self.submitted_graph()
        self.assertEqual(graph["3"]["class_type"], "VAELoader")
        self.assertEqual(
            self.backend.prepare_for_engine.call_args.kwargs["moss_vae_loader"],
            moss_vae.LEGACY)
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")
        self.assertIn("unavailable", timings["moss_vae_loader_fallback_reason"])

    def test_schema_mismatch_and_unoffered_vae_fall_back(self):
        mismatch = dict(SUPPORTED, supported=False,
                        reason="schema does not return VAE")
        self.backend.moss_vae_schema = Mock(return_value=mismatch)
        _, timings = self.run_moss([message("executing")])
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")
        self.http.reset_mock()
        self.backend.moss_vae_schema = Mock(return_value=dict(
            SUPPORTED, vae_options=["other.safetensors"]))
        _, timings = self.run_moss([message("executing")])
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")
        self.assertIn("not offered", timings["moss_vae_loader_fallback_reason"])

    def test_revalidate_after_prepare_restart_falls_back(self):
        self.backend.moss_vae_schema = Mock(
            side_effect=[dict(SUPPORTED), dict(MISSING)])
        _, timings = self.run_moss([message("executing")])
        policies = [c.kwargs["moss_vae_loader"]
                    for c in self.backend.prepare_for_engine.call_args_list]
        self.assertEqual(policies, [moss_vae.EXPLICIT_FP32, moss_vae.LEGACY])
        self.assertEqual(self.submitted_graph()["3"]["class_type"], "VAELoader")
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")

    def test_cold_start_explicit_then_fallback(self):
        ready = {"value": False}
        self.backend.is_ready = Mock(side_effect=lambda: ready["value"])

        def start(engine_id=None, **kwargs):
            ready["value"] = True
            self.backend._launched_cli_flags = ["--fp16-vae"]
            self.assertEqual(kwargs.get("moss_vae_loader"),
                             moss_vae.EXPLICIT_FP32)

        self.backend.start = Mock(side_effect=start)
        self.backend.moss_vae_schema = Mock(return_value=dict(MISSING))
        _, timings = self.run_moss([message("executing")])
        self.backend.start.assert_called_once()
        self.assertEqual(
            self.backend.prepare_for_engine.call_args.kwargs["moss_vae_loader"],
            moss_vae.LEGACY)
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")

    def test_default_env_is_legacy_no_schema_check(self):
        with patch.dict(os.environ, {}, clear=True):
            self.backend.moss_vae_schema = Mock(
                side_effect=AssertionError("schema must not be checked"))
            _, timings = self.run_moss([message("executing")])
        self.assertEqual(timings["moss_vae_loader_requested"], "legacy")
        self.assertEqual(self.submitted_graph()["3"]["class_type"], "VAELoader")

    def test_unmanaged_daemon_falls_back_legacy_no_optin(self):
        self.backend._launched_cli_flags = []
        self.backend.moss_vae_schema = Mock(
            side_effect=AssertionError("schema must not be checked"))
        _, timings = self.run_moss([message("executing")])
        self.assertEqual(self.submitted_graph()["3"]["class_type"], "VAELoader")
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")
        self.assertIn("unmanaged", timings["moss_vae_loader_fallback_reason"])

    def test_install_failure_fails_closed_legacy(self):
        self.backend._moss_vae_install_error = "foreign directory"
        self.backend.moss_vae_schema = Mock(
            side_effect=AssertionError("schema must not be checked"))
        _, timings = self.run_moss([message("executing")])
        self.assertEqual(self.submitted_graph()["3"]["class_type"], "VAELoader")
        self.assertIn("install failed", timings["moss_vae_loader_fallback_reason"])

    def test_revalidate_install_error_after_restart_falls_back(self):
        # Reinstall during the prepare restart fails, but the stale
        # node still answers schema as supported: opt-in must not
        # continue on it.
        self.backend.moss_vae_schema = Mock(return_value=dict(SUPPORTED))

        def prepare(engine_id, **kwargs):
            if kwargs.get("moss_vae_loader") == moss_vae.EXPLICIT_FP32:
                self.backend._moss_vae_install_error = "foreign directory"

        self.backend.prepare_for_engine = Mock(side_effect=prepare)
        _, timings = self.run_moss([message("executing")])
        policies = [c.kwargs["moss_vae_loader"]
                    for c in self.backend.prepare_for_engine.call_args_list]
        self.assertEqual(policies, [moss_vae.EXPLICIT_FP32, moss_vae.LEGACY])
        self.assertEqual(self.submitted_graph()["3"]["class_type"], "VAELoader")
        self.assertEqual(timings["moss_vae_loader_configured"], "legacy")
        self.assertIn("install failed after restart",
                      timings["moss_vae_loader_fallback_reason"])

    def test_revalidate_vae_name_after_restart_falls_back(self):
        self.backend.moss_vae_schema = Mock(side_effect=[
            dict(SUPPORTED),
            dict(SUPPORTED, vae_options=["other.safetensors"])])
        _, timings = self.run_moss([message("executing")])
        self.assertEqual(self.submitted_graph()["3"]["class_type"], "VAELoader")
        self.assertIn("after restart", timings["moss_vae_loader_fallback_reason"])

    def test_cancel_before_submit(self):
        self.backend.moss_vae_schema = Mock(return_value=dict(SUPPORTED))
        token = threading.Event()
        token.set()
        with self.assertRaises(InterruptedError):
            self.backend.execute_workflow("moss", moss_graph(), cancelled=token)
        posts = [c for c in self.http.call_args_list
                 if getattr(c.args[0], "selector", "") == "/prompt"]
        self.assertEqual(posts, [])


if __name__ == "__main__":
    unittest.main()
