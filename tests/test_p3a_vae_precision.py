# -*- coding: utf-8 -*-
"""P3A VAE precision lab: CPU/mock tests, no GPU, no checkpoints."""
import base64
import hashlib
import io
import json
import socket
import threading
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import p3a_vae_precision_lab as lab


def _schema(options, new_format=True):
    if new_format:
        spec = ["COMBO", {"options": options, "default": "default"}]
    else:
        spec = [options, {"default": "default"}]
    return {"VAEComputeDtype": {"input": {"required": {
        "vae": ["VAE"], "dtype": spec}}}}


def _evidence(**overrides):
    ev = {
        "checkpoint_match": True, "latent_match": True,
        "schema_supported": True,
        "dtype_evidence": {
            "a_decode_dtype": "torch.float32",
            "b_decode_dtype": "torch.float32",
            "b_weight_storage_dtype": {"torch.float32": 10},
            "b_effective_weights_match_a": True},
        "aa_png": {"mae": 0.0, "max_abs": 0.0, "nan_inf": {}},
        "ab_png": {"mae": 0.5, "max_abs": 2.0,
                   "nan_inf": {"a_nan": 0, "b_nan": 0}},
        "failures": [],
    }
    ev.update(overrides)
    return ev


class SchemaTests(unittest.TestCase):
    def test_new_combo_format_supported(self):
        schema = lab.parse_vae_compute_dtype_schema(
            _schema(["default", "fp32", "fp16", "bf16"]))
        self.assertTrue(schema["supports_fp32"])
        lab.require_schema(schema)

    def test_legacy_combo_format_supported(self):
        schema = lab.parse_vae_compute_dtype_schema(
            _schema(["default", "fp32"], new_format=False))
        self.assertTrue(schema["supports_fp32"])

    def test_unsupported_schema_refuses_fallback(self):
        schema = lab.parse_vae_compute_dtype_schema(
            _schema(["default", "fp16"]))
        self.assertFalse(schema["supports_fp32"])
        with self.assertRaises(lab.LabError):
            lab.require_schema(schema)

    def test_missing_node_unsupported(self):
        schema = lab.parse_vae_compute_dtype_schema({})
        self.assertFalse(schema["node_available"])
        with self.assertRaises(lab.LabError):
            lab.require_schema(schema)


class GraphTests(unittest.TestCase):
    def test_variant_a_no_compute_node(self):
        graph = lab.build_decode_graph("x.latent", "a_fp32_vae")
        types = [n["class_type"] for n in graph.values()]
        self.assertNotIn("VAEComputeDtype", types)
        self.assertIn("--fp32-vae", lab.daemon_flags("a_fp32_vae", 9))

    def test_variant_b_compute_fp32(self):
        graph = lab.build_decode_graph(
            "x.latent", "b_fp16_vae_compute_fp32")
        node = [n for n in graph.values()
                if n["class_type"] == "VAEComputeDtype"][0]
        self.assertEqual(node["inputs"]["dtype"], "fp32")
        self.assertIn("--fp16-vae",
                      lab.daemon_flags("b_fp16_vae_compute_fp32", 9))

    def test_flags_identical_except_vae_flag(self):
        a = lab.daemon_flags("a_fp32_vae", 9)
        b = lab.daemon_flags("b_fp16_vae_compute_fp32", 9)
        self.assertEqual([f for f in a if "vae" not in f],
                         [f for f in b if "vae" not in f])

    def test_latent_shape_768(self):
        self.assertEqual(lab.latent_shape(768), [1, 128, 48, 48])
        with self.assertRaises(lab.LabError):
            lab.latent_shape(100)


class CheckpointTests(unittest.TestCase):
    def _write_safetensors(self, path, header):
        raw = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 16)

    def test_header_dtype_and_norm_buffers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flux2-vae.safetensors"
            self._write_safetensors(path, {
                "__metadata__": {"format": "pt"},
                "decoder.conv.weight": {"dtype": "F32", "shape": [4],
                                        "data_offsets": [0, 16]},
                "decoder.norm1.weight": {"dtype": "F16", "shape": [4],
                                         "data_offsets": [0, 8]},
            })
            header = lab.safetensors_header(path)
            self.assertEqual(header["dtype_histogram"],
                             {"F32": 1, "F16": 1})
            self.assertIn("decoder.norm1.weight",
                          header["normalization_buffers"])

    def test_missing_vae_never_downloads_or_substitutes_small(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(lab.LabError, "never downloads"):
                lab.resolve_vae_path(Path(tmp))


class MetricsTests(unittest.TestCase):
    def test_compare_arrays(self):
        metrics = lab.compare_arrays(
            [[[0.0, 1.0, 0.5]]], [[[0.0, 1.0, 0.75]]])
        self.assertAlmostEqual(metrics["max_abs"], 0.25)
        self.assertEqual(len(metrics["channel_stats"]), 3)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(lab.LabError):
            lab.compare_arrays([[1.0]], [[1.0, 2.0]])

    def test_png_compare_identical(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
        metrics = lab.compare_png_bytes(buf.getvalue(), buf.getvalue())
        self.assertTrue(metrics["pixel_identical"])
        self.assertEqual(metrics["mae"], 0.0)

    def test_fixtures_deterministic(self):
        a = lab.synthetic_fixture_images(64)
        b = lab.synthetic_fixture_images(64)
        self.assertEqual(sorted(a), ["color_gradient", "stress_noise",
                                     "texture_checker"])
        for name in a:
            self.assertEqual(a[name].tobytes(), b[name].tobytes())


class GateTests(unittest.TestCase):
    def test_pass_only_with_full_evidence(self):
        self.assertEqual(lab.evaluate_gate(_evidence())["gate"], "PASS")

    def test_missing_dtype_evidence_pending(self):
        ev = _evidence(dtype_evidence={})
        result = lab.evaluate_gate(ev)
        self.assertEqual(result["gate"], "PENDING")

    def test_unproven_weights_pending_not_pass(self):
        ev = _evidence()
        ev["dtype_evidence"]["b_effective_weights_match_a"] = None
        self.assertEqual(lab.evaluate_gate(ev)["gate"], "PENDING")

    def test_rounded_weights_fail(self):
        ev = _evidence()
        ev["dtype_evidence"]["b_effective_weights_match_a"] = False
        self.assertEqual(lab.evaluate_gate(ev)["gate"], "FAIL")

    def test_b_decode_fp16_fails(self):
        ev = _evidence()
        ev["dtype_evidence"]["b_decode_dtype"] = "torch.float16"
        self.assertEqual(lab.evaluate_gate(ev)["gate"], "FAIL")

    def test_metrics_outside_tolerance_fail(self):
        ev = _evidence(ab_png={"mae": 5.0, "max_abs": 40.0,
                               "nan_inf": {}})
        self.assertEqual(lab.evaluate_gate(ev)["gate"], "FAIL")

    def test_nan_fails(self):
        ev = _evidence(ab_png={"mae": 0.0, "max_abs": 0.0,
                               "nan_inf": {"b_nan": 3}})
        self.assertEqual(lab.evaluate_gate(ev)["gate"], "FAIL")

    def test_mismatched_checkpoint_or_latent_pending(self):
        for key in ("checkpoint_match", "latent_match"):
            self.assertEqual(
                lab.evaluate_gate(_evidence(**{key: False}))["gate"],
                "PENDING")

    def test_recorded_failure_pending_partial_report(self):
        ev = _evidence(failures=["LabError: CUDA out of memory (tiled)"])
        result = lab.evaluate_gate(ev)
        self.assertEqual(result["gate"], "PENDING")
        self.assertIn("out of memory", result["reasons"][0])

    def test_tolerance_from_aa_with_floors(self):
        tol = lab.derive_tolerance({"mae": 0.0, "max_abs": 0.0}, "png")
        self.assertEqual(tol["mae"], lab.PNG_MAE_FLOOR)
        tol = lab.derive_tolerance({"mae": 2.0, "max_abs": 3.0}, "png")
        self.assertEqual(tol["mae"], 8.0)
        self.assertEqual(tol["max_abs"], 12.0)

    def test_no_fabricated_parity_without_metrics(self):
        ev = _evidence(aa_png=None, ab_png=None)
        self.assertEqual(lab.evaluate_gate(ev)["gate"], "PENDING")


class DaemonTests(unittest.TestCase):
    def test_cleanup_own_process_only(self):
        daemon = lab.IsolatedDaemon("a_fp32_vae", Path("/tmp"))
        proc = mock.Mock()
        proc.poll.return_value = None
        daemon.process = proc
        daemon.stop()
        proc.terminate.assert_called_once()
        self.assertIsNone(daemon.process)

    def test_decode_failure_recorded_not_retried(self):
        daemon = lab.IsolatedDaemon("a_fp32_vae", Path("/tmp"))
        daemon.run_graph = mock.Mock(
            side_effect=lab.LabError("CUDA out of memory"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(lab.LabError):
                lab._decode_once(daemon, "a_fp32_vae", "f", "x.latent",
                                 Path(tmp), Path(tmp), cold=True)
        self.assertEqual(daemon.run_graph.call_count, 1)

    def test_probe_unavailable_without_comfy(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = lab.probe_isolated(
                Path("/nonexistent/flux2-vae.safetensors"),
                {"color_gradient": Path("/nonexistent/x.latent")},
                Path(tmp), comfy_dir=Path("/nonexistent"))
        self.assertFalse(result["available"])


class _FakeTensor:
    def __init__(self, dtype, values, shape=None):
        self.dtype = dtype
        self.values = tuple(values)
        self.shape = shape if shape is not None else [len(values)]

    def equal(self, other):
        return self.values == other.values


def _scaled(mae=0.5, max_abs=2.0):
    return {"units": "float_post_clamp_scaled_255_not_png",
            "mae": mae, "max_abs": max_abs, "shape_match": True,
            "nan_inf": {"a_nan": 0, "b_nan": 0}}


def _candidate_evidence(**overrides):
    fixtures = {name: {
        "aa_repeats": [_scaled(0.0, 0.0) for _ in range(3)],
        "ac_repeats": [_scaled() for _ in range(3)],
        "ac_post_reload": _scaled(),
        "state_checks": {"at_load": True, "during_decode": True,
                         "during_post_reload_decode": True,
                         "after_reload": True},
        "a_input_dtype": "torch.float32",
        "candidate_input_dtype": "torch.float32",
        "a_decode_dtype": "torch.float32",
        "candidate_decode_dtype": "torch.float32",
        "candidate_post_reload_decode_dtype": "torch.float32",
        "candidate_post_reload_input_dtype": "torch.float32",
        "candidate_post_reload_first_param_dtype": "torch.float32",
        "a_repeat_dtypes": [{
            "input_latent_dtype": "torch.float32",
            "first_module_input_dtype": "torch.float32",
            "first_param_dtype_during_decode": "torch.float32",
            "decode_output_dtype": "torch.float32"}
            for _ in range(3)],
        "candidate_repeat_dtypes": [{
            "input_latent_dtype": "torch.float32",
            "first_module_input_dtype": "torch.float32",
            "first_param_dtype_during_decode": "torch.float32",
            "decode_output_dtype": "torch.float32"}
            for _ in range(3)],
        "latent_shape_match": True, "checkpoint_hash_match": True,
        "latent_hash_match": True,
        "tiling": {"a_decode_tiled_calls": 0,
                   "candidate_decode_tiled_calls": 0}}
        for name in lab.EXPECTED_FIXTURES}
    ev = {
        "checkpoint_match": True, "latent_match": True,
        "expected_repeats": 3,
        "dtype_evidence": {
            "a_global_flag": "--fp32-vae",
            "candidate_global_flag": "--fp16-vae",
            "a_args_parsing_enabled": True,
            "candidate_args_parsing_enabled": True,
            "a_parsed_fp32_vae": True, "a_parsed_fp16_vae": False,
            "candidate_parsed_fp32_vae": False,
            "candidate_parsed_fp16_vae": True,
            "a_global_vae_dtype": "torch.float32",
            "candidate_global_vae_dtype": "torch.float16",
            "a_process_isolated": True,
            "candidate_process_isolated": True,
            "reload_factory_registered": True,
            "real_unload_reload": True},
        "fixtures": fixtures, "failures": [],
    }
    ev.update(overrides)
    return ev


class P3A1Tests(unittest.TestCase):
    def test_candidate_c_variant_explicit_loader_inprocess_only(self):
        cfg = lab.VARIANTS["c_fp16_vae_explicit_fp32_loader"]
        self.assertEqual(cfg["daemon_flag"], "--fp16-vae")
        self.assertEqual(cfg["explicit_loader_dtype"], "float32")
        self.assertTrue(cfg["inprocess_only"])
        self.assertIsNone(cfg["compute_dtype_node"])

    def test_explicit_factory_passes_dtype_and_metadata(self):
        calls = {}

        class FakeVAE:
            def __init__(self, sd=None, metadata=None, dtype=None):
                calls.update(sd=sd, metadata=metadata, dtype=dtype)

        comfy_sd = mock.Mock(VAE=FakeVAE)
        torch = mock.Mock(float32="torch.float32")
        lab.explicit_fp32_vae_factory(
            comfy_sd, torch, {"w": 1}, {"format": "pt"})
        self.assertEqual(calls["dtype"], "torch.float32")
        self.assertEqual(calls["metadata"], {"format": "pt"})
        self.assertEqual(calls["sd"], {"w": 1})

    def _real_entry(self, cached=("1", "2"), prompt_id="p-1"):
        # Real rev-3640a9fa history shapes: execution_success carries
        # ONLY prompt_id, never a node list.
        return {"status": {"status_str": "success", "messages": [
            ["execution_start", {"prompt_id": prompt_id}],
            ["execution_cached",
             {"nodes": list(cached), "prompt_id": prompt_id}],
            ["execution_success", {"prompt_id": prompt_id}]]},
            "outputs": {"5": {"images": []}}}

    def _real_ws(self, prompt_id="p-1", nodes=("1", "2", "4", "5")):
        events = [{"type": "executing",
                   "data": {"node": n, "display_node": n,
                            "prompt_id": prompt_id}} for n in nodes]
        events.append({"type": "executed",
                       "data": {"node": "5", "display_node": "5",
                                "output": {}, "prompt_id": prompt_id}})
        events.append({"type": "execution_success",
                       "data": {"prompt_id": prompt_id}})
        return events

    def _evidence(self, entry=None, ws=None, **kw):
        return lab.execution_evidence(
            entry if entry is not None else self._real_entry(),
            ws_events=self._real_ws() if ws is None else ws,
            prompt_id="p-1", client_id="client-1",
            cache_disabled=True, **kw)

    def test_false_cache_hit_rejected(self):
        evidence = self._evidence(
            entry=self._real_entry(cached=("1", "2", "4")))
        self.assertTrue(evidence["decode_cached"])
        with self.assertRaisesRegex(lab.LabError, "false cache hit"):
            lab.require_decode_executed(evidence)

    def test_unproven_execution_rejected_not_assumed(self):
        evidence = lab.execution_evidence(
            {"status": {"messages": []}, "outputs": {"5": {}}})
        self.assertFalse(evidence["decode_executed"])
        with self.assertRaisesRegex(lab.LabError, "unproven"):
            lab.require_decode_executed(evidence)

    def test_real_payload_executing_accepted(self):
        evidence = self._evidence()
        self.assertTrue(evidence["decode_executed"])
        self.assertTrue(evidence["cache_negative"])
        self.assertTrue(evidence["terminal_success"])
        lab.require_decode_executed(evidence)

    def test_execution_success_nodes_never_invented(self):
        # Old invented shape must NOT prove execution anymore.
        entry = {"status": {"messages": [
            ["execution_cached", {"nodes": ["1"], "prompt_id": "p-1"}],
            ["execution_success",
             {"nodes": ["2", "4", "5"], "prompt_id": "p-1"}]]},
            "outputs": {"5": {}}}
        evidence = self._evidence(entry=entry, ws=[])
        self.assertFalse(evidence["decode_executed"])
        self.assertEqual(evidence["executing_nodes"], [])
        with self.assertRaisesRegex(lab.LabError, "unproven"):
            lab.require_decode_executed(evidence)

    def test_ws_events_other_prompt_ignored(self):
        evidence = self._evidence(ws=self._real_ws(prompt_id="other"))
        self.assertFalse(evidence["decode_executed"])
        with self.assertRaisesRegex(lab.LabError, "executing"):
            lab.require_decode_executed(evidence)

    def test_cache_none_required(self):
        evidence = lab.execution_evidence(
            self._real_entry(), ws_events=self._real_ws(),
            prompt_id="p-1", client_id="client-1",
            cache_disabled=False)
        self.assertFalse(evidence["decode_executed"])
        with self.assertRaisesRegex(lab.LabError, "cache-none"):
            lab.require_decode_executed(evidence)

    def test_missing_cache_negative_rejected(self):
        entry = {"status": {"messages": [
            ["execution_start", {"prompt_id": "p-1"}],
            ["execution_success", {"prompt_id": "p-1"}]]},
            "outputs": {"5": {}}}
        evidence = self._evidence(entry=entry)
        self.assertFalse(evidence["cache_negative"])
        with self.assertRaisesRegex(lab.LabError, "cache-negative"):
            lab.require_decode_executed(evidence)

    def test_ws_frame_codec_roundtrip(self):
        payload = json.dumps({"type": "executing",
                              "data": {"node": "4"}}).encode()
        frames, rest = lab.ws_decode_frames(
            lab.ws_encode_frame(payload))
        self.assertEqual(rest, b"")
        self.assertEqual(frames[0][2], payload)
        # Server-style unmasked frame, split across chunks.
        raw = bytes([0x81, len(payload)]) + payload
        frames, rest = lab.ws_decode_frames(raw[:5])
        self.assertEqual(frames, [])
        frames, rest = lab.ws_decode_frames(rest + raw[5:])
        self.assertEqual(frames[0][2], payload)

    def test_unique_output_names_per_repeat(self):
        names = {lab.unique_save_prefix("a_fp32_vae", "f", r)
                 for r in range(3)}
        self.assertEqual(len(names), 3)
        self.assertNotEqual(lab.unique_save_prefix("a", "f", 0),
                            lab.unique_save_prefix("a", "f", 0))

    def test_cache_disable_flag_only_when_supported(self):
        self.assertNotIn("--cache-none", lab.daemon_flags("a_fp32_vae", 9))
        self.assertIn("--cache-none",
                      lab.daemon_flags("a_fp32_vae", 9, disable_cache=True))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "comfy").mkdir()
            (root / "comfy" / "cli_args.py").write_text(
                "parser.add_argument('--cache-none')")
            self.assertTrue(lab.cache_disable_supported(root))
            self.assertFalse(lab.cache_disable_supported(root / "nope"))

    def test_buffer_only_mismatch_detected(self):
        a = {"decoder.conv.weight": _FakeTensor("torch.float32", [1.0]),
             "bn.running_mean": _FakeTensor("torch.float32", [0.5])}
        b = {"decoder.conv.weight": _FakeTensor("torch.float32", [1.0]),
             "bn.running_mean": _FakeTensor("torch.float16", [0.5])}
        result = lab.compare_state_dicts(a, b)
        self.assertFalse(result["match"])
        self.assertEqual(result["dtype_mismatched"], ["bn.running_mean"])

    def test_state_value_and_missing_mismatch(self):
        a = {"w": _FakeTensor("torch.float32", [1.0]),
             "bn.running_var": _FakeTensor("torch.float32", [2.0])}
        b = {"w": _FakeTensor("torch.float32", [1.5])}
        result = lab.compare_state_dicts(a, b)
        self.assertFalse(result["match"])
        self.assertEqual(result["missing_in_b"], ["bn.running_var"])
        self.assertIn("w", result["value_mismatched"])

    def test_candidate_gate_pass_all_fixtures(self):
        self.assertEqual(
            lab.evaluate_candidate_gate(_candidate_evidence())["gate"],
            "PASS")

    def test_missing_fixture_pending(self):
        ev = _candidate_evidence()
        del ev["fixtures"]["stress_noise"]
        result = lab.evaluate_candidate_gate(ev)
        self.assertEqual(result["gate"], "PENDING")
        self.assertTrue(any("stress_noise" in r for r in result["reasons"]))

    def test_incomplete_metrics_pending(self):
        ev = _candidate_evidence()
        ev["fixtures"]["color_gradient"]["ac_repeats"][1] = None
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"],
                         "PENDING")

    def test_first_probe_alone_never_passes(self):
        ev = _candidate_evidence()
        for entry in ev["fixtures"].values():
            entry["ac_repeats"] = entry["ac_repeats"][:1]
            entry["aa_repeats"] = entry["aa_repeats"][:1]
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"],
                         "PENDING")

    def test_missing_post_reload_pending(self):
        ev = _candidate_evidence()
        ev["fixtures"]["stress_noise"]["ac_post_reload"] = None
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"],
                         "PENDING")

    def test_missing_dtype_evidence_pending(self):
        ev = _candidate_evidence()
        ev["fixtures"]["color_gradient"]["candidate_input_dtype"] = None
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"],
                         "PENDING")

    def test_wrong_global_flag_fails(self):
        ev = _candidate_evidence()
        ev["dtype_evidence"]["candidate_global_flag"] = "--fp32-vae"
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_reload_not_real_fails(self):
        ev = _candidate_evidence()
        ev["dtype_evidence"]["real_unload_reload"] = False
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_flag_string_without_parsed_evidence_pending(self):
        # Regression: argv flag alone proved nothing at rev 3640a9fa
        # (args_parsing defaults False -> parse_args([]) defaults).
        ev = _candidate_evidence()
        for key in ("a_args_parsing_enabled",
                    "candidate_args_parsing_enabled",
                    "a_parsed_fp32_vae", "a_parsed_fp16_vae",
                    "candidate_parsed_fp32_vae",
                    "candidate_parsed_fp16_vae",
                    "a_global_vae_dtype",
                    "candidate_global_vae_dtype"):
            del ev["dtype_evidence"][key]
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"],
                         "PENDING")

    def test_args_parsing_disabled_fails(self):
        ev = _candidate_evidence()
        ev["dtype_evidence"]["candidate_args_parsing_enabled"] = False
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_candidate_global_dtype_not_fp16_fails(self):
        # Both workers silently defaulting to fp32 must FAIL, not pass
        # as a global-FP16 candidate test.
        ev = _candidate_evidence()
        ev["dtype_evidence"]["candidate_global_vae_dtype"] = \
            "torch.float32"
        ev["dtype_evidence"]["candidate_parsed_fp16_vae"] = False
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_prepare_comfy_argv_enables_parsing_first(self):
        # Fake ComfyUI package: cli_args records args_parsing at import
        # time, mirroring rev 3640a9fa parse_args([]) fallback.
        import importlib
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "comfy"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("")
            (pkg / "options.py").write_text(
                "args_parsing = False\n"
                "def enable_args_parsing(enable=True):\n"
                "    global args_parsing\n"
                "    args_parsing = enable\n")
            (pkg / "cli_args.py").write_text(
                "import comfy.options\n"
                "import sys\n"
                "parsed = list(sys.argv[1:]) "
                "if comfy.options.args_parsing else []\n")
            saved = {k: sys.modules.get(k) for k in
                     ("comfy", "comfy.options", "comfy.cli_args")}
            saved_argv = sys.argv
            try:
                for k in saved:
                    sys.modules.pop(k, None)
                options = lab.prepare_comfy_argv(Path(tmp),
                                                 "--fp16-vae")
                self.assertTrue(options.args_parsing)
                cli_args = importlib.import_module("comfy.cli_args")
                self.assertEqual(cli_args.parsed, ["--fp16-vae"])
            finally:
                sys.argv = saved_argv
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v
                sys.path.remove(tmp) if tmp in sys.path else None

    def _gate_evidence_with_unload(self, unload):
        results = {
            "vae_sha256": "abc", "fixtures": {
                name: {"latent_sha256": "lat"}
                for name in lab.EXPECTED_FIXTURES},
            "repeats": 3, "failures": [], "sizes": [768],
            "probe": {"workers": {"a": {}, "c": {}},
                      "fixtures": {name: {"unload_reload": unload}
                                   for name in
                                   lab.EXPECTED_FIXTURES}}}
        return lab._candidate_gate_evidence(results)

    def test_noop_unload_is_not_real_reload(self):
        # Patcher still loaded after unload_all_models(): vacuous.
        ev = self._gate_evidence_with_unload({
            "same_patcher_object": True,
            "unload_api": "comfy.model_management.unload_all_models",
            "loaded_before_unload": True,
            "loaded_after_unload": True,
            "loaded_after_reload_decode": True,
            "patcher_id_before_unload": 7,
            "patcher_id_after_reload": 7})
        self.assertIs(
            ev["dtype_evidence"]["real_unload_reload"], False)

    def test_unload_transition_unobserved_pending(self):
        ev = self._gate_evidence_with_unload({
            "same_patcher_object": True,
            "unload_api": "comfy.model_management.unload_all_models"})
        self.assertIsNone(ev["dtype_evidence"]["real_unload_reload"])

    def test_real_unload_transition_accepted(self):
        ev = self._gate_evidence_with_unload({
            "loaded_before_unload": True,
            "loaded_after_unload": False,
            "loaded_after_reload_decode": True,
            "patcher_id_before_unload": 7,
            "patcher_id_after_reload": 7})
        self.assertIs(ev["dtype_evidence"]["real_unload_reload"], True)

    def test_missing_during_post_reload_state_pending(self):
        ev = _candidate_evidence()
        del ev["fixtures"]["color_gradient"]["state_checks"][
            "during_post_reload_decode"]
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"],
                         "PENDING")

    def test_wrong_dtype_in_later_repeat_fails(self):
        ev = _candidate_evidence()
        ev["fixtures"]["texture_checker"]["candidate_repeat_dtypes"][
            2]["first_param_dtype_during_decode"] = "torch.float16"
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_buffer_mismatch_during_decode_fails(self):
        ev = _candidate_evidence()
        ev["fixtures"]["texture_checker"]["state_checks"][
            "during_decode"] = False
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_state_mismatch_after_reload_fails(self):
        ev = _candidate_evidence()
        ev["fixtures"]["color_gradient"]["state_checks"][
            "after_reload"] = False
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_max_error_one_repeat_fails_even_if_mae_ok(self):
        ev = _candidate_evidence()
        ev["fixtures"]["texture_checker"]["ac_repeats"][2] = _scaled(
            mae=0.1, max_abs=99.0)
        result = lab.evaluate_candidate_gate(ev)
        self.assertEqual(result["gate"], "FAIL")
        self.assertTrue(any("texture_checker" in r
                            for r in result["reasons"]))

    def test_nan_inf_post_reload_fails(self):
        ev = _candidate_evidence()
        ev["fixtures"]["stress_noise"]["ac_post_reload"]["nan_inf"] = {
            "b_inf": 1}
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_tiling_fallback_difference_fails(self):
        ev = _candidate_evidence()
        ev["fixtures"]["color_gradient"]["tiling"][
            "candidate_decode_tiled_calls"] = 1
        self.assertEqual(lab.evaluate_candidate_gate(ev)["gate"], "FAIL")

    def test_hash_or_shape_mismatch_fails(self):
        for key in ("checkpoint_hash_match", "latent_hash_match",
                    "latent_shape_match"):
            ev = _candidate_evidence()
            ev["fixtures"]["stress_noise"][key] = False
            self.assertEqual(
                lab.evaluate_candidate_gate(ev)["gate"], "FAIL", key)

    def test_scaled_metrics_labelled_not_png(self):
        metrics = lab._scaled_metrics([[[0.0, 0.5, 1.0]]],
                                      [[[0.0, 0.5, 1.0]]])
        self.assertIn("not_png", metrics["units"])
        self.assertEqual(metrics["mae"], 0.0)

    def test_state_fingerprint_compare(self):
        a = {"w": {"dtype": "torch.float32", "shape": [2],
                   "sha256": "aa"},
             "bn.running_mean": {"dtype": "torch.float32",
                                 "shape": [2], "sha256": "bb"}}
        b = {"w": {"dtype": "torch.float32", "shape": [2],
                   "sha256": "aa"},
             "bn.running_mean": {"dtype": "torch.float16",
                                 "shape": [2], "sha256": "cc"}}
        result = lab.compare_state_fingerprints(a, b)
        self.assertFalse(result["match"])
        self.assertEqual(result["dtype_mismatched"], ["bn.running_mean"])
        self.assertTrue(lab.compare_state_fingerprints(a, a)["match"])

    def test_lab_loader_node_registration(self):
        calls = {}

        class FakeVAE:
            def __init__(self, sd=None, metadata=None, dtype=None):
                calls.update(sd=sd, metadata=metadata, dtype=dtype)

        nodes_module = mock.Mock(
            NODE_CLASS_MAPPINGS={})
        cls, registered = lab.register_lab_loader_node(
            mock.Mock(VAE=FakeVAE), mock.Mock(float32="torch.float32"),
            nodes_module)
        self.assertTrue(registered)
        self.assertIs(
            nodes_module.NODE_CLASS_MAPPINGS[
                "P3AExplicitFP32VAELoader"], cls)
        (vae,) = cls().load(sd={"w": 1}, metadata={"format": "pt"})
        self.assertEqual(calls["dtype"], "torch.float32")

    def test_tolerance_unchanged_floors(self):
        tol = lab.derive_tolerance({"mae": 0.0, "max_abs": 0.0}, "png")
        self.assertEqual((tol["mae"], tol["max_abs"]), (1.0, 4.0))


class CpuApiSmokeTests(unittest.TestCase):
    """Fake ComfyUI HTTP+WS server: real payloads through run_graph."""

    def test_run_graph_ws_bound_execution_evidence(self):
        prompt_id = "smoke-prompt-1"
        seen = {}
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(5)
        port = server.getsockname()[1]

        def send_ws_events(conn):
            events = [
                {"type": "execution_start",
                 "data": {"prompt_id": prompt_id}},
                {"type": "executing",
                 "data": {"node": "4", "display_node": "4",
                          "prompt_id": prompt_id}},
                {"type": "executed",
                 "data": {"node": "5", "display_node": "5",
                          "output": {}, "prompt_id": prompt_id}},
                {"type": "execution_success",
                 "data": {"prompt_id": prompt_id}},
            ]
            for event in events:
                payload = json.dumps(event).encode()
                header = bytes([0x81, len(payload)]) if len(payload) < 126 \
                    else bytes([0x81, 126]) + len(payload).to_bytes(2, "big")
                conn.sendall(header + payload)

        def handle(conn):
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                data += chunk
            head, body = data.split(b"\r\n\r\n", 1)
            request_line = head.split(b"\r\n")[0].decode()
            if "/ws?" in request_line:
                key = [line.split(": ", 1)[1] for line in
                       head.decode().split("\r\n")
                       if line.lower().startswith("sec-websocket-key")][0]
                accept = base64.b64encode(hashlib.sha1(
                    (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
                    .encode()).digest()).decode()
                conn.sendall((
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
                seen["ws_conn"] = conn
                seen["ws_path"] = request_line
                return  # keep open; events sent after POST /prompt
            length = int([line.split(": ", 1)[1] for line in
                          head.decode().split("\r\n")
                          if line.lower().startswith("content-length")]
                         [0]) if b"content-length" in head.lower() else 0
            while len(body) < length:
                body += conn.recv(4096)
            if request_line.startswith("POST /prompt"):
                seen["prompt_body"] = json.loads(body)
                payload = json.dumps(
                    {"prompt_id": prompt_id}).encode()
                send_ws_events(seen["ws_conn"])
            else:  # GET /history/<id>
                payload = json.dumps({prompt_id: {
                    "status": {"status_str": "success", "messages": [
                        ["execution_start", {"prompt_id": prompt_id}],
                        ["execution_cached",
                         {"nodes": ["1", "2"], "prompt_id": prompt_id}],
                        ["execution_success",
                         {"prompt_id": prompt_id}]]},
                    "outputs": {"5": {"images": []}}}}).encode()
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: "
                         b"application/json\r\nContent-Length: "
                         + str(len(payload)).encode()
                         + b"\r\n\r\n" + payload)
            conn.close()

        def serve():
            server.settimeout(15)
            try:
                while True:
                    conn, _ = server.accept()
                    threading.Thread(target=handle, args=(conn,),
                                     daemon=True).start()
            except (socket.timeout, OSError):
                pass

        threading.Thread(target=serve, daemon=True).start()
        daemon = lab.IsolatedDaemon("a_fp32_vae", Path("/tmp"))
        daemon.port = port
        daemon.cache_disabled = True
        try:
            entry = daemon.run_graph(
                lab.build_decode_graph("x.latent", "a_fp32_vae"),
                timeout=15)
        finally:
            server.close()
            ws_conn = seen.get("ws_conn")
            if ws_conn is not None:
                ws_conn.close()
        # client_id bound in both WS path and POST body.
        self.assertIn("clientId=" + entry["_p3a_client_id"],
                      seen["ws_path"])
        self.assertEqual(seen["prompt_body"]["client_id"],
                         entry["_p3a_client_id"])
        evidence = lab.execution_evidence(
            entry, ws_events=entry["_p3a_ws_events"],
            prompt_id=entry["_p3a_prompt_id"],
            client_id=entry["_p3a_client_id"], cache_disabled=True)
        self.assertTrue(evidence["decode_executed"], evidence)
        lab.require_decode_executed(evidence)


class TensorSha256Tests(unittest.TestCase):
    def test_numpy_tobytes_path_not_bytewise_storage(self):
        # Regression: bytes(untyped_storage()) iterates byte-by-byte
        # and hung the T4 probe worker >25 min hashing VAE state.
        class _Arr:
            def tobytes(self):
                return b"\x00\x01\x02\x03" * 1024
        class _T:
            def detach(self):
                return self
            def cpu(self):
                return self
            def contiguous(self):
                return self
            def numpy(self):
                return _Arr()
            def untyped_storage(self):
                raise AssertionError("bytewise storage path used")
        self.assertEqual(
            lab._tensor_sha256(_T()),
            hashlib.sha256(b"\x00\x01\x02\x03" * 1024).hexdigest())


if __name__ == "__main__":
    unittest.main()
