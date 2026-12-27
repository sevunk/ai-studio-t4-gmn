# -*- coding: utf-8 -*-
"""P3A VAE precision lab: CPU/mock tests, no GPU, no checkpoints."""
import io
import json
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
        result = lab.probe_inprocess(
            Path("/nonexistent/flux2-vae.safetensors"),
            Path("/nonexistent/x.latent"),
            comfy_dir=Path("/nonexistent"))
        self.assertFalse(result["available"])


if __name__ == "__main__":
    unittest.main()
