"""P0/P1 T4 performance lab: honest timings, attention opt-in, graph safety."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import perf
from engines import ENGINE_CLASSES

FIXTURE = Path(__file__).parent / "fixtures" / "baseline_graphs.json"
PROMPT = "a red cat sitting by a window, studio light"


def baseline_graphs():
    """Regenerate 6 engines x 3 presets + standalone upscaler (seed 42)."""
    graphs = {}
    for engine_id in ("anima", "moss", "qwen21", "krea2", "z_image", "wan21"):
        with tempfile.TemporaryDirectory() as td:
            engine = ENGINE_CLASSES[engine_id](comfy_dir=Path(td))
            dp = engine.default_params
            for preset_name, preset in dp["presets"].items():
                params = {k: v for k, v in dp.items()
                          if k not in ("presets", "aspect_ratios", "placeholder",
                                       "default_aspect", "default_preset")}
                params.update(preset)
                params.update(
                    prompt=PROMPT, negative_prompt="blurry, low quality", seed=42,
                    preset_mode=preset_name, lora_slots=[], auto_upscale=False,
                    assume_turbo_lora=engine_id == "moss",
                    has_lazycache=bool(params.get("use_lazycache")),
                    has_qwen_cache=engine_id == "qwen21",
                )
                if engine_id == "wan21":
                    from PIL import Image

                    params["start_image"] = Image.new("RGB", (640, 368), (128, 64, 32))
                graph = engine.build_workflow(params)
                for node in graph.values():
                    image = node["inputs"].get("image")
                    if isinstance(image, str) and "_STAGED" not in image:
                        node["inputs"]["image"] = image.split("_")[0] + "_STAGED.png" \
                            if image.startswith(("wan21_start", "upscale_src")) else image
                        # staged names carry timestamp+uid; normalize fully
                        if node["class_type"] == "LoadImage":
                            prefix = "wan21_start" if engine_id == "wan21" else "upscale_src"
                            node["inputs"]["image"] = f"{prefix}_STAGED.png"
                graphs[f"{engine_id}::{preset_name}"] = graph
    with tempfile.TemporaryDirectory() as td:
        from PIL import Image

        src = Path(td) / "src.png"
        Image.new("RGB", (64, 64), (10, 20, 30)).save(src)
        upscaler = ENGINE_CLASSES["upscaler"](comfy_dir=Path(td))
        graph = upscaler.build_workflow({"input_image": str(src)})
        for node in graph.values():
            if node["class_type"] == "LoadImage":
                node["inputs"]["image"] = "upscale_src_STAGED.png"
        graphs["upscaler::standalone"] = graph
    return graphs


class TimingTests(unittest.TestCase):
    def test_unobserved_stages_are_unavailable_not_synthesized(self):
        ticks = iter([0.0, 1.0, 11.0])
        timer = perf.StageTimer(clock=lambda: next(ticks))
        timer.mark("entry")
        timer.mark("submitted")
        timer.mark("outputs_ready")
        stages = perf.compute_stage_timings(timer)
        self.assertEqual(stages["total_elapsed_sec"], 11.0)
        for key in ("t_stage1", "t_stage2", "t_stage3", "queue_wait_sec",
                    "inference_sec", "output_transfer_sec"):
            self.assertIsNone(stages[key], key)

    def test_observed_stage_boundaries(self):
        marks = ["entry", "daemon_ready", "prepared", "submitted",
                 "first_executing", "sampler_start", "decode_start",
                 "execution_end", "outputs_ready"]
        ticks = iter([0, 2, 3, 3.5, 4.5, 6.5, 16.5, 18.5, 19.0])
        timer = perf.StageTimer(clock=lambda: next(ticks))
        for name in marks:
            timer.mark(name)
        stages = perf.compute_stage_timings(timer)
        self.assertEqual(stages["daemon_start_sec"], 2)
        self.assertEqual(stages["queue_wait_sec"], 1.0)
        self.assertEqual(stages["t_stage1"], 2.0)
        self.assertEqual(stages["t_stage2"], 10.0)
        self.assertEqual(stages["t_stage3"], 2.0)
        self.assertEqual(stages["output_transfer_sec"], 0.5)
        self.assertEqual(stages["total_elapsed_sec"], 19.0)

    def test_fmt_and_sum_measured(self):
        self.assertEqual(perf.fmt_seconds(None), "n/a")
        self.assertEqual(perf.fmt_seconds(1.26), "1.3s")
        self.assertIsNone(perf.sum_measured([None, None]))
        self.assertEqual(perf.sum_measured([1.0, None, 2.5]), 3.5)


class GraphRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.graphs = baseline_graphs()

    def test_default_graphs_19_of_19_identical(self):
        self.assertEqual(len(self.expected), 19)
        self.assertEqual(set(self.graphs), set(self.expected))
        for key, expected in self.expected.items():
            with self.subTest(graph=key):
                self.assertEqual(self.graphs[key], expected)

    def test_opt_in_patch_only_adds_attention_node(self):
        for engine_id in perf.ATTENTION_ELIGIBLE_ENGINES:
            key = next(k for k in self.graphs if k.startswith(engine_id + "::"))
            original = self.graphs[key]
            patched = perf.apply_attention_patch(original)
            with self.subTest(engine=engine_id):
                self.assertEqual(len(patched), len(original) + 1)
                added = [n for nid, n in patched.items() if nid not in original]
                self.assertEqual(added[0]["class_type"], "ModelAttentionBackend")
                self.assertEqual(added[0]["inputs"]["attention"], "comfy kitchen attention")
                # Every original node identical except sampler model link.
                for nid, node in original.items():
                    if "Sampler" in node["class_type"]:
                        before = copy.deepcopy(node)
                        after = copy.deepcopy(patched[nid])
                        self.assertNotEqual(after["inputs"]["model"], before["inputs"]["model"])
                        after["inputs"]["model"] = before["inputs"]["model"]
                        self.assertEqual(after, before)
                    else:
                        self.assertEqual(patched[nid], node)
                # Input graph untouched.
                self.assertNotIn("ModelAttentionBackend",
                                 [n["class_type"] for n in original.values()])

    def test_patch_preserves_model_chain(self):
        key = next(k for k in self.graphs if k.startswith("moss::⚡"))
        patched = perf.apply_attention_patch(self.graphs[key])
        sampler = next(n for n in patched.values() if n["class_type"] == "KSampler")
        attention = patched[sampler["inputs"]["model"][0]]
        self.assertEqual(attention["class_type"], "ModelAttentionBackend")
        chain = []
        ref = attention["inputs"]["model"]
        while True:
            node = patched[ref[0]]
            chain.append(node["class_type"])
            model = node["inputs"].get("model")
            if not isinstance(model, (list, tuple)):
                break
            ref = model
        # LoRA/DMD + ModelSampling remain upstream of the attention patch.
        self.assertIn("LoraLoaderModelOnly", chain)
        self.assertIn("ModelSamplingAuraFlow", chain)

    def test_patch_without_sampler_rejected(self):
        with self.assertRaises(ValueError):
            perf.apply_attention_patch({"1": {"class_type": "SaveImage", "inputs": {}}})


class AttentionConfigTests(unittest.TestCase):
    def test_default_is_pytorch(self):
        with patch.dict(os.environ, {}, clear=True):
            for engine_id in ("moss", "qwen21", "z_image", "anima"):
                self.assertEqual(perf.requested_attention(engine_id), perf.ATTENTION_PYTORCH)

    def test_per_engine_env_opt_in(self):
        with patch.dict(os.environ, {"AI_STUDIO_ATTENTION_MOSS": "comfy-kitchen"}, clear=True):
            self.assertEqual(perf.requested_attention("moss"), perf.ATTENTION_COMFY_KITCHEN)
            self.assertEqual(perf.requested_attention("qwen21"), perf.ATTENTION_PYTORCH)

    def test_schema_with_and_without_ck_option(self):
        full = {"ModelAttentionBackend": {"input": {"required": {
            "model": ["MODEL", {}],
            "attention": [["pytorch attention", "comfy kitchen attention"], {}]}}}}
        schema = perf.parse_attention_schema(full)
        self.assertTrue(schema["node_available"] and schema["supports_comfy_kitchen"])
        stock = {"ModelAttentionBackend": {"input": {"required": {
            "model": ["MODEL", {}], "attention": [["pytorch attention"], {}]}}}}
        schema = perf.parse_attention_schema(stock)
        self.assertTrue(schema["node_available"])
        self.assertFalse(schema["supports_comfy_kitchen"])
        self.assertFalse(perf.parse_attention_schema({})["node_available"])
        self.assertFalse(perf.parse_attention_schema(None)["node_available"])
        # Current ComfyUI io.Combo payload (verified live on Colab T4,
        # ComfyUI 0.50.0): ["COMBO", {options: [...]}] — not the legacy
        # [[options], {}] shape. Parsing only the legacy shape made the
        # CK variant always fall back despite an available INT8 kernel.
        live = {"ModelAttentionBackend": {"input": {"required": {
            "model": ["MODEL", {"tooltip": "The model to patch."}],
            "attention": ["COMBO", {
                "display_name": "backend",
                "default": "pytorch attention",
                "multiselect": False,
                "options": ["pytorch attention", "comfy kitchen attention"]}]}}}}
        schema = perf.parse_attention_schema(live)
        self.assertTrue(schema["node_available"] and schema["has_model_input"])
        self.assertEqual(schema["options"],
                         ["pytorch attention", "comfy kitchen attention"])
        self.assertTrue(schema["supports_comfy_kitchen"])

    def test_log_evidence_conservative(self):
        self.assertFalse(perf.attention_log_evidence(""))
        self.assertFalse(perf.attention_log_evidence("Model loaded in 3s"))
        # Enabled/keyword lines are configuration, not dispatch proof.
        self.assertFalse(perf.attention_log_evidence("comfy_kitchen int8 attention enabled"))
        self.assertFalse(perf.attention_log_evidence(
            "WARNING comfy_kitchen unavailable, fallback to pytorch attention"))
        self.assertTrue(perf.attention_log_evidence(
            "comfy_kitchen int8 attention dispatched on cuda:0"))


class TelemetryTests(unittest.TestCase):
    def test_sampler_observed_peaks_with_fake_probe(self):
        readings = iter([
            {"vram_used_mib": 1024, "gpu_util_pct": 10},
            {"vram_used_mib": 4096, "gpu_util_pct": 95},
            {"vram_used_mib": 2048, "gpu_util_pct": 50},
        ])
        sampler = perf.ResourceSampler(gpu_probe=lambda: next(readings))
        for _ in range(3):
            sampler.sample_once()
        result = sampler.stop()
        self.assertEqual(result["observed_peak"]["vram_used_gib"], 4.0)
        self.assertEqual(result["observed_peak"]["gpu_util_pct"], 95)
        self.assertIn("not exact CUDA", result["note"])

    def test_environment_snapshot_never_imports_torch(self):
        import sys

        before = "torch" in sys.modules
        snapshot = perf.environment_snapshot(Path(tempfile.mkdtemp()), {})
        self.assertEqual("torch" in sys.modules, before)
        for key in ("python", "torch", "comfyui_commit", "comfy_kitchen",
                    "gpu_name", "driver_version", "compute_capability",
                    "version_mismatches"):
            self.assertIn(key, snapshot)


if __name__ == "__main__":
    unittest.main()


class BenchmarkValidityTests(unittest.TestCase):
    def row(self, seed, wall, **kw):
        base = {"seed": seed, "cli_wall_sec": wall, "t_stage2": 5.0,
                "attention_effective": perf.ATTENTION_PYTORCH,
                "attention_state": perf.ATTENTION_STATE_EFFECTIVE,
                "attention_fallback_reason": None,
                "output_dimensions_ok": True}
        base.update(kw)
        return base

    def test_evidence_states_separated(self):
        cases = {
            "comfy kitchen attention backend enabled": "unverified",
            "INT8 attention available": "unverified",
            "WARNING: comfy_kitchen unavailable, fallback to pytorch attention": "fallback",
            "comfy_kitchen int8 attention dispatched": "effective",
            "comfy_kitchen int8 attention dispatched\n"
            "fallback to pytorch attention": "mixed",
            "pytorch attention dispatched": "fallback",
            "": "unverified",
        }
        for log, expected in cases.items():
            with self.subTest(log=log):
                self.assertEqual(perf.classify_attention_evidence(log)["state"], expected)

    def test_faster_pytorch_fallback_claims_no_int8_speedup(self):
        baseline = [self.row(s, 20.0) for s in (42, 43, 44)]
        # CK variant fell back to PyTorch and happened to run faster.
        ck = [self.row(s, 10.0, attention_state="fallback",
                       attention_fallback_reason="schema lacks ck option")
              for s in (42, 43, 44)]
        result = perf.benchmark_comparison(baseline, ck)
        self.assertFalse(result["comparison_valid"])
        self.assertEqual(result["comparison_status"], "pending")
        self.assertIsNone(result["speedup_pct"])
        self.assertIsNone(result["target_10pct_met"])
        self.assertEqual(result["median_cli_wall_sec"], {"baseline": 20.0, "ck": 10.0})
        self.assertIsNone(result["visual_quality_approved"])

    def test_unverified_mixed_failed_and_unsampled_are_pending(self):
        baseline = [self.row(s, 20.0) for s in (42, 43, 44)]
        variants = [
            [self.row(s, 10.0, attention_effective="unverified",
                      attention_state="unverified") for s in (42, 43, 44)],
            [self.row(s, 10.0, attention_effective="mixed",
                      attention_state="mixed") for s in (42, 43, 44)],
            [self.row(s, 10.0, attention_effective=perf.ATTENTION_COMFY_KITCHEN,
                      error="OOM") for s in (42, 43, 44)],
            [self.row(s, 10.0, attention_effective=perf.ATTENTION_COMFY_KITCHEN,
                      t_stage2=None) for s in (42, 43, 44)],
        ]
        for ck in variants:
            result = perf.benchmark_comparison(baseline, ck)
            self.assertIsNone(result["speedup_pct"])
            self.assertIsNone(result["target_10pct_met"])
            self.assertTrue(result["invalid_reasons"])

    def test_proven_effective_int8_comparison_valid(self):
        baseline = [self.row(s, 20.0) for s in (42, 43, 44)]
        ck = [self.row(s, 16.0, attention_effective=perf.ATTENTION_COMFY_KITCHEN)
              for s in (42, 43, 44)]
        result = perf.benchmark_comparison(baseline, ck)
        self.assertTrue(result["comparison_valid"])
        self.assertEqual(result["speedup_pct"], 20.0)
        self.assertTrue(result["target_10pct_met"])
        self.assertIsNone(result["visual_quality_approved"])

    def test_t_stage2_null_without_decode_boundary(self):
        ticks = iter([0.0, 1.0, 5.0, 9.0])
        timer = perf.StageTimer(clock=lambda: next(ticks))
        for name in ("entry", "sampler_start", "execution_end", "outputs_ready"):
            timer.mark(name)
        stages = perf.compute_stage_timings(timer)
        self.assertIsNone(stages["t_stage2"])
        self.assertIsNone(stages["t_stage3"])

    def test_sampler_start_does_not_block_caller(self):
        import time as _time

        def slow_probe():
            _time.sleep(0.6)
            return {"vram_used_mib": 1024, "gpu_util_pct": 1}

        sampler = perf.ResourceSampler(gpu_probe=slow_probe)
        started = _time.monotonic()
        sampler.start()
        self.assertLess(_time.monotonic() - started, 0.3)
        result = sampler.stop()
        self.assertFalse(result["coverage"]["blocking_on_caller"])
        self.assertIn("pids", result["coverage"])


class BenchmarkDaemonAndQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "t4_benchmark", Path(__file__).parent.parent / "tools" / "t4_benchmark.py")
        cls.bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.bench)

    def test_warmup_seed_valid_and_non_colliding(self):
        self.assertEqual(self.bench.warmup_seed([0, 1, 2]), 3)
        self.assertNotIn(self.bench.warmup_seed([42, 43, 44]), (42, 43, 44))
        self.assertGreaterEqual(self.bench.warmup_seed([0, 5, 9]), 0)

    def test_qwen_refs_validated_and_lock_off_for_benchmark(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref.png"
            Image.new("RGB", (64, 48)).save(ref)
            missing = str(Path(td) / "nope.png")
            with self.assertRaises(SystemExit):
                self.bench.validate_refs([missing], "edit")
            with self.assertRaises(SystemExit):
                self.bench.validate_refs([], "edit")
            engine = ENGINE_CLASSES["qwen21"](comfy_dir=Path(td))
            args = type("A", (), {"preset": None, "prompt": "edit it",
                                  "mode": "edit", "ref": [str(ref)]})()
            params = self.bench.build_params(engine, 768, 42, args)
            self.assertFalse(params["lock_ref_size"])
            self.assertEqual(params["ref_img1"], str(ref))
            # Missing ref in engine graph build: error, never silent T2I.
            with self.assertRaises(ValueError):
                engine.build_workflow({**params, "ref_img1": missing})

    def test_benchmark_daemon_isolated_and_fail_closed(self):
        bench = self.bench
        with tempfile.TemporaryDirectory() as td:
            with patch.object(bench, "studio_daemon_active", return_value=True):
                with self.assertRaises(SystemExit):
                    bench.create_benchmark_backend(Path(td))
            with patch.object(bench, "studio_daemon_active", return_value=False):
                backend = bench.create_benchmark_backend(Path(td))
            self.assertNotEqual(backend.port, bench.STUDIO_PORT)
            self.assertEqual(backend.log_file.parent, Path(td))
            self.assertEqual(backend.pid_file.parent, Path(td))
            # Cleanup touches only the owned Popen handle, never a PID file.
            killed = []
            fake = type("P", (), {
                "poll": lambda self: None,
                "terminate": lambda self: killed.append("terminate"),
                "wait": lambda self, timeout=None: 0,
                "kill": lambda self: killed.append("kill"),
            })()
            backend.process = fake
            backend.pid_file.write_text("999999", encoding="utf-8")
            bench.cleanup_benchmark_backend(backend)
            self.assertEqual(killed, ["terminate"])
            self.assertIsNone(backend.process)
            self.assertTrue(backend.pid_file.exists())  # untouched by cleanup

    def test_ck_oom_preserves_baseline_partial_report(self):
        # Belki simulation: baseline succeeds, INT8 variant OOMs. The
        # partial results.json must keep baseline measurements, record the
        # failed INT8 render, keep the comparison pending, stop without
        # retry, and still clean up the benchmark daemon.
        import io
        import sys

        from PIL import Image

        bench = self.bench
        buf = io.BytesIO()
        Image.new("RGB", (768, 768), (90, 60, 30)).save(buf, format="PNG")
        png = buf.getvalue()
        calls = {"baseline": 0, "ck": 0}
        seen_during_ck = {}

        class FakeEngine:
            engine_id = "moss"

            def build_workflow(self, params):
                return {"params": params}

        class FakeBackend:
            port = 18188

            def __init__(self, out_dir):
                self.log_file = out_dir / "benchmark_comfyui.log"
                self.pid_file = out_dir / "benchmark_comfyui.pid"
                killed = []
                self.killed = killed
                self.process = type("P", (), {
                    "poll": lambda self: None,
                    "terminate": lambda self: killed.append("terminate"),
                    "wait": lambda self, timeout=None: 0,
                    "kill": lambda self: killed.append("kill"),
                })()

            def execute_workflow(self, engine_id, workflow, attention=None):
                variant = "ck" if attention == perf.ATTENTION_COMFY_KITCHEN else "baseline"
                calls[variant] += 1
                if variant == "ck":
                    # Incremental persistence: baseline already on disk
                    # before the INT8 variant even starts rendering.
                    on_disk = json.loads(
                        (Path(seen_during_ck["out"]) / "results.json")
                        .read_text(encoding="utf-8"))
                    seen_during_ck["baseline_renders"] = len(
                        on_disk["sizes"]["768"]["baseline"]["renders"])
                    if calls["ck"] > 1:  # warm-up ok, first measured OOMs
                        raise RuntimeError("CUDA out of memory")
                timings = {
                    "t_stage2": 5.0, "total_elapsed_sec": 8.0,
                    "attention_effective": attention,
                    "attention_state": perf.ATTENTION_STATE_EFFECTIVE,
                    "attention_fallback_reason": None,
                }
                return [png], timings

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bench"
            seen_during_ck["out"] = str(out_dir)
            backend = FakeBackend(out_dir)
            argv = ["t4_benchmark.py", "--engine", "moss", "--sizes", "768",
                    "--seeds", "42,43,44", "--out", str(out_dir)]
            with patch.object(bench, "missing_models", return_value=[]), \
                    patch.object(bench, "create_benchmark_backend",
                                 return_value=backend), \
                    patch.object(bench, "build_params",
                                 lambda engine, size, seed, args: {"seed": seed}), \
                    patch.dict(bench.ENGINE_CLASSES, {"moss": FakeEngine}), \
                    patch.object(sys, "argv", argv):
                code = bench.main()
            self.assertEqual(code, 1)
            self.assertEqual(calls, {"baseline": 4, "ck": 2})  # no retry/continue
            self.assertEqual(seen_during_ck["baseline_renders"], 3)
            results = json.loads(
                (out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["status"], "failed")
            self.assertTrue(results["partial"])
            entry = results["sizes"]["768"]
            baseline = entry["baseline"]["renders"]
            self.assertEqual([r["seed"] for r in baseline], [42, 43, 44])
            self.assertTrue(all(r["status"] == "completed" for r in baseline))
            ck = entry["ck"]["renders"]
            self.assertEqual(len(ck), 1)
            self.assertEqual(ck[0]["status"], "failed")
            self.assertIn("CUDA out of memory", ck[0]["error"])
            self.assertFalse(entry["comparison_valid"])
            self.assertEqual(entry["comparison_status"], "pending")
            self.assertIsNone(entry["speedup_pct"])
            self.assertIsNone(entry["target_10pct_met"])
            self.assertEqual(backend.killed, ["terminate"])  # daemon cleaned
            self.assertIsNone(backend.process)
