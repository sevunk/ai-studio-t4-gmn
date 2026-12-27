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

    def test_log_evidence_conservative(self):
        self.assertFalse(perf.attention_log_evidence(""))
        self.assertFalse(perf.attention_log_evidence("Model loaded in 3s"))
        self.assertTrue(perf.attention_log_evidence("comfy_kitchen int8 attention enabled"))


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
