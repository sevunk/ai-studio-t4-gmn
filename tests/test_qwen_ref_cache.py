"""P2 Qwen reference cache: P2A stable staging + P2B cache-config experiment.

No GPU: staging, graph, schema, evidence and benchmark-matrix behavior are
verified with fakes. Execution-cache *benefit* remains unverified until a
real T4 run produces execution_cached evidence.
"""
import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from core import perf
from engines import ENGINE_CLASSES
from engines.qwen21_engine import Qwen21Engine, resolve_qwen_cache_experiment
from engines.qwen_ref_staging import (
    QwenRefStager,
    resolve_ref_staging_mode,
    validate_ref_image,
)

PROMPT = "edit <image1> into a studio portrait"


def make_ref(path: Path, color=(200, 30, 30), size=(64, 48), mode="RGB"):
    Image.new(mode, size, color).save(path)
    return path


def qwen_params(ref=None, **kw):
    params = {"prompt": PROMPT, "seed": 42, "has_qwen_cache": True,
              "lock_ref_size": True, "ref_resolution": 992}
    if ref is not None:
        params["ref_img1"] = str(ref)
    params.update(kw)
    return params


def load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "t4_benchmark", Path(__file__).parent.parent / "tools" / "t4_benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


class StagingModeTests(unittest.TestCase):
    def test_default_is_legacy_and_invalid_fails(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_ref_staging_mode(), "legacy")
            self.assertEqual(resolve_ref_staging_mode("stable"), "stable")
            with self.assertRaises(ValueError):
                resolve_ref_staging_mode("sometimes")
        with patch.dict(os.environ, {"AI_STUDIO_QWEN_REF_STAGING": "stable"}, clear=True):
            self.assertEqual(resolve_ref_staging_mode(), "stable")
            self.assertEqual(resolve_ref_staging_mode("legacy"), "legacy")

    def test_default_workflow_uses_legacy_names(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            with patch.dict(os.environ, {}, clear=True):
                graph = engine.build_workflow(qwen_params(ref))
            name = graph["31"]["inputs"]["image"]
            self.assertTrue(name.startswith("qwen21_ref1_"), name)
            self.assertEqual(engine.last_ref_staging["mode"], "legacy")


class StableStagingTests(unittest.TestCase):
    def build(self, engine, ref, seed=42, session="session-a", **kw):
        return engine.build_workflow(qwen_params(
            ref, seed=seed, qwen_ref_staging="stable",
            ref_staging_session=session, **kw))

    def test_same_ref_same_name_batch_and_cross_generate(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            names = []
            for seed in (42, 43, 44, 45):  # batch of 4, diff seeds
                graph = self.build(engine, ref, seed=seed)
                names.append(graph["31"]["inputs"]["image"])
                # Sampler seed changes; reference conditioning inputs do not.
                self.assertEqual(graph["9"]["inputs"]["seed"], seed)
            self.assertEqual(len(set(names)), 1)
            self.assertEqual(engine.last_ref_staging["reuse_count"], 1)
            self.assertEqual(engine.last_ref_staging["bytes_copied"], 0)
            staged = list((td / "comfy" / "input" / "qwen21_refs").rglob("qwen21_ref_*"))
            self.assertEqual(len(staged), 1)  # no duplicate copies
            self.assertEqual(staged[0].read_bytes(), ref.read_bytes())

    def test_content_change_same_path_size_mtime_invalidates(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.bmp", color=(10, 20, 30))
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            first = self.build(engine, ref)["31"]["inputs"]["image"]
            stat = ref.stat()
            make_ref(ref, color=(250, 240, 230))  # same BMP size
            os.utime(ref, (stat.st_atime, stat.st_mtime))
            self.assertEqual(ref.stat().st_size, stat.st_size)
            second = self.build(engine, ref)["31"]["inputs"]["image"]
            self.assertNotEqual(first, second)
            self.assertEqual(engine.last_ref_staging["miss_count"], 1)

    def test_original_bytes_and_alpha_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = td / "ref.png"
            Image.new("RGBA", (64, 48), (255, 0, 0, 128)).save(ref)
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            graph = self.build(engine, ref)
            staged = td / "comfy" / "input" / graph["31"]["inputs"]["image"]
            self.assertEqual(staged.read_bytes(), ref.read_bytes())
            with Image.open(staged) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertEqual(im.getpixel((0, 0))[3], 128)

    def test_pil_legacy_conversion_preserved_and_stable(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            image = Image.new("RGBA", (64, 48), (0, 255, 0, 64))
            params = {"prompt": PROMPT, "seed": 42, "ref_img1": image,
                      "qwen_ref_staging": "stable", "ref_staging_session": "s"}
            first = engine.build_workflow(params)["31"]["inputs"]["image"]
            second = engine.build_workflow({**params, "seed": 43})["31"]["inputs"]["image"]
            self.assertEqual(first, second)
            staged = td / "comfy" / "input" / first
            with Image.open(staged) as im:
                self.assertEqual(im.mode, "RGB")  # legacy convert("RGB")
                self.assertEqual(im.size, (64, 48))  # no resize

    def test_ref_counts_order_and_reorder(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            refs = [make_ref(td / f"r{i}.png", color=(i * 60, 10, 10))
                    for i in range(3)]
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            # 0 refs: T2I, resolution 0, no LoadImage.
            graph = engine.build_workflow(qwen_params(qwen_ref_staging="stable"))
            self.assertNotIn("31", graph)
            self.assertEqual(graph["4"]["inputs"]["resolution"], 0)
            # 1/2/3 refs map to slots in order.
            for count in (1, 2, 3):
                params = qwen_params(qwen_ref_staging="stable",
                                     ref_staging_session="s")
                for i in range(count):
                    params[f"ref_img{i + 1}"] = str(refs[i])
                graph = engine.build_workflow(params)
                encode = graph["4"]["inputs"]
                for i in range(count):
                    self.assertEqual(encode[f"images.image_{i + 1}"],
                                     [str(31 + i), 0])
            # Reorder changes slot mapping (no stale conditioning).
            params = qwen_params(qwen_ref_staging="stable", ref_staging_session="s",
                                 ref_img1=str(refs[1]), ref_img2=str(refs[0]))
            graph = engine.build_workflow(params)
            sha0 = hashlib.sha256(refs[0].read_bytes()).hexdigest()
            sha1 = hashlib.sha256(refs[1].read_bytes()).hexdigest()
            self.assertIn(sha1, graph["31"]["inputs"]["image"])
            self.assertIn(sha0, graph["32"]["inputs"]["image"])
            # Same ref in two slots: one staged file, two LoadImage nodes.
            params = qwen_params(qwen_ref_staging="stable", ref_staging_session="s",
                                 ref_img1=str(refs[0]), ref_img2=str(refs[0]))
            graph = engine.build_workflow(params)
            self.assertEqual(graph["31"]["inputs"]["image"],
                             graph["32"]["inputs"]["image"])
            # >3 refs is an explicit error, never a silent slice.
            with self.assertRaises(ValueError):
                engine.build_workflow(qwen_params(
                    qwen_ref_staging="stable",
                    ref_images=[str(r) for r in refs] + [str(refs[0])]))

    def test_missing_and_corrupt_refs_explicit_never_t2i(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            for mode in ("legacy", "stable"):
                with self.assertRaises(ValueError):
                    engine.build_workflow(qwen_params(
                        td / "nope.png", qwen_ref_staging=mode))
                corrupt = td / "corrupt.png"
                corrupt.write_bytes(b"not an image at all")
                with self.assertRaises(ValueError):
                    engine.build_workflow(qwen_params(
                        corrupt, qwen_ref_staging=mode))
            with self.assertRaises(ValueError):
                validate_ref_image(td / "nope.png")

    def test_session_isolation_and_instance_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            a = self.build(engine, ref, session="alice")["31"]["inputs"]["image"]
            b = self.build(engine, ref, session="bob")["31"]["inputs"]["image"]
            self.assertNotEqual(a, b)
            self.assertNotIn("alice", a)  # raw session never in path
            # No session: bounded to the engine instance.
            params = qwen_params(ref, qwen_ref_staging="stable")
            first = engine.build_workflow(params)["31"]["inputs"]["image"]
            second = engine.build_workflow({**params, "seed": 43})["31"]["inputs"]["image"]
            other = Qwen21Engine(comfy_dir=td / "comfy")
            third = other.build_workflow(params)["31"]["inputs"]["image"]
            self.assertEqual(first, second)
            self.assertNotEqual(first, third)

    def test_prompt_and_param_change_no_stale_conditioning(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            base = self.build(engine, ref)
            changed_prompt = self.build(engine, ref, prompt="a different edit")
            self.assertEqual(base["31"], changed_prompt["31"])  # same ref node
            self.assertNotEqual(base["4"]["inputs"]["prompt"],
                                changed_prompt["4"]["inputs"]["prompt"])
            changed_res = self.build(engine, ref, ref_resolution=512)
            self.assertEqual(changed_res["4"]["inputs"]["resolution"], 512)
            changed_cfg = self.build(engine, ref, cfg=2.0, steps=12)
            self.assertEqual(changed_cfg["9"]["inputs"]["cfg"], 2.0)
            self.assertEqual(changed_cfg["9"]["inputs"]["steps"], 12)

    def test_concurrent_staging_converges(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            input_dir = td / "input"
            results, errors = [], []

            def worker():
                try:
                    stager = QwenRefStager(input_dir, session="shared")
                    results.append(stager.stage(str(ref))[0])
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(set(results)), 1)
            staged = list(input_dir.rglob("qwen21_ref_*"))
            self.assertEqual(len(staged), 1)
            self.assertEqual(staged[0].read_bytes(), ref.read_bytes())
            self.assertEqual(list(input_dir.rglob(".tmp-*")), [])

    def test_symlink_protection(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            input_dir = td / "input"
            stager = QwenRefStager(input_dir, session="s")
            name, _ = stager.stage(str(ref))
            dest = input_dir / name
            outside = td / "outside.png"
            make_ref(outside, color=(1, 2, 3))
            dest.unlink()
            dest.symlink_to(outside)
            with self.assertRaises(ValueError):
                stager.stage(str(ref))
            self.assertEqual(outside.read_bytes(),
                             make_ref(td / "check.png", color=(1, 2, 3)).read_bytes())
            # Symlinked staging root is refused too.
            input2 = td / "input2"
            input2.mkdir()
            (input2 / "qwen21_refs").symlink_to(td, target_is_directory=True)
            with self.assertRaises(ValueError):
                QwenRefStager(input2, session="s").stage(str(ref))

    def test_tampered_staged_file_self_heals(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            stager = QwenRefStager(td / "input", session="s")
            name, _ = stager.stage(str(ref))
            dest = td / "input" / name
            dest.write_bytes(b"x" * dest.stat().st_size)  # same size, wrong bytes
            name2, stats = stager.stage(str(ref))
            self.assertEqual(name, name2)
            self.assertFalse(stats["reused"])
            self.assertEqual(dest.read_bytes(), ref.read_bytes())

    def test_bounded_eviction_only_own_stale(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            input_dir = td / "input"
            stager = QwenRefStager(input_dir, session="s", max_bytes=10,
                                   stale_after_sec=60)
            ref_a = make_ref(td / "a.bmp", color=(1, 1, 1))
            ref_b = make_ref(td / "b.bmp", color=(2, 2, 2))
            name_a, _ = stager.stage(str(ref_a))
            # Age A beyond the stale threshold, keep an unrelated file and
            # another scope's file; only A may be evicted.
            old = time.time() - 3600
            os.utime(input_dir / name_a, (old, old))
            keep = stager.scope_dir / "user_file.txt"
            keep.write_text("keep", encoding="utf-8")
            os.utime(keep, (old, old))
            other = QwenRefStager(input_dir, session="other", max_bytes=10)
            other_name, _ = other.stage(str(ref_a))
            os.utime(input_dir / other_name, (old, old))
            name_b, _ = stager.stage(str(ref_b))
            stager.release([name_a])  # job finished: known inactive
            result = stager.evict_stale([name_b])
            self.assertEqual(result["evicted_files"], 1)
            self.assertFalse((input_dir / name_a).exists())
            self.assertTrue((input_dir / name_b).exists())  # active, over cap ok
            self.assertTrue(keep.exists())
            self.assertTrue((input_dir / other_name).exists())
            self.assertTrue(ref_a.exists())  # original untouched

    def test_other_engines_staging_untouched(self):
        # Wan/upscaler keep legacy timestamp staging even if env opts Qwen in.
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            with patch.dict(os.environ,
                            {"AI_STUDIO_QWEN_REF_STAGING": "stable"}, clear=True):
                wan = ENGINE_CLASSES["wan21"](comfy_dir=td / "comfy")
                graph = wan.build_workflow({
                    "prompt": "move", "seed": 42,
                    "start_image": Image.new("RGB", (640, 368), (9, 9, 9))})
                names = [n["inputs"]["image"] for n in graph.values()
                         if n["class_type"] == "LoadImage"]
                self.assertTrue(all("qwen21_refs" not in n for n in names), names)
                src = make_ref(td / "src.png")
                upscaler = ENGINE_CLASSES["upscaler"](comfy_dir=td / "comfy")
                graph = upscaler.build_workflow({"input_image": str(src)})
                names = [n["inputs"]["image"] for n in graph.values()
                         if n["class_type"] == "LoadImage"]
                self.assertTrue(all("qwen21_refs" not in n for n in names), names)


class P2BCacheExperimentTests(unittest.TestCase):
    def test_production_default_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            with patch.dict(os.environ, {}, clear=True):
                edit = engine.build_workflow(qwen_params(ref))
                t2i = engine.build_workflow(qwen_params())
            self.assertEqual((edit["15"]["inputs"]["device"],
                              edit["15"]["inputs"]["dtype"]), ("cpu", "int8"))
            self.assertEqual((t2i["15"]["inputs"]["device"],
                              t2i["15"]["inputs"]["dtype"]), ("auto", "default"))

    def test_experiment_pairs_and_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            for experiment, pair in (("cpu_int8", ("cpu", "int8")),
                                     ("auto_default", ("auto", "default"))):
                for params in (qwen_params(ref), qwen_params()):
                    graph = engine.build_workflow(
                        {**params, "qwen_cache_experiment": experiment})
                    self.assertEqual((graph["15"]["inputs"]["device"],
                                      graph["15"]["inputs"]["dtype"]), pair)
            with self.assertRaises(ValueError):
                resolve_qwen_cache_experiment("gpu_int4")
            with patch.dict(os.environ,
                            {"AI_STUDIO_QWEN_CACHE_EXPERIMENT": "auto_default"},
                            clear=True):
                graph = engine.build_workflow(qwen_params(ref))
                self.assertEqual(graph["15"]["inputs"]["device"], "auto")

    def test_schema_both_combo_formats(self):
        legacy = {"QwenImage21Cache": {"input": {"required": {
            "model": ["MODEL", {}],
            "device": [["auto", "gpu", "cpu", "off"], {}],
            "dtype": [["default", "int8", "int4"], {}]}}}}
        current = {"QwenImage21Cache": {"input": {"required": {
            "model": ["MODEL", {}],
            "device": ["COMBO", {"options": ["auto", "gpu", "cpu", "off"],
                                 "default": "auto"}],
            "dtype": ["COMBO", {"options": ["default", "int8", "int4"],
                                "default": "default"}]}}}}
        for payload in (legacy, current):
            schema = perf.parse_qwen_cache_schema(payload)
            self.assertTrue(schema["node_available"] and schema["has_model_input"])
            self.assertEqual(schema["supports"],
                             {"cpu_int8": True, "auto_default": True})
        partial = {"QwenImage21Cache": {"input": {"required": {
            "model": ["MODEL", {}],
            "device": ["COMBO", {"options": ["auto"]}],
            "dtype": ["COMBO", {"options": ["default"]}]}}}}
        schema = perf.parse_qwen_cache_schema(partial)
        self.assertFalse(schema["supports"]["cpu_int8"])
        self.assertTrue(schema["supports"]["auto_default"])
        self.assertFalse(perf.parse_qwen_cache_schema({})["node_available"])
        self.assertFalse(perf.parse_qwen_cache_schema(None)["node_available"])


class ExecutionEvidenceTests(unittest.TestCase):
    WORKFLOW = {
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": {}},
        "31": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
        "9": {"class_type": "KSampler", "inputs": {}},
    }

    def test_cached_executed_unknown(self):
        ev = perf.execution_evidence(self.WORKFLOW, ["4", "31"], ["9"])
        self.assertEqual(ev["text_encode_state"], "cached")
        self.assertEqual(ev["load_image_state"], "cached")
        ev = perf.execution_evidence(self.WORKFLOW, ["31"], ["4", "9"])
        self.assertEqual(ev["text_encode_state"], "executed")
        ev = perf.execution_evidence(self.WORKFLOW, None, None)
        self.assertEqual(ev["text_encode_state"], "unknown")
        ev = perf.execution_evidence(self.WORKFLOW, [], ["9"])
        self.assertEqual(ev["text_encode_state"], "unknown")

    def test_history_messages_parsing(self):
        messages = [["execution_start", {"prompt_id": "p"}],
                    ["execution_cached", {"nodes": ["4", 31], "prompt_id": "p"}]]
        self.assertEqual(perf.history_cached_nodes(messages), ["4", "31"])
        self.assertIsNone(perf.history_cached_nodes([["execution_start", {}]]))
        self.assertIsNone(perf.history_cached_nodes(None))


def p2_row(seed, wall, mode, encode_state="cached", experiment=None,
           reused=None, sha=None, prompt=PROMPT, **kw):
    if reused is None:
        reused = mode == "stable"
    content_sha = sha or "a" * 64
    pair = perf.QWEN_CACHE_EXPERIMENTS.get(experiment, ("cpu", "int8"))
    row = {
        "seed": seed, "cli_wall_sec": wall,
        "t_stage1": 1.0, "t_stage2": 5.0, "t_stage3": 0.5,
        "output_dimensions_ok": True,
        "attention_effective": perf.ATTENTION_PYTORCH,
        "prompt": prompt,
        "ref_content_sha256": [content_sha],
        "params": {"steps": 8, "cfg": 1.0, "width": 768, "height": 768,
                   "qwen_ref_staging": mode,
                   "qwen_cache_experiment": experiment},
        "ref_staging": {
            "mode": mode,
            "refs": [{"reused": reused, "staging_sec": 0.01,
                      "bytes_copied": 0 if reused else 123,
                      "sha256": content_sha if mode == "stable" else None}],
            "reuse_count": 1 if reused else 0,
            "miss_count": 0 if reused else 1,
            "bytes_copied": 0 if reused else 123,
            "staging_sec": 0.01,
        },
        "qwen_cache_experiment": experiment,
        "qwen_cache_config": {"device": pair[0], "dtype": pair[1],
                              "node_present": True},
        "execution_evidence": {"text_encode_state": encode_state},
    }
    row.update(kw)
    return row


class P2ComparisonGateTests(unittest.TestCase):
    def test_p2a_valid_only_with_execution_cache_proof(self):
        baseline = [p2_row(s, 20.0, "legacy", "executed") for s in (42, 43, 44)]
        variant = [p2_row(s, 16.0, "stable", "cached") for s in (42, 43, 44)]
        result = perf.benchmark_comparison_p2(baseline, variant, "p2a_staging")
        self.assertTrue(result["comparison_valid"], result["invalid_reasons"])
        self.assertEqual(result["speedup_pct"], 20.0)
        # File reuse without execution evidence: no claim.
        unknown = [p2_row(s, 16.0, "stable", "unknown") for s in (42, 43, 44)]
        result = perf.benchmark_comparison_p2(baseline, unknown, "p2a_staging")
        self.assertIsNone(result["speedup_pct"])
        self.assertIsNone(result["target_10pct_met"])
        # P2B leaking into a P2A variant invalidates.
        mixed = [p2_row(s, 16.0, "stable", "cached", experiment="auto_default")
                 for s in (42, 43, 44)]
        result = perf.benchmark_comparison_p2(baseline, mixed, "p2a_staging")
        self.assertIsNone(result["speedup_pct"])

    def test_p2a_correctness_cases_never_claim_speedup(self):
        baseline = [p2_row(s, 20.0, "legacy", "executed", sha=f"{s:064x}")
                    for s in (42, 43, 44)]
        executed = [p2_row(s, 16.0, "stable", "executed", reused=False,
                           sha=f"{s:064x}") for s in (42, 43, 44)]
        result = perf.benchmark_comparison_p2(
            baseline, executed, "p2a_staging", case="changed_content_same_path")
        self.assertIsNone(result["speedup_pct"])
        self.assertEqual(result["speedup_status"], "not_claimed")
        self.assertEqual(result["correctness_status"], "pass",
                         result["correctness_reasons"])
        self.assertEqual(result["invalid_reasons"], [])
        stale = [p2_row(s, 16.0, "stable", "cached", prompt=f"edit {s}")
                 for s in (42, 43, 44)]
        baseline_cp = [p2_row(s, 20.0, "legacy", "executed", prompt=f"edit {s}")
                       for s in (42, 43, 44)]
        result = perf.benchmark_comparison_p2(
            baseline_cp, stale, "p2a_staging", case="changed_prompt")
        self.assertIsNone(result["speedup_pct"])
        self.assertEqual(result["correctness_status"], "fail")
        self.assertTrue(any("stale" in r for r in result["correctness_reasons"]))

    def test_p2b_gates(self):
        def rows(wall, experiment, mode="legacy"):
            device, dtype = perf.QWEN_CACHE_EXPERIMENTS[experiment]
            return [p2_row(s, wall, mode, "executed", experiment=experiment,
                           qwen_cache_config={"device": device, "dtype": dtype},
                           qwen_cache_schema_validated=True)
                    for s in (42, 43, 44)]

        result = perf.benchmark_comparison_p2(
            rows(20.0, "cpu_int8"), rows(17.0, "auto_default"), "p2b_cache_config")
        self.assertTrue(result["comparison_valid"], result["invalid_reasons"])
        self.assertEqual(result["speedup_pct"], 15.0)
        # Staging differing between variants = combined experiment, invalid.
        result = perf.benchmark_comparison_p2(
            rows(20.0, "cpu_int8"), rows(17.0, "auto_default", mode="stable"),
            "p2b_cache_config")
        self.assertIsNone(result["speedup_pct"])
        # Unvalidated schema invalidates.
        unvalidated = rows(17.0, "auto_default")
        for row in unvalidated:
            row["qwen_cache_schema_validated"] = None
        result = perf.benchmark_comparison_p2(
            rows(20.0, "cpu_int8"), unvalidated, "p2b_cache_config")
        self.assertIsNone(result["speedup_pct"])


class BenchmarkMatrixTests(unittest.TestCase):
    """Fake-backend matrix: variants/cases wired, partial results kept."""

    def run_bench(self, td, experiment, cases, fail_variant=None):
        bench = load_benchmark()
        import io as _io

        buf = _io.BytesIO()
        Image.new("RGB", (768, 768), (90, 60, 30)).save(buf, format="PNG")
        png = buf.getvalue()
        ref = make_ref(Path(td) / "ref.png")
        calls = []
        encode_seen = set()

        class FakeBackend:
            port = 18189

            def __init__(self, out_dir):
                self.log_file = out_dir / "benchmark_comfyui.log"
                self.pid_file = out_dir / "benchmark_comfyui.pid"
                self.process = type("P", (), {
                    "poll": lambda self: None,
                    "terminate": lambda self: None,
                    "wait": lambda self, timeout=None: 0,
                    "kill": lambda self: None,
                })()

            def start(self, engine_id=None):
                pass

            def qwen_cache_schema(self):
                return {"node_available": True, "has_model_input": True,
                        "device_options": ["auto", "cpu"],
                        "dtype_options": ["default", "int8"],
                        "supports": {"cpu_int8": True, "auto_default": True}}

            def execute_workflow(self, engine_id, workflow, attention=None):
                calls.append(copy.deepcopy(workflow))
                cache = workflow.get("15", {}).get("inputs", {})
                if fail_variant == "variant" and (
                        cache.get("device") == "auto"
                        or "qwen21_refs" in json.dumps(workflow)):
                    # Only fail measured variant renders after warm-up by
                    # counting: warm-up is the first such call.
                    variant_calls = [c for c in calls
                                     if "qwen21_refs" in json.dumps(c)
                                     or c.get("15", {}).get("inputs", {}).get("device") == "auto"]
                    if len(variant_calls) > 1:
                        raise RuntimeError("CUDA out of memory")
                load_names = tuple(
                    n["inputs"]["image"] for n in workflow.values()
                    if n["class_type"] == "LoadImage")
                encode_sig = (load_names,
                              workflow.get("4", {}).get("inputs", {}).get("prompt"))
                encode_cached = encode_sig in encode_seen
                encode_seen.add(encode_sig)
                timings = {
                    "t_stage1": 1.0, "t_stage2": 5.0, "t_stage3": 0.5,
                    "total_elapsed_sec": 7.0,
                    "attention_effective": perf.ATTENTION_PYTORCH,
                    "attention_state": perf.ATTENTION_STATE_EFFECTIVE,
                    "attention_fallback_reason": None,
                    "execution_cached_nodes": ["4", "31"] if encode_cached else [],
                    "executed_node_ids": ["9"] if encode_cached else ["4", "9", "31"],
                    "resources": {"observed_peak": {"vram_used_gib": 12.0,
                                                    "ram_used_gib": 9.0}},
                }
                return [png], timings

        out_dir = Path(td) / "bench"
        backend = FakeBackend(out_dir)
        argv = ["t4_benchmark.py", "--engine", "qwen21",
                "--experiment", experiment, "--ref", str(ref),
                "--sizes", "768", "--seeds", "42,43,44",
                "--cases", cases, "--out", str(out_dir)]
        real_engine = Qwen21Engine(comfy_dir=Path(td) / "comfy")
        with patch.object(bench, "missing_models", return_value=[]), \
                patch.object(bench, "create_benchmark_backend", return_value=backend), \
                patch.dict(bench.ENGINE_CLASSES, {"qwen21": lambda: real_engine}), \
                patch.object(sys, "argv", argv):
            code = bench.main()
        results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        return code, results, calls

    def test_p2a_matrix_rows_and_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            code, results, calls = self.run_bench(
                td, "p2a", "t2i_control,edit1_same_ref,changed_prompt,"
                           "changed_content_same_path,batch4_same_ref")
            self.assertEqual(code, 0)
            cases = results["sizes"]["768"]["cases"]
            edit = cases["edit1_same_ref"]
            self.assertTrue(edit["comparison_valid"], edit["invalid_reasons"])
            variant_rows = edit["variant"]["renders"]
            self.assertEqual([r["seed"] for r in variant_rows], [42, 43, 44])
            for row in variant_rows:
                self.assertEqual(row["ref_staging"]["mode"], "stable")
                self.assertEqual(row["ref_staging"]["reuse_count"], 1)
                self.assertEqual(row["ref_staging"]["bytes_copied"], 0)
                self.assertEqual(
                    row["execution_evidence"]["text_encode_state"], "cached")
                self.assertEqual(row["params"]["lock_ref_size"], False)
                self.assertIsNone(row["qwen_cache_experiment"])
            baseline_rows = edit["baseline"]["renders"]
            self.assertTrue(all(r["ref_staging"]["mode"] == "legacy"
                                for r in baseline_rows))
            # Legacy staging measured: bytes actually copied, time recorded.
            ref_size = Path(td, "ref.png").stat().st_size
            for row in baseline_rows:
                self.assertEqual(row["ref_staging"]["bytes_copied"], ref_size)
                self.assertIsInstance(row["ref_staging"]["staging_sec"], float)
                self.assertEqual(
                    (row["qwen_cache_config"]["device"],
                     row["qwen_cache_config"]["dtype"]), ("cpu", "int8"))
            # Control/correctness cases never claim speedup; correctness
            # is reported separately from speedup status.
            self.assertIsNone(cases["t2i_control"]["speedup_pct"])
            self.assertEqual(cases["t2i_control"]["speedup_status"], "not_claimed")
            self.assertEqual(cases["t2i_control"]["correctness_status"],
                             "not_applicable")
            for case in ("changed_prompt", "changed_content_same_path"):
                self.assertIsNone(cases[case]["speedup_pct"], case)
                self.assertEqual(cases[case]["speedup_status"], "not_claimed")
                self.assertEqual(cases[case]["correctness_status"], "pass",
                                 (case, cases[case]["correctness_reasons"]))
            batch_rows = cases["batch4_same_ref"]["variant"]["renders"]
            self.assertEqual(batch_rows[0]["batch"], 4)
            self.assertEqual(len(batch_rows[0]["items"]), 4)
            self.assertEqual(batch_rows[0]["ref_staging"]["reuse_count"], 4)
            self.assertEqual(batch_rows[0]["t_stage2"], 20.0)  # 4 items x 5s
            self.assertEqual(
                batch_rows[0]["resources"]["observed_peak"]["vram_used_gib"], 12.0)
            self.assertTrue(cases["batch4_same_ref"]["comparison_valid"],
                            cases["batch4_same_ref"]["invalid_reasons"])
            # Peaks aggregate warm-up (4 items) + measured (3x4 items).
            variant_resources = cases["batch4_same_ref"]["variant"]["resources"]
            self.assertEqual(variant_resources["entries"], 16)
            self.assertEqual(variant_resources["unobserved"]["vram_used_gib"], 0)
            self.assertEqual(
                variant_resources["observed_peak"]["ram_used_gib"], 9.0)

    def test_p2b_matrix_isolated_from_staging(self):
        with tempfile.TemporaryDirectory() as td:
            code, results, calls = self.run_bench(td, "p2b", "edit1_same_ref")
            self.assertEqual(code, 0)
            edit = results["sizes"]["768"]["cases"]["edit1_same_ref"]
            self.assertTrue(edit["comparison_valid"], edit["invalid_reasons"])
            for variant, experiment, pair in (
                    ("baseline", "cpu_int8", ("cpu", "int8")),
                    ("variant", "auto_default", ("auto", "default"))):
                for row in edit[variant]["renders"]:
                    self.assertEqual(row["qwen_cache_experiment"], experiment)
                    self.assertEqual(row["ref_staging"]["mode"], "legacy")
                    self.assertTrue(row["qwen_cache_schema_validated"])
                    self.assertEqual(
                        (row["qwen_cache_config"]["device"],
                         row["qwen_cache_config"]["dtype"]), pair)
            self.assertTrue(results["qwen_cache_schema"]["node_available"])

    def test_p2a_matrix_env_leak_blocked(self):
        # Hostile env: P2B experiment + stable staging opted in globally.
        # P2A must still lock production KV and pin staging per variant.
        env = {"AI_STUDIO_QWEN_CACHE_EXPERIMENT": "auto_default",
               "AI_STUDIO_QWEN_REF_STAGING": "stable"}
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, env, clear=True):
                code, results, calls = self.run_bench(
                    td, "p2a", "edit1_same_ref,batch4_same_ref")
            self.assertEqual(code, 0)
            for case in ("edit1_same_ref", "batch4_same_ref"):
                entry = results["sizes"]["768"]["cases"][case]
                self.assertTrue(entry["comparison_valid"],
                                (case, entry["invalid_reasons"]))
                for variant, mode in (("baseline", "legacy"),
                                      ("variant", "stable")):
                    for row in entry[variant]["renders"]:
                        for item in row.get("items") or [row]:
                            self.assertEqual(item["ref_staging"]["mode"], mode)
                            self.assertIsNone(item["qwen_cache_experiment"])
                            self.assertEqual(
                                (item["qwen_cache_config"]["device"],
                                 item["qwen_cache_config"]["dtype"]),
                                ("cpu", "int8"))
        # P2B remains legacy staging even with stable opted in via env.
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, env, clear=True):
                code, results, calls = self.run_bench(td, "p2b", "edit1_same_ref")
            self.assertEqual(code, 0)
            edit = results["sizes"]["768"]["cases"]["edit1_same_ref"]
            self.assertTrue(edit["comparison_valid"], edit["invalid_reasons"])
            for variant in ("baseline", "variant"):
                for row in edit[variant]["renders"]:
                    self.assertEqual(row["ref_staging"]["mode"], "legacy")
                    self.assertGreater(row["ref_staging"]["bytes_copied"], 0)

    def test_p2_oom_partial_results_no_retry(self):
        with tempfile.TemporaryDirectory() as td:
            code, results, calls = self.run_bench(
                td, "p2a", "edit1_same_ref", fail_variant="variant")
            self.assertEqual(code, 1)
            self.assertTrue(results["partial"])
            edit = results["sizes"]["768"]["cases"]["edit1_same_ref"]
            self.assertEqual(len(edit["baseline"]["renders"]), 3)
            self.assertEqual(edit["variant"]["renders"][0]["status"], "failed")
            self.assertIn("CUDA out of memory",
                          edit["variant"]["renders"][0]["error"])
            self.assertIsNone(edit["speedup_pct"])


class ChangedContentCaseSetupTests(unittest.TestCase):
    def test_mutation_same_path_size_mtime_new_bytes(self):
        bench = load_benchmark()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            args = type("A", (), {"ref": [str(ref)], "prompt": "edit"})()
            refs, _, batch, mutate = bench._case_setup(
                "changed_content_same_path", args, td)
            work = Path(refs[0])
            first = work.read_bytes()
            first_stat = work.stat()
            mutate(42, False)
            second = work.read_bytes()
            self.assertNotEqual(first, second)
            self.assertEqual(len(first), len(second))
            self.assertEqual(work.stat().st_mtime, first_stat.st_mtime)
            self.assertTrue(ref.exists())  # user original never mutated


class HotfixRegressionTests(unittest.TestCase):
    """Belki review reproducers: benchmark validity/safety gaps."""

    def batch_row(self, seed, wall, mode, encode_state):
        items = [p2_row(seed + i * 1000, wall / 4, mode, encode_state)
                 for i in range(4)]
        return {"seed": seed, "seeds": [item["seed"] for item in items],
                "cli_wall_sec": wall, "t_stage2": 20.0, "batch": 4,
                "status": "completed", "items": items}

    def test_batch4_every_item_validated_not_last(self):
        baseline = [self.batch_row(s, 40.0, "legacy", "executed")
                    for s in (42, 43, 44)]
        variant = [self.batch_row(s, 32.0, "stable", "cached")
                   for s in (42, 43, 44)]
        result = perf.benchmark_comparison_p2(
            baseline, variant, "p2a_staging", case="batch4_same_ref")
        self.assertTrue(result["comparison_valid"], result["invalid_reasons"])
        self.assertEqual(result["speedup_pct"], 20.0)

        def mutated(mutate):
            rows = copy.deepcopy(variant)
            mutate(rows[1]["items"][1])  # middle item of middle row
            return perf.benchmark_comparison_p2(
                baseline, rows, "p2a_staging", case="batch4_same_ref")

        mutations = [
            lambda item: item.update(t_stage2=None),  # sampling unobserved
            lambda item: item["execution_evidence"].update(
                text_encode_state="unknown"),  # cache evidence unknown
            lambda item: item["execution_evidence"].update(
                text_encode_state="executed"),  # encode not cached
            lambda item: item.update(output_dimensions_ok=False),
            lambda item: item.update(output_dimensions_ok=None),
            lambda item: item["qwen_cache_config"].update(
                device="auto", dtype="default"),  # actual node config
            lambda item: item["params"].update(steps=12),  # configuration
            lambda item: item["ref_staging"].update(mode="legacy"),
            lambda item: item["ref_staging"]["refs"][0].update(
                reused=False, bytes_copied=123),  # staging not reused
            lambda item: item.update(error="CUDA out of memory"),
            lambda item: item.update(attention_effective="unverified"),
        ]
        for mutate in mutations:
            result = mutated(mutate)
            self.assertIsNone(result["speedup_pct"], result["invalid_reasons"])
            self.assertFalse(result["comparison_valid"])
        # Baseline middle item unknown also kills the claim.
        bad_baseline = copy.deepcopy(baseline)
        bad_baseline[0]["items"][2]["execution_evidence"][
            "text_encode_state"] = "unknown"
        result = perf.benchmark_comparison_p2(
            bad_baseline, variant, "p2a_staging", case="batch4_same_ref")
        self.assertIsNone(result["speedup_pct"])

    def test_stage_aggregate_never_partial_sum(self):
        self.assertEqual(perf.sum_measured_complete([1.0, 2.5]), 3.5)
        self.assertIsNone(perf.sum_measured_complete([1.0, None, 2.5]))
        self.assertIsNone(perf.sum_measured_complete([]))
        peaks = perf.aggregate_observed_peaks([
            {"observed_peak": {"vram_used_gib": 10.0, "ram_used_gib": 8.0},
             "samples": 3},
            {"observed_peak": {"vram_used_gib": 13.5, "ram_used_gib": None},
             "samples": 2},
        ])
        self.assertEqual(peaks["observed_peak"]["vram_used_gib"], 13.5)
        self.assertEqual(peaks["observed_peak"]["ram_used_gib"], 8.0)
        self.assertEqual(peaks["unobserved"]["ram_used_gib"], 1)

    def test_peak_gate_includes_warmup_and_fails_closed(self):
        bench = load_benchmark()

        def results(warmup_vram, item_vram=12.0):
            def frag(vram):
                return {"resources": {"observed_peak": {"vram_used_gib": vram}}}
            return {"sizes": {"768": {"cases": {"batch4_same_ref": {
                "baseline": {"warmup_items": [frag(warmup_vram)],
                             "renders": [{"items": [frag(item_vram)] * 4}]},
                "variant": {"warmup_items": [frag(11.0)],
                            "renders": [{"items": [frag(12.5)] * 4}]},
            }}}}}

        # Warm-up peak counts toward the 1024 safety gate.
        self.assertEqual(bench._observed_vram_peak_gib(results(15.0)), 15.0)
        self.assertEqual(bench._observed_vram_peak_gib(results(10.0)), 12.5)
        # Any unobserved item/warm-up: no safety proof.
        self.assertIsNone(bench._observed_vram_peak_gib(results(None)))
        self.assertIsNone(bench._observed_vram_peak_gib(results(10.0, None)))
        self.assertIsNone(bench._observed_vram_peak_gib({"sizes": {}}))

    def test_changed_cases_correctness_states(self):
        def content_rows(mode, state, reused, hashes):
            return [p2_row(s, 16.0, mode, state, reused=reused, sha=h)
                    for s, h in zip((42, 43, 44), hashes)]

        distinct = [f"{s:064x}" for s in (42, 43, 44)]
        baseline = content_rows("legacy", "executed", False, distinct)
        # Pass: new hash + staging miss + re-execute.
        result = perf.benchmark_comparison_p2(
            baseline, content_rows("stable", "executed", False, distinct),
            "p2a_staging", case="changed_content_same_path")
        self.assertEqual(result["correctness_status"], "pass",
                         result["correctness_reasons"])
        self.assertEqual(result["speedup_status"], "not_claimed")
        self.assertIsNone(result["speedup_pct"])
        # Fail: same hash reused (stale content would be served).
        result = perf.benchmark_comparison_p2(
            baseline, content_rows("stable", "executed", True,
                                   ["a" * 64] * 3),
            "p2a_staging", case="changed_content_same_path")
        self.assertEqual(result["correctness_status"], "fail")
        # Unverified: encode evidence unknown, nothing contradicted.
        result = perf.benchmark_comparison_p2(
            baseline, content_rows("stable", "unknown", False, distinct),
            "p2a_staging", case="changed_content_same_path")
        self.assertEqual(result["correctness_status"], "unverified")
        # Unverified: hash unrecorded.
        no_hash = content_rows("stable", "executed", False, distinct)
        for row in no_hash:
            row["ref_content_sha256"] = None
            row["ref_staging"]["refs"][0]["sha256"] = None
        result = perf.benchmark_comparison_p2(
            baseline, no_hash, "p2a_staging", case="changed_content_same_path")
        self.assertEqual(result["correctness_status"], "unverified")

        def prompt_rows(mode, state, reused):
            return [p2_row(s, 16.0, mode, state, reused=reused,
                           prompt=f"edit {s}") for s in (42, 43, 44)]

        baseline_cp = prompt_rows("legacy", "executed", False)
        # Pass: staging reuse, same hash, encode re-executes.
        result = perf.benchmark_comparison_p2(
            baseline_cp, prompt_rows("stable", "executed", True),
            "p2a_staging", case="changed_prompt")
        self.assertEqual(result["correctness_status"], "pass",
                         result["correctness_reasons"])
        # Fail: staging miss on identical content.
        result = perf.benchmark_comparison_p2(
            baseline_cp, prompt_rows("stable", "executed", False),
            "p2a_staging", case="changed_prompt")
        self.assertEqual(result["correctness_status"], "fail")
        # Unverified: encode evidence unknown.
        result = perf.benchmark_comparison_p2(
            baseline_cp, prompt_rows("stable", "unknown", True),
            "p2a_staging", case="changed_prompt")
        self.assertEqual(result["correctness_status"], "unverified")

    def test_legacy_staging_measured_not_zero(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.bmp", size=(512, 512))
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            with patch.dict(os.environ, {}, clear=True):
                graph = engine.build_workflow(
                    qwen_params(ref, qwen_ref_staging="legacy"))
            stats = engine.last_ref_staging
            staged = td / "comfy" / "input" / graph["31"]["inputs"]["image"]
            self.assertEqual(stats["refs"][0]["bytes_copied"],
                             staged.stat().st_size)
            self.assertEqual(stats["bytes_copied"], ref.stat().st_size)
            self.assertGreater(stats["refs"][0]["staging_sec"], 0)
            self.assertGreater(stats["staging_sec"], 0)
            self.assertFalse(stats["refs"][0]["reused"])
            # PIL legacy path also measures the bytes actually written.
            engine.build_workflow({
                "prompt": PROMPT, "seed": 42,
                "ref_img1": Image.new("RGB", (256, 256), (1, 2, 3)),
                "qwen_ref_staging": "legacy"})
            self.assertGreater(engine.last_ref_staging["bytes_copied"], 0)
            self.assertGreater(engine.last_ref_staging["staging_sec"], 0)

    def test_p2a_locks_production_kv_against_env_leak(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = make_ref(td / "ref.png")
            engine = Qwen21Engine(comfy_dir=td / "comfy")
            env = {"AI_STUDIO_QWEN_CACHE_EXPERIMENT": "auto_default",
                   "AI_STUDIO_QWEN_REF_STAGING": "stable"}
            with patch.dict(os.environ, env, clear=True):
                # Explicit None (P2A benchmark) locks production cpu/int8
                # and explicit legacy staging beats the env opt-in.
                graph = engine.build_workflow(qwen_params(
                    ref, qwen_ref_staging="legacy",
                    qwen_cache_experiment=None))
                self.assertEqual((graph["15"]["inputs"]["device"],
                                  graph["15"]["inputs"]["dtype"]),
                                 ("cpu", "int8"))
                self.assertIsNone(engine.last_qwen_cache_config["experiment"])
                self.assertEqual(engine.last_ref_staging["mode"], "legacy")
                # Absent param still honors the env opt-in (production).
                graph = engine.build_workflow(qwen_params(ref))
                self.assertEqual(graph["15"]["inputs"]["device"], "auto")
                self.assertEqual(resolve_qwen_cache_experiment(None), None)
                self.assertEqual(resolve_qwen_cache_experiment(), "auto_default")
            # Gate: a leaked actual node config invalidates P2A even when
            # the recorded experiment field claims production.
            baseline = [p2_row(s, 20.0, "legacy", "executed")
                        for s in (42, 43, 44)]
            leaked = [p2_row(s, 16.0, "stable", "cached",
                             qwen_cache_config={"device": "auto",
                                                "dtype": "default",
                                                "node_present": True})
                      for s in (42, 43, 44)]
            result = perf.benchmark_comparison_p2(baseline, leaked, "p2a_staging")
            self.assertIsNone(result["speedup_pct"])
            self.assertTrue(any("actual QwenImage21Cache" in r
                                for r in result["invalid_reasons"]))

    def test_eviction_preserves_active_and_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            input_dir = td / "input"
            stager = QwenRefStager(input_dir, session="s", max_bytes=10,
                                   stale_after_sec=60)
            ref_a = make_ref(td / "a.bmp", color=(1, 1, 1))
            ref_b = make_ref(td / "b.bmp", color=(2, 2, 2))
            name_a, _ = stager.stage(str(ref_a))  # active, never released
            # Unknown-status file: staging pattern, never registered here
            # (another process / restart), aged far beyond the threshold.
            unknown = stager.scope_dir / f"qwen21_ref_{'f' * 64}.bmp"
            unknown.write_bytes(ref_b.read_bytes())
            old = time.time() - 7200
            os.utime(input_dir / name_a, (old, old))
            os.utime(unknown, (old, old))
            name_b, _ = stager.stage(str(ref_b))
            result = stager.evict_stale([name_b])
            self.assertEqual(result["evicted_files"], 0)
            self.assertEqual(result["preserved_active_files"], 1)
            self.assertEqual(result["preserved_unknown_files"], 1)
            self.assertTrue((input_dir / name_a).exists())
            self.assertTrue(unknown.exists())
            # Refcounted: staged again for a second job, one release is
            # not enough to make it known-inactive.
            stager.stage(str(ref_a))
            os.utime(input_dir / name_a, (old, old))
            stager.release([name_a])
            result = stager.evict_stale([name_b])
            self.assertTrue((input_dir / name_a).exists())
            # Fully released + stale + over cap: now eviction may proceed,
            # while the unknown file still survives.
            stager.release([name_a])
            result = stager.evict_stale([name_b])
            self.assertEqual(result["evicted_files"], 1)
            self.assertFalse((input_dir / name_a).exists())
            self.assertTrue(unknown.exists())
            self.assertTrue((input_dir / name_b).exists())


class CallbackParityTests(unittest.TestCase):
    def test_callback_counts_unchanged(self):
        import ast

        source = (Path(__file__).parent.parent / "ui" / "fooocus_app.py").read_text(
            encoding="utf-8")
        tree = ast.parse(source)
        counts = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords}
            fn = keywords.get("fn")
            if not isinstance(fn, ast.Name):
                continue
            if fn.id in ("on_main_generate", "on_engine_change",
                         "on_preset_change", "on_run_standalone_upscale"):
                inputs = keywords.get("inputs")
                outputs = keywords.get("outputs")
                counts[fn.id] = (
                    len(inputs.elts) if isinstance(inputs, ast.List) else None,
                    len(outputs.elts) if isinstance(outputs, ast.List) else None,
                )
        self.assertEqual(counts["on_main_generate"], (39, 5))
        self.assertEqual(counts["on_engine_change"], (1, 32))
        self.assertEqual(counts["on_preset_change"], (2, 10))
        self.assertEqual(counts["on_run_standalone_upscale"], (4, 5))


if __name__ == "__main__":
    unittest.main()
