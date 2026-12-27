# -*- coding: utf-8 -*-
"""Opt-in Colab T4 benchmark: P1 INT8 attention and P2 Qwen reference cache.

Uses the real engine graph builders + HeadlessComfyManager backend. It never
downloads checkpoints: if required model files are missing it lists them and
exits. Run on Colab Free with a Tesla T4 after the normal Studio bootstrap,
with the Studio UI/daemon STOPPED: the benchmark refuses to run while a
Studio daemon is active, and manages its own isolated daemon (own port, log
and PID file) so it can never stop or reuse the Studio instance.

Examples:
    python tools/t4_benchmark.py --engine moss --sizes 768,1024
    python tools/t4_benchmark.py --engine qwen21 --mode edit --ref ref.png
    python tools/t4_benchmark.py --engine z_image --seeds 42,43,44,45
    # P2A staging (legacy vs stable), 768 first; P2B cache config is a
    # separate experiment and is never combined with P2A in one variant:
    python tools/t4_benchmark.py --engine qwen21 --experiment p2a --mode edit --ref ref.png
    python tools/t4_benchmark.py --engine qwen21 --experiment p2b --mode edit --ref ref.png

P2 cases (--cases): t2i_control, edit1_same_ref, edit3_same_ref (needs
3x --ref), changed_prompt, changed_content_same_path, batch4_same_ref.
Same daemon and warm-up conditions per variant; warm-up discarded; >=3
warm paired seeds; attention/model/LoRA/ref_resolution/lock_ref_size/CFG/
steps/sampler/scheduler preserved and recorded per row. Rows carry staging
time/bytes/reuse, execution_cached node IDs and TextEncodeQwenImage21
execution evidence, t_stage1/2/3, CLI latency, observed RAM/VRAM peaks and
output dimension/quality flags. Staging file reuse is never treated as
execution-cache proof. 1024 runs only after 768 with observed VRAM peak
leaving headroom; otherwise it is recorded as skipped, not attempted.

Method: optional cold render (own-daemon restart inside the timer, reported
separately), one warm-up render per variant (discarded, seed valid and
distinct from measurement seeds), then >=3 warm renders per variant. Each
render uses a distinct seed so ComfyUI caching cannot skip sampling, and the
seed list is identical between baseline and INT8 for pairing.

Timing is CLI wall-clock from workflow build to output image saved on disk;
it is not UI click-to-result time. The INT8 comparison is validity-gated:
fallback/mixed/unverified dispatch, a failed render, unobserved sampling, or
wrong output dimensions keep the raw latencies but force speedup and the
10% target to null/pending. Visual quality approval is a separate human
decision recorded as null until a person reviews the paired images.
results.json is written atomically after every render; an error/OOM is
recorded as a failed render, the comparison stays pending, the benchmark
stops without auto-retry, and the partial report is preserved.
"""

import argparse
import copy
import hashlib
import io
import json
import os
import socket
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.catalog import BASE_DIR, ENGINE_CATALOG, MODELS_DIR, check_file_installed  # noqa: E402
from core import perf  # noqa: E402
from core.backend import HeadlessComfyManager  # noqa: E402
from engines import ENGINE_CLASSES  # noqa: E402

PRIORITY = ("moss", "qwen21", "z_image")
STUDIO_PORT = 8188

# P2 experiments. P2A varies only reference staging; P2B varies only the
# QwenImage21Cache device/dtype pair with staging pinned legacy in both
# variants, so the two effects can never be combined in one variant.
P2_VARIANTS = {
    "p2a": {
        "baseline": {"qwen_ref_staging": "legacy", "qwen_cache_experiment": None},
        "variant": {"qwen_ref_staging": "stable", "qwen_cache_experiment": None},
    },
    "p2b": {
        "baseline": {"qwen_ref_staging": "legacy", "qwen_cache_experiment": "cpu_int8"},
        "variant": {"qwen_ref_staging": "legacy", "qwen_cache_experiment": "auto_default"},
    },
}
P2_CASES = ("t2i_control", "edit1_same_ref", "edit3_same_ref",
            "changed_prompt", "changed_content_same_path", "batch4_same_ref")
# 1024 only when the observed 768 VRAM peak leaves real headroom on a T4.
P2_1024_MAX_768_VRAM_GIB = 14.0


class BenchmarkRenderError(RuntimeError):
    """A render failed; its record is already persisted, stop the benchmark."""


def write_results_atomic(out_dir: Path, results: dict) -> Path:
    """Atomically replace results.json so partial evidence survives a stop."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "results.json"
    tmp = out_dir / ".results.json.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return target


def missing_models(engine_id: str):
    return [spec for spec in ENGINE_CATALOG[engine_id]["files"]
            if not check_file_installed(spec, MODELS_DIR)[0]]


def warmup_seed(seeds) -> int:
    """Valid (>=0) seed that cannot collide with measurement seeds."""
    candidate = max(seeds) + 1
    while candidate in seeds:
        candidate += 1
    return candidate


def validate_refs(refs, mode: str):
    """All references validated before any execute; edit never becomes T2I."""
    refs = [r for r in (refs or []) if r]
    if mode == "edit" and not refs:
        raise SystemExit("--mode edit requires at least one --ref <image>")
    if len(refs) > 3:
        raise SystemExit("At most 3 reference images are supported.")
    for ref in refs:
        path = Path(ref)
        if not path.is_file():
            raise SystemExit(f"Reference image not found: {ref}")
        try:
            from PIL import Image

            with Image.open(path) as im:
                im.verify()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"Reference image unreadable: {ref} ({exc})")
    return refs


def build_params(engine, size: int, seed: int, args, variant_config=None,
                 case=None, prompt=None, refs=None) -> dict:
    dp = engine.default_params
    preset_name = args.preset or dp.get("default_preset")
    params = {k: v for k, v in dp.items()
              if k not in ("presets", "aspect_ratios", "placeholder",
                           "default_aspect", "default_preset")}
    params.update(dp["presets"].get(preset_name, {}))
    params.update(prompt=args.prompt, seed=seed, width=size, height=size,
                  preset_mode=preset_name, lora_slots=[], auto_upscale=False,
                  assume_turbo_lora=engine.engine_id == "moss",
                  has_lazycache=bool(params.get("use_lazycache")),
                  has_qwen_cache=engine.engine_id == "qwen21")
    if prompt is not None:
        params["prompt"] = prompt
    if engine.engine_id == "qwen21":
        # Controlled-resolution benchmark: lock_ref_size off for the
        # benchmark only (Studio default unchanged), output size verified.
        params["lock_ref_size"] = False
        effective_refs = refs
        if effective_refs is None and args.mode == "edit":
            effective_refs = validate_refs(args.ref, args.mode)
        for index, ref in enumerate(effective_refs or [], start=1):
            params[f"ref_img{index}"] = ref
        if variant_config is not None:
            params["qwen_ref_staging"] = variant_config["qwen_ref_staging"]
            # P2A passes explicit None: lock the production KV policy,
            # never inherit AI_STUDIO_QWEN_CACHE_EXPERIMENT from the env.
            # P2B pins cpu_int8/auto_default with legacy staging.
            params["qwen_cache_experiment"] = variant_config["qwen_cache_experiment"]
            # Isolated stable-staging scope per experiment/variant/case so
            # priming one variant can never prime the other.
            experiment = getattr(args, "experiment", "p2")
            params["ref_staging_session"] = (f"bench-{experiment}-{case}-"
                                             f"{variant_config.get('_label', 'variant')}")
    return params


def pixel_flags(image_bytes: bytes) -> dict:
    """Blank/washed heuristics; NaN cannot survive PNG encoding."""
    try:
        from PIL import Image, ImageStat

        with Image.open(io.BytesIO(image_bytes)) as im:
            stat = ImageStat.Stat(im.convert("RGB"))
        mean = sum(stat.mean) / 3
        std = sum(stat.stddev) / 3
        return {"mean": round(mean, 2), "std": round(std, 2),
                "blank_suspect": std < 2.0, "washed_suspect": mean > 235 and std < 25}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def output_dimensions(image_bytes: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as im:
        return im.size  # (width, height)


# --------------------------------------------------------------------------
# Isolated benchmark daemon (never the Studio instance)
# --------------------------------------------------------------------------

def studio_daemon_active() -> bool:
    """True if a Studio ComfyUI answers on the default port or its PID lives."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{STUDIO_PORT}/system_stats", timeout=2.0) as resp:
            if resp.status == 200:
                return True
    except Exception:
        pass
    pid_file = BASE_DIR / "comfyui_headless.pid"
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        import os

        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return port if port != STUDIO_PORT else _free_port()


def create_benchmark_backend(out_dir: Path) -> HeadlessComfyManager:
    """Own daemon: isolated port/log/PID, fail closed if Studio is active."""
    if studio_daemon_active():
        raise SystemExit(
            "A Studio ComfyUI daemon appears active (port 8188 or shared PID "
            "file). Stop the Studio first; the benchmark never stops or "
            "reuses the Studio daemon.")
    backend = HeadlessComfyManager(port=_free_port())
    backend.log_file = out_dir / "benchmark_comfyui.log"
    backend.pid_file = out_dir / "benchmark_comfyui.pid"
    backend._benchmark_owned = True
    return backend


def cleanup_benchmark_backend(backend) -> None:
    """Terminate only the benchmark's own Popen handle; never a PID file."""
    process = getattr(backend, "process", None)
    if process is None:
        return
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except Exception:
                process.kill()
                process.wait(timeout=8)
    except Exception:
        pass
    finally:
        backend.process = None


def restart_benchmark_daemon(backend, engine_id: str) -> None:
    cleanup_benchmark_backend(backend)
    backend.active_engine_id = None
    backend.memory_manager.active_engine_id = None
    backend.start(engine_id=engine_id)


def _params_snapshot(params: dict) -> dict:
    keys = ("steps", "cfg", "shift", "sampler", "scheduler", "width", "height",
            "ref_resolution", "lock_ref_size", "lora_slots", "preset_mode",
            "unet_name", "clip_name", "vae_name", "qwen_ref_staging",
            "qwen_cache_experiment")
    return {k: copy.deepcopy(params.get(k)) for k in keys if k in params}


def _ref_content_hashes(params: dict):
    """SHA-256 of each reference source file, in slot order (or None)."""
    hashes = []
    for index in (1, 2, 3):
        ref = params.get(f"ref_img{index}")
        if ref is None:
            continue
        if not isinstance(ref, (str, Path)) or not Path(ref).is_file():
            return None
        hashes.append(hashlib.sha256(Path(ref).read_bytes()).hexdigest())
    return hashes


def _actual_qwen_cache_config(workflow: dict, params: dict) -> dict:
    """Cache config read from the submitted graph node, not engine claims."""
    for node in (workflow or {}).values():
        if isinstance(node, dict) and node.get("class_type") == "QwenImage21Cache":
            inputs = node.get("inputs") or {}
            return {"experiment": params.get("qwen_cache_experiment"),
                    "device": inputs.get("device"), "dtype": inputs.get("dtype"),
                    "node_present": True}
    return {"experiment": params.get("qwen_cache_experiment"),
            "device": None, "dtype": None, "node_present": False}


def _render_once(backend, engine, size, seed, variant, args, out_dir,
                 variant_config, case, refs, prompt, save_name):
    """One build+execute; returns (row_fragment, output_bytes)."""
    started = time.monotonic()  # CLI wall: build (incl. staging) -> saved
    if variant_config is None:
        params = build_params(engine, size, seed, args)
        attention = (perf.ATTENTION_COMFY_KITCHEN if variant == "ck"
                     else perf.ATTENTION_PYTORCH)
    else:
        params = build_params(engine, size, seed, args,
                              variant_config=variant_config, case=case,
                              prompt=prompt, refs=refs)
        attention = perf.ATTENTION_PYTORCH  # P2 never varies attention
    ref_hashes = _ref_content_hashes(params)
    workflow = engine.build_workflow(params)
    outputs, timings = backend.execute_workflow(
        engine_id=engine.engine_id, workflow=workflow, attention=attention)
    # Job finished: its staged refs are known-inactive for eviction. On
    # failure this is never reached, so they stay protected as unknown.
    release = getattr(engine, "release_ref_staging", None)
    if callable(release):
        release()
    width, height = output_dimensions(outputs[0])
    if save_name:
        (out_dir / save_name).write_bytes(outputs[0])
    evidence = timings.get("execution_evidence") or perf.execution_evidence(
        workflow, timings.get("execution_cached_nodes"),
        timings.get("executed_node_ids"))
    fragment = {
        "seed": seed,
        "cli_wall_sec": round(time.monotonic() - started, 3),
        "output_width": width, "output_height": height,
        "output_dimensions_ok": (width, height) == (size, size),
        "pixel_flags": pixel_flags(outputs[0]),
        "params": _params_snapshot(params),
        "prompt": params.get("prompt"),
        "ref_content_sha256": ref_hashes,
        "ref_staging": copy.deepcopy(getattr(engine, "last_ref_staging", None)),
        "qwen_cache_experiment": params.get("qwen_cache_experiment"),
        "qwen_cache_config": _actual_qwen_cache_config(workflow, params),
        "execution_evidence": evidence,
        **timings,
    }
    # timings may carry its own execution_evidence; keep the computed one.
    fragment["execution_evidence"] = evidence
    return fragment, outputs[0]


def run_variant(backend, engine, size, seeds, variant, args, out_dir: Path,
                on_render=None, variant_config=None, case="edit1_same_ref",
                refs=None, prompt_for_seed=None, batch=1,
                schema_validated=None, before_render=None):
    rows = []
    warmup_items = []
    # Warm-up (discarded for latency, kept for peaks/correctness) then
    # measured renders, distinct seed each.
    for index, seed in enumerate([warmup_seed(seeds)] + list(seeds)):
        started = time.monotonic()
        try:
            fragments = []
            for item in range(batch):
                # Strided so batch items never reuse a sampler seed from
                # another measured row (that could cache sampling itself).
                item_seed = seed + item * 1000 if batch > 1 else seed
                if before_render is not None:
                    before_render(item_seed, index == 0)
                prompt = prompt_for_seed(item_seed) if prompt_for_seed else None
                name = None
                if index > 0:
                    suffix = f"_item{item}" if batch > 1 else ""
                    label = variant if variant_config is None else f"{case}_{variant}"
                    name = f"{engine.engine_id}_{size}_{label}_seed{seed}{suffix}.png"
                fragment, _ = _render_once(
                    backend, engine, size, item_seed, variant, args, out_dir,
                    variant_config, case, refs, prompt, name)
                fragments.append(fragment)
        except Exception as exc:  # noqa: BLE001 - record, persist, stop; no retry
            rows.append({
                "seed": seed, "warmup": index == 0, "status": "failed",
                "variant": variant, "case": case,
                "cli_wall_sec": round(time.monotonic() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "t_stage2": None, "output_dimensions_ok": False,
                "attention_requested": (
                    perf.ATTENTION_COMFY_KITCHEN if variant == "ck"
                    else perf.ATTENTION_PYTORCH),
                "attention_effective": "unverified",
                "attention_state": "unverified",
                "attention_fallback_reason": None,
                "ref_staging": copy.deepcopy(
                    getattr(engine, "last_ref_staging", None)),
                "qwen_cache_experiment": (
                    variant_config["qwen_cache_experiment"]
                    if variant_config else None),
                "qwen_cache_schema_validated": schema_validated,
                "items": fragments,
                "resources": perf.aggregate_observed_peaks(
                    [f.get("resources") for f in fragments]),
            })
            if on_render is not None:
                on_render(variant, rows, warmup_items)
            raise BenchmarkRenderError(
                f"{variant} {size}px seed={seed} failed: {exc}") from exc
        if index == 0:
            warmup_items = fragments
            wall = round(time.monotonic() - started, 3)
            print(f"[{variant} {size}px] warm-up seed={seed} {wall}s (discarded)")
            if on_render is not None:
                on_render(variant, rows, warmup_items)
            continue
        wall = round(time.monotonic() - started, 3)
        if batch == 1:
            row = {"warmup": False, "status": "completed",
                   "variant": variant, "case": case,
                   "image": f"{engine.engine_id}_{size}_"
                            f"{variant if variant_config is None else case + '_' + variant}"
                            f"_seed{seed}.png",
                   **fragments[0]}
            row["cli_wall_sec"] = wall
        else:
            # Batch row: strict totals across EVERY item. An unobserved
            # stage/staging value in any item makes the aggregate null,
            # never a partial sum; peaks are the max across items; the
            # validity gate re-validates each item, not this summary.
            # Sampler seeds differ per item so sampling is never cached.
            staging_refs = [r for f in fragments
                            for r in ((f.get("ref_staging") or {}).get("refs") or [])]
            modes = {(f.get("ref_staging") or {}).get("mode") for f in fragments}
            encode_states = {(f.get("execution_evidence") or {}).get(
                "text_encode_state") for f in fragments}
            attention_states = {f.get("attention_effective") for f in fragments}
            bytes_total = perf.sum_measured_complete(
                [r.get("bytes_copied") for r in staging_refs])
            staging_total = perf.sum_measured_complete(
                [r.get("staging_sec") for r in staging_refs])
            row = {
                "seed": seed, "seeds": [f["seed"] for f in fragments],
                "warmup": False, "status": "completed",
                "variant": variant, "case": case, "batch": batch,
                "cli_wall_sec": wall,
                "cli_wall_per_image_sec": round(wall / batch, 3),
                "t_stage1": perf.sum_measured_complete(
                    [f.get("t_stage1") for f in fragments]),
                "t_stage2": perf.sum_measured_complete(
                    [f.get("t_stage2") for f in fragments]),
                "t_stage3": perf.sum_measured_complete(
                    [f.get("t_stage3") for f in fragments]),
                "total_elapsed_sec": perf.sum_measured_complete(
                    [f.get("total_elapsed_sec") for f in fragments]),
                "output_width": fragments[0]["output_width"],
                "output_height": fragments[0]["output_height"],
                "output_dimensions_ok": all(
                    f["output_dimensions_ok"] is True for f in fragments),
                "pixel_flags": {
                    "blank_suspect": any(
                        (f.get("pixel_flags") or {}).get("blank_suspect")
                        for f in fragments),
                    "washed_suspect": any(
                        (f.get("pixel_flags") or {}).get("washed_suspect")
                        for f in fragments),
                },
                "params": fragments[0]["params"],
                "prompt": fragments[0].get("prompt"),
                "ref_content_sha256": fragments[0].get("ref_content_sha256"),
                "ref_staging": {
                    "mode": modes.pop() if len(modes) == 1 else None,
                    "refs": staging_refs,
                    "reuse_count": sum(1 for r in staging_refs
                                       if r.get("reused") is True),
                    "miss_count": sum(1 for r in staging_refs
                                      if r.get("reused") is False),
                    "bytes_copied": (int(bytes_total)
                                     if bytes_total is not None else None),
                    "staging_sec": (round(staging_total, 6)
                                    if staging_total is not None else None),
                },
                "qwen_cache_experiment": fragments[0].get("qwen_cache_experiment"),
                "qwen_cache_config": fragments[0].get("qwen_cache_config"),
                "execution_evidence": {
                    "text_encode_state": (encode_states.pop()
                                          if len(encode_states) == 1 else "mixed"),
                },
                "items": fragments,
                "attention_effective": (attention_states.pop()
                                        if len(attention_states) == 1 else "mixed"),
                "attention_state": fragments[0].get("attention_state"),
                "attention_fallback_reason": next(
                    (f.get("attention_fallback_reason") for f in fragments
                     if f.get("attention_fallback_reason")), None),
                "resources": perf.aggregate_observed_peaks(
                    [f.get("resources") for f in fragments]),
            }
        row["qwen_cache_schema_validated"] = schema_validated
        rows.append(row)
        if on_render is not None:
            on_render(variant, rows, warmup_items)
        print(f"[{variant} {size}px] seed={seed} cli_wall={wall}s "
              f"sampling={row.get('t_stage2')} "
              f"state={row.get('attention_state')} "
              f"effective={row.get('attention_effective')} "
              f"encode={(row.get('execution_evidence') or {}).get('text_encode_state')}")
    return rows


def median(rows, key):
    values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(statistics.median(values), 3) if values else None



def _case_setup(case, args, out_dir: Path):
    """Return (refs, prompt_for_seed, batch, before_render) or skip reason."""
    refs = validate_refs(args.ref, "edit") if args.ref else []
    if case == "t2i_control":
        return [], None, 1, None
    if not refs:
        return None, f"case {case} needs at least one --ref"
    if case == "edit1_same_ref":
        return refs[:1], None, 1, None
    if case == "edit3_same_ref":
        if len(refs) < 3:
            return None, "edit3_same_ref needs 3x --ref"
        return refs[:3], None, 1, None
    if case == "changed_prompt":
        return refs[:1], lambda seed: f"{args.prompt} (variant {seed})", 1, None
    if case == "batch4_same_ref":
        return refs[:1], None, 4, None
    if case == "changed_content_same_path":
        # Own work copy only; the user's reference file is never mutated.
        # BMP keeps byte size identical while content changes; mtime is
        # reset too, so only content hashing can tell the renders apart.
        from PIL import Image

        work = out_dir / "changed_content_ref.bmp"
        with Image.open(refs[0]) as im:
            base = im.convert("RGB")
        fixed_mtime = 1700000000

        def mutate(seed, warmup):
            image = base.copy()
            px = image.load()
            value = (seed * 37) % 256
            for x in range(min(16, image.width)):
                for y in range(min(16, image.height)):
                    px[x, y] = (value, (value * 3) % 256, (value * 7) % 256)
            image.save(work, format="BMP")
            os.utime(work, (fixed_mtime, fixed_mtime))

        mutate(0, True)
        return [str(work)], None, 1, mutate
    return None, f"unknown case {case}"


def _observed_vram_peak_gib(results: dict):
    """Max observed VRAM across every item incl. warm-up, or None.

    None (fail closed for the 1024 gate) when nothing was observed or
    any render/item/warm-up lacks a VRAM observation: the max of the
    rest would only be a lower bound, not a safety proof.
    """
    peak = None
    entries = 0
    for entry in results.get("sizes", {}).values():
        for case_entry in (entry.get("cases") or {}).values():
            for variant in ("baseline", "variant"):
                data = case_entry.get(variant) or {}
                fragments = list(data.get("warmup_items") or [])
                for row in data.get("renders", []):
                    fragments.extend(row.get("items") or [row])
                for fragment in fragments:
                    entries += 1
                    value = ((fragment.get("resources") or {}).get("observed_peak")
                             or {}).get("vram_used_gib")
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        return None
                    peak = value if peak is None else max(peak, value)
    return peak if entries else None


def run_p2_experiment(backend, engine, args, seeds, sizes, out_dir, results):
    """P2A or P2B matrix; partial results persisted after every render."""
    experiment = args.experiment
    kind = "p2a_staging" if experiment == "p2a" else "p2b_cache_config"
    cases = [c.strip() for c in (args.cases or ",".join(P2_CASES)).split(",") if c.strip()]
    unknown = [c for c in cases if c not in P2_CASES]
    if unknown:
        raise SystemExit(f"Unknown --cases {unknown}; choose from {list(P2_CASES)}")
    schema_validated = None
    if experiment == "p2b":
        # Validate the live QwenImage21Cache schema before any render;
        # an unsupported pair must fail explicitly, never run mislabeled.
        if hasattr(backend, "start"):
            backend.start(engine_id=args.engine)
        schema = backend.qwen_cache_schema() if hasattr(
            backend, "qwen_cache_schema") else {}
        results["qwen_cache_schema"] = schema
        write_results_atomic(out_dir, results)
        if not (schema.get("node_available") and schema.get("has_model_input")
                and all((schema.get("supports") or {}).values())):
            raise BenchmarkRenderError(
                f"QwenImage21Cache live schema does not support both P2B "
                f"configs: {schema}")
        schema_validated = True
    for size in sizes:
        if size > 768:
            peak = _observed_vram_peak_gib(results)
            if peak is None or peak > P2_1024_MAX_768_VRAM_GIB:
                results["sizes"][str(size)] = {
                    "status": "skipped",
                    "reason": (f"1024+ only after 768 with observed VRAM peak "
                               f"<= {P2_1024_MAX_768_VRAM_GIB} GiB; observed={peak}"),
                }
                write_results_atomic(out_dir, results)
                print(f"[{size}px] skipped: {results['sizes'][str(size)]['reason']}")
                continue
        entry = {"cases": {}}
        results["sizes"][str(size)] = entry
        write_results_atomic(out_dir, results)
        for case in cases:
            refs, prompt_for_seed, batch, before = _case_setup(case, args, out_dir)
            if refs is None:
                entry["cases"][case] = {"status": "skipped", "reason": prompt_for_seed}
                write_results_atomic(out_dir, results)
                print(f"[{size}px {case}] skipped: {prompt_for_seed}")
                continue
            case_entry = {v: {"renders": []} for v in ("baseline", "variant")}
            case_entry.update(perf.benchmark_comparison_p2([], [], kind, case))
            entry["cases"][case] = case_entry
            write_results_atomic(out_dir, results)

            def persist(variant, rows, warmup_items=None,
                        _entry=case_entry, _case=case):
                warmup_items = list(warmup_items or [])
                fragments = warmup_items + [
                    item for row in rows for item in (row.get("items") or [row])]
                _entry[variant] = {
                    "renders": list(rows),
                    "warmup_items": warmup_items,
                    # Peak RAM/VRAM across warm-up + every measured item.
                    "resources": perf.aggregate_observed_peaks(
                        [f.get("resources") for f in fragments]),
                    "median_cli_wall_sec": median(rows, "cli_wall_sec"),
                    "median_sampling_sec": median(rows, "t_stage2"),
                    "median_total_sec": median(rows, "total_elapsed_sec"),
                    "median_staging_sec": median(
                        [{"v": (r.get("ref_staging") or {}).get("staging_sec")}
                         for r in rows], "v"),
                }
                _entry.update(perf.benchmark_comparison_p2(
                    _entry["baseline"]["renders"],
                    _entry["variant"]["renders"], kind, _case,
                    warmup_baseline=_entry["baseline"].get("warmup_items"),
                    warmup_variant=_entry["variant"].get("warmup_items")))
                write_results_atomic(out_dir, results)

            for variant in ("baseline", "variant"):
                config = {**P2_VARIANTS[experiment][variant], "_label": variant}
                run_variant(backend, engine, size, seeds, variant, args,
                            out_dir, on_render=persist, variant_config=config,
                            case=case, refs=refs,
                            prompt_for_seed=prompt_for_seed, batch=batch,
                            schema_validated=schema_validated,
                            before_render=before)
            print(f"[{size}px {case}] baseline median="
                  f"{case_entry['median_cli_wall_sec']['baseline']}s variant median="
                  f"{case_entry['median_cli_wall_sec']['variant']}s "
                  f"speedup_status={case_entry['speedup_status']} "
                  f"speedup={case_entry['speedup_pct']} "
                  f"correctness={case_entry['correctness_status']}")
            if case_entry["invalid_reasons"]:
                print(f"[{size}px {case}] comparison pending: "
                      f"{'; '.join(case_entry['invalid_reasons'])}")
            if case_entry["correctness_reasons"]:
                print(f"[{size}px {case}] correctness "
                      f"{case_entry['correctness_status']}: "
                      f"{'; '.join(case_entry['correctness_reasons'])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=PRIORITY, default="moss")
    parser.add_argument("--mode", choices=("t2i", "edit"), default="t2i",
                        help="qwen21 edit mode needs --ref")
    parser.add_argument("--ref", action="append", default=[],
                        help="reference image (repeat up to 3x for qwen21 edit)")
    parser.add_argument("--experiment", choices=("attention", "p2a", "p2b"),
                        default="attention",
                        help="p2a: Qwen staging legacy vs stable; p2b: "
                             "QwenImage21Cache cpu+int8 vs auto+default "
                             "(separate, never combined)")
    parser.add_argument("--cases", default=None,
                        help="P2 cases, comma-separated (default: all)")
    parser.add_argument("--sizes", default=None,
                        help="default 768,1024 for attention; 768 for P2 "
                             "(1024 only after 768 memory check)")
    parser.add_argument("--seeds", default="42,43,44",
                        help=">=3 distinct seeds, same list for both variants")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--prompt", default="a red cat sitting by a window, studio light")
    parser.add_argument("--cold", action="store_true",
                        help="restart own daemon inside the timer, record cold render separately")
    parser.add_argument("--out", default="benchmark_results")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise SystemExit("Need >=3 distinct non-negative seeds.")
    if args.mode == "edit" and args.engine != "qwen21":
        raise SystemExit("--mode edit is only supported for --engine qwen21.")
    if args.experiment in ("p2a", "p2b"):
        if args.engine != "qwen21":
            raise SystemExit("--experiment p2a/p2b is Qwen 2.1 only.")
        if args.cold:
            raise SystemExit("--cold is not combined with P2 experiments; "
                             "run the attention cold render separately.")
        if not args.ref:
            raise SystemExit("P2 experiments need --ref (edit cases); "
                             "t2i_control alone does not justify a run.")
        args.mode = "edit"
    if args.sizes is None:
        args.sizes = "768" if args.experiment in ("p2a", "p2b") else "768,1024"
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    if args.experiment in ("p2a", "p2b") and any(s > 768 for s in sizes) \
            and (not sizes or sizes[0] != 768):
        raise SystemExit("P2 sizes must start at 768 before any 1024+ size.")
    validate_refs(args.ref, args.mode)  # before any daemon/execute
    missing = missing_models(args.engine)
    if missing:
        print("Missing model files (benchmark never downloads checkpoints):")
        for spec in missing:
            print(f"  {spec.rel_path}")
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = create_benchmark_backend(out_dir)  # fail closed if Studio active
    engine = ENGINE_CLASSES[args.engine]()
    results = {
        "engine": args.engine, "mode": args.mode, "seeds": seeds,
        "experiment": args.experiment,
        "warmup_seed": warmup_seed(seeds), "sizes": {},
        "status": "running", "partial": True,
        "timing_scope": "CLI wall-clock, workflow build -> output image saved; "
                        "not UI click-to-result time",
        "daemon": {"isolated": True, "port": backend.port,
                   "log": str(backend.log_file), "pid_file": str(backend.pid_file)},
    }
    # Partial report exists before the first render and is atomically
    # rewritten after every render, so an OOM/error later cannot erase
    # measurements already taken. A failure stops the benchmark: no
    # auto-retry and no further jobs on uncertain GPU state.
    write_results_atomic(out_dir, results)
    return_code = 0
    try:
        if args.cold:
            size = int(args.sizes.split(",")[0])
            started = time.monotonic()  # cold restart inside the timer
            try:
                restart_benchmark_daemon(backend, args.engine)
                workflow = engine.build_workflow(
                    build_params(engine, size, warmup_seed(seeds), args))
                outputs, timings = backend.execute_workflow(
                    engine_id=args.engine, workflow=workflow)
            except Exception as exc:  # noqa: BLE001 - record, persist, stop
                results["cold_render"] = {
                    "status": "failed",
                    "cli_wall_sec": round(time.monotonic() - started, 3),
                    "includes_daemon_restart": True,
                    "error": f"{type(exc).__name__}: {exc}", "t_stage2": None}
                write_results_atomic(out_dir, results)
                raise BenchmarkRenderError(f"cold render failed: {exc}") from exc
            name = f"{args.engine}_{size}_cold.png"
            (out_dir / name).write_bytes(outputs[0])
            results["cold_render"] = {
                "status": "completed",
                "cli_wall_sec": round(time.monotonic() - started, 3),
                "includes_daemon_restart": True, "image": name, **timings}
            write_results_atomic(out_dir, results)
            print(f"[cold] {results['cold_render']['cli_wall_sec']}s (restart included)")

        if args.experiment in ("p2a", "p2b"):
            run_p2_experiment(backend, engine, args, seeds, sizes, out_dir, results)
            results["status"] = "completed"
            results["partial"] = False
            return return_code
        for size in sizes:
            entry = {variant: {"renders": []} for variant in ("baseline", "ck")}
            entry.update(perf.benchmark_comparison([], []))
            results["sizes"][str(size)] = entry
            write_results_atomic(out_dir, results)

            def persist(variant, rows, warmup_items=None, _entry=entry):
                _entry[variant] = {
                    "renders": list(rows),
                    "warmup_items": list(warmup_items or []),
                    "median_cli_wall_sec": median(rows, "cli_wall_sec"),
                    "median_sampling_sec": median(rows, "t_stage2"),
                    "median_total_sec": median(rows, "total_elapsed_sec"),
                }
                _entry.update(perf.benchmark_comparison(
                    _entry["baseline"]["renders"], _entry["ck"]["renders"]))
                write_results_atomic(out_dir, results)

            for variant in ("baseline", "ck"):
                run_variant(backend, engine, size, seeds, variant, args,
                            out_dir, on_render=persist)
            print(f"[{size}px] baseline median={entry['median_cli_wall_sec']['baseline']}s "
                  f"ck median={entry['median_cli_wall_sec']['ck']}s "
                  f"valid={entry['comparison_valid']} speedup={entry['speedup_pct']} "
                  f"target10={entry['target_10pct_met']}")
            if entry["invalid_reasons"]:
                print(f"[{size}px] comparison pending: {'; '.join(entry['invalid_reasons'])}")
        results["status"] = "completed"
        results["partial"] = False
    except Exception as exc:  # noqa: BLE001 - partial report is the evidence
        results["status"] = "failed"
        results["partial"] = True
        results["failure"] = f"{type(exc).__name__}: {exc}"
        return_code = 1
        print(f"Benchmark stopped: {results['failure']} "
              "(partial results preserved; no auto-retry)")
    finally:
        cleanup_benchmark_backend(backend)
        write_results_atomic(out_dir, results)

    print(f"Wrote {out_dir / 'results.json'} (paired images alongside for visual review)")
    return return_code

if __name__ == "__main__":
    raise SystemExit(main())
