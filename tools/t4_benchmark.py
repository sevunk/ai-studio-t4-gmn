# -*- coding: utf-8 -*-
"""Opt-in Colab T4 benchmark: baseline PyTorch vs Comfy Kitchen INT8 attention.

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


def build_params(engine, size: int, seed: int, args) -> dict:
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
    if engine.engine_id == "qwen21":
        # Controlled-resolution benchmark: lock_ref_size off for the
        # benchmark only (Studio default unchanged), output size verified.
        params["lock_ref_size"] = False
        if args.mode == "edit":
            refs = validate_refs(args.ref, args.mode)
            for index, ref in enumerate(refs, start=1):
                params[f"ref_img{index}"] = ref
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


def run_variant(backend, engine, size, seeds, variant, args, out_dir: Path,
                on_render=None):
    attention = perf.ATTENTION_COMFY_KITCHEN if variant == "ck" else perf.ATTENTION_PYTORCH
    rows = []
    # Warm-up (discarded) then measured renders, distinct seed each.
    for index, seed in enumerate([warmup_seed(seeds)] + list(seeds)):
        started = time.monotonic()  # CLI wall: build -> output saved
        try:
            workflow = engine.build_workflow(build_params(engine, size, seed, args))
            outputs, timings = backend.execute_workflow(
                engine_id=engine.engine_id, workflow=workflow, attention=attention)
            width, height = output_dimensions(outputs[0])
            name = f"{engine.engine_id}_{size}_{variant}_seed{seed}.png"
            if index > 0:
                (out_dir / name).write_bytes(outputs[0])
        except Exception as exc:  # noqa: BLE001 - record, persist, stop; no retry
            rows.append({
                "seed": seed, "warmup": index == 0, "status": "failed",
                "cli_wall_sec": round(time.monotonic() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "t_stage2": None, "output_dimensions_ok": False,
                "attention_requested": attention,
                "attention_effective": "unverified",
                "attention_state": "unverified",
                "attention_fallback_reason": None,
            })
            if on_render is not None:
                on_render(variant, rows)
            raise BenchmarkRenderError(
                f"{variant} {size}px seed={seed} failed: {exc}") from exc
        dimensions_ok = (width, height) == (size, size)
        if index == 0:
            wall = round(time.monotonic() - started, 3)
            print(f"[{variant} {size}px] warm-up seed={seed} {wall}s (discarded)")
            if on_render is not None:
                on_render(variant, rows)
            continue
        wall = round(time.monotonic() - started, 3)
        row = {"seed": seed, "warmup": False, "status": "completed",
               "image": name, "cli_wall_sec": wall,
               "output_width": width, "output_height": height,
               "output_dimensions_ok": dimensions_ok,
               "pixel_flags": pixel_flags(outputs[0]), **timings}
        rows.append(row)
        if on_render is not None:
            on_render(variant, rows)
        print(f"[{variant} {size}px] seed={seed} cli_wall={wall}s "
              f"sampling={timings.get('t_stage2')} "
              f"state={timings.get('attention_state')} "
              f"effective={timings.get('attention_effective')}")
    return rows

def median(rows, key):
    values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(statistics.median(values), 3) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=PRIORITY, default="moss")
    parser.add_argument("--mode", choices=("t2i", "edit"), default="t2i",
                        help="qwen21 edit mode needs --ref")
    parser.add_argument("--ref", action="append", default=[],
                        help="reference image (repeat up to 3x for qwen21 edit)")
    parser.add_argument("--sizes", default="768,1024")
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

        for size in [int(s) for s in args.sizes.split(",") if s.strip()]:
            entry = {variant: {"renders": []} for variant in ("baseline", "ck")}
            entry.update(perf.benchmark_comparison([], []))
            results["sizes"][str(size)] = entry
            write_results_atomic(out_dir, results)

            def persist(variant, rows, _entry=entry):
                _entry[variant] = {
                    "renders": list(rows),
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
