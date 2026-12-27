# -*- coding: utf-8 -*-
"""Opt-in Colab T4 benchmark: baseline PyTorch vs Comfy Kitchen INT8 attention.

Uses the real engine graph builders + HeadlessComfyManager backend. It never
downloads checkpoints: if required model files are missing it lists them and
exits. Run on Colab Free with a Tesla T4 after the normal Studio bootstrap.

Examples:
    python tools/t4_benchmark.py --engine moss --sizes 768,1024
    python tools/t4_benchmark.py --engine qwen21 --mode edit --ref ref.png
    python tools/t4_benchmark.py --engine z_image --seeds 42,43,44,45

Method: optional cold render (daemon restart, reported separately), one
warm-up render per variant (discarded), then >=3 warm renders per variant.
Each render uses a distinct seed so ComfyUI caching cannot skip sampling,
and the seed list is identical between baseline and INT8 for pairing.
Outputs paired images + results.json with medians; visual defects
(blank/washed/noise) are flagged from pixel statistics for human review.
A >=10% end-to-end gain is the target, never a precondition for reporting.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.catalog import ENGINE_CATALOG, MODELS_DIR, check_file_installed  # noqa: E402
from core import perf  # noqa: E402
from core.backend import HeadlessComfyManager  # noqa: E402
from engines import ENGINE_CLASSES  # noqa: E402

PRIORITY = ("moss", "qwen21", "z_image")


def missing_models(engine_id: str):
    return [spec for spec in ENGINE_CATALOG[engine_id]["files"]
            if not check_file_installed(spec, MODELS_DIR)[0]]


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
    if engine.engine_id == "qwen21" and args.mode == "edit":
        if not args.ref:
            raise SystemExit("--mode edit requires --ref <image>")
        params["ref_img1"] = args.ref
    return params


def pixel_flags(image_bytes: bytes) -> dict:
    """Blank/washed heuristics; NaN cannot survive PNG encoding."""
    try:
        import io

        from PIL import Image, ImageStat

        with Image.open(io.BytesIO(image_bytes)) as im:
            stat = ImageStat.Stat(im.convert("RGB"))
        mean = sum(stat.mean) / 3
        std = sum(stat.stddev) / 3
        return {"mean": round(mean, 2), "std": round(std, 2),
                "blank_suspect": std < 2.0, "washed_suspect": mean > 235 and std < 25}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_variant(backend, engine, size, seeds, variant, args, out_dir: Path):
    attention = perf.ATTENTION_COMFY_KITCHEN if variant == "ck" else perf.ATTENTION_PYTORCH
    rows = []
    # Warm-up (discarded) then measured renders, distinct seed each.
    for index, seed in enumerate([seeds[0] - 1] + list(seeds)):
        workflow = engine.build_workflow(build_params(engine, size, seed, args))
        started = time.monotonic()
        outputs, timings = backend.execute_workflow(
            engine_id=engine.engine_id, workflow=workflow, attention=attention)
        wall = round(time.monotonic() - started, 3)
        if index == 0:
            print(f"[{variant} {size}px] warm-up seed={seed} {wall}s (discarded)")
            continue
        name = f"{engine.engine_id}_{size}_{variant}_seed{seed}.png"
        (out_dir / name).write_bytes(outputs[0])
        row = {"seed": seed, "image": name, "wall_sec": wall,
               "pixel_flags": pixel_flags(outputs[0]), **timings}
        rows.append(row)
        print(f"[{variant} {size}px] seed={seed} wall={wall}s "
              f"sampling={timings.get('t_stage2')} effective={timings.get('attention_effective')}")
    return rows


def median(rows, key):
    values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(statistics.median(values), 3) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=PRIORITY, default="moss")
    parser.add_argument("--mode", choices=("t2i", "edit"), default="t2i",
                        help="qwen21 edit mode needs --ref")
    parser.add_argument("--ref", default=None)
    parser.add_argument("--sizes", default="768,1024")
    parser.add_argument("--seeds", default="42,43,44",
                        help=">=3 distinct seeds, same list for both variants")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--prompt", default="a red cat sitting by a window, studio light")
    parser.add_argument("--cold", action="store_true",
                        help="restart daemon and record one cold render separately")
    parser.add_argument("--out", default="benchmark_results")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise SystemExit("Need >=3 distinct seeds.")
    missing = missing_models(args.engine)
    if missing:
        print("Missing model files (benchmark never downloads checkpoints):")
        for spec in missing:
            print(f"  {spec.rel_path}")
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = HeadlessComfyManager()
    engine = ENGINE_CLASSES[args.engine]()
    results = {"engine": args.engine, "mode": args.mode, "seeds": seeds, "sizes": {}}

    if args.cold:
        backend.restart(engine_id=args.engine)
        workflow = engine.build_workflow(build_params(engine, 768, seeds[0], args))
        started = time.monotonic()
        _, timings = backend.execute_workflow(engine_id=args.engine, workflow=workflow)
        results["cold_render"] = {"wall_sec": round(time.monotonic() - started, 3), **timings}
        print(f"[cold] {results['cold_render']['wall_sec']}s")

    for size in [int(s) for s in args.sizes.split(",") if s.strip()]:
        entry = {}
        for variant in ("baseline", "ck"):
            rows = run_variant(backend, engine, size, seeds, variant, args, out_dir)
            entry[variant] = {
                "renders": rows,
                "median_wall_sec": median(rows, "wall_sec"),
                "median_sampling_sec": median(rows, "t_stage2"),
                "median_total_sec": median(rows, "total_elapsed_sec"),
            }
        base, ck = entry["baseline"]["median_wall_sec"], entry["ck"]["median_wall_sec"]
        entry["speedup_pct"] = round(100 * (base - ck) / base, 2) if base and ck else None
        entry["target_10pct_met"] = bool(entry["speedup_pct"] and entry["speedup_pct"] >= 10)
        results["sizes"][str(size)] = entry
        print(f"[{size}px] baseline median={base}s ck median={ck}s "
              f"speedup={entry['speedup_pct']}% target10={entry['target_10pct_met']}")

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'results.json'} (paired images alongside for visual review)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
