# MOSS Turbo T4 benchmark evidence — 2026-12-27

Raw evidence from the first real Google Colab Tesla T4 run of the P0/P1
performance lab (PR #14). Archived as measured; no speedup is claimed.

## Environment

- GPU: Tesla T4, SM75 (compute capability 7.5)
- Driver 580.82.07, CUDA 13.0, Python 3.13.18
- torch 2.14.1+cu130, ComfyUI 0.50.0 (commit `3640a9fa`),
  comfy-kitchen 0.2.45, no version mismatches reported
- Kernel diagnosis: comfy-kitchen CUDA backend available; INT8 attention
  and INT8 linear smoke tests passed on SM75

## Method

MOSS Turbo at 768×768 and 1024×1024, baseline (stock PyTorch attention)
vs opt-in comfy-kitchen INT8 attention. Cold render recorded separately
(76.3 s), warm-up discarded, 3 warm renders per variant, paired seeds
42/43/44. Full raw records in `results-moss-t4.json`; paired 1024×1024 seed-42 outputs archived as 512×512 JPEG copies in
`moss_1024_baseline_seed42.jpg.b64` and `moss_1024_ck_seed42.jpg.b64`
(base64 text, because the available GitHub connector cannot push binary
files; decode with `base64 -d`). The original 1024×1024 PNGs are
retained with the local benchmark evidence.

## Results (median wall-clock, warm renders)

| Size | Baseline | Comfy-kitchen opt-in |
| --- | ---: | ---: |
| 768×768 | 11.768 s | 11.958 s |
| 1024×1024 | 21.714 s | 21.676 s |

Sampling medians: 768 baseline 9.909 s vs CK 10.011 s; 1024 baseline
18.748 s vs CK 18.655 s. Observed VRAM peaks: 12.755 GiB at 768,
14.317 GiB at 1024; RAM ≈9.9 GiB; GPU utilisation 100%. No OOM, NaN,
blank, or washed-out suspects; output dimensions exact.

## Interpretation

The CK variant was configured as `comfy_kitchen_int8` with no fallback,
and its images differ from baseline at the same seed, consistent with a
changed attention path. However the daemon emitted no explicit per-job
INT8 dispatch line, so `attention_state` remains **unverified** under the
benchmark validity gates: the comparison is null/pending, **no INT8
speedup is claimed, and the 10% target was not met**. The raw numbers
are essentially a tie for MOSS Turbo on T4.

A schema-parser bug was found by this run (current ComfyUI `io.Combo`
format vs the legacy combo format) and fixed on the PR branch before
these measurements were taken.

## Still pending

- Per-job INT8 dispatch evidence (upstream does not log it)
- Qwen 2.1 and Z-Image benchmarks
- Human paired visual-quality approval

Default attention remains stock PyTorch; comfy-kitchen INT8 stays
experimental and opt-in per engine.
