# Qwen 2.1 P2A edit1 T4 benchmark evidence — 2026-12-27

Raw evidence from a short Google Colab Tesla T4 rerun of PR #15 head
`467a578`, edit1 only, archived to replace evidence lost in the first
full-matrix run. The full matrix is not repeated here.

## Environment

- GPU: Tesla T4, SM75 (compute capability 7.5), 15,360 MiB
- Driver 580.82.07, CUDA 13.0, Python 3.13.18
- torch 2.14.1+cu130, ComfyUI 0.50.0 (commit `3640a9fa`),
  comfy-kitchen 0.2.45
- Attention: stock PyTorch in every render; KV policy locked to
  production cpu+int8 in both variants

## Method

Qwen 2.1 edit, 1 reference, 768×768, legacy staging (baseline) vs
content-addressed stable staging (P2A variant). Warm-up discarded,
3 warm renders per variant, paired seeds 42/43/44. Full raw records in
`results-qwen-p2a-edit1.json`; paired seed-42 outputs archived as
512×512 JPEG copies in `qwen_768_edit1_baseline_seed42.jpg.b64` and
`qwen_768_edit1_stable_seed42.jpg.b64` (base64 text, because the
available GitHub connector cannot push binary files; decode with
`base64 -d`). Original 768×768 PNGs retained with the local evidence.
1024 was not run: observed 768 VRAM headroom was too narrow.

## Results (median CLI wall-clock, warm renders)

| Variant | Median | TextEncodeQwenImage21 |
| --- | ---: | --- |
| Legacy staging | 32.467 s | executed, all seeds |
| Stable staging (P2A) | 18.454 s | cached, all seeds |

`speedup_status: valid`, `speedup_pct: 43.16`, `target_10pct_met: true`.
Sampling medians are unchanged (16.529 s vs 16.805 s); the saving is the
skipped reference re-encoding. Seed-42 baseline and stable outputs are
pixel-identical (max channel difference 0), so quality is preserved for
this pair; human visual approval of the wider matrix is still pending.

## Reported results not independently archived

The earlier full-matrix run (same head) reported, but its raw files were
lost before download, so these are reported results, not archived
evidence: edit3 90.190 → 35.750 s (60.36%), batch4 150.248 → 82.740 s
(44.93%), changed-prompt and changed-content correctness pass with no
speedup claimed, and P2B auto+default ~60% slower than production
cpu+int8 (60.239 s vs 37.678 s median), so cpu+int8 remains the choice.

## Status

P2A remains opt-in; the production default is still legacy staging
pending final review. No merge is implied by this archive.
