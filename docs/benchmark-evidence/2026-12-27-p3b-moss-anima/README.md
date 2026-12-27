# P3B MOSS/Anima switch validation — T4 evidence (2026-12-27)

Opt-in `AI_STUDIO_MOSS_VAE_LOADER=explicit_fp32` removes the Anima↔MOSS
daemon restart with exact visual parity in this run. Default stays
legacy; PR remains Draft pending review.

- Environment: Colab Tesla T4 (15360 MiB), driver 580.82.07,
  Python 3.13.18, torch 2.14.1+cu130, ComfyUI rev
  `3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed`, branch head `58523e9`
  at run time. 768 only, no 1024, no other engines.
- Setup excluded from latencies: clone 1.3 s, bootstrap (ComfyUI +
  Anima/MOSS model downloads ~18 GB) 186.8 s, ComfyUI pin + pip
  1.6 s; setup total 194.3 s. Compute units 22.01 → 21.59
  (0.42 drain incl. provisioning). Raw evidence downloaded and
  hash-verified outside the runtime before stopping; session stopped,
  verified empty.
- Method per policy (fresh benchmark backend/daemon each): Anima
  cold warm-up (seed 1000), MOSS warm-up switch (1001), then 3 paired
  switch cycles Anima (142/143/144) → MOSS (42/43/44), MOSS warm
  repeats (45/46), Anima switch (145), Anima warm repeat (146).
  Same prompt/preset/seeds both policies. Switch latency = wall time
  of `execute_workflow` for the first render after an engine change
  (prepare/restart/unload + model load + sampling + decode, i.e.
  end-to-end switch+render). Warm latency = same-engine repeat.
  Downloads/setup are not included in any latency.

## Results (median wall seconds)

| Render | Legacy | Opt-in | Improvement |
|---|---|---|---|
| Anima→MOSS switch (n=3) | 78.596 | 63.201 | 19.6% |
| MOSS→Anima switch (n=4) | 47.656 | 28.863 | 39.4% |
| MOSS warm repeat (n=2) | 12.238 | 12.921 | −5.6% (noise, n=2) |
| Anima warm repeat (n=1) | 5.221 | 5.163 | — |

The ≥10% switch target is met in both directions in this run. The
remaining switch cost is the deliberate engine-transition
unload/model reload (prepare phase: legacy ~11–15 s incl. daemon
restart vs opt-in ~0.2–0.4 s), not sampling.

- Daemon PID: legacy changed on **7/7** measured switches
  (3069→3479→4079→4434→5026→5371→5967→6312→7110 across the
  sequence); opt-in **0/7**, one PID (7493) for all 12 renders.
- Visual parity: MOSS seeds 42/43/44 and Anima seeds 142/143/144
  **pixel-identical** legacy vs opt-in (MAE 0.0, max 0). PNG SHA-256
  per render in `results.json`; paired images here as `.jpg.b64`
  (connector cannot push binaries).
- Loader evidence: every opt-in MOSS switch render configured
  `explicit_fp32` with effective load dtype `float32` (bound log
  evidence); warm repeats `unverified` (cache hit, by design).
  Legacy MOSS switch renders effective `float32` via `--fp32-vae`.
  No fallback, no OOM in either policy.
- Observed peaks (0.5 s sampling): VRAM 12.755 GiB legacy /
  12.757 GiB opt-in (MOSS), ~6.1–6.3 GiB Anima; host RAM ~10.7 GiB
  both. No meaningful resource difference.
- Limits: single T4 session, one prompt, 768, n=3–4 switches per
  direction, policy order legacy-then-opt-in (model files already on
  disk for both; downloads excluded). Warm MOSS repeat slightly
  slower under opt-in at n=2 — treated as noise, not a claim either
  way. Human visual approval is still a separate decision; pixel
  identity makes it moot for these seeds.
