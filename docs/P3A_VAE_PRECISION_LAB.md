# P3A — MOSS VAE precision parity lab

Gate experiment for P3B. It proves (or refutes) that native
`VAEComputeDtype(fp32)` under a `--fp16-vae` daemon reproduces the
precision/quality of the current `--fp32-vae` MOSS daemon. It does not
change production: memory-manager flags, the MOSS FP32 guard, engine
graphs/presets, P0–P2, security, UI, GaCP policy and CI are untouched.
Production stays legacy until T4 validation passes and the maintainer
approves P3B.

## Variants

- **A (baseline):** daemon `--fp32-vae`, `VAELoader → VAEDecode`.
- **B:** daemon `--fp16-vae`,
  `VAELoader → VAEComputeDtype(dtype="fp32") → VAEDecode`.

Identical daemon settings otherwise (isolated port/log, own process,
Studio daemon must be stopped and is never reused or stopped). Checkpoint
is the current MOSS default `flux2-vae.safetensors`, SHA-256 recorded;
the Small VAE is never substituted and nothing is downloaded — no UNet,
text encoder or LoRA is needed.

## Why this is not obvious

Source evidence at ComfyUI rev
`3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed` (the rev used by the P1/P2 T4
benchmarks): `VAEComputeDtype.execute` clones the VAE, sets
`vae.vae_dtype`, and calls `vae.patcher.set_model_compute_dtype(...)`
(`comfy_extras/nodes_model_advanced.py`, class at L582 in that rev). That
controls compute dtype, but the loader may already have rounded
weights/buffers when the VAE was first loaded under `--fp16-vae`;
upcasting cannot restore lost precision. Whether the dynamic or
non-dynamic patcher path preserves storage dtype is an empirical
question the lab records (patcher class, weight storage dtype histogram,
normalization-buffer dtypes, effective-weight equality vs A) instead of
assuming both paths behave the same. PNG dtype, loader log lines and
node presence are never treated as proof of effective precision.

## Method

- Fixed latents, never re-sampled. Three deterministic synthetic
  fixtures (color gradient, textured checker/wave, high-contrast stress
  noise) are encoded **once** in variant A via `VAEEncode → SaveLatent`;
  the identical `.latent` files (SHA-256 verified before B) feed both
  variants through `LoadLatent`. Flux2 latent geometry: 128 channels,
  downscale 16, so 768×768 is `[1, 128, 48, 48]`.
- Synthetic decode parity is reported separately from real MOSS image
  quality. Even a synthetic PASS requires separate end-to-end visual
  validation in P3B. A real render latent may be added later without
  downloading new checkpoints.
- Live `VAEComputeDtype` schema is probed from `/object_info` (both
  legacy and current COMBO formats); unsupported schema aborts — no
  silent FP16 fallback.
- Cold decode is recorded separately from warm repeats (≥3 paired
  decodes per variant/fixture), with observed peak RAM/VRAM. 768 first;
  1024 only as a follow-up when observed 768 VRAM leaves headroom. OOM
  or decode failure is recorded with the partial report preserved; no
  auto-retry, no precision drop, no tiling claim without evidence.
- Float output before PNG quantization is observable only via the
  optional in-process probe (`--probe-inprocess`), which imports ComfyUI
  inside the benchmark process and decodes the same latent tensor both
  ways, capturing float metrics, NaN/Inf before clamp, channel stats,
  and dtype evidence. Without it those fields are unavailable, not
  invented. Paired PNGs always carry dimensions, SHA-256, MAE/RMSE/max
  absolute error, PSNR and channel statistics.
- No daemon-transition speedup is claimed by P3A; that is P3B's target
  (≥10% on engine transition, not promised).

## Pre-registered gate

Tolerance is fixed in code before any A-vs-B result exists:
`tolerance = max(A-vs-A repeatability × 4, floor)` with PNG floors
MAE 1.0 / max 4.0 (0–255 units) and float floors MAE 1/255 / max 4/255.
It is never loosened after seeing B.

- **PASS:** checkpoint and latent identity proven, schema supports
  fp32, B decode dtype observed fp32, B effective weights equal A, no
  NaN/Inf, A-vs-B metrics within tolerance.
- **FAIL:** B decode dtype is not fp32, effective weights differ
  (loader rounded before upcast), NaN/Inf present, or metrics outside
  tolerance. If B fails, do not proceed to P3B; research an explicit
  dtype loader option or keep the current restart behavior.
- **PENDING:** any required evidence missing/unobserved, or a recorded
  failure (including OOM). Missing proof never passes.

## Run (Colab T4, separate maintainer approval for compute units)

```bash
python tools/p3a_vae_precision_lab.py \
  --out-dir /content/p3a-evidence --probe-inprocess
```

Record compute-unit balance before/after, download the raw evidence
(`results.json`, paired PNGs, daemon logs) before ending the session,
stop the session and verify none remains.

## P3A.1 — explicit-loader candidate C (T4 gate PASS, B FAIL stands)

Follow-up review fixes (still CPU stage, B FAIL preserved): execution
evidence now follows `execution.py` at rev `3640a9fa` exactly —
history `execution_success` carries only `prompt_id` (no node list is
invented), per-node proof comes from WebSocket `executing` events
bound to the lab client_id and prompt_id, plus terminal success,
cache-negative evidence (bound `execution_cached` not listing
VAEDecode) and the daemon actually running `--cache-none`. A and C
probes run in separate worker processes with the real global flags.
Correction (review of `c396299`): argv alone does NOT set the global
flag at rev `3640a9fa` — `comfy/cli_args.py` parses argv only when
`comfy.options.args_parsing` is enabled (default False, otherwise
`parse_args([])` silently applies defaults in both workers). Each
worker now calls `comfy.options.enable_args_parsing(True)` before
importing any other ComfyUI module and aborts unless the parsed
`fp32_vae`/`fp16_vae` values and `model_management.vae_dtype()`
match its role; the gate likewise requires that parsed evidence
(flag string alone = PENDING, wrong parsed/global dtype = FAIL).
A and B are built with `dtype=None` so the global setting is
load-bearing; only C passes an explicit dtype. The explicit loader
is registered as a temporary lab node only inside the C worker, and
C performs a real unload → reload through
`comfy.model_management.unload_all_models()`, proven by the exact
patcher leaving and re-entering `loaded_models()` with the same
patcher id (a no-op unload is FAIL, unobserved transition PENDING),
observing input dtype, effective weights
(all-parameter/buffer fingerprints) during decode — including
during the post-reload decode — pre-clamp raw output, post-clamp
float output and tiling-fallback calls. The gate checks every
fixture and every repeat (per-repeat input/first-parameter/output
dtypes, not first repeat only) plus post-reload; float metrics
scaled by 255 are labelled `float_post_clamp_scaled_255_not_png`,
never actual PNG.

B failed on T4 as recorded above; that result stands. P3A.1 adds
candidate **C**: global `--fp16-vae` with a lab-only explicit loader
`comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32)`
(`VAE.__init__` accepts `dtype` at ComfyUI rev `3640a9fa`,
`comfy/sd.py` L752). C runs only in an isolated probe worker process under the real
global `--fp16-vae` flag (A in its own `--fp32-vae` process) — no
permanent custom node (the lab loader node is registered only inside
the C worker), no monkey-patching the global flag, production MOSS
stays FP32 with the current restart behavior. Reload is a real
unload → reload of the same patcher through ComfyUI model
management, never a bare `VAE(sd=sd)` reconstruction that would fall
back to the global FP16 setting.

Benchmark-validity fixes, pre-registered before any C measurement:

- Lab daemon must run `--cache-none`; every repeat must carry bound
  WebSocket `executing` evidence for VAEDecode, terminal
  `execution_success` for the same prompt_id, and cache-negative
  evidence. A cached decode (false cache hit) or unproven execution
  aborts the comparison — A-vs-A must truly re-decode. Unique output
  prefix per repeat; cold (first) separated from warm repeats; C
  post-reload decode recorded separately.
- All parameters **and buffers** are compared against A (names,
  shapes, dtypes, exact values) at load, during decode (forward-hook
  observation) and after reload. A buffer-only mismatch such as
  `bn.running_mean` in FP16 is a FAIL. Actual dtype evidence only;
  log lines or output dtype prove nothing.
- Every fixture is gated individually, not just the worst MAE.
  Missing fixture, incomplete metrics or missing dtype evidence is
  PENDING; NaN/Inf, MAE or max error outside the unchanged
  pre-registered tolerance (PNG floors MAE 1.0 / max 4.0) is FAIL.
- Identical checkpoint and latent files (SHA-256) for A, B and C.

T4 validation (2026-12-27, separately approved, VAE-only 768, same
three fixtures): candidate C **PASS** — A-vs-C exact (MAE 0.0/max 0.0
all fixtures/repeats/post-reload, no NaN/Inf), all 251
parameters/buffers identical to A at load/during decode/after a real
unload→reload, global FP32 vs FP16 flags proven parsed in isolated
workers. B FAIL reproduced. Evidence:
`docs/benchmark-evidence/2026-12-27-p3a1-vae-c/`. The run also found
and fixed a lab hang: `_tensor_sha256` bytewise storage iteration.
Synthetic PASS only; production change and end-to-end visual
validation remain P3B. No merge before Rao/Belki review.
