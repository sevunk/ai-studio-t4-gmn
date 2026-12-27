# P3A VAE precision parity — T4 evidence (2026-12-27)

Gate: **FAIL** (pre-registered criteria, not loosened).

- Environment: Colab Tesla T4 SM75, driver 580.82.07, Python 3.13.18,
  torch 2.14.1+cu130, ComfyUI rev
  `3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed`, branch head `4b3098c`
  plus the LoadLatent staging fix in this PR update.
- Checkpoint: `flux2-vae.safetensors` only (336,211,292 bytes,
  SHA-256 `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3`;
  header 251 tensors, 250×F32 + 1×I64). No UNet/text encoder/LoRA,
  no VAE Small.
- Method: 768×768, three deterministic synthetic fixtures encoded once
  in A (`--fp32-vae`), identical `.latent` files (SHA verified) decoded
  in A and B (`--fp16-vae` + `VAEComputeDtype(fp32)`), 3 paired decodes
  per variant/fixture, in-process float/dtype probe. 1024 not run: the
  gate already failed at 768.
- A-vs-A PNG repeatability: pixel-identical (MAE 0, max 0) on all three
  fixtures. Tolerance therefore the pre-registered floors
  (MAE 1.0, max 4.0 in 0–255 units).
- A-vs-B PNG: MAE 0.0070 / 0.0096 / 0.0301, max abs 1.0,
  PSNR 69.7 / 68.3 / 63.3 dB — inside tolerance. Float probe
  (gradient fixture): MAE 3.6e-05, max 1.6e-04, PSNR 86.9 dB,
  no NaN/Inf in either variant.
- Why FAIL despite tiny pixel error: B's effective weights do not
  match A. Under `--fp16-vae` the loader stored all 248 parameters and
  the `bn.running_mean`/`bn.running_var` buffers as float16;
  `VAEComputeDtype(fp32)` set configured/compute dtype to fp32 and the
  decode output was fp32, but upcasting cannot restore the precision
  rounded away at load. Pre-registered PASS required effective-weight
  equality, so the gate fails and P3B must not proceed on this route.
  Options: research an explicit-dtype loader, or keep the current
  restart behavior. Production remains legacy.
- Observed peaks (sampling interval, not allocator peaks): VRAM
  2.485 GiB (A cold) / 2.298 GiB (B cold), RAM ~2.7 GiB. No OOM.
- Compute units: 22.83 before and 22.83 after at check time; session
  stopped and verified empty. Raw evidence downloaded and verified
  outside the runtime before stopping.
- Files: `results.json` (full raw lab output), paired decode images as
  `.jpg.b64` (GitHub connector cannot push binaries; PNG SHA-256s are
  in `results.json`).
- Identity/test-count claims in the GaCP handoff remain unverified;
  this evidence does not claim them.
