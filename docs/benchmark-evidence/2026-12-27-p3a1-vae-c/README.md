# P3A.1 candidate C — T4 evidence (2026-12-27)

Gate C: **PASS** (pre-registered criteria, not loosened). Gate B remains
**FAIL** as recorded in the P3A evidence; this run reproduces it.

- Environment: Colab Tesla T4 SM75, driver 580.82.07, Python 3.13.18,
  torch 2.14.1+cu130, ComfyUI rev
  `3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed`, branch head `c72c905`
  plus the `_tensor_sha256` fix in this PR update (see below).
- Checkpoint: `flux2-vae.safetensors` only (336,211,292 bytes,
  SHA-256 `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3`).
  No UNet/text encoder/LoRA, no VAE Small, 768 only, no 1024.
- Method: same three deterministic fixtures, identical `.latent` files,
  A daemon `--fp32-vae` vs B `--fp16-vae` + `VAEComputeDtype(fp32)`
  (3 paired decodes each, `--cache-none`, bound WebSocket execution
  evidence), plus isolated probe workers A (global FP32) and C
  (global FP16 + explicit `comfy.sd.VAE(..., dtype=torch.float32)`
  lab loader).
- Global flags proven parsed, not self-reported: args parsing enabled
  in both workers; A parsed fp32_vae=True/fp16_vae=False,
  `vae_dtype()` float32; C parsed fp32_vae=False/fp16_vae=True,
  `vae_dtype()` float16. Reload factory registered in C worker.
- A-vs-C: **exact** — MAE 0.0 / max 0.0 (float post-clamp scaled 255)
  on all three fixtures, all 3 repeats, and post-reload; pre-clamp
  raw compared, NaN/Inf zero everywhere. Tolerance was the
  pre-registered floor MAE 1.0 / max 4.0 (A-vs-A pixel-identical).
- State: all 251 parameters/buffers match A exactly (dtype, shape,
  value SHA-256) at load, during decode, during post-reload decode
  and after reload, per fixture. Input/first-param/output dtype
  float32 in every C repeat and post-reload. Tiling calls 0.
- Real unload→reload per fixture: patcher in `loaded_models()`
  before, absent after `unload_all_models()` (devices cuda:0→cpu,
  loaded size 336,185,492→0), present again after post-reload decode
  (cpu→cuda:0, same patcher id, size restored).
- B reproduced FAIL: effective weights differ (248 params + bn buffers
  float16 under global FP16; compute upcast cannot restore them),
  PNG MAE within tolerance but weight equality required.
- Lab bug found and fixed during this run: `_tensor_sha256` used
  `bytes(cpu.untyped_storage())`, which iterates byte-by-byte in
  Python; hashing the 336 MB state repeatedly hung the first probe
  worker >25 minutes (kernel restarted, partial daemon evidence kept,
  run repeated). Fix prefers `cpu.numpy().tobytes()` with the storage
  path as exotic fallback; regression test added. The successful run
  above used the fixed code.
- Compute units: 22.75 before, 22.01 after (0.74 drain, mostly the
  hung first attempt); raw evidence downloaded and verified outside
  the runtime before stopping; session stopped, verified empty.
- Files: `results.json` (full raw lab output incl. gate + gate_c),
  paired A/B decode images as `.jpg.b64` (connector cannot push
  binaries; PNG SHA-256s in `results.json`). C has no daemon PNG —
  it is probe-only by design; its float arrays are summarized in
  `results.json` metrics.
- Synthetic PASS only: end-to-end MOSS visual validation and any
  production change remain P3B, not started. Production stays legacy
  FP32 + restart.
