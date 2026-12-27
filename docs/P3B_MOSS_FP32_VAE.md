# P3B — MOSS per-workflow FP32 VAE (opt-in)

Status: implemented, CPU/CI validated, **T4-validated 2026-12-27**
(evidence `docs/benchmark-evidence/2026-12-27-p3b-moss-anima/`).
Production default is unchanged (legacy); opt-in only.

## Why

P3A.1 candidate C proved exact FP32 VAE parity on a Tesla T4 under a
global `--fp16-vae` daemon when the VAE is loaded through
`comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32)`
(9/9 repeats exact, 251 parameters/buffers identical, real
unload/reload; evidence in
`docs/benchmark-evidence/2026-12-27-p3a1-vae-c/`). Candidate B
(FP16 load + FP32 compute) FAILED and remains forbidden.

Legacy behaviour swaps the daemon flag to `--fp32-vae` for MOSS, so
Anima ↔ MOSS restarts the daemon for the VAE flag alone. P3B removes
that restart when opted in; profile differences (`--lowvram`) still
restart, and engine-transition unload/RAM guard/cancel are unchanged.

## Opt-in and rollback

```bash
AI_STUDIO_MOSS_VAE_LOADER=explicit_fp32   # opt in
unset AI_STUDIO_MOSS_VAE_LOADER           # rollback to legacy
```

Any other value falls back to legacy with a recorded reason.

## How it works

- Studio-owned node `AIStudioMossFP32VAELoader`
  (`studio_nodes/ai_studio_moss_vae/`), installed by bootstrap (and
  before a cold MOSS start) into
  `ComfyUI/custom_nodes/ai_studio_moss_vae` only. A pre-existing
  same-name directory without the Studio ownership marker, or any
  symlink, is refused — upstream and third-party nodes are never
  modified. No new cache is created.
- The node mirrors the stock VAELoader file path
  (`folder_paths.get_full_path_or_raise`,
  `comfy.utils.load_torch_file(..., return_metadata=True)`, metadata
  intact) and differs only in `dtype=torch.float32`. It validates
  FP32 parameters/buffers at load and registers a Studio-owned reload factory
  (`patcher.cached_patcher_init`, upstream signature
  `(vae_path, metadata, device, disable_dynamic=False)`) that rebuilds
  `VAE(sd=sd, device=device, dtype=torch.float32, metadata=metadata)`
  and revalidates FP32 state; dtype is never forwarded positionally
  to a native factory (whose third positional is `device`), so
  offload/reload cannot fall back to global FP16.
- Backend policy (`core/moss_vae.py` + `core/backend.py`): live
  `/object_info/AIStudioMossFP32VAELoader` capability is validated
  **before submit** and before the FP32 global-flag guard is
  released. Only MOSS node 3 (`VAELoader` → Studio loader) changes in
  the submitted workflow; VAEDecode node 10, sampler, LoRA, presets,
  VAE override filename and upscale are untouched. The 19 default
  workflow graphs are unchanged.
- Missing/unsupported node, schema mismatch, install failure, or an
  unpatchable graph falls back to legacy `--fp32-vae` **before
  submit** (managed daemon restarts; an unmanaged daemon is never
  killed, never uses the opt-in node, and keeps the mandatory legacy
  guard). Schema and `vae_name` are rechecked fresh after any
  prepare restart. Installer staging is a unique `tempfile.mkdtemp`
  directory cleaned up only by its own invocation; marker symlinks
  and foreign directories are refused and user folders never deleted.
  A submitted prompt is never retried.
- Metadata separates requested / configured / effective load dtype /
  configured compute dtype / effective compute dtype / fallback
  reason. The loader log proves load dtype only; compute is
  configured FP32 but effective compute stays `unverified` without
  decode-operation evidence. Effective load FP32 is claimed only
  with bound runtime evidence: node 3 executed in that prompt plus
  the Studio loader log line for the exact `vae_name`. A cache
  hit stays `unverified`; generic VAE log lines from other VAEs are
  not read as MOSS proof; a bound non-FP32 line rejects the job.

## T4 validation (2026-12-27)

MOSS Turbo + Anima 768, paired seeds, legacy vs opt-in, 3 switch
cycles per policy: daemon restarts on 7/7 measured legacy switches
vs 0/7 opt-in (one PID); median switch+render latency Anima→MOSS
78.596 → 63.201 s (19.6%) and MOSS→Anima 47.656 → 28.863 s (39.4%),
meeting the ≥10% switch target in this run; warm repeats unchanged
within noise; paired MOSS/Anima images pixel-identical; no
fallback/OOM; VRAM peaks equal. Remaining switch cost is the
deliberate unload/model reload. Full method, limits and raw results
in the evidence README above. Default remains legacy pending review.

CI note: the workflow compileall list covers core/engines/tools/ui; the Studio node package is exercised by `tests/test_p3b_moss_vae.py` against fake ComfyUI modules.
