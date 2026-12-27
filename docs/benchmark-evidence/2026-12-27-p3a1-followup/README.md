# P3A.1 follow-up — CPU stage evidence note

Scope approved by Rao for the CPU stage only (lab/tests/docs/evidence;
external approval in trusted context, not retroactive; global GaCP
policy unchanged). No Colab/compute units used. B FAIL preserved.
Gate C: **PENDING** — unproven until a separately approved T4 run.

Follow-up fixes in this update:

- Execution evidence per ComfyUI `execution.py` rev `3640a9fa`:
  WebSocket `executing` node ID bound to prompt/client ID, terminal
  `execution_success`, cache-negative evidence and `--cache-none`.
  `execution_success.nodes` is never invented (the real payload has
  no node list). Real-payload unit tests plus a CPU API smoke test
  against a fake ComfyUI HTTP+WebSocket server.
- A and C in isolated worker processes with actual global
  `--fp32-vae` vs `--fp16-vae` flags. Temporary lab loader node
  registered only inside the C worker; real unload → reload through
  `comfy.model_management.unload_all_models()` and the patcher
  lifecycle (same patcher object), observing input dtype, effective
  weights during decode, all parameters/buffers (fingerprints),
  pre-clamp raw output and tiling-fallback calls.
- Gate checks all fixtures and all repeats plus post-reload, not the
  first probe. Missing evidence = PENDING; mismatch, nonfinite or
  wrong dtype = FAIL. Checkpoint/latent hashes, shapes and the
  unchanged pre-registered tolerance are checked. Float metrics
  scaled by 255 are labelled not-PNG.
- GaCP handoff in the PR description follows
  `.gacp/handoff.schema.json`; identity/history/test counts remain
  unverified (empty role map), validator run with the genuinely
  available approved scope and live PR/CI facts.

Production MOSS stays FP32 with the current restart. No merge, no
P3B, no auto-merge/token/branch protection.
