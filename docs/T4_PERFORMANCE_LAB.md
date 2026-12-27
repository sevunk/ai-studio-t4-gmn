# T4 Native Performance Lab (P0 + P1)

Target: Google Colab Free, Tesla T4 (SM75). Status: experimental, opt-in.
Stock PyTorch attention remains the default for every engine.

## P0 — Profiling & capability check

Every generation now records monotonic wall-clock stage timings in its
gallery metadata. Stages are only reported when actually observed;
unobserved stages are `null` (unavailable), never synthesized from a
percentage of the total.

| Field | Meaning |
|---|---|
| `preprocess_sec` | Generate click → validation/workflow build done (download excluded) |
| `download_sec` | Model download time (separate from inference) |
| `daemon_start_sec` | Backend entry → daemon ready (cold-start/restart) |
| `prepare_sec` | Engine-transition guard / memory preflight |
| `queue_wait_sec` | Prompt submit → first node executing |
| `t_stage1` | First node → sampler start (load + text encoding) |
| `t_stage2` | Sampler start → decode start (sampling); `null` when the decode boundary was never observed |
| `t_stage3` | Decode start → execution end (VAE decode + save nodes) |
| `inference_sec` | First node → execution end |
| `output_transfer_sec` | History fetch + output download |
| `video_encode_sec` | Wan MP4 encoding (video only) |
| `gallery_save_sec` | Gallery file + thumbnail + metadata write |
| `end_to_end_sec` | Generate click → result saved in gallery |
| `total_elapsed_sec` | Backend entry → outputs ready |

Metadata also carries `environment` (ComfyUI commit, Python, Torch,
comfy-kitchen, GPU, driver, compute capability, version mismatches) and
`resources` (observed RAM/RSS/cgroup/VRAM/GPU-util peaks from 0.5s
sampling — observed peaks, not exact CUDA allocator peaks). Telemetry
never initializes a CUDA context in the Gradio process.

### Capability diagnostic (separate process)

```bash
python tools/diagnose_attention.py
```

Imports torch/comfy_kitchen outside Gradio, prints `list_backends()`,
device + compute capability, and runs tiny INT8 attention / INT8 linear
kernel smoke tests. Package or node presence alone is not proof a kernel
runs. Nothing is installed or upgraded.

## P1 — Native INT8 attention (opt-in, experimental)

Eligible engines: MOSS, Qwen 2.1, Z-Image. Enable per engine:

```bash
export AI_STUDIO_ATTENTION_MOSS=comfy-kitchen
export AI_STUDIO_ATTENTION_QWEN21=comfy-kitchen
export AI_STUDIO_ATTENTION_Z_IMAGE=comfy-kitchen
```

Before submitting, the backend checks the live
`/object_info/ModelAttentionBackend` schema. The
`"comfy kitchen attention"` option only exists upstream when
`COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE` is truthy, so its presence is
the capability signal. If unsupported, the exact baseline graph runs and
`attention_fallback_reason` explains why. When patched, the official
`ModelAttentionBackend` node is inserted on the final MODEL path into the
sampler, preserving LoRA/DMD, ModelSampling, Qwen KV cache, SLG and
LazyCache chains. No CFG/steps/seed/scheduler/sampler/checkpoint/VAE/
preset changes, and no global `--use-ck-attention`.

Metadata separates the states: `attention_requested` (what was asked),
`attention_configured` (what the submitted graph contains),
`attention_effective` + `attention_state`
(`effective`/`fallback`/`mixed`/`unverified`), `attention_evidence`, and
`attention_fallback_reason`. A patched graph only proves configuration.
Effective INT8 requires explicit per-job dispatch lines in that job's
daemon log delta; "backend enabled" messages, fallback warnings, and mere
INT8/attention keyword occurrences are not dispatch proof. Mixed
INT8+PyTorch signals report `mixed`, never full INT8.

Requirements (upstream): comfy-kitchen needs PyTorch ≥ 2.7.0, CUDA
runtime ≥ 13.0 wheels, NVIDIA driver r580+; INT8 attention needs the
compiled CUDA extension on SM75+. Version mismatches are recorded in
metadata; nothing is force-upgraded.

## Benchmark kit (Colab T4)

After the normal Studio bootstrap, with model files already present
(the benchmark never downloads checkpoints) and the Studio UI/daemon
**stopped**. The benchmark fails closed while a Studio daemon is active
and manages its own isolated daemon (own port, log, PID file); it never
stops or reuses the Studio instance, and cleanup terminates only its own
process handle, in a `finally` block, never via a shared PID file.

```bash
python tools/diagnose_attention.py
python tools/t4_benchmark.py --engine moss --sizes 768,1024 --cold
python tools/t4_benchmark.py --engine qwen21 --sizes 768,1024
python tools/t4_benchmark.py --engine qwen21 --mode edit --ref ref.png
python tools/t4_benchmark.py --engine z_image --sizes 768,1024
```

Method: cold render separate (with `--cold`, daemon restart inside the
timer), one discarded warm-up per variant (valid seed distinct from the
measurement seeds), ≥3 warm renders per variant, distinct seed per render
(so cache cannot skip sampling), identical seed list for baseline vs
INT8. Qwen edit references (up to 3 `--ref`) are all validated before any
execute — edit mode never falls through to T2I — and the benchmark
disables `lock_ref_size` for itself only, verifying actual output
dimensions against the requested size.

Timing is CLI wall-clock from workflow build to output image saved, not
UI click-to-result time. Resource sampling coverage (PIDs, interval,
sample count) is recorded per render; sampling runs in its own thread and
never blocks the caller.

Validity gate: if the CK variant fell back, dispatched mixed, stayed
unverified, failed, produced wrong dimensions, or sampling was not
observed (`t_stage2` null) in either variant, raw latencies and reasons
are kept but `speedup_pct` and `target_10pct_met` are `null` (pending) —
a faster PyTorch fallback never counts as an INT8 speedup.
`visual_quality_approved` stays `null` until a human reviews the paired
images; it is separate from the latency target and never inferred from
pixel flags. Target ≥10% faster CLI wall-clock with stable quality; the
target is not a reporting precondition.

`results.json` is written atomically after every render. If a render
errors or OOMs, the failure is recorded as a failed render, the comparison
stays pending (`speedup_pct`/`target_10pct_met` null), the benchmark stops
with no auto-retry and no further jobs on uncertain GPU state, the daemon
is cleaned up, and the partial report — including any completed baseline
measurements — is preserved.

## Pending

Real T4 inference and performance numbers are **PENDING** until the
benchmark runs on Colab hardware. The development VM has no GPU, so
kernel dispatch, speedup, and visual parity are unverified here.
