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
| `preprocess_sec` | Generate click → validation/workflow build done |
| `download_sec` | Model download time (separate from inference) |
| `daemon_start_sec` | Backend entry → daemon ready (cold-start/restart) |
| `prepare_sec` | Engine-transition guard / memory preflight |
| `queue_wait_sec` | Prompt submit → first node executing |
| `t_stage1` | First node → sampler start (load + text encoding) |
| `t_stage2` | Sampler start → decode start (sampling) |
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

Metadata: `attention_requested`, `attention_effective`,
`attention_fallback_reason`. `attention_effective` is `"unverified"`
unless daemon log evidence shows INT8 attention dispatched — a patched
graph alone does not prove the kernel ran, and mixed dispatch is never
claimed as full INT8.

Requirements (upstream): comfy-kitchen needs PyTorch ≥ 2.7.0, CUDA
runtime ≥ 13.0 wheels, NVIDIA driver r580+; INT8 attention needs the
compiled CUDA extension on SM75+. Version mismatches are recorded in
metadata; nothing is force-upgraded.

## Benchmark kit (Colab T4)

After the normal Studio bootstrap, with model files already present
(the benchmark never downloads checkpoints):

```bash
python tools/diagnose_attention.py
python tools/t4_benchmark.py --engine moss --sizes 768,1024 --cold
python tools/t4_benchmark.py --engine qwen21 --sizes 768,1024
python tools/t4_benchmark.py --engine qwen21 --mode edit --ref ref.png
python tools/t4_benchmark.py --engine z_image --sizes 768,1024
```

Method: cold render separate (with `--cold`), one discarded warm-up per
variant, ≥3 warm renders per variant, distinct seed per render (so cache
cannot skip sampling), identical seed list for baseline vs INT8. Compares
median seconds/image, sampling time, observed VRAM/RAM peaks, and paired
images with blank/washed pixel flags for visual review (NaN, noise,
washed colors, OOM noted in `results.json`). Target ≥10% faster
end-to-end with stable quality; the target is not a reporting precondition.

## Pending

Real T4 inference and performance numbers are **PENDING** until the
benchmark runs on Colab hardware. The development VM has no GPU, so
kernel dispatch, speedup, and visual parity are unverified here.
