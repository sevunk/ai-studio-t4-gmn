# Colab T4 Diffusion

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sevunk/colab-t4-diffusion/blob/main/notebooks/AI_Studio_Colab_Launcher.ipynb)

A Gradio workspace for image generation, multi-image editing, image-to-video and upscaling, backed by headless ComfyUI. Designed for Google Colab with a Tesla T4 GPU, with on-demand model downloads and configurable memory profiles.

## Features

- Five image engines and one image-to-video engine in a single workspace.
- Image editing with up to three Qwen references; Wan 2.1 video generation from a start frame.
- Standalone and automatic tiled upscaling with four model options.
- A responsive studio with a scrollable generation feed, masonry gallery, full-resolution viewer, metadata and parameter reuse.
- Quantized model bundles, custom UNet and LoRA support, and model downloads from Hugging Face, Civitai and ModelScope.

## Quick start on Colab

1. Open the [launcher notebook](https://colab.research.google.com/github/sevunk/colab-t4-diffusion/blob/main/notebooks/AI_Studio_Colab_Launcher.ipynb) and select a T4 GPU under **Runtime > Change runtime type**.
2. Run **Cell 1: Setup & Base Models**. Select one or two engines to start. Choose **Full Bundle** for the default weights or **TE & VAE Only** if you plan to supply a compatible custom UNet.
3. Optionally run **Cell 2: Custom Models (UNet & LoRA)** to download your own weights. Keep access tokens in Colab Secrets if required.
4. Run **Cell 3: Launch Studio** and open the Gradio link printed in the notebook.

The Gradio share link is public and `ENABLE_AUTH` is already `True` by default in Cell 3, so the studio is password-protected out of the box. Keep the link, password and access tokens private.

Available GPU memory, system RAM and disk space depend on the runtime. Check free disk space before downloading additional models.

## Supported models

The table lists the default model bundles and their estimated download sizes, **not** their peak VRAM usage. Some text encoders and VAEs are shared across engines. The [model catalogue](config/catalog.py) defines the current files and download sources.

| Engine | Task | Default weights and components | Approx. download |
| :--- | :--- | :--- | ---: |
| Anima 2B Turbo v1.2 | Text-to-image | `anima-turbo-v1.2.safetensors`, `qwen_3_06b_base`, Qwen Image VAE | 5.62 GB |
| MOSS-Image-SFT 5B | Text-to-image | MOSS-Image INT8 ConvRot, nif0 Qwen3.5 9B W4A8, FLUX.2 VAE FP32, `lora_latest` (0.7) | 12.37 GB |
| Qwen-Image 2.1 Turbo 7B | Text-to-image, multi-image editing | INT8 ConvRot, Qwen3-VL 8B W4A8, RGBA VAE | 14.25 GB |
| Krea 2 Turbo 12B | Text-to-image | `Krea-2-Turbo-Q4_K_M-4.93bpw.gguf`, Qwen3-VL 4B FP8, Qwen Image VAE | 13.39 GB |
| Z-Image-Turbo 6B | Text-to-image | INT8 ConvRot, Qwen3 4B FP8, AE | 12.16 GB |
| Wan 2.1 I2V 14B 480p | Image-to-video | `wan2.1-i2v-14b-480p-Q4_K_S.gguf`, UMT5-XXL Q4_K_M, LightX2V 4-step LoRA, CLIP Vision H | 16.31 GB |

### Upscalers

The tiled Spandrel upscaler supports the following weights and output scales of 1.5×, 2× or 4×.

| Model file | Approx. download |
| :--- | ---: |
| `4x-UltraSharpV2_Lite.safetensors` | 29.6 MB |
| `4x-UltraSharp.safetensors` | 66.9 MB |
| `4x-AnimeSharp.safetensors` | 33.5 MB |
| `RealESRGAN_x4plus_anime_6B.pth` | 17.9 MB |

## Using the studio

Choose a model and preset in the settings sidebar. On a phone, use the **Settings** button in the top bar. Enter a prompt and select **Generate**. Use **Stop** to cancel the active generation in your session.

- **Qwen 2.1:** Selecting Qwen opens the Input Images panel automatically. Upload one to three references and use `<image1>`, `<image2>` or `<image3>` in the prompt. Leave the slots empty for text-only generation. The reference aspect ratio lock is enabled by default and reference resolution defaults to 992.
- **Wan 2.1:** Selecting Wan opens its required Start Frame uploader, auto-crop settings, source/target dimensions and motion tags. Choose the source frame count and output frame rate in the sidebar.
- **Upscaling:** Open **Upscaler** to select a model and scale, upload an image or use the last result. Enable **Auto upscale** in the sidebar to apply the selected upscaler during image generation.
- **History:** The generation feed displays results newest first in groups of 24. Select **Load older results** to extend the feed.
- **Gallery:** Filter by media type and engine, sort by date, and open a thumbnail to inspect the original and its metadata. Load additional items in groups of 24. You can download, delete or send an image to the upscaler. **Export ZIP** includes all active results, regardless of the current filters.
- **Reuse Parameters:** Applies available prompt, negative prompt, width, height, steps, CFG, shift and seed. Engine, model, LoRAs, sampler and scheduler are unchanged. Use `-1` to request a random seed.

### MOSS-Image

Turbo uses eight Euler steps, CFG 1, shift 5 and the `sgm_uniform` scheduler. If no DMD LoRA is selected, the latest adapter is applied automatically at strength 0.7 (legacy adapter: 1.0). Selecting one DMD adapter in a LoRA mixer slot overrides the automatic filename and strength. At strength 0, DMD is disabled and Turbo may not produce suitable results. DMD is only supported in the Turbo preset; negative prompts are inactive at CFG 1.

Balanced uses 25 steps with CFG 2.5 and `er_sde / simple`; Quality uses 50 Euler steps, CFG 3 and negative-branch skip layer 22. Turbo remains the default.

MOSS requests FP32 VAE decoding. The original `flux2-vae.safetensors` remains the default; select `flux2-vae_small.safetensors` under **Model overrides > VAE** to download the alternative on demand. The effect of switching VAE weights or schedulers on image quality has not yet been established by controlled tests.

## Memory management and downloads

Open **Advanced settings > Memory profile** to choose how ComfyUI manages memory.

| Profile | Behaviour |
| :--- | :--- |
| Auto (default) | Selects Profile 1 for image engines and Profile 2 for Wan. |
| Profile 1 | Favours retaining image model weights in VRAM for faster reuse. |
| Profile 2 | Uses ComfyUI's `--lowvram` mode and sequential memory cleanup for Wan. |

Manual profile selections remain active until you select Auto again. ComfyUI restarts when its required launch flags change, including switching between MOSS's FP32 VAE and the other engines' FP16 VAE. The service requests ComfyUI memory cleanup and uses a native C++ helper for local heap trimming and model-file cache advice; this is not a guarantee of memory release in the separate ComfyUI process. Actual memory usage depends on the model, resolution and settings.

The downloader uses `aria2c` with up to 16 connections, followed by a Hugging Face or HTTP fallback when needed. It checks for incomplete files and HTML error responses before accepting downloaded weights. Custom downloads never overwrite an existing file unless overwrite is explicitly enabled; otherwise the new file is saved as `name__2.ext`. Partial (`.part`) files are resumed only for the same source they were started from. Keep provider tokens in Colab Secrets or the token fields — URLs containing an embedded token are rejected. Local launches bind `127.0.0.1` by default; a public share link or a non-loopback host always requires authentication.

## Reproducible setup

Upstream checkouts and dependency pins are recorded in
[config/upstream_manifest.json](config/upstream_manifest.json) and
[docs/REPRODUCIBLE_SETUP.md](docs/REPRODUCIBLE_SETUP.md): ComfyUI 0.50.0 at a
benchmark-proven commit, a ComfyUI-GGUF revision proven in the S2 T4 smoke, and comfy-kitchen 0.2.45. Setup fails closed on foreign/dirty
checkouts and audits a pip dry-run report so the Colab CUDA runtime is never
silently replaced.

## Compatibility and troubleshooting

- The application targets Tesla T4 (`sm_75`). [requirements.txt](requirements.txt) does not explicitly install PyTorch, Triton or xFormers, to avoid replacing the Colab CUDA build.
- Avoid ComfyUI's `--fast fp16_accumulation` on Turing GPUs; it may cause CUDA errors with 3D VAE decoding.
- If Hugging Face downloads stall, try setting `HF_HUB_DISABLE_XET=1`.
- Download only the engines you need. Model downloads, generated outputs and temporary files all use runtime disk space.

## Opt-in experiments (P2/P3)

Production defaults stay on the legacy paths. The experiments below are
opt-in only, via environment variables (the `AI_STUDIO_` prefix is kept for
compatibility), and rollback is simply unsetting the variable before
launch. None of them is required for normal use.

| Experiment | Opt in | Default / rollback | Notes |
| :--- | :--- | :--- | :--- |
| P2A — Qwen reference stable staging | `AI_STUDIO_QWEN_REF_STAGING=stable` | Legacy staging | Content-addressed (SHA-256) reference staging so identical Qwen references can hit ComfyUI's native execution cache. See [docs/T4_PERFORMANCE_LAB.md](docs/T4_PERFORMANCE_LAB.md). |
| P2B — Qwen KV-cache config experiment | `AI_STUDIO_QWEN_CACHE_EXPERIMENT=cpu_int8` or `auto_default` | Production `cpu`+`int8` with references, `auto`+`default` for text-to-image | Benchmarking only; never changes staging. See [docs/T4_PERFORMANCE_LAB.md](docs/T4_PERFORMANCE_LAB.md). |
| P3B — MOSS explicit FP32 VAE loader | `AI_STUDIO_MOSS_VAE_LOADER=explicit_fp32` | Legacy `--fp32-vae` daemon flag | Avoids the Anima ↔ MOSS daemon restart for the VAE flag alone; falls back to legacy before submit if unsupported. See [docs/P3B_MOSS_FP32_VAE.md](docs/P3B_MOSS_FP32_VAE.md). |

Related opt-in: per-engine INT8 attention via
`AI_STUDIO_ATTENTION_MOSS` / `AI_STUDIO_ATTENTION_QWEN21` /
`AI_STUDIO_ATTENTION_Z_IMAGE` set to `comfy-kitchen` (stock PyTorch
attention remains the default), documented in
[docs/T4_PERFORMANCE_LAB.md](docs/T4_PERFORMANCE_LAB.md).

## Validation

The following results were reported for the workspace redesign at commit [`0a3e7ac`](https://github.com/sevunk/colab-t4-diffusion/commit/0a3e7ac9661d5862c051cc380f21d1b1acc4ae6d), integrated in [PR #7](https://github.com/sevunk/colab-t4-diffusion/pull/7).

| Environment | Reported result |
| :--- | :--- |
| Cloud, Python 3.12.14 / Gradio 6.34.0 / Chromium | 82 tests and 72 subtests passed, including browser tests at three screen sizes |
| Colab T4 | 80 tests and 69 subtests passed; two browser tests skipped because Chromium was unavailable |

The MOSS-Image updates in [PR #9](https://github.com/sevunk/colab-t4-diffusion/pull/9), commit [`c69e857`](https://github.com/sevunk/colab-t4-diffusion/commit/c69e8576fc20511fd18f8b049a7235c4394b2a7d), report 94 tests and 102 subtests passed in the cloud environment, including Chromium. CPU daemon startup verified that switching between MOSS and other engines applies the requested VAE precision flags; this does not establish GPU decode precision or visual quality on every render.

Native Tesla T4 smoke (S2, 2026-12-29): all six engines — Anima, MOSS, Krea 2, Qwen-Image 2.1, Z-Image and Wan 2.1 — plus the standalone upscaler passed production-bootstrap smoke renders (768×768 Turbo images; Wan 640×368, 17 frames at 16 FPS), including the opt-in P2A and P3B paths on their own tests (both remain opt-in, defaults unchanged). This verifies the tested presets/resolutions only, not every preset or resolution. Evidence: [docs/benchmark-evidence/2026-12-29-s2-smoke/](docs/benchmark-evidence/2026-12-29-s2-smoke/README.md).

The tests cover UI interactions, model workflow construction, history management, backend queueing and cancellation with simulated inference. Controlled VAE/scheduler A/B comparisons and every preset/resolution combination have not been independently verified across all supported engines. Gradio 4 and 5 compatibility has not been tested for the redesign.

See [tests/](tests/) for the regression and opt-in browser suites.

## Credits and sources

This studio is a workspace and launcher built around models and software created by others. The models below are **not** created by this project, and each remains under its own license. Several engines carry non-commercial terms or a revenue threshold, so check the official license before any commercial use. Quantized or repackaged weight files downloaded by the catalogue (for example the Comfy-Org, byteshape, city96, nif0 and lodestones files) are community conversions/repacks, not official releases by the model creators.

| Model | Creator | Official source | License |
| :--- | :--- | :--- | :--- |
| Krea 2 Turbo | Krea AI | [github.com/krea-ai/krea-2](https://github.com/krea-ai/krea-2) | Krea 2 Community License — free commercial use only below US$1M annual revenue; above that an enterprise license is required |
| MOSS-Image-SFT | OpenMOSS Team | [huggingface.co/OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | Apache-2.0 (its FLUX.2 VAE is by Black Forest Labs; text encoder by Qwen) |
| Anima | CircleStone Labs with Comfy Org | [huggingface.co/circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) | CircleStone Non-Commercial License plus NVIDIA Open Model License — weights non-commercial; paid hosting needs a separate license |
| Qwen-Image 2.1 Turbo | Alibaba Qwen | [huggingface.co/Qwen](https://huggingface.co/Qwen) | Qwen Research License — research and evaluation use only, not merely "non-commercial" (unlike the older Apache-2.0 Qwen-Image) |
| Z-Image-Turbo | Tongyi-MAI, Alibaba | [huggingface.co/Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Apache-2.0 |
| Wan 2.1 I2V | Wan-AI, Alibaba | [github.com/Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) | Apache-2.0 (LightX2V step-distill LoRA also Apache-2.0) |

### Upscaler weights

| Weights | Creator | License |
| :--- | :--- | :--- |
| UltraSharp, UltraSharpV2, AnimeSharp | [Kim2091](https://huggingface.co/Kim2091) | CC BY-NC-SA 4.0 — non-commercial, attribution required, share-alike |
| RealESRGAN anime | Xintao Wang et al., [github.com/xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause |

### Software

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) by Comfy Org (GPL-3.0) — the headless inference backend this studio drives; it is not part of this project's code.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) by city96 (Apache-2.0) — GGUF loader custom node cloned at setup time.
- [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) by Comfy Org (Apache-2.0) — optional fused INT8 kernels, used only with the INT8 attention opt-in.
- [tela](https://github.com/sfumato-ai/tela) by ScrapeGraphAI Inc. (d/b/a Sfumato AI) — Business Source License 1.1 (BSL 1.1), not open source; production use only under its Additional Use Grant conditions. This repo only builds `tela-cli` for Tesla T4 (`sm_75`) and ships the upstream `LICENSE` in that artifact.
- [Gradio](https://github.com/gradio-app/gradio) (Apache-2.0) — the workspace UI framework.
- [Spandrel](https://github.com/chaiNNer-org/spandrel) (MIT) — tiled upscaler model loading.

### Quantized and LoRA sources

Specific files downloaded by [config/catalog.py](config/catalog.py), as
community conversions/repacks under the model licenses above:
[byteshape/Krea-2-Turbo-GGUF](https://huggingface.co/byteshape/Krea-2-Turbo-GGUF),
[Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2),
[Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image),
[nif0/MOSS-Image-SFT-ComfyUI](https://huggingface.co/nif0/MOSS-Image-SFT-ComfyUI),
[lodestones MOSS 8-step DMD LoRA](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd),
[Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1),
[Comfy-Org/Z-Image-Turbo](https://huggingface.co/Comfy-Org/Z-Image-Turbo),
[city96 Wan 2.1 GGUF](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf),
[city96 UMT5-XXL GGUF](https://huggingface.co/city96/umt5-xxl-encoder-gguf),
[Comfy-Org/Wan_2.1_ComfyUI_repackaged](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), and the
[LightX2V Wan 2.1 step-distill LoRA](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v) (Apache-2.0).

## License

This project's own original code and documentation are MIT-licensed; see
[LICENSE](LICENSE). That license does not cover third-party software, model
weights, LoRAs, or quantized/repackaged files — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their creators, sources,
and licenses.
