# Third-party notices

Colab T4 Diffusion is a workspace and launcher. Its own original code is
MIT-licensed (see [LICENSE](LICENSE)). Everything below was created by
others, is **not** covered by that MIT license, and remains under its own
license. Several items carry non-commercial, research-only, or
revenue-threshold terms — read the official license before any commercial
use. Quantized or repackaged weight files are community conversions/repacks,
not official releases by the model creators, unless the source says so.

## Models

| Model | Creator | Official source | License |
| :--- | :--- | :--- | :--- |
| Krea 2 Turbo | Krea AI | <https://github.com/krea-ai/krea-2> | Krea 2 Community License — free commercial use only below US$1M annual revenue; above that an enterprise license is required |
| MOSS-Image-SFT | OpenMOSS Team | <https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT> | Apache-2.0 (its FLUX.2 VAE is by Black Forest Labs; text encoder by Qwen) |
| Anima | CircleStone Labs with Comfy Org | <https://huggingface.co/circlestone-labs/Anima> | CircleStone Non-Commercial License plus NVIDIA Open Model License — weights non-commercial; paid hosting needs a separate license |
| Qwen-Image 2.1 Turbo | Alibaba Qwen | <https://huggingface.co/Qwen> | Qwen Research License — research and evaluation use only, not merely "non-commercial" (unlike the older Apache-2.0 Qwen-Image) |
| Z-Image-Turbo | Tongyi-MAI, Alibaba | <https://huggingface.co/Tongyi-MAI/Z-Image-Turbo> | Apache-2.0 |
| Wan 2.1 I2V | Wan-AI, Alibaba | <https://github.com/Wan-Video/Wan2.1> | Apache-2.0 |

## Quantized, repackaged, and LoRA files actually downloaded

These are the specific sources in [config/catalog.py](config/catalog.py).
They are conversions/repacks by the named accounts; the underlying model
licenses above still apply.

- Krea 2 Turbo GGUF (byteshape): <https://huggingface.co/byteshape/Krea-2-Turbo-GGUF>
  (`Krea-2-Turbo-Q4_K_M-4.93bpw.gguf`); text encoder and VAE repack
  (Comfy-Org): <https://huggingface.co/Comfy-Org/Krea-2>
- MOSS-Image INT8 ConvRot and FLUX.2 VAE repack (Comfy-Org):
  <https://huggingface.co/Comfy-Org/MOSS-Image>; Qwen3.5 9B W4A8 text
  encoder (nif0): <https://huggingface.co/nif0/MOSS-Image-SFT-ComfyUI>;
  8-step DMD LoRA `lora_latest` (lodestones):
  <https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd>
- Qwen-Image 2.1 INT8 ConvRot, Qwen3-VL 8B W4A8, RGBA VAE repack
  (Comfy-Org): <https://huggingface.co/Comfy-Org/Qwen-Image-2.1>
- Z-Image-Turbo INT8 ConvRot, Qwen3 4B FP8, AE repack (Comfy-Org):
  <https://huggingface.co/Comfy-Org/Z-Image-Turbo>
- Anima Turbo v1.2, Qwen3 0.6B base, Qwen Image VAE (CircleStone Labs):
  <https://huggingface.co/circlestone-labs/Anima>
- Wan 2.1 I2V 14B 480p GGUF and UMT5-XXL GGUF (city96):
  <https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf>,
  <https://huggingface.co/city96/umt5-xxl-encoder-gguf>; CLIP Vision H and
  Wan VAE repack (Comfy-Org):
  <https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged>;
  LightX2V 4-step step-distill LoRA (Apache-2.0):
  <https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v>

## Upscaler weights

| Weights | Creator | Source | License |
| :--- | :--- | :--- | :--- |
| UltraSharp, UltraSharpV2, AnimeSharp | Kim2091 | <https://huggingface.co/Kim2091/UltraSharp>, <https://huggingface.co/Kim2091/UltraSharpV2>, <https://huggingface.co/Kim2091/AnimeSharp> | CC BY-NC-SA 4.0 — non-commercial, attribution required, share-alike |
| RealESRGAN anime | Xintao Wang et al. | <https://github.com/xinntao/Real-ESRGAN> (downloaded file mirrored at <https://huggingface.co/amd/realesrgan-x4plus-anime-6b>) | BSD-3-Clause |

## Software

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) by Comfy Org (GPL-3.0) —
  the headless inference backend this studio drives; cloned at setup time,
  not part of this project's code.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) by city96
  (Apache-2.0) — GGUF loader custom node cloned at setup time (with a small
  local `krea2` architecture patch applied by `bootstrap.py`).
- [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) by Comfy Org
  (Apache-2.0) — optional fused INT8 kernels, installed from PyPI; only used
  when an engine's INT8 attention opt-in is enabled.
- [tela](https://github.com/sfumato-ai/tela) by ScrapeGraphAI Inc.
  (d/b/a Sfumato AI) — **Business Source License 1.1 (BSL 1.1)**, not an
  open-source license. Production use is granted only under the conditions
  in its Additional Use Grant (including a Total Finances threshold below
  US$1,000,000 and exclusions for hosting on behalf of larger third
  parties); other use needs a commercial license from the licensor. This
  repository only builds `tela-cli` for Tesla T4 (`sm_75`) via
  `.github/workflows/build-tela-sm75.yml` and ships the upstream `LICENSE`
  in that build artifact.
- [Gradio](https://github.com/gradio-app/gradio) (Apache-2.0) — workspace UI.
- [Spandrel](https://github.com/chaiNNer-org/spandrel) (MIT) — tiled
  upscaler model loading.

Other Python dependencies in [requirements.txt](requirements.txt) remain
under their respective upstream licenses.
