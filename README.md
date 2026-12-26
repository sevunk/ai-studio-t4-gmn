# AI Studio T4 (`ai-studio-t4-gmn`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sevunk/ai-studio-t4-gmn/blob/main/notebooks/AI_Studio_Colab_Launcher.ipynb)

**Unified Multi-Engine AI Studio (T4 Edition)** — an English-language Gradio workspace wrapping **Headless ComfyUI**, designed specifically for **Google Colab Tesla T4** (`15 GiB VRAM`, `~12.7 GiB System RAM`, `~70 GiB Disk`).

## Key Features

- **8 Generation Engines + 4 Spandrel Tiled Upscalers** in a single UI with *on-demand* model detection & download.
- **WanGP + Native C++ Memory Guard (`core/memory_manager.py` & `core/studio_native_mem.cpp`):**
  - Automatically compiles `libstudio_mem.so` (`mallopt`, `malloc_trim(0)`, and `POSIX_FADV_DONTNEED` to evict the VFS page cache of inactive weight files).
  - **Profile 1 (`profile_1_speed`)**: VRAM-resident for the 7 image engines.
  - **Profile 2 (`profile_2_lowram`)**: Automatically restarts the ComfyUI daemon with `--lowvram` when switching to **Wan 2.1 I2V 14B**, and automatically returns to `profile_1_speed` when switching back to an image engine.
- **Smart Phase-Aware Backend (`core/backend.py`):** In-memory `/object_info` cache, *phase-aware WebSocket*, and **Auto-Heal Daemon**.
- **Fast Thumbnail Gallery (`core/gallery.py`):** `*.thumb.jpg` thumbnail cache (~20 KB) + `default_concurrency_limit=8` so the gallery stays responsive while the GPU is rendering.
- **Universal Downloader (`core/downloader.py`):** 16-connection `aria2c` + `huggingface_hub` fallback (`hf_xet>=1.2.0`), Hugging Face, Civitai, and ModelScope support, plus an **Anti-HTML Guard**.

## The 8 Engines & Default Weights

| # | Engine | Function | Main Weights | Estimated Size |
| :- | :--- | :--- | :--- | ---: |
| 1 | **Anima 2B Turbo v1.2** | Image T2I (Anime/Illustration) | `anima-turbo-v1.2.safetensors` + `qwen_3_06b_base` + `qwen_image_vae` *(shared)* | ~5.62 GB |
| 2 | **MOSS-Image-SFT 5B** *(Native ComfyUI)* | Image T2I (Editorial/Realism) | `Comfy-Org/MOSS-Image` INT8 ConvRot + `nif0` Qwen3.5 9B W4A8 (`5.06 GiB`) + `flux2-vae` FP32 + `lora_latest` (0.7) | ~12.37 GB |
| 3 | **Qwen-Image 2.1 Turbo 7B** | T2I & 3-Ref Multi-Image Edit | `qwen_image_2.1_turbo_int8_convrot` + `qwen3vl_8b_w4a8` + RGBA VAE (`QwenImage21Cache` CPU+INT8 during editing) | ~14.25 GB |
| 4 | **Krea 2 Turbo 12B** | Image T2I (Photography/Editorial) | `Krea-2-Turbo-Q4_K_M-4.93bpw.gguf` + `qwen3vl_4b_fp8_scaled` + `qwen_image_vae` *(shared)* | ~13.39 GB |
| 5 | **Chroma1-HD 8.9B** | Image T2I (De-Distilled FLUX) | `Chroma1-HD-Q5_K_M.gguf` + `Chroma1-Flash_r12` 8-Step LoRA + `t5xxl_fp8` *(shared)* + `ae.safetensors` *(shared)* | ~12.32 GB |
| 6 | **Z-Image-Turbo 6B** | Image T2I (Photorealism & Bilingual Text) | `z_image_turbo_int8_convrot` + `qwen_3_4b_fp8_mixed` + `ae.safetensors` *(shared)* | ~12.16 GB |
| 7 | **Flux-Fusion V2 12B** | Image T2I (4-Step FLUX Merge) | `FluxFusionV2-Q4_K_M.gguf` + `t5xxl_fp8` *(shared)* + `clip_l` + `ae.safetensors` *(shared)* | ~12.66 GB |
| 8 | **Wan 2.1 I2V 14B 480P** | Video Image-to-Video (16→32 FPS) | `wan2.1-i2v-14b-480p-Q4_K_S.gguf` + `umt5-xxl-Q4_K_M` + LightX2V 4-Step LoRA + `clip_vision_h` | ~16.31 GB |

**Spandrel Tiled Upscalers (`<350 MB VRAM`):** `4x-UltraSharpV2_Lite.safetensors` (29.6 MB, RealPLKSR), `4x-UltraSharp.safetensors` (66.9 MB), `4x-AnimeSharp.safetensors` (33.5 MB), `RealESRGAN_x4plus_anime_6B.pth` (17.9 MB).

## How to Use on Google Colab (Tesla T4)

1. Click the **Open In Colab** button above (make sure **Runtime → Change runtime type → T4 GPU**).
2. Run **Cell 1 (`Setup & Base Models`)** — pick 1–2 initial engines so the Colab disk space (~70 GiB) stays roomy.
3. *(Optional)* Run **Cell 2** to download a Custom LoRA or UNet from Hugging Face, Civitai, or ModelScope.
4. Run **Cell 3 (`Launch Studio`)**, then open the public link `https://xxxx.gradio.live`.

## Studio and Gallery

In **Studio**, choose a model and preset on the left. On a phone, open **Settings** in the top bar. Expand **Advanced settings** to choose a memory profile. Auto follows the engine. A manual profile stays active until you select Auto again.

Enter your prompt, choose a batch size and select **Generate**. Use **Stop** to cancel the current batch in your session. For Qwen edits, expand **Reference images**. For Wan, upload a **Start frame**. Open **Upscaler** for standalone upscaling or to choose the inline model and scale.

The generation feed lists saved results newest first. **Gallery** filters images and videos by engine and loads 24 items at a time. Open a thumbnail for the original, metadata, downloads and confirmed deletion. **Export ZIP** includes all active results, regardless of filters.

**Reuse Parameters** applies the available prompt, negative prompt, dimensions, steps, CFG, shift and decimal seed. Choose the engine, model, LoRAs, sampler and scheduler separately. A seed of `-1` requests a random seed.

## Tesla T4 Compatibility Notes (`sm_75`)

- `requirements.txt` deliberately does not install `torch`/`triton`/`xformers` so it does not overwrite Google Colab's built-in CUDA build.
- Do not add the `--fast fp16_accumulation` flag to ComfyUI on Turing GPUs (`sm_75`), as it can trigger a `CUDA 719` error on the 3D VAE.
- If Hugging Face downloads slow down/stall on Colab, set the environment variable `HF_HUB_DISABLE_XET=1`.
