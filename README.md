# AI Studio T4 (`ai-studio-t4-gmn`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sevunk/ai-studio-t4-gmn/blob/main/notebooks/AI_Studio_Colab_Launcher.ipynb)

**Unified Multi-Engine AI Studio (T4 Edition)** — antarmuka web Gradio 2-tab bergaya Fooocus yang membungkus **Headless ComfyUI**, dirancang khusus untuk **Google Colab Tesla T4** (`15 GiB VRAM`, `~12.7 GiB System RAM`, `~70 GiB Disk`).

## Fitur Utama

- **8 Engine Generasi + 4 Spandrel Tiled Upscaler** dalam satu UI dengan deteksi & unduh model *on-demand*.
- **WanGP + Native C++ Memory Guard (`core/memory_manager.py` & `core/studio_native_mem.cpp`):**
  - Otomatis mengompilasi `libstudio_mem.so` (`mallopt`, `malloc_trim(0)`, dan `POSIX_FADV_DONTNEED` untuk evict VFS page cache file bobot tak aktif).
  - **Profile 1 (`profile_1_speed`)**: VRAM-resident untuk 7 engine gambar.
  - **Profile 2 (`profile_2_lowram`)**: Otomatis me-restart daemon ComfyUI dengan `--lowvram` saat berpindah ke **Wan 2.1 I2V 14B**, dan otomatis kembali ke `profile_1_speed` saat berpindah balik ke engine gambar.
- **Smart Phase-Aware Backend (`core/backend.py`):** In-memory cache `/object_info`, *phase-aware WebSocket*, dan **Auto-Heal Daemon**.
- **Fast Thumbnail Gallery (`core/gallery.py`):** Cache thumbnail `*.thumb.jpg` (~20 KB) + `default_concurrency_limit=8` agar galeri tetap responsif saat GPU merender.
- **Universal Downloader (`core/downloader.py`):** `aria2c` 16-koneksi + fallback `huggingface_hub` (`hf_xet>=1.2.0`), dukungan Hugging Face, Civitai, ModelScope, serta **Anti-HTML Guard**.

## Daftar 8 Engine & Bobot Default

| # | Engine | Fungsi | Bobot Utama | Estimasi Ukuran |
| :- | :--- | :--- | :--- | :---: |
| 1 | **Anima 2B Turbo v1.2** | Image T2I (Anime/Ilustrasi) | `anima-turbo-v1.2.safetensors` + `qwen_3_06b_base` + `qwen_image_vae` *(shared)* | ~5.62 GB |
| 2 | **MOSS-Image-SFT 5B** *(Native ComfyUI)* | Image T2I (Editorial/Realisme) | `Comfy-Org/MOSS-Image` INT8 ConvRot + `nif0` Qwen3.5 9B W4A8 (`5.06 GiB`) + `flux2-vae` FP32 + `lora_latest` (0.7) | ~12.37 GB |
| 3 | **Qwen-Image 2.1 Turbo 7B** | T2I & 3-Ref Multi-Image Edit | `qwen_image_2.1_turbo_int8_convrot` + `qwen3vl_8b_w4a8` + RGBA VAE (`QwenImage21Cache` CPU+INT8 saat edit) | ~14.25 GB |
| 4 | **Krea 2 Turbo 12B** | Image T2I (Fotografi/Editorial) | `Krea-2-Turbo-Q4_K_M-4.93bpw.gguf` + `qwen3vl_4b_fp8_scaled` + `qwen_image_vae` *(shared)* | ~13.39 GB |
| 5 | **Chroma1-HD 8.9B** | Image T2I (De-Distilled FLUX) | `Chroma1-HD-Q5_K_M.gguf` + `Chroma1-Flash_r12` 8-Step LoRA + `t5xxl_fp8` *(shared)* + `ae.safetensors` *(shared)* | ~12.32 GB |
| 6 | **Z-Image-Turbo 6B** | Image T2I (Fotorealisme & Teks Dwibahasa) | `z_image_turbo_int8_convrot` + `qwen_3_4b_fp8_mixed` + `ae.safetensors` *(shared)* | ~12.16 GB |
| 7 | **Flux-Fusion V2 12B** | Image T2I (4-Step FLUX Merge) | `FluxFusionV2-Q4_K_M.gguf` + `t5xxl_fp8` *(shared)* + `clip_l` + `ae.safetensors` *(shared)* | ~12.66 GB |
| 8 | **Wan 2.1 I2V 14B 480P** | Video Image-to-Video (16→32 FPS) | `wan2.1-i2v-14b-480p-Q4_K_S.gguf` + `umt5-xxl-Q4_K_M` + LightX2V 4-Step LoRA + `clip_vision_h` | ~16.31 GB |

**Spandrel Tiled Upscalers (`<350 MB VRAM`):** `4x-UltraSharpV2_Lite.safetensors` (29.6 MB, RealPLKSR), `4x-UltraSharp.safetensors` (66.9 MB), `4x-AnimeSharp.safetensors` (33.5 MB), `RealESRGAN_x4plus_anime_6B.pth` (17.9 MB).

## Cara Pakai di Google Colab (Tesla T4)

1. Klik tombol **Open In Colab** di atas (pastikan **Runtime → Change runtime type → T4 GPU**).
2. Jalankan **Sel 1 (`Setup Sistem & Pilih Model Awal`)** — pilih 1–2 engine awal agar ruang disk Colab (~70 GiB) tetap lega.
3. *(Opsional)* Jalankan **Sel 2** untuk mengunduh Custom LoRA atau UNet dari Hugging Face, Civitai, atau ModelScope.
4. Jalankan **Sel 3 (`Launch Fooocus-Style Multi-Engine Studio`)** lalu buka tautan publik `https://xxxx.gradio.live`.

## Catatan Kompatibilitas Tesla T4 (`sm_75`)

- `requirements.txt` sengaja tidak memasang `torch`/`triton`/`xformers` agar tidak menimpa build CUDA bawaan Google Colab.
- Jangan menambahkan flag `--fast fp16_accumulation` pada ComfyUI di GPU Turing (`sm_75`) karena dapat memicu error `CUDA 719` pada VAE 3D.
- Jika unduhan Hugging Face melambat/stagnan di Colab, set environment variable `HF_HUB_DISABLE_XET=1`.
