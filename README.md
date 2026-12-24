# AI Studio T4 (`ai-studio-t4-gmn`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sevunk/ai-studio-t4-gmn/blob/main/notebooks/AI_Studio_Colab_Launcher.ipynb)

**Unified Multi-Engine AI Studio (T4 Edition)** — antarmuka web Gradio bergaya Fooocus yang membungkus **Headless ComfyUI**, dirancang khusus untuk **Google Colab Tesla T4** (`15 GiB VRAM`, `~12.7 GiB System RAM`, `~70 GiB Disk`).

## Fitur Utama

- **6 Engine Generasi + 4 Spandrel Tiled Upscaler** dalam satu UI dengan deteksi & unduh model *on-demand*.
- **WanGP-Style Memory Manager (`core/memory_manager.py`):**
  - **Profile 1 (`profile_1_speed`)**: VRAM-resident untuk 5 engine gambar.
  - **Profile 2 (`profile_2_lowram`)**: Otomatis me-restart daemon ComfyUI dengan `--lowvram` + *sequential stage flush* saat berpindah ke **Wan 2.1 I2V 14B**, dan otomatis kembali ke Profile 1 saat berpindah balik ke engine gambar.
  - **Pre-Flight RAM Watchdog (`3.8 GiB`)** & `libc.so.6:malloc_trim(0)` untuk mencegah Linux OOM Killer di Colab.
- **Cold-Load Resilient Backend (`core/backend.py`):** WebSocket heartbeat `4.0s` tahan *cold-load* bobot 6–10 GB + **Auto-Heal Daemon**.
- **Universal Downloader (`core/downloader.py`):** `aria2c` 16-koneksi + fallback `huggingface_hub` (`hf_xet>=1.2.0`), dukungan Hugging Face, Civitai, ModelScope, serta **Anti-HTML Guard**.

## Daftar Engine & Bobot Default

| # | Engine | Fungsi | Bobot Utama | Estimasi Ukuran |
| :- | :--- | :--- | :--- | :---: |
| 1 | **Anima 2B Turbo v1.2** | Image T2I (Anime/Ilustrasi) | `anima-turbo-v1.2.safetensors` + `qwen_3_06b_base` + `qwen_image_vae` *(shared)* | ~5.62 GB |
| 2 | **MOSS-Image-SFT 5B** *(Native ComfyUI)* | Image T2I (Editorial/Realisme) | `Comfy-Org/MOSS-Image` INT8 ConvRot + `qwen3.5_9b_w4a8_gptq` + `flux2-vae` + `lora_latest` (0.7) | ~14.28 GB |
| 3 | **Qwen-Image 2.1 Turbo 7B** | T2I & 3-Ref Multi-Image Edit | `qwen_image_2.1_turbo_int8_convrot` + `qwen3vl_8b_w4a8` + RGBA VAE (`QwenImage21Cache` CPU+INT8 saat edit) | ~14.25 GB |
| 4 | **Krea 2 Turbo 12B** | Image T2I (Fotografi/Editorial) | `Krea-2-Turbo-Q4_K_M-4.93bpw.gguf` + `qwen3vl_4b_fp8_scaled` + `qwen_image_vae` *(shared)* | ~13.39 GB |
| 5 | **Chroma1-HD 8.9B** | Image T2I (De-Distilled FLUX) | `Chroma1-HD-Q5_K_M.gguf` + `t5xxl_fp8_e4m3fn_scaled` + `ae.safetensors` | ~12.15 GB |
| 6 | **Wan 2.1 I2V 14B 480P** | Video Image-to-Video (16→32 FPS) | `wan2.1-i2v-14b-480p-Q4_K_S.gguf` + `umt5-xxl-Q4_K_M` + LightX2V 4-Step LoRA + `clip_vision_h` | ~16.31 GB |

**Spandrel Tiled Upscalers (`<350 MB VRAM`):** `4x-UltraSharpV2_Lite.safetensors` (29.6 MB, RealPLKSR), `4x-UltraSharp.safetensors` (66.9 MB), `4x-AnimeSharp.safetensors` (33.5 MB), `RealESRGAN_x4plus_anime_6B.pth` (17.9 MB).

## Cara Pakai di Google Colab (Tesla T4)

1. Klik tombol **Open In Colab** di atas (pastikan **Runtime → Change runtime type → T4 GPU**).
2. Jalankan **Sel 1 (`Setup Sistem & Pilih Model Awal`)** — pilih 1–2 engine awal agar ruang disk Colab (~70 GiB) tetap lega.
3. *(Opsional)* Jalankan **Sel 2** untuk mengunduh Custom LoRA atau UNet dari Hugging Face, Civitai, atau ModelScope.
4. Jalankan **Sel 3 (`Launch Fooocus-Style Multi-Engine Studio`)** lalu buka tautan publik `https://xxxx.gradio.live`.

## Menjalankan Secara Lokal / CLI

```bash
python bootstrap.py --engines anima --upscalers
python run_studio.py --port 7860
```

## Catatan Kompatibilitas Tesla T4 (`sm_75`)

- `requirements.txt` sengaja tidak memasang `torch`/`triton`/`xformers` agar tidak menimpa build CUDA bawaan Google Colab.
- Jangan menambahkan flag `--fast fp16_accumulation` pada ComfyUI di GPU Turing (`sm_75`) karena dapat memicu error `CUDA 719` pada VAE 3D.
- Jika unduhan Hugging Face melambat/stagnan di Colab, set environment variable `HF_HUB_DISABLE_XET=1`.
