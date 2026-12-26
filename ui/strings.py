"""Presentation translations for messages supplied by the existing runtime."""
import os
import re
from functools import wraps
from html import escape

import gradio as gr


def redact(value):
    message = str(value)
    for name in ("HF_TOKEN", "CIVITAI_TOKEN", "MODELSCOPE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if secret := os.getenv(name):
            message = message.replace(secret, "[redacted]")
    return re.sub(r"(?i)(bearer\s+|(?:token|api[_-]?key|signature)=)[^\s&'\"]+|\bhf_[A-Za-z0-9]{10,}",
                  "[redacted]", message)


_MESSAGES = {
    "Tahap": "Stage", "Menjalankan": "Running", " dtk": "s",
    "Menyiapkan model & menyandikan prompt": "Preparing model and encoding prompt",
    "Sinyal pembatalan (Interrupt) berhasil dikirim ke ComfyUI.": "Interrupt sent to ComfyUI.",
    "Gagal mengirim sinyal interrupt": "Could not interrupt ComfyUI",
    "Pembatalan dicatat. Tidak ada prompt aktif untuk diinterupsi.": "Cancellation requested. No active prompt.",
    "RAM & VRAM dibersihkan": "RAM and VRAM flushed",
    "File log ComfyUI belum tersedia.": "No ComfyUI log yet.",
    "Gagal membaca log": "Could not read log",
    "Server Headless ComfyUI berhasil di-restart dan memori telah disegarkan.": "ComfyUI restarted and memory cleared.",
    "ComfyUI belum ditemukan di": "ComfyUI not found in",
    "Jalankan bootstrap.py terlebih dahulu.": "Run bootstrap.py first.",
    "Daemon ComfyUI berhenti mendadak saat startup": "ComfyUI stopped during startup",
    "ComfyUI melewati batas waktu startup": "ComfyUI startup timed out after",
    "Daemon ComfyUI sempat terhenti (kemungkinan kehabisan memori/OOM) dan telah dinyalakan ulang secara otomatis (Auto-Healed). Silakan klik Generate lagi.":
        "ComfyUI stopped (possible OOM) and restarted automatically. Click Generate to retry.",
    "Gagal membuka WebSocket ComfyUI. Workflow belum dikirim.": "ComfyUI WebSocket unavailable. Workflow was not sent.",
    "ComfyUI menolak workflow": "ComfyUI rejected workflow",
    "Eksekusi melebihi batas waktu": "Execution timed out after",
    " detik.": " seconds.", "Eksekusi ComfyUI dibatalkan.": "Execution cancelled.",
    "ComfyUI gagal pada node": "ComfyUI failed at node",
    "Eksekusi selesai tetapi output tidak ditemukan di /history ComfyUI.": "Output missing from ComfyUI /history.",
    "ComfyUI melaporkan error": "ComfyUI reported an error",
    "Eksekusi ComfyUI selesai tanpa gambar atau frame.": "ComfyUI finished without images or frames.",
    "Generate dibatalkan": "Generation cancelled",
    "UNet Wan harus berupa file .gguf atau .safetensors.": "Wan UNet requires a .gguf or .safetensors file.",
    "Tidak ada frame video yang dihasilkan dari VAEDecodeTiled.": "VAEDecodeTiled produced no frames.",
    "Ruang disk tidak cukup di": "Insufficient space on", "Perkiraan butuh": "Estimated requirement",
    "byte termasuk margin, tersedia": "bytes including margin, available",
    "File hasil unduhan tidak ditemukan": "Downloaded file not found",
    "Unduhan gagal untuk": "Download failed for", "Server mengembalikan halaman": "Server returned",
    "(bukan bobot model). Pastikan": "(expected model weights). Check",
    "yang valid sudah diisi untuk model gated/early-access.": "for gated or early-access models.",
    "URL Civitai tidak memiliki ID model yang valid": "Invalid Civitai model ID",
    "Civitai menolak akses metadata model": "Civitai denied model metadata access",
    "Isi CIVITAI_TOKEN (API Key) di Cell 2 atau Colab Secrets.": "Set CIVITAI_TOKEN in Cell 2 or Colab Secrets.",
    "Tidak ditemukan modelVersions pada": "Missing modelVersions at",
    "Civitai menolak unduhan": "Civitai denied download", " untuk '": " for '",
    "Pastikan CIVITAI_TOKEN (API Key dari civitai.com/user/account) valid.": "Check CIVITAI_TOKEN at civitai.com/user/account.",
    "Dua unduhan parsial untuk": "Two partial downloads for",
    "Periksa file resume sebelum melanjutkan.": "Check resume files before continuing.",
    "Respons HTTP tidak lengkap untuk": "Incomplete HTTP response for",
    "Respons HTTP terlalu besar untuk": "Oversized HTTP response for",
    "belum lengkap": "incomplete", "Silakan ulangi unduhan untuk melanjutkan (resume).": "Retry to resume.",
    "Repositori": "Repository", "berhasil di-clone, tetapi tidak ditemukan file model di dalamnya.": "cloned without model files.",
}


def english(message):
    value = redact(message)
    for original, translation in _MESSAGES.items():
        value = value.replace(original, translation)
    return value


def safe_errors(fn):
    @wraps(fn)
    def invoke(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(escape(f"{type(exc).__name__}: {english(exc)}")) from None

    return invoke
