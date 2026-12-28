# S2 — Native Tesla T4 GPU smoke (10/10)

Production-bootstrap smoke on Colab Tesla T4 (SM75, 14.56 GiB VRAM),
Python 3.13, torch 2.14.1+cu130 (Colab CUDA runtime untouched), stock
PyTorch attention, opt-ins only on their own tests. Latencies are smoke
wall times including load; no speedup is claimed.

## Commits under test

- G1–G4 + first G5 attempt: main `4be278a` (PR #29 merged).
- G5 rerun after the sentencepiece 0.2.2 fix: main `5afb3e0` (PR #30 merged).
- Pins both runs: ComfyUI `3640a9fa`, ComfyUI-GGUF `6ea2651`,
  comfy-kitchen 0.2.45; GGUF loader patch sha256 `d17ebd1d…01b4c`.
  pip check before = after: only pre-existing `ipython requires jedi`.

## Gates

| Gate | Status | Metrics |
|---|---|---|
| setup | PASS | production bootstrap rc 0, pins verified |
| Anima | PASS | Turbo 768×768 seed 42, wall 60.7s cold, peak VRAM 6.16 GiB |
| MOSS | PASS | Turbo 768×768 seed 42, wall 68.6s, VRAM 12.76 GiB |
| P3B (opt-in) | PASS | Anima→MOSS→Anima one PID, explicit_fp32, no fallback, VAE load dtype float32; compute effective unverified, not claimed |
| standalone upscaler | PASS | real UI callback, 4x-UltraSharp 2.0x, 768→1536×1536, saved to gallery |
| Krea 2 (G2) | PASS | Turbo 768×768, GGUF Q4_K_M `UnetLoaderGGUF` executed, wall 91.0s, VRAM 12.93 GiB |
| Qwen-Image 2.1 | PASS | T2I 768×768 seed 42, wall 92.9s, VRAM 13.04 GiB |
| P2A (opt-in) | PASS | 1-ref edit, TextEncode executed then `execution_cached`, staging reuse 0→1 |
| Z-Image | PASS | Turbo 768×768 seed 42, wall 59.7s, VRAM 11.60 GiB |
| Wan 2.1 (G5 rerun) | PASS | I2V 640×368, 17 frames, 16 FPS, wall 187.88s, VRAM 12.571 GiB; UNet + UMT5 GGUF loaders both executed; MP4 h264 1.0625s, 593,344 bytes |

No NaN/blank/broken outputs; contact-sheet visual check passed.
First G5 attempt failed at `CLIPLoaderGGUF` (sentencepiece gencode
7.36.1 vs protobuf runtime 6.33.6); fixed by pinning
sentencepiece 0.2.2 (S1.3, PR #30) without changing protobuf, then
G5 rerun passed. ComfyUI-GGUF `6ea2651` is therefore promoted from
candidate-gpu-untested to proven on G2 + G5 evidence.

## Compute units

Balance 21.37 CU before the first S2 attempt → 20.12 CU after billing
settled: **1.25 CU total** across all S2 attempts (0.09 setup-blocked
attempts, 0.97 main run, 0.07 shown for G5 rerun, remainder billing
settling). Sessions stopped and verified empty.

## Evidence archives (sha256, verified after download)

- g1.tar.gz `168b7d6d896b9cc472783a86ecb76852e6281573601f12cf8d199c1e9118ef3e`
- g2.tar.gz `71993a4f1fe44478a9daab0fc287dabecd88cdcc3022b686745e53ce44a451fe`
- g3.tar.gz `87af3622e9bc427ce8dc07708e2dd62f22c08cfe3ca16308bd82a87acdcc3f50`
- g4.tar.gz `ca8ba97bee787355e94df84fec51531c5f8e2ee6a87542f725989607fc965bbe`
- final.tar.gz (main run) `83a8d3433a06436e97163fe4831f00e456cc9cd4125c004dbeeb2a39ca9dd563`
- g5.tar.gz `3096d35f9695e93f74dd73e02f5980a3c76f6932253ceee74fdb759170059822`
- g5-wan.mp4 `56bb84f34687e0896479a093d4c208496b590f3c094eea52e0f09f3376097694`

Archives are retained by the maintainer; checksums above identify them.

## Limits

Smoke scope only: tested presets/resolutions above, one prompt family,
single T4 session class. Not verified: every preset/resolution,
1024px Wan or longer video, P3B compute dtype effective, INT8
attention dispatch, or visual quality beyond basic validity. P2A/P3B
remain opt-in; defaults unchanged.
