# -*- coding: utf-8 -*-
"""Separate-process comfy-kitchen capability diagnostic (P0).

Run this OUTSIDE the Gradio process: it imports torch/comfy_kitchen and may
initialize CUDA. It never installs or upgrades anything.

    python tools/diagnose_attention.py

Reports list_backends(), CUDA device + compute capability, and tiny
INT8 attention / INT8 linear kernel smoke tests. Package or node presence
alone is not treated as proof a kernel runs -- only a completed kernel
call with finite output counts.
"""

import json
import sys


def main() -> int:
    report = {"python": sys.version.split()[0]}
    try:
        import torch

        report["torch"] = torch.__version__
        report["torch_cuda"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name(0)
            report["compute_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception as exc:  # noqa: BLE001 - diagnostic must report, not crash
        report["torch_error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(report, indent=2))
        return 1

    try:
        import comfy_kitchen as ck

        report["comfy_kitchen_file"] = getattr(ck, "__file__", None)
        try:
            backends = ck.list_backends()
            report["list_backends"] = backends if isinstance(backends, (list, dict)) else repr(backends)
        except Exception as exc:  # noqa: BLE001
            report["list_backends_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001
        report["comfy_kitchen_error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(report, indent=2))
        return 1

    if not report.get("cuda_available"):
        report["kernel_tests"] = "PENDING: no CUDA GPU in this environment"
        print(json.dumps(report, indent=2))
        return 0

    import torch

    device = "cuda"
    # INT8 attention smoke: [batch, heads, seq, head_dim], fp16.
    try:
        q = torch.randn(1, 4, 128, 64, device=device, dtype=torch.float16)
        k = torch.randn(1, 4, 128, 64, device=device, dtype=torch.float16)
        v = torch.randn(1, 4, 128, 64, device=device, dtype=torch.float16)
        out = ck.int8_attention(q, k, v)
        torch.cuda.synchronize()
        report["int8_attention"] = {
            "ok": bool(torch.isfinite(out.float()).all().item()),
            "shape": list(out.shape),
        }
    except Exception as exc:  # noqa: BLE001
        report["int8_attention"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # INT8 linear (GEMM) smoke via the public quantized-linear entry if present.
    try:
        fn = getattr(ck, "int8_linear", None)
        if fn is None:
            report["int8_linear"] = {"ok": None, "error": "no public int8_linear entry point"}
        else:
            x = torch.randn(64, 256, device=device, dtype=torch.float16)
            w = torch.randint(-127, 127, (128, 256), device=device, dtype=torch.int8)
            scale = torch.ones(128, device=device, dtype=torch.float32)
            out = fn(x, w, scale)
            torch.cuda.synchronize()
            report["int8_linear"] = {
                "ok": bool(torch.isfinite(out.float()).all().item()),
                "shape": list(out.shape),
            }
    except Exception as exc:  # noqa: BLE001
        report["int8_linear"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
