# -*- coding: utf-8 -*-
"""P3A lab: MOSS VAE precision parity, --fp32-vae vs VAEComputeDtype(fp32).

Opt-in diagnostic only. It never changes production flags, engine graphs,
presets or metadata, and it never downloads checkpoints: the current MOSS
default ``flux2-vae.safetensors`` must already exist (the Small VAE is
rejected). No UNet / text encoder / LoRA is needed.

Question (gate for P3B, not permission to change production): when the
daemon starts with ``--fp16-vae``, does inserting the native
``VAEComputeDtype(dtype="fp32")`` node between VAELoader and VAEDecode
reproduce the precision/quality of a daemon started with ``--fp32-vae``?
The node sets compute dtype on a clone, but the loader may already have
rounded weights/buffers to FP16 at load time; upcasting cannot restore
lost precision. That is exactly what this lab measures.

Variants (identical settings except the flag and the node):
    A: daemon --fp32-vae, VAELoader -> VAEDecode            (baseline)
    B: daemon --fp16-vae, VAELoader -> VAEComputeDtype(fp32) -> VAEDecode
    C: global --fp16-vae, lab-only explicit loader
       ``comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32)``
       (P3A.1; temporary lab node registered only inside an isolated
       probe worker process, no permanent node, no monkey-patch of the
       global flag). B already FAILED on T4 (weights rounded at load);
       C is unproven until a separately approved T4 run.

Execution evidence follows ComfyUI ``execution.py`` at rev 3640a9fa:
the history status messages are ``execution_start``/``execution_cached``
(``{"nodes": [...], "prompt_id": ...}``)/``execution_success``
(``{"prompt_id": ...}`` only -- it carries NO node list and none is
invented). Per-node execution is observed over the WebSocket bound to
our client_id: ``executing``/``executed`` events carry
``{"node", "display_node", "prompt_id"}``. A repeat counts as a real
re-decode only with the decode node in the bound ``executing`` events,
terminal ``execution_success`` for the same prompt_id, cache-negative
evidence (bound ``execution_cached`` not listing the decode node) and
the lab daemon actually started with ``--cache-none``.

A and C probes run in separate worker processes started with the real
global flags (``--fp32-vae`` vs ``--fp16-vae``). Putting the flag in
argv is NOT enough at rev 3640a9fa: ``comfy/cli_args.py`` parses argv
only when ``comfy.options.args_parsing`` is enabled (it defaults to
False, otherwise ``parse_args([])`` silently yields defaults in BOTH
workers). Each worker therefore enables args parsing via
``comfy.options.enable_args_parsing(True)`` BEFORE importing any other
ComfyUI module, then verifies the parsed ``fp32_vae``/``fp16_vae``
values and ``model_management.vae_dtype()`` against its role; a
mismatch aborts the worker. The self-reported flag string alone is
never gate evidence. A and B are constructed with ``dtype=None`` so
the global setting is load-bearing; only C passes an explicit dtype.
Candidate C additionally performs a real unload -> reload cycle
through ComfyUI model management, proven by the patcher leaving and
re-entering ``loaded_models()`` (same patcher id), not by a hardcoded
claim or by merely constructing a second object.

Method: fixed latents, never re-sampled. Fixtures are deterministic
synthetic images encoded ONCE (in variant A) to .latent files in
LoadLatent format; the same files (SHA-256 recorded) feed both variants.
Synthetic decode parity is reported separately from real MOSS image
quality; an end-to-end visual validation remains a P3B requirement.

Tolerance is pre-registered here, before any A-vs-B result exists: it is
derived from A-vs-A repeatability measured in the same run, with fixed
floors. It is never loosened after seeing B. Missing dtype evidence,
mismatched checkpoint/latent, or unobserved decode dtype keeps the gate
PENDING; metrics outside tolerance or NaN/Inf make it FAIL. PNG dtype,
loader log lines, or node presence are never treated as proof of
effective compute precision.

Float output before PNG quantization is only observable in the optional
in-process probe (``--probe-inprocess``), which imports ComfyUI inside
this benchmark process and decodes the same latent tensor both ways.
Without it, float metrics are recorded as unavailable, not invented.

Usage (Colab T4, Studio daemon stopped, VAE already downloaded):
    python tools/p3a_vae_precision_lab.py --out-dir /content/p3a-evidence
    python tools/p3a_vae_precision_lab.py --probe-inprocess --out-dir ...
768 first; 1024 only with observed VRAM headroom. No auto-retry and no
precision drop on OOM: a failed decode is recorded, the partial report
is preserved, and the gate stays PENDING/FAIL as the evidence dictates.
No daemon-transition speedup is claimed by P3A.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.catalog import COMFY_DIR, MODELS_DIR  # noqa: E402
from core import perf  # noqa: E402

COMFYUI_REV = "3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed"
VAE_FILENAME = "flux2-vae.safetensors"  # current MOSS default; never Small
LATENT_CHANNELS = 128
LATENT_DOWNSCALE = 16
VAE_NODE = "VAEComputeDtype"
# 1024 only when the observed 768 VRAM peak leaves real headroom on a T4.
P3A_1024_MAX_768_VRAM_GIB = 13.5
# Pre-registered tolerance rule (fixed before any A-vs-B measurement):
# tolerance = max(A-vs-A repeatability * factor, floor). Floors are in
# 0..1 float units for float metrics and 0..255 units for PNG metrics.
TOLERANCE_FACTOR = 4.0
FLOAT_MAE_FLOOR = 1.0 / 255.0
FLOAT_MAX_FLOOR = 4.0 / 255.0
PNG_MAE_FLOOR = 1.0
PNG_MAX_FLOOR = 4.0

VARIANTS = {
    "a_fp32_vae": {"daemon_flag": "--fp32-vae", "compute_dtype_node": None},
    "b_fp16_vae_compute_fp32": {
        "daemon_flag": "--fp16-vae", "compute_dtype_node": "fp32"},
    # C never runs as a daemon graph: no permanent custom node exists for
    # the explicit loader, by design. It is exercised only by the
    # in-process probe under a global FP16 VAE setting.
    "c_fp16_vae_explicit_fp32_loader": {
        "daemon_flag": "--fp16-vae", "compute_dtype_node": None,
        "explicit_loader_dtype": "float32", "inprocess_only": True},
}
EXPECTED_FIXTURES = ("color_gradient", "texture_checker", "stress_noise")
DECODE_NODE_ID = "4"


def write_results_atomic(out_dir: Path, results: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "results.json"
    tmp = out_dir / ".results.json.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, target)
    return target


def studio_daemon_active() -> bool:
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:8188/system_stats", timeout=2.0) as resp:
            return resp.status == 200
    except Exception:
        return False


class LabError(RuntimeError):
    """Recorded lab failure; partial report is preserved, gate not faked."""


# --------------------------------------------------------------------------
# Checkpoint / latent identity (stdlib only)
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safetensors_header(path: Path) -> dict:
    """Parse the safetensors JSON header without loading tensors."""
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise LabError(f"{path.name}: truncated safetensors header")
        (header_len,) = struct.unpack("<Q", raw)
        header = json.loads(fh.read(header_len).decode("utf-8"))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    dtype_hist = {}
    for spec in tensors.values():
        dtype_hist[spec.get("dtype", "?")] = \
            dtype_hist.get(spec.get("dtype", "?"), 0) + 1
    norm_keys = sorted(
        k for k in tensors
        if any(tok in k.lower() for tok in ("norm", "bn", "running")))
    return {
        "tensor_count": len(tensors),
        "dtype_histogram": dtype_hist,
        "metadata": header.get("__metadata__") or {},
        "normalization_buffers": {
            k: {"dtype": tensors[k].get("dtype"),
                "shape": tensors[k].get("shape")} for k in norm_keys},
    }


def resolve_vae_path(models_dir: Path = MODELS_DIR) -> Path:
    path = models_dir / "vae" / VAE_FILENAME
    if not path.is_file():
        raise LabError(
            f"{VAE_FILENAME} not found at {path}; P3A never downloads "
            "checkpoints and never substitutes the Small VAE.")
    return path


def latent_shape(size: int):
    if size % LATENT_DOWNSCALE:
        raise LabError(f"size {size} not divisible by {LATENT_DOWNSCALE}")
    side = size // LATENT_DOWNSCALE
    return [1, LATENT_CHANNELS, side, side]


# --------------------------------------------------------------------------
# Live schema (both COMBO formats, no silent FP16 fallback)
# --------------------------------------------------------------------------

def parse_vae_compute_dtype_schema(object_info) -> dict:
    node, required = perf._node_required_inputs(object_info, VAE_NODE)
    options = perf.parse_combo_options(required.get("dtype"))
    return {
        "node_available": bool(node),
        "has_vae_input": "vae" in required,
        "dtype_options": options,
        "supports_fp32": "fp32" in options,
    }


def require_schema(schema: dict) -> None:
    if not schema["node_available"] or not schema["supports_fp32"] \
            or not schema["has_vae_input"]:
        raise LabError(
            f"VAEComputeDtype fp32 not supported by live schema {schema}; "
            "refusing silent fallback to FP16 decode.")


# --------------------------------------------------------------------------
# Graphs (lab-only; production engine graphs untouched)
# --------------------------------------------------------------------------

def build_decode_graph(latent_name: str, variant: str,
                       vae_name: str = VAE_FILENAME,
                       save_prefix: str = "p3a") -> dict:
    cfg = VARIANTS[variant]
    graph = {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "2": {"class_type": "LoadLatent",
              "inputs": {"latent": latent_name}},
    }
    vae_ref = ["1", 0]
    if cfg["compute_dtype_node"]:
        graph["3"] = {"class_type": VAE_NODE, "inputs": {
            "vae": vae_ref, "dtype": cfg["compute_dtype_node"]}}
        vae_ref = ["3", 0]
    graph["4"] = {"class_type": "VAEDecode", "inputs": {
        "samples": ["2", 0], "vae": vae_ref}}
    graph["5"] = {"class_type": "SaveImage", "inputs": {
        "images": ["4", 0], "filename_prefix": save_prefix}}
    return graph


def build_encode_graph(image_name: str, save_prefix: str,
                       vae_name: str = VAE_FILENAME) -> dict:
    """Fixture creation, run once in variant A only."""
    return {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "VAEEncode", "inputs": {
            "pixels": ["2", 0], "vae": ["1", 0]}},
        "4": {"class_type": "SaveLatent", "inputs": {
            "samples": ["3", 0], "filename_prefix": save_prefix}},
    }


def build_empty_latent_graph(size: int) -> dict:
    """Shape reference only: verifies EmptyFlux2LatentImage geometry."""
    return {"1": {"class_type": "EmptyFlux2LatentImage", "inputs": {
        "width": size, "height": size, "batch_size": 1}}}


# --------------------------------------------------------------------------
# Deterministic synthetic fixtures (PIL; encoded once, then fixed)
# --------------------------------------------------------------------------

def synthetic_fixture_images(size: int):
    """Colored/textured/stress images, fully deterministic (no RNG state)."""
    from PIL import Image
    fixtures = {}
    gradient = Image.new("RGB", (size, size))
    px = gradient.load()
    for y in range(size):
        for x in range(size):
            px[x, y] = (x * 255 // max(size - 1, 1),
                        y * 255 // max(size - 1, 1),
                        (x + y) * 255 // max(2 * (size - 1), 1))
    fixtures["color_gradient"] = gradient
    texture = Image.new("RGB", (size, size))
    px = texture.load()
    for y in range(size):
        for x in range(size):
            checker = 255 if ((x // 8) + (y // 8)) % 2 else 0
            wave = int(127 + 127 * math.sin(x / 9.0) * math.cos(y / 7.0))
            px[x, y] = (checker, wave, (x * 7 + y * 13) % 256)
    fixtures["texture_checker"] = texture
    stress = Image.new("RGB", (size, size))
    px = stress.load()
    state = 0x2545F491
    for y in range(size):
        for x in range(size):
            vals = []
            for _ in range(3):
                state ^= (state << 13) & 0xFFFFFFFF
                state ^= state >> 17
                state ^= (state << 5) & 0xFFFFFFFF
                vals.append(state % 256)
            px[x, y] = tuple(vals)
    fixtures["stress_noise"] = stress
    return fixtures


# --------------------------------------------------------------------------
# Metrics (numpy when available; never fabricated)
# --------------------------------------------------------------------------

def _as_float_array(values):
    import numpy as np
    return np.asarray(values, dtype=np.float64)


def compare_arrays(a, b) -> dict:
    """MAE/RMSE/max/PSNR/channel stats/NaN-Inf for same-shape arrays."""
    import numpy as np
    x, y = _as_float_array(a), _as_float_array(b)
    if x.shape != y.shape:
        raise LabError(f"shape mismatch {x.shape} vs {y.shape}")
    nan_inf = {
        "a_nan": int(np.isnan(x).sum()), "a_inf": int(np.isinf(x).sum()),
        "b_nan": int(np.isnan(y).sum()), "b_inf": int(np.isinf(y).sum()),
    }
    diff = np.abs(x - y)
    mse = float(np.mean((x - y) ** 2))
    peak = float(max(np.nanmax(x) if x.size else 0.0,
                     np.nanmax(y) if y.size else 0.0, 1.0))
    psnr = None if mse == 0 else 20.0 * math.log10(peak / math.sqrt(mse))
    channels = []
    if x.ndim == 3:
        for c in range(x.shape[2]):
            channels.append({
                "channel": c,
                "mae": float(np.mean(diff[:, :, c])),
                "max_abs": float(np.max(diff[:, :, c])),
                "a_mean": float(np.mean(x[:, :, c])),
                "b_mean": float(np.mean(y[:, :, c])),
            })
    return {
        "shape": list(x.shape),
        "mae": float(np.mean(diff)),
        "rmse": math.sqrt(mse),
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "psnr_db": psnr,
        "channel_stats": channels,
        "nan_inf": nan_inf,
    }


def compare_png_bytes(a_bytes: bytes, b_bytes: bytes) -> dict:
    import io
    import numpy as np
    from PIL import Image
    img_a = Image.open(io.BytesIO(a_bytes)).convert("RGB")
    img_b = Image.open(io.BytesIO(b_bytes)).convert("RGB")
    if img_a.size != img_b.size:
        raise LabError(f"PNG size mismatch {img_a.size} vs {img_b.size}")
    metrics = compare_arrays(np.asarray(img_a), np.asarray(img_b))
    metrics["dimensions"] = list(img_a.size)
    metrics["a_sha256"] = hashlib.sha256(a_bytes).hexdigest()
    metrics["b_sha256"] = hashlib.sha256(b_bytes).hexdigest()
    metrics["pixel_identical"] = bool(
        np.array_equal(np.asarray(img_a), np.asarray(img_b)))
    return metrics


# --------------------------------------------------------------------------
# Gate (pure, fail-closed, pre-registered tolerance)
# --------------------------------------------------------------------------

def derive_tolerance(aa_metrics: dict, kind: str) -> dict:
    """Tolerance from A-vs-A repeatability; floors fixed in advance."""
    if kind == "float":
        mae_floor, max_floor = FLOAT_MAE_FLOOR, FLOAT_MAX_FLOOR
    else:
        mae_floor, max_floor = PNG_MAE_FLOOR, PNG_MAX_FLOOR
    return {
        "kind": kind,
        "mae": max(aa_metrics["mae"] * TOLERANCE_FACTOR, mae_floor),
        "max_abs": max(aa_metrics["max_abs"] * TOLERANCE_FACTOR, max_floor),
        "derived_from": "a_vs_a_repeatability",
        "factor": TOLERANCE_FACTOR,
    }


def evaluate_gate(evidence: dict) -> dict:
    """PASS/FAIL/PENDING from evidence; missing proof never passes.

    Required evidence keys: checkpoint_match, latent_match,
    schema_supported, dtype_evidence {a_decode_dtype, b_decode_dtype,
    b_weight_storage_dtype, b_effective_weights_match_a},
    aa_png, ab_png (metrics dicts or None), failures (list).
    """
    reasons = []
    if evidence.get("failures"):
        return {"gate": "PENDING",
                "reasons": [f"recorded failure: {f}"
                            for f in evidence["failures"]]}
    for key in ("checkpoint_match", "latent_match", "schema_supported"):
        if evidence.get(key) is not True:
            reasons.append(f"{key} not proven")
    dtype_ev = evidence.get("dtype_evidence") or {}
    for key in ("a_decode_dtype", "b_decode_dtype"):
        if not dtype_ev.get(key):
            reasons.append(f"{key} unobserved")
    b_dtype = str(dtype_ev.get("b_decode_dtype") or "")
    if b_dtype and not (b_dtype.endswith("float32") or b_dtype == "fp32"):
        return {"gate": "FAIL",
                "reasons": [f"B decode dtype is "
                            f"{dtype_ev.get('b_decode_dtype')}, not fp32"]}
    if dtype_ev.get("b_effective_weights_match_a") is None:
        reasons.append("effective B weights vs A unproven "
                       "(loader rounding unknown)")
    aa, ab = evidence.get("aa_png"), evidence.get("ab_png")
    if not aa or not ab:
        reasons.append("paired PNG metrics missing")
    if reasons:
        return {"gate": "PENDING", "reasons": reasons}
    nan_inf = ab.get("nan_inf") or {}
    if any(nan_inf.values()):
        return {"gate": "FAIL", "reasons": [f"NaN/Inf present: {nan_inf}"]}
    tol = derive_tolerance(aa, "png")
    if ab["mae"] > tol["mae"] or ab["max_abs"] > tol["max_abs"]:
        return {"gate": "FAIL", "tolerance": tol,
                "reasons": [f"A-vs-B mae={ab['mae']} max={ab['max_abs']} "
                            f"outside pre-registered tolerance {tol}"]}
    if dtype_ev.get("b_effective_weights_match_a") is False:
        return {"gate": "FAIL", "tolerance": tol,
                "reasons": ["B effective weights differ from A "
                            "(loader rounded before upcast)"]}
    return {"gate": "PASS", "tolerance": tol,
            "reasons": ["dtype proven fp32, weights match, PNG parity "
                        "within A-vs-A-derived tolerance"]}


def _bound_messages(history_entry, prompt_id):
    """History status messages bound to prompt_id (real rev-3640a9fa shapes).

    execution_start/execution_success carry only {"prompt_id": ...};
    execution_cached carries {"nodes": [...], "prompt_id": ...}.
    Messages for another prompt, or malformed shapes, are ignored --
    never reinterpreted as node evidence.
    """
    status = (history_entry or {}).get("status") or {}
    bound = []
    for message in status.get("messages") or []:
        if not (isinstance(message, (list, tuple)) and len(message) == 2
                and isinstance(message[0], str)
                and isinstance(message[1], dict)):
            continue
        kind, payload = message
        if prompt_id is not None and payload.get("prompt_id") != prompt_id:
            continue
        bound.append((kind, payload))
    return bound


def execution_evidence(history_entry: dict, ws_events=None,
                       prompt_id=None, client_id=None,
                       cache_disabled: bool = False,
                       decode_node: str = DECODE_NODE_ID) -> dict:
    """Real re-decode evidence: WS executing + terminal + cache-negative.

    History alone can never prove a node executed: at rev 3640a9fa
    ``execution_success`` has no node list. The WebSocket ``executing``
    event (bound to our client_id at connect time and to prompt_id in
    its payload) is the per-node execution record; ``executed`` is only
    emitted for UI-output nodes, so it is recorded but not required for
    VAEDecode. Cache-negative evidence is the bound
    ``execution_cached`` message NOT listing the decode node, plus the
    daemon actually running with ``--cache-none``.
    """
    decode_node = str(decode_node)
    cached_nodes, cached_message_seen = [], False
    terminal_success = False
    terminal_error = False
    for kind, payload in _bound_messages(history_entry, prompt_id):
        if kind == "execution_cached":
            cached_message_seen = True
            cached_nodes.extend(str(n) for n in payload.get("nodes") or [])
        elif kind == "execution_success":
            terminal_success = True
        elif kind in ("execution_error", "execution_interrupted"):
            terminal_error = True
    executing_nodes, executed_nodes = [], []
    ws_bound = bool(ws_events) and prompt_id is not None \
        and client_id is not None
    for event in ws_events or []:
        if not isinstance(event, dict):
            continue
        data = event.get("data")
        if not isinstance(data, dict) or data.get("prompt_id") != prompt_id:
            continue
        if event.get("type") == "executing" and data.get("node") is not None:
            executing_nodes.append(str(data["node"]))
        elif event.get("type") == "executed" and data.get("node") is not None:
            executed_nodes.append(str(data["node"]))
        elif event.get("type") == "execution_success":
            terminal_success = True
        elif event.get("type") in ("execution_error",
                                   "execution_interrupted"):
            terminal_error = True
    decode_cached = decode_node in cached_nodes
    return {
        "prompt_id": prompt_id,
        "client_id": client_id,
        "ws_bound_to_client": ws_bound,
        "executing_nodes": sorted(set(executing_nodes)),
        "executed_nodes": sorted(set(executed_nodes)),
        "cached_nodes": sorted(set(cached_nodes)),
        "cached_message_seen": cached_message_seen,
        "cache_negative": bool(cached_message_seen and not decode_cached),
        "cache_disabled": bool(cache_disabled),
        "terminal_success": bool(terminal_success and not terminal_error),
        "terminal_error": terminal_error,
        "decode_node": decode_node,
        "decode_cached": decode_cached,
        "decode_executed": bool(
            ws_bound and decode_node in executing_nodes
            and terminal_success and not terminal_error
            and cached_message_seen and not decode_cached
            and cache_disabled),
        "has_outputs": bool((history_entry or {}).get("outputs")),
    }


def require_decode_executed(evidence: dict) -> None:
    if evidence.get("decode_cached"):
        raise LabError(
            "false cache hit: VAEDecode node "
            f"{evidence.get('decode_node')} listed in bound "
            "execution_cached; repeat is not a re-decode")
    if not evidence.get("cache_disabled"):
        raise LabError(
            "decode execution unproven: lab daemon was not started "
            "with --cache-none")
    if not evidence.get("ws_bound_to_client"):
        raise LabError(
            "decode execution unproven: no WebSocket events bound to "
            "prompt/client ID")
    if evidence.get("decode_node") not in (
            evidence.get("executing_nodes") or []):
        raise LabError(
            "decode execution unproven: no bound WebSocket executing "
            f"event for VAEDecode node {evidence.get('decode_node')}")
    if not evidence.get("terminal_success"):
        raise LabError(
            "decode execution unproven: no terminal execution_success "
            "for this prompt_id")
    if not evidence.get("cache_negative"):
        raise LabError(
            "decode execution unproven: no cache-negative evidence "
            "(bound execution_cached message missing)")


def cache_disable_supported(comfy_dir: Path) -> bool:
    """True when this ComfyUI build advertises --cache-none (lab-only)."""
    for rel in ("comfy/cli_args.py", "main.py"):
        try:
            if "--cache-none" in (Path(comfy_dir) / rel).read_text(
                    encoding="utf-8", errors="ignore"):
                return True
        except OSError:
            continue
    return False


def unique_save_prefix(variant: str, fixture: str, repeat: int) -> str:
    return f"p3a_{variant}_{fixture}_r{repeat}_{uuid.uuid4().hex[:8]}"


def compare_state_dicts(a_state: dict, b_state: dict) -> dict:
    """All parameters AND buffers: names, shapes, dtypes, exact values.

    Works with torch tensors and with CPU-test fakes exposing
    ``dtype``/``shape``/``equal``. A buffer-only mismatch (e.g.
    ``bn.running_mean`` rounded to FP16) is a mismatch, full stop.
    """
    a_keys, b_keys = set(a_state or {}), set(b_state or {})
    mismatched, dtype_mismatched = [], []
    for name in sorted(a_keys & b_keys):
        a_t, b_t = a_state[name], b_state[name]
        if str(getattr(a_t, "dtype", None)) != \
                str(getattr(b_t, "dtype", None)):
            dtype_mismatched.append(name)
        equal = getattr(a_t, "equal", None)
        try:
            same = bool(equal(b_t)) if callable(equal) else a_t == b_t
        except Exception:  # noqa: BLE001 - incomparable counts as mismatch
            same = False
        if list(getattr(a_t, "shape", []) or []) != \
                list(getattr(b_t, "shape", []) or []) or not same:
            mismatched.append(name)
    return {
        "a_count": len(a_keys), "b_count": len(b_keys),
        "missing_in_b": sorted(a_keys - b_keys),
        "extra_in_b": sorted(b_keys - a_keys),
        "dtype_mismatched": dtype_mismatched,
        "value_mismatched": mismatched,
        "match": bool(a_keys) and a_keys == b_keys
        and not dtype_mismatched and not mismatched,
    }


def compare_state_fingerprints(a_fp: dict, b_fp: dict) -> dict:
    """Compare per-tensor fingerprints {name: {dtype, shape, sha256}}.

    Workers in separate processes cannot share tensors; the SHA-256 of
    each tensor's exact bytes (plus dtype and shape) is the equality
    proof for every parameter AND buffer.
    """
    a_fp, b_fp = a_fp or {}, b_fp or {}
    a_keys, b_keys = set(a_fp), set(b_fp)
    dtype_mismatched, value_mismatched, shape_mismatched = [], [], []
    for name in sorted(a_keys & b_keys):
        a_t, b_t = a_fp[name] or {}, b_fp[name] or {}
        if a_t.get("dtype") != b_t.get("dtype"):
            dtype_mismatched.append(name)
        if list(a_t.get("shape") or []) != list(b_t.get("shape") or []):
            shape_mismatched.append(name)
        if not a_t.get("sha256") or a_t.get("sha256") != b_t.get("sha256"):
            value_mismatched.append(name)
    return {
        "a_count": len(a_keys), "b_count": len(b_keys),
        "missing_in_b": sorted(a_keys - b_keys),
        "extra_in_b": sorted(b_keys - a_keys),
        "dtype_mismatched": dtype_mismatched,
        "shape_mismatched": shape_mismatched,
        "value_mismatched": value_mismatched,
        "match": bool(a_keys) and a_keys == b_keys
        and not dtype_mismatched and not shape_mismatched
        and not value_mismatched,
    }


def _is_fp32_dtype(value) -> bool:
    text = str(value or "")
    return text.endswith("float32") or text == "fp32"


def evaluate_candidate_gate(evidence: dict) -> dict:
    """Gate for candidate C over ALL fixtures and ALL repeats.

    Evidence per fixture: ``aa_repeats`` and ``ac_repeats`` metric
    lists (float output clamped then scaled by 255 -- labelled as
    such, never called actual PNG), ``ac_post_reload`` metrics,
    ``state_checks`` (load/during-decode/after-reload fingerprint
    comparisons vs A), input/decode dtypes, tiling counts, latent and
    output shapes. The first probe alone can never pass: missing
    fixture/repeat/evidence is PENDING; mismatch, nonfinite values or
    wrong dtype anywhere is FAIL. Tolerance is the unchanged
    pre-registered rule derived from every A-vs-A repeat pair.
    """
    if evidence.get("failures"):
        return {"gate": "PENDING",
                "reasons": [f"recorded failure: {f}"
                            for f in evidence["failures"]]}
    reasons, fails = [], []
    for key in ("checkpoint_match", "latent_match"):
        if evidence.get(key) is not True:
            reasons.append(f"{key} not proven")
    expected_repeats = evidence.get("expected_repeats") or 0
    if not expected_repeats:
        reasons.append("expected repeat count unproven")
    dtype_ev = evidence.get("dtype_evidence") or {}
    for key in ("a_global_flag", "candidate_global_flag",
                "a_process_isolated", "candidate_process_isolated",
                "reload_factory_registered", "real_unload_reload",
                "a_args_parsing_enabled",
                "candidate_args_parsing_enabled",
                "a_parsed_fp32_vae", "a_parsed_fp16_vae",
                "candidate_parsed_fp32_vae",
                "candidate_parsed_fp16_vae",
                "a_global_vae_dtype", "candidate_global_vae_dtype"):
        if dtype_ev.get(key) is None:
            reasons.append(f"{key} unobserved")
    if dtype_ev.get("a_global_flag") not in (None, "--fp32-vae"):
        fails.append("A worker did not run with global --fp32-vae")
    if dtype_ev.get("candidate_global_flag") not in (None, "--fp16-vae"):
        fails.append("C worker did not run with global --fp16-vae")
    # The flag string is self-reported; only the parsed cli_args values
    # plus the effective global vae_dtype prove the flag took effect.
    # (At rev 3640a9fa argv is ignored unless args parsing is enabled,
    # so both workers would silently run defaults without this.)
    for key in ("a_args_parsing_enabled",
                "candidate_args_parsing_enabled"):
        if dtype_ev.get(key) is False:
            fails.append(f"{key} is False: argv flag never parsed")
    parsed_expect = {"a_parsed_fp32_vae": True,
                     "a_parsed_fp16_vae": False,
                     "candidate_parsed_fp32_vae": False,
                     "candidate_parsed_fp16_vae": True}
    for key, want in parsed_expect.items():
        got = dtype_ev.get(key)
        if got is not None and bool(got) is not want:
            fails.append(f"{key}={got}, expected {want}: global flag "
                         "did not take effect")
    a_global_dtype = dtype_ev.get("a_global_vae_dtype")
    if a_global_dtype is not None and not _is_fp32_dtype(a_global_dtype):
        fails.append(f"A global vae_dtype is {a_global_dtype}, not fp32")
    c_global_dtype = dtype_ev.get("candidate_global_vae_dtype")
    if c_global_dtype is not None and \
            not str(c_global_dtype).endswith("float16"):
        fails.append(f"C global vae_dtype is {c_global_dtype}, not "
                     "fp16: candidate was not tested under a global "
                     "FP16 daemon setting")
    for key in ("a_process_isolated", "candidate_process_isolated",
                "reload_factory_registered", "real_unload_reload"):
        if dtype_ev.get(key) is False:
            fails.append(f"{key} is False")
    fixtures = evidence.get("fixtures") or {}
    per_fixture = {}
    for name in EXPECTED_FIXTURES:
        entry = fixtures.get(name)
        if not entry:
            reasons.append(f"fixture {name} missing")
            continue
        aa = entry.get("aa_repeats") or []
        ac = entry.get("ac_repeats") or []
        post = entry.get("ac_post_reload")
        if expected_repeats and len(aa) < expected_repeats:
            reasons.append(
                f"fixture {name} A-vs-A repeats {len(aa)}"
                f"<{expected_repeats}")
        if expected_repeats and len(ac) < expected_repeats:
            reasons.append(
                f"fixture {name} A-vs-C repeats {len(ac)}"
                f"<{expected_repeats}")
        if not post:
            reasons.append(f"fixture {name} post-reload metrics missing")
        # Tolerance from every A-vs-A repeat (worst repeatability),
        # same pre-registered factor/floors, scaled-float units.
        tol = None
        if aa and all("mae" in m and "max_abs" in m for m in aa):
            worst_aa = {"mae": max(m["mae"] for m in aa),
                        "max_abs": max(m["max_abs"] for m in aa)}
            tol = derive_tolerance(worst_aa, "png")
            tol["units"] = "float_clamped_scaled_255_not_png"
        elif aa:
            reasons.append(f"fixture {name} A-vs-A metrics incomplete")
        per_fixture[name] = {"tolerance": tol,
                             "aa_repeats": len(aa), "ac_repeats": len(ac)}
        for label, metrics in ([(f"repeat {i}", m)
                                for i, m in enumerate(ac)]
                               + ([("post-reload", post)] if post else [])):
            if not metrics or "mae" not in metrics \
                    or "max_abs" not in metrics:
                reasons.append(
                    f"fixture {name} {label} metrics incomplete")
                continue
            nan_inf = metrics.get("nan_inf") or {}
            if any(nan_inf.values()):
                fails.append(f"fixture {name} {label} NaN/Inf: {nan_inf}")
            if metrics.get("shape_match") is False:
                fails.append(f"fixture {name} {label} output shape "
                             "mismatch vs A")
            if tol and (metrics["mae"] > tol["mae"]
                        or metrics["max_abs"] > tol["max_abs"]):
                fails.append(
                    f"fixture {name} {label} mae={metrics['mae']} "
                    f"max={metrics['max_abs']} outside unchanged "
                    f"pre-registered tolerance {tol}")
        for key in ("a_input_dtype", "candidate_input_dtype",
                    "a_decode_dtype", "candidate_decode_dtype",
                    "candidate_post_reload_decode_dtype",
                    "candidate_post_reload_input_dtype",
                    "candidate_post_reload_first_param_dtype"):
            value = entry.get(key)
            if value is None:
                reasons.append(f"fixture {name} {key} unobserved")
            elif not _is_fp32_dtype(value):
                fails.append(f"fixture {name} {key} is {value}, not fp32")
        # Every repeat, not just the first: input dtype actually seen
        # by the first module, its first parameter dtype during decode,
        # and decode output dtype, for both A and C.
        for key in ("a_repeat_dtypes", "candidate_repeat_dtypes"):
            rows = entry.get(key)
            if not rows or (expected_repeats
                            and len(rows) < expected_repeats):
                reasons.append(
                    f"fixture {name} {key} incomplete: "
                    f"{len(rows or [])}<{expected_repeats}")
                continue
            for i, row in enumerate(rows):
                for sub in ("input_latent_dtype",
                            "first_module_input_dtype",
                            "first_param_dtype_during_decode",
                            "decode_output_dtype"):
                    value = (row or {}).get(sub)
                    if value is None:
                        reasons.append(
                            f"fixture {name} {key}[{i}].{sub} "
                            "unobserved")
                    elif not _is_fp32_dtype(value):
                        fails.append(
                            f"fixture {name} {key}[{i}].{sub} is "
                            f"{value}, not fp32")
        state_checks = entry.get("state_checks") or {}
        for phase in ("at_load", "during_decode",
                      "during_post_reload_decode", "after_reload"):
            check = state_checks.get(phase)
            if check is None:
                reasons.append(
                    f"fixture {name} state check {phase} missing")
            elif check is not True:
                fails.append(
                    f"fixture {name} parameter/buffer mismatch vs A "
                    f"{phase}")
        for key in ("latent_shape_match", "checkpoint_hash_match",
                    "latent_hash_match"):
            if entry.get(key) is None:
                reasons.append(f"fixture {name} {key} unobserved")
            elif entry.get(key) is not True:
                fails.append(f"fixture {name} {key} is False")
        tiling = entry.get("tiling") or {}
        if tiling.get("a_decode_tiled_calls") is None or \
                tiling.get("candidate_decode_tiled_calls") is None:
            reasons.append(f"fixture {name} tiling fallback unobserved")
        elif tiling["a_decode_tiled_calls"] != \
                tiling["candidate_decode_tiled_calls"]:
            fails.append(
                f"fixture {name} tiling fallback differs: A="
                f"{tiling['a_decode_tiled_calls']} C="
                f"{tiling['candidate_decode_tiled_calls']}")
    if fails:
        return {"gate": "FAIL", "per_fixture": per_fixture,
                "reasons": fails}
    if reasons:
        return {"gate": "PENDING", "per_fixture": per_fixture,
                "reasons": reasons}
    return {"gate": "PASS", "per_fixture": per_fixture,
            "reasons": ["all fixtures and repeats within tolerance, "
                        "FP32 input/decode observed, all parameters/"
                        "buffers match A at load, during decode and "
                        "after a real unload->reload, isolated global "
                        "FP32 vs FP16 processes"]}


# --------------------------------------------------------------------------
# Minimal stdlib WebSocket client (execution events; no new dependency)
# --------------------------------------------------------------------------

def ws_encode_frame(payload: bytes, opcode: int = 0x1,
                    mask_key: bytes = b"\x01\x02\x03\x04") -> bytes:
    """Client->server frame (masked, as RFC 6455 requires of clients)."""
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header += struct.pack(">H", length)
    else:
        header.append(0x80 | 127)
        header += struct.pack(">Q", length)
    masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return bytes(header) + mask_key + masked


def ws_decode_frames(buffer: bytes):
    """Decode complete server frames; returns (frames, remaining).

    frames are (opcode, payload_bytes). Fragmented messages are
    reassembled by the caller. Malformed/incomplete input stays in
    ``remaining`` or raises LabError on impossible lengths.
    """
    frames = []
    while True:
        if len(buffer) < 2:
            break
        b0, b1 = buffer[0], buffer[1]
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        offset = 2
        if length == 126:
            if len(buffer) < offset + 2:
                break
            (length,) = struct.unpack(">H", buffer[offset:offset + 2])
            offset += 2
        elif length == 127:
            if len(buffer) < offset + 8:
                break
            (length,) = struct.unpack(">Q", buffer[offset:offset + 8])
            offset += 8
        if length > 64 * 1024 * 1024:
            raise LabError(f"websocket frame too large: {length}")
        mask_key = b""
        if masked:
            if len(buffer) < offset + 4:
                break
            mask_key = buffer[offset:offset + 4]
            offset += 4
        if len(buffer) < offset + length:
            break
        payload = buffer[offset:offset + length]
        if masked:
            payload = bytes(b ^ mask_key[i % 4]
                            for i, b in enumerate(payload))
        frames.append((bool(b0 & 0x80), opcode, payload))
        buffer = buffer[offset + length:]
    return frames, buffer


class WsEventCollector:
    """Collect ComfyUI /ws events for one client_id in a thread.

    Connects BEFORE the prompt is posted so no executing event can be
    missed. Binary preview frames are ignored; only JSON text events
    are kept. The connection is lab-local (127.0.0.1 daemon).
    """

    def __init__(self, port: int, client_id: str):
        self.port = port
        self.client_id = client_id
        self.events = []
        self.error = None
        self._sock = None
        self._thread = None
        self._stop = threading.Event()
        self.connected = threading.Event()

    def start(self, timeout: float = 10.0):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self.connected.wait(timeout):
            raise LabError(
                f"websocket connect failed: {self.error or 'timeout'}")
        if self.error:
            raise LabError(f"websocket connect failed: {self.error}")
        return self

    def _run(self):
        try:
            sock = socket.create_connection(("127.0.0.1", self.port),
                                            timeout=10.0)
            self._sock = sock
            key = base64.b64encode(os.urandom(16)).decode()
            path = "/ws?clientId=" + urllib.parse.quote(self.client_id)
            sock.sendall((
                f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n").encode())
            buffer = b""
            while b"\r\n\r\n" not in buffer:
                chunk = sock.recv(4096)
                if not chunk:
                    raise LabError("websocket handshake closed early")
                buffer += chunk
            head, buffer = buffer.split(b"\r\n\r\n", 1)
            if b" 101" not in head.split(b"\r\n", 1)[0]:
                raise LabError(
                    f"websocket upgrade refused: {head[:200]!r}")
            self.connected.set()
            sock.settimeout(1.0)
            fragments = b""
            while not self._stop.is_set():
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buffer += chunk
                frames, buffer = ws_decode_frames(buffer)
                for fin, opcode, payload in frames:
                    if opcode == 0x9:  # ping -> pong
                        sock.sendall(ws_encode_frame(payload, opcode=0xA))
                    elif opcode == 0x8:
                        return
                    elif opcode in (0x1, 0x0):
                        fragments += payload
                        if fin:
                            self._record(fragments)
                            fragments = b""
                    # binary preview frames (0x2) are not evidence
        except Exception as exc:  # noqa: BLE001 - recorded, gate fails closed
            self.error = f"{type(exc).__name__}: {exc}"
            self.connected.set()

    def _record(self, payload: bytes):
        try:
            event = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        if isinstance(event, dict) and isinstance(event.get("type"), str):
            self.events.append(event)

    def wait_terminal(self, prompt_id: str, timeout: float):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for event in list(self.events):
                data = event.get("data") or {}
                if data.get("prompt_id") == prompt_id and event.get(
                        "type") in ("execution_success", "execution_error",
                                    "execution_interrupted"):
                    return event
            if self.error:
                return None
            time.sleep(0.05)
        return None

    def stop(self):
        self._stop.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.sendall(ws_encode_frame(b"", opcode=0x8))
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)


# --------------------------------------------------------------------------
# Isolated daemon (own port/log/PID; identical flags except VAE flag)
# --------------------------------------------------------------------------

def daemon_flags(variant: str, port: int, disable_cache: bool = False):
    flags = [
        "--port", str(port),
        "--reserve-vram", "0.4",
        VARIANTS[variant]["daemon_flag"],
        "--use-pytorch-cross-attention",
        "--preview-method", "none",
        "--disable-auto-launch",
    ]
    if disable_cache:
        # Lab daemon only; production daemon flags are untouched.
        flags.append("--cache-none")
    return flags


class IsolatedDaemon:
    def __init__(self, variant: str, out_dir: Path,
                 comfy_dir: Path = COMFY_DIR, popen=subprocess.Popen):
        self.variant = variant
        self.out_dir = out_dir
        self.comfy_dir = comfy_dir
        self._popen = popen
        self.process = None
        self.port = None
        self.cache_disabled = False

    def start(self, timeout: float = 300.0):
        if studio_daemon_active():
            raise LabError("Studio daemon active; lab never reuses or "
                           "stops it. Stop the Studio first.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        log = (self.out_dir / f"daemon_{self.variant}.log").open("ab")
        self.cache_disabled = cache_disable_supported(self.comfy_dir)
        argv = [sys.executable, str(self.comfy_dir / "main.py"),
                *daemon_flags(self.variant, self.port,
                              disable_cache=self.cache_disabled)]
        self.process = self._popen(
            argv, cwd=str(self.comfy_dir), stdout=log,
            stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise LabError(f"daemon {self.variant} exited early "
                               f"rc={self.process.returncode}")
            try:
                self._get("/system_stats", timeout=2.0)
                return self
            except Exception:
                time.sleep(1.0)
        raise LabError(f"daemon {self.variant} not ready in {timeout}s")

    def stop(self):
        # Own Popen handle only; never a shared PID file.
        process, self.process = self.process, None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except Exception:
                    process.kill(); process.wait(timeout=8)
        except Exception:
            pass

    def _get(self, path: str, timeout: float = 30.0):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}{path}",
                timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def object_info(self, node: str = VAE_NODE):
        return self._get(f"/object_info/{node}")

    def system_argv(self):
        stats = self._get("/system_stats")
        return (stats.get("system") or {}).get("argv") or []

    def run_graph(self, graph: dict, timeout: float = 600.0) -> dict:
        """Post a prompt with a bound client_id; collect WS evidence.

        The WebSocket connects before POST /prompt (body carries
        client_id, as ComfyUI expects) so executing events for this
        prompt cannot be missed. The returned history entry is
        augmented with _p3a_prompt_id/_p3a_client_id/_p3a_ws_events.
        """
        client_id = uuid.uuid4().hex
        collector = WsEventCollector(self.port, client_id).start()
        try:
            body = json.dumps(
                {"prompt": graph, "client_id": client_id}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/prompt", data=body,
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    prompt_id = json.loads(
                        resp.read().decode())["prompt_id"]
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:2000]
                raise LabError(
                    f"prompt rejected HTTP {exc.code}: {detail}") from exc
            deadline = time.monotonic() + timeout
            entry = None
            while time.monotonic() < deadline:
                history = self._get(f"/history/{prompt_id}")
                candidate = history.get(prompt_id)
                if candidate:
                    status = candidate.get("status") or {}
                    if status.get("status_str") == "error":
                        raise LabError(
                            "graph execution error: "
                            f"{status.get('messages')}")
                    if candidate.get("outputs"):
                        entry = candidate
                        break
                time.sleep(0.5)
            if entry is None:
                raise LabError(
                    f"graph {prompt_id} timed out after {timeout}s")
            # Terminal WS event may trail history by a moment; wait for
            # it (bounded) so evidence is complete, never assumed.
            collector.wait_terminal(
                prompt_id,
                timeout=max(0.0, min(10.0, deadline - time.monotonic())))
            entry = dict(entry)
            entry["_p3a_prompt_id"] = prompt_id
            entry["_p3a_client_id"] = client_id
            entry["_p3a_ws_events"] = list(collector.events)
            entry["_p3a_ws_error"] = collector.error
            return entry
        finally:
            collector.stop()


def output_files(history_entry: dict, key: str):
    files = []
    for node_out in (history_entry.get("outputs") or {}).values():
        for item in node_out.get(key) or []:
            files.append(item)
    return files


# --------------------------------------------------------------------------
# In-process probe (benchmark process only; float + dtype evidence)
# --------------------------------------------------------------------------

def explicit_fp32_vae_factory(comfy_sd, torch, sd, metadata=None):
    """Candidate C loader (lab-only): explicit dtype at construction.

    Mirrors the approved form ``comfy.sd.VAE(sd=sd, metadata=metadata,
    dtype=torch.float32)`` at ComfyUI rev 3640a9fa, where ``VAE.__init__``
    accepts ``dtype``. The reload factory is this same callable: a
    reload/offload cycle must reconstruct through it, never through a
    bare ``VAE(sd=sd)`` that would fall back to the global FP16 setting.
    """
    return comfy_sd.VAE(sd=dict(sd), metadata=metadata,
                        dtype=torch.float32)


def _tensor_sha256(tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    try:
        # numpy tobytes first: bytes(untyped_storage()) iterates
        # byte-by-byte in Python and hung the T4 probe worker for
        # >25 minutes hashing the 336 MB VAE state repeatedly.
        raw = cpu.numpy().tobytes()
    except Exception:  # noqa: BLE001 - fallback for exotic storages
        raw = bytes(cpu.untyped_storage())
    return hashlib.sha256(raw).hexdigest()


def _state_fingerprints(vae) -> dict:
    """Every parameter AND buffer: dtype, shape, exact-bytes SHA-256."""
    return {name: {"dtype": str(t.dtype), "shape": list(t.shape),
                   "sha256": _tensor_sha256(t)}
            for name, t in vae.first_stage_model.state_dict().items()}


def _dtype_hist_fingerprints(fingerprints) -> dict:
    hist = {}
    for spec in (fingerprints or {}).values():
        hist[spec["dtype"]] = hist.get(spec["dtype"], 0) + 1
    return hist


def register_lab_loader_node(comfy_sd, torch, nodes_module=None):
    """Register the temporary explicit-loader node (worker process only).

    Registration lives and dies inside the isolated C worker; nothing
    is installed into ComfyUI custom_nodes and production graphs never
    see it. The node's load() is the explicit FP32 factory.
    """
    class P3AExplicitFP32VAELoader:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"vae_name": ("STRING",)}}

        RETURN_TYPES = ("VAE",)
        FUNCTION = "load"
        CATEGORY = "p3a/lab"

        def load(self, vae_name=None, sd=None, metadata=None):
            return (explicit_fp32_vae_factory(
                comfy_sd, torch, sd, metadata),)

    registered = False
    if nodes_module is not None:
        mappings = getattr(nodes_module, "NODE_CLASS_MAPPINGS", None)
        if isinstance(mappings, dict):
            mappings["P3AExplicitFP32VAELoader"] = \
                P3AExplicitFP32VAELoader
            registered = mappings.get(
                "P3AExplicitFP32VAELoader") is P3AExplicitFP32VAELoader
    return P3AExplicitFP32VAELoader, registered


def _decode_observed(torch, vae, samples):
    """Decode observing input/weight dtype, state and tiling fallback.

    Returns (post_clamp_image, pre_clamp_raw, observed). Pre-clamp raw
    is captured by temporarily replacing process_output with identity
    in this lab worker only, then restoring it before the normal
    post-clamp decode. Tiling fallback is counted by wrapping the
    instance's tiled-decode entry points when they exist.
    """
    observed = {"tiling_calls": 0, "tiling_entry_points": []}
    tiling_originals = {}
    for attr in ("decode_tiled_", "decode_tiled"):
        original = getattr(vae, attr, None)
        if callable(original):
            observed["tiling_entry_points"].append(attr)
            tiling_originals[attr] = original

            def _counting(*args, _orig=original, **kwargs):
                observed["tiling_calls"] += 1
                return _orig(*args, **kwargs)

            setattr(vae, attr, _counting)
    state_during = {}

    def hook(module, inputs, _output):
        if state_during:
            return
        for item in inputs or ():
            if hasattr(item, "dtype"):
                observed["first_module_input_dtype"] = str(item.dtype)
                break
        for name, param in module.named_parameters(recurse=False):
            observed["first_param"] = name
            observed["first_param_dtype_during_decode"] = str(param.dtype)
            break
        state_during.update(_state_fingerprints(vae))

    handles = [m.register_forward_hook(hook)
               for m in vae.first_stage_model.modules()
               if any(True for _ in m.parameters(recurse=False))]
    original_process_output = getattr(vae, "process_output", None)
    try:
        with torch.no_grad():
            if callable(original_process_output):
                vae.process_output = lambda image: image
                try:
                    raw = vae.decode(samples.clone())
                finally:
                    vae.process_output = original_process_output
            else:
                raw = None
            image = vae.decode(samples.clone())
    finally:
        for handle in handles:
            handle.remove()
        for attr, original in tiling_originals.items():
            setattr(vae, attr, original)
    observed["hook_fired"] = bool(state_during)
    observed["state_during_decode"] = state_during
    observed["input_latent_dtype"] = str(samples.dtype)
    observed["decode_output_dtype"] = str(image.dtype)
    observed["pre_clamp_output_dtype"] = \
        str(raw.dtype) if raw is not None else None
    observed["output_shape"] = list(image.shape)
    return image, raw, observed


def _param_devices(vae):
    return sorted({str(p.device)
                   for p in vae.first_stage_model.parameters()})


def prepare_comfy_argv(comfy_dir: Path, flag: str):
    """Enable ComfyUI argv parsing BEFORE any other ComfyUI import.

    At rev 3640a9fa ``comfy/cli_args.py`` runs ``parser.parse_args()``
    only if ``comfy.options.args_parsing`` is True; it defaults to
    False, in which case ``parse_args([])`` silently applies defaults
    and a ``--fp16-vae``/``--fp32-vae`` placed in sys.argv has NO
    effect. Importing ``comfy.options`` first (package init only) and
    enabling parsing is therefore mandatory; returns the options
    module so the caller can record that it was enabled.
    """
    comfy_dir = Path(comfy_dir)
    sys.argv = [str(comfy_dir / "main.py"), flag]
    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    import comfy.options as comfy_options
    comfy_options.enable_args_parsing(True)
    return comfy_options


def _patcher_loaded(model_management, patcher) -> bool:
    """True iff this exact patcher is in ComfyUI's loaded-models list."""
    loaded = getattr(model_management, "loaded_models", None)
    if not callable(loaded):
        return False
    return any(m is patcher for m in loaded())


def _patcher_loaded_size(patcher):
    size = getattr(patcher, "loaded_size", None)
    if not callable(size):
        return None
    try:
        return int(size())
    except Exception:  # noqa: BLE001 - evidence only
        return None


def _probe_worker_main() -> int:
    """Isolated A/C probe worker; config arrives via environment.

    Args parsing is enabled and sys.argv carries the real global VAE
    flag BEFORE any other ComfyUI import, and the parsed values plus
    effective global vae_dtype are verified against the role, so A
    truly runs global FP32 and C truly runs global FP16 in separate
    processes. (Argv alone is ignored at rev 3640a9fa unless
    ``comfy.options.enable_args_parsing(True)`` runs first.)
    """
    config = json.loads(os.environ["P3A_PROBE_CONFIG"])
    role = config["role"]
    flag = "--fp32-vae" if role == "a" else "--fp16-vae"
    comfy_dir = Path(config["comfy_dir"])
    result = {"role": role, "global_flag": flag, "available": False,
              "fixtures": {}}
    arrays = {}
    try:
        comfy_options = prepare_comfy_argv(comfy_dir, flag)
        result["args_parsing_enabled"] = bool(
            comfy_options.args_parsing)
        import numpy as np
        import torch
        from comfy import model_management, sd as comfy_sd
        from comfy.cli_args import args as comfy_args
        from safetensors import safe_open
        from safetensors.torch import load_file
        result["parsed_fp32_vae"] = bool(
            getattr(comfy_args, "fp32_vae", False))
        result["parsed_fp16_vae"] = bool(
            getattr(comfy_args, "fp16_vae", False))
        result["global_vae_dtype"] = str(
            model_management.vae_dtype())
        expected = (True, False, "torch.float32") if role == "a" \
            else (False, True, "torch.float16")
        actual = (result["parsed_fp32_vae"],
                  result["parsed_fp16_vae"],
                  result["global_vae_dtype"])
        if actual != expected:
            raise LabError(
                f"global VAE flag {flag} did not take effect: "
                f"parsed fp32_vae/fp16_vae/global_vae_dtype="
                f"{actual}, expected {expected}")
        try:
            import nodes as nodes_module
        except Exception:  # noqa: BLE001
            nodes_module = None
        vae_path = Path(config["vae_path"])
        result["checkpoint_sha256"] = sha256_file(vae_path)
        sd = load_file(str(vae_path))
        with safe_open(str(vae_path), framework="pt") as handle:
            metadata = handle.metadata()
        loader_cls, registered = (None, False)
        if role == "c":
            loader_cls, registered = register_lab_loader_node(
                comfy_sd, torch, nodes_module)
        result["reload_factory_registered"] = registered
        repeats = int(config.get("repeats") or 3)
        for fixture, latent_path in config["latent_paths"].items():
            latent_path = Path(latent_path)
            latent = load_file(str(latent_path))
            samples = latent.get("latent_tensor", latent.get("samples"))
            if samples is None:
                raise LabError(f"no latent tensor in {latent_path.name}")
            entry = {
                "latent_sha256": sha256_file(latent_path),
                "latent_shape": list(samples.shape),
                "latent_dtype": str(samples.dtype),
                "variants": {},
            }
            builders = {}
            if role == "a":
                # dtype=None: the verified global --fp32-vae setting
                # decides, exactly like VAELoader in the A daemon.
                builders["a_fp32"] = lambda: comfy_sd.VAE(
                    sd=dict(sd), metadata=metadata)
            else:
                builders["b_fp16_then_compute_fp32"] = lambda: _b_clone(
                    comfy_sd, torch, sd, metadata)
                builders["c_explicit_fp32_loader"] = lambda: \
                    loader_cls().load(sd=dict(sd), metadata=metadata)[0]
            for label, build in builders.items():
                vae = build()
                variant = {
                    "configured_vae_dtype": str(
                        getattr(vae, "vae_dtype", None)),
                    "patcher_class": type(
                        getattr(vae, "patcher", None)).__name__,
                    "patcher_is_dynamic": bool(
                        vae.patcher.is_dynamic())
                    if getattr(vae, "patcher", None) is not None
                    and hasattr(vae.patcher, "is_dynamic") else None,
                    "state_at_load": _state_fingerprints(vae),
                    "repeats": [],
                }
                variant["state_dtype_histogram"] = \
                    _dtype_hist_fingerprints(variant["state_at_load"])
                n_repeats = repeats if label != \
                    "b_fp16_then_compute_fp32" else 1
                for rep in range(n_repeats):
                    image, raw, observed = _decode_observed(
                        torch, vae, samples)
                    variant["repeats"].append(observed)
                    prefix = f"{label}_{fixture}_r{rep}"
                    arrays[prefix + "_post_clamp"] = \
                        image.detach().cpu().float().numpy()
                    if raw is not None:
                        arrays[prefix + "_pre_clamp_raw"] = \
                            raw.detach().cpu().float().numpy()
                if label == "c_explicit_fp32_loader":
                    # Real unload -> reload through ComfyUI model
                    # management, proven by observed transitions: the
                    # exact patcher must be in loaded_models() before,
                    # leave it on unload_all_models(), and re-enter on
                    # the post-reload decode (load_models_gpu inside
                    # VAE.decode). A no-op unload (e.g. patcher never
                    # registered) yields loaded_after_unload=True and
                    # the gate refuses to call it real.
                    patcher = vae.patcher
                    patcher_id_before = id(patcher)
                    devices_before = _param_devices(vae)
                    loaded_before = _patcher_loaded(
                        model_management, patcher)
                    loaded_size_before = _patcher_loaded_size(patcher)
                    model_management.unload_all_models()
                    devices_after_unload = _param_devices(vae)
                    loaded_after_unload = _patcher_loaded(
                        model_management, patcher)
                    loaded_size_after_unload = _patcher_loaded_size(
                        patcher)
                    image, raw, observed = _decode_observed(
                        torch, vae, samples)
                    variant["unload_reload"] = {
                        "unload_api": "comfy.model_management."
                                      "unload_all_models",
                        "devices_before_unload": devices_before,
                        "devices_after_unload": devices_after_unload,
                        "devices_after_reload_decode":
                            _param_devices(vae),
                        "patcher_id_before_unload": patcher_id_before,
                        "patcher_id_after_reload": id(vae.patcher),
                        "same_patcher_object":
                            id(vae.patcher) == patcher_id_before,
                        "loaded_before_unload": loaded_before,
                        "loaded_after_unload": loaded_after_unload,
                        "loaded_after_reload_decode": _patcher_loaded(
                            model_management, vae.patcher),
                        "loaded_size_before_unload":
                            loaded_size_before,
                        "loaded_size_after_unload":
                            loaded_size_after_unload,
                        "loaded_size_after_reload_decode":
                            _patcher_loaded_size(vae.patcher),
                        "post_reload_observed": observed,
                        "state_after_reload": _state_fingerprints(vae),
                    }
                    prefix = f"{label}_{fixture}_post_reload"
                    arrays[prefix + "_post_clamp"] = \
                        image.detach().cpu().float().numpy()
                    if raw is not None:
                        arrays[prefix + "_pre_clamp_raw"] = \
                            raw.detach().cpu().float().numpy()
                entry["variants"][label] = variant
            result["fixtures"][fixture] = entry
        result["available"] = True
    except Exception as exc:  # noqa: BLE001 - evidence, not a crash
        import traceback
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback_tail"] = traceback.format_exc()[-3000:]
    out_json = Path(config["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if arrays:
        import numpy as np
        np.savez_compressed(config["out_npz"], **arrays)
        result["arrays_file"] = Path(config["out_npz"]).name
    out_json.write_text(json.dumps(result), encoding="utf-8")
    return 0 if result["available"] else 3


def _b_clone(comfy_sd, torch, sd, metadata):
    # dtype=None under the verified global --fp16-vae setting, like
    # VAELoader in the B daemon; then compute-dtype upcast on a clone,
    # mirroring VAEComputeDtype(fp32).
    vae = comfy_sd.VAE(sd=dict(sd), metadata=metadata).clone()
    vae.vae_dtype = torch.float32
    vae.patcher.set_model_compute_dtype(torch.float32)
    return vae


def _scaled_metrics(a_array, b_array):
    """Float post-clamp metrics scaled by 255. NOT actual PNG metrics."""
    metrics = compare_arrays(a_array, b_array)
    return {
        "units": "float_post_clamp_scaled_255_not_png",
        "mae": metrics["mae"] * 255.0,
        "max_abs": metrics["max_abs"] * 255.0,
        "rmse": metrics["rmse"] * 255.0,
        "psnr_db": metrics["psnr_db"],
        "shape": metrics["shape"],
        "shape_match": True,
        "nan_inf": metrics["nan_inf"],
        "channel_stats": metrics["channel_stats"],
    }


def probe_isolated(vae_path: Path, latent_files: dict, out_dir: Path,
                   comfy_dir: Path = COMFY_DIR, repeats: int = 3,
                   popen=subprocess.Popen) -> dict:
    """Spawn isolated A (global FP32) and C (global FP16) workers.

    ``latent_files`` maps fixture name -> latent Path (identical files
    for both workers; hashes verified parent-side and worker-side).
    Returns combined per-fixture evidence; unavailable ComfyUI yields
    {"available": False, ...} and the gate stays PENDING.
    """
    comfy_dir = Path(comfy_dir)
    if not (comfy_dir / "main.py").is_file():
        return {"available": False,
                "error": f"ComfyUI main.py not found under {comfy_dir}"}
    probe_dir = Path(out_dir) / "probe-workers"
    probe_dir.mkdir(parents=True, exist_ok=True)
    workers = {}
    for role in ("a", "c"):
        config = {
            "role": role, "comfy_dir": str(comfy_dir),
            "vae_path": str(vae_path),
            "latent_paths": {name: str(path)
                             for name, path in latent_files.items()},
            "repeats": repeats,
            "out_json": str(probe_dir / f"worker_{role}.json"),
            "out_npz": str(probe_dir / f"worker_{role}.npz"),
        }
        env = dict(os.environ)
        env["P3A_PROBE_CONFIG"] = json.dumps(config)
        env["P3A_PROBE_WORKER"] = "1"
        proc = popen([sys.executable, str(Path(__file__).resolve())],
                     env=env, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
        try:
            stdout, _ = proc.communicate(timeout=1800)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, _ = proc.communicate()
            workers[role] = {"available": False,
                             "error": "probe worker timed out",
                             "stdout_tail": (stdout or "")[-2000:]}
            continue
        out_json = Path(config["out_json"])
        if out_json.is_file():
            workers[role] = json.loads(
                out_json.read_text(encoding="utf-8"))
        else:
            workers[role] = {"available": False,
                             "error": f"worker rc={proc.returncode}, "
                                      "no result json"}
        workers[role]["stdout_tail"] = (stdout or "")[-2000:]
        workers[role]["returncode"] = proc.returncode
    if not all(w.get("available") for w in workers.values()):
        return {"available": False, "workers": workers,
                "error": "; ".join(
                    f"{role}: {w.get('error')}"
                    for role, w in workers.items()
                    if not w.get("available"))}
    import numpy as np
    arrays = {}
    for role in ("a", "c"):
        npz = probe_dir / f"worker_{role}.npz"
        if npz.is_file():
            with np.load(npz) as data:
                arrays.update({k: data[k] for k in data.files})
    combined = {
        "available": True,
        "workers": {role: {k: v for k, v in w.items()
                           if k != "fixtures"}
                    for role, w in workers.items()},
        "fixtures": {},
    }
    a_worker, c_worker = workers["a"], workers["c"]
    for fixture in latent_files:
        a_entry = (a_worker.get("fixtures") or {}).get(fixture) or {}
        c_entry = (c_worker.get("fixtures") or {}).get(fixture) or {}
        a_var = (a_entry.get("variants") or {}).get("a_fp32") or {}
        b_var = (c_entry.get("variants") or {}).get(
            "b_fp16_then_compute_fp32") or {}
        c_var = (c_entry.get("variants") or {}).get(
            "c_explicit_fp32_loader") or {}
        a_state = a_var.get("state_at_load") or {}

        def state_match(other):
            if not a_state or not other:
                return None
            return compare_state_fingerprints(a_state, other)["match"]

        def repeat_metrics(label, count):
            rows = []
            base = arrays.get(f"a_fp32_{fixture}_r0_post_clamp")
            for rep in range(count):
                arr = arrays.get(f"{label}_{fixture}_r{rep}_post_clamp")
                raw = arrays.get(f"{label}_{fixture}_r{rep}_pre_clamp_raw")
                a_raw = arrays.get(f"a_fp32_{fixture}_r0_pre_clamp_raw")
                if base is None or arr is None:
                    rows.append(None)
                    continue
                if list(base.shape) != list(arr.shape):
                    rows.append({"mae": float("inf"),
                                 "max_abs": float("inf"),
                                 "shape_match": False,
                                 "nan_inf": {}})
                    continue
                row = _scaled_metrics(base[0], arr[0])
                if raw is not None and a_raw is not None and \
                        list(raw.shape) == list(a_raw.shape):
                    row["pre_clamp_raw"] = compare_arrays(
                        a_raw[0], raw[0])
                rows.append(row)
            return rows

        aa_rows = []
        base = arrays.get(f"a_fp32_{fixture}_r0_post_clamp")
        for rep in range(repeats):
            arr = arrays.get(f"a_fp32_{fixture}_r{rep}_post_clamp")
            aa_rows.append(
                _scaled_metrics(base[0], arr[0])
                if base is not None and arr is not None
                and list(base.shape) == list(arr.shape) else None)
        post_arr = arrays.get(
            f"c_explicit_fp32_loader_{fixture}_post_reload_post_clamp")
        post_metrics = _scaled_metrics(base[0], post_arr[0]) \
            if base is not None and post_arr is not None \
            and list(base.shape) == list(post_arr.shape) else None
        unload = c_var.get("unload_reload") or {}
        c_repeats = c_var.get("repeats") or []
        a_repeats = a_var.get("repeats") or []
        combined["fixtures"][fixture] = {
            "latent_sha256_a_worker": a_entry.get("latent_sha256"),
            "latent_sha256_c_worker": c_entry.get("latent_sha256"),
            "latent_shape": a_entry.get("latent_shape"),
            "latent_shape_c_worker": c_entry.get("latent_shape"),
            "aa_repeats": aa_rows,
            "ac_repeats": repeat_metrics(
                "c_explicit_fp32_loader", repeats),
            "ac_post_reload": post_metrics,
            "b_metrics": repeat_metrics(
                "b_fp16_then_compute_fp32", 1),
            "state_checks": {
                "at_load": state_match(c_var.get("state_at_load")),
                "during_decode": all(
                    state_match(r.get("state_during_decode")) is True
                    for r in c_repeats) if c_repeats else None,
                # Fingerprints observed DURING the post-reload decode
                # itself, not only after it finished.
                "during_post_reload_decode": state_match(
                    (unload.get("post_reload_observed") or {}).get(
                        "state_during_decode")),
                "after_reload": state_match(
                    unload.get("state_after_reload")),
            },
            "state_comparisons": {
                "c_at_load": compare_state_fingerprints(
                    a_state, c_var.get("state_at_load") or {}),
                "b_at_load": compare_state_fingerprints(
                    a_state, b_var.get("state_at_load") or {}),
            },
            "b_state_match": state_match(b_var.get("state_at_load")),
            "a_input_dtype": (a_repeats[0].get("input_latent_dtype")
                              if a_repeats else None),
            "candidate_input_dtype": (
                c_repeats[0].get("input_latent_dtype")
                if c_repeats else None),
            "a_decode_dtype": (a_repeats[0].get("decode_output_dtype")
                               if a_repeats else None),
            "candidate_decode_dtype": (
                c_repeats[0].get("decode_output_dtype")
                if c_repeats else None),
            "candidate_post_reload_decode_dtype": (
                (unload.get("post_reload_observed") or {}).get(
                    "decode_output_dtype")),
            "candidate_post_reload_input_dtype": (
                (unload.get("post_reload_observed") or {}).get(
                    "first_module_input_dtype")),
            "candidate_post_reload_first_param_dtype": (
                (unload.get("post_reload_observed") or {}).get(
                    "first_param_dtype_during_decode")),
            "a_repeat_dtypes": [
                {k: r.get(k) for k in (
                    "input_latent_dtype", "first_module_input_dtype",
                    "first_param_dtype_during_decode",
                    "decode_output_dtype")} for r in a_repeats],
            "candidate_repeat_dtypes": [
                {k: r.get(k) for k in (
                    "input_latent_dtype", "first_module_input_dtype",
                    "first_param_dtype_during_decode",
                    "decode_output_dtype")} for r in c_repeats],
            "tiling": {
                "a_decode_tiled_calls": sum(
                    r.get("tiling_calls") or 0 for r in a_repeats)
                if a_repeats else None,
                "candidate_decode_tiled_calls": sum(
                    r.get("tiling_calls") or 0 for r in c_repeats)
                if c_repeats else None,
            },
            "unload_reload": {k: v for k, v in unload.items()
                              if k not in ("state_after_reload",
                                           "post_reload_observed")},
            "variants": {
                label: {k: v for k, v in var.items()
                        if k not in ("state_at_load", "repeats",
                                     "unload_reload")}
                for label, var in (("a_fp32", a_var),
                                   ("b_fp16_then_compute_fp32", b_var),
                                   ("c_explicit_fp32_loader", c_var))},
        }
    return combined


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_lab(args) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vae_path = resolve_vae_path(Path(args.models_dir))
    results = {
        "lab": "p3a_vae_precision_parity",
        "comfyui_rev_expected": COMFYUI_REV,
        "vae_file": VAE_FILENAME,
        "vae_sha256": sha256_file(vae_path),
        "vae_header": safetensors_header(vae_path),
        "sizes": args.sizes,
        "repeats": args.repeats,
        "variants": VARIANTS,
        "fixtures": {},
        "decodes": [],
        "failures": [],
        "gate": {"gate": "PENDING", "reasons": ["not run yet"]},
        "notes": [
            "Synthetic decode parity only; real MOSS end-to-end visual "
            "quality requires separate P3B validation.",
            "No daemon-transition speedup is claimed by P3A.",
        ],
    }
    write_results_atomic(out_dir, results)
    comfy_dir = Path(args.comfy_dir)
    input_dir = comfy_dir / "input"
    output_dir = comfy_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    size = args.sizes[0]
    try:
        # Fixtures: synthetic images -> encode ONCE in variant A.
        images = synthetic_fixture_images(size)
        latent_files = {}
        daemon = IsolatedDaemon("a_fp32_vae", out_dir, comfy_dir).start()
        try:
            results["daemon_a_argv"] = daemon.system_argv()
            for name, image in images.items():
                img_name = f"p3a_{name}_{size}.png"
                image.save(input_dir / img_name)
                entry = daemon.run_graph(build_encode_graph(
                    img_name, f"p3a_latent_{name}_{size}"))
                saved = output_files(entry, "latents") or \
                    output_files(entry, "files")
                if not saved:
                    raise LabError(f"encode {name}: no latent output")
                latent_name = saved[0]["filename"]
                latent_path = output_dir / saved[0].get("subfolder", "") \
                    / latent_name
                # SaveLatent writes to output/ but LoadLatent only
                # accepts files under input/; stage an identical copy
                # (SHA verified below and again before variant B).
                staged = input_dir / latent_name
                if staged.resolve() != latent_path.resolve():
                    shutil.copyfile(latent_path, staged)
                latent_path = staged
                latent_files[name] = (latent_name, latent_path)
                results["fixtures"][name] = {
                    "image": img_name, "latent": latent_name,
                    "latent_sha256": sha256_file(latent_path),
                    "expected_latent_shape": latent_shape(size),
                    "kind": "synthetic_encode_once_variant_a",
                }
            # A decodes (cold first, then warm repeats for A-vs-A).
            for name, (latent_name, _) in latent_files.items():
                for rep in range(args.repeats):
                    results["decodes"].append(_decode_once(
                        daemon, "a_fp32_vae", name, latent_name,
                        output_dir, out_dir, cold=(rep == 0), repeat=rep))
                    write_results_atomic(out_dir, results)
        finally:
            daemon.stop()
        # B decodes on the identical latent files.
        daemon = IsolatedDaemon(
            "b_fp16_vae_compute_fp32", out_dir, comfy_dir).start()
        try:
            results["daemon_b_argv"] = daemon.system_argv()
            schema = parse_vae_compute_dtype_schema(daemon.object_info())
            results["vae_compute_dtype_schema"] = schema
            require_schema(schema)
            for name, (latent_name, latent_path) in latent_files.items():
                if sha256_file(latent_path) != \
                        results["fixtures"][name]["latent_sha256"]:
                    raise LabError(f"latent {name} changed between "
                                   "variants; refusing comparison")
                for rep in range(args.repeats):
                    results["decodes"].append(_decode_once(
                        daemon, "b_fp16_vae_compute_fp32", name,
                        latent_name, output_dir, out_dir, cold=(rep == 0),
                        repeat=rep))
                    write_results_atomic(out_dir, results)
        finally:
            daemon.stop()
        if args.probe_inprocess:
            # Isolated A (global FP32) and C (global FP16) worker
            # processes over every fixture and repeat; identical
            # latent files, hashes re-verified before spawning.
            for name, (_, latent_path) in latent_files.items():
                if sha256_file(latent_path) != \
                        results["fixtures"][name]["latent_sha256"]:
                    raise LabError(f"latent {name} changed before probe")
            results["probe"] = probe_isolated(
                vae_path,
                {name: path for name, (_, path) in latent_files.items()},
                out_dir, comfy_dir, repeats=args.repeats)
        results["comparison"] = _compare_decodes(results, out_dir)
        results["gate"] = evaluate_gate(_gate_evidence(results))
        results["gate_c"] = evaluate_candidate_gate(
            _candidate_gate_evidence(results))
    except (LabError, OSError) as exc:
        results["failures"].append(f"{type(exc).__name__}: {exc}")
        results["gate"] = evaluate_gate(_gate_evidence(results))
        results["gate_c"] = evaluate_candidate_gate(
            _candidate_gate_evidence(results))
    write_results_atomic(out_dir, results)
    return results


def _decode_once(daemon, variant, fixture, latent_name, output_dir,
                 out_dir, cold, repeat=0):
    sampler = perf.ResourceSampler()
    sampler.start()
    started = time.monotonic()
    try:
        entry = daemon.run_graph(build_decode_graph(
            latent_name, variant,
            save_prefix=unique_save_prefix(variant, fixture, repeat)))
    finally:
        resources = sampler.stop()
    elapsed = time.monotonic() - started
    evidence = execution_evidence(
        entry, ws_events=entry.get("_p3a_ws_events"),
        prompt_id=entry.get("_p3a_prompt_id"),
        client_id=entry.get("_p3a_client_id"),
        cache_disabled=bool(getattr(daemon, "cache_disabled", False)))
    if entry.get("_p3a_ws_error"):
        evidence["ws_error"] = entry["_p3a_ws_error"]
    # Every repeat, including A-vs-A, must be a real re-decode.
    require_decode_executed(evidence)
    images = output_files(entry, "images")
    if not images:
        raise LabError(f"decode {variant}/{fixture}: no image output")
    src = output_dir / images[0].get("subfolder", "") / images[0]["filename"]
    data = src.read_bytes()
    dest = out_dir / f"{variant}_{fixture}_r{repeat}_{images[0]['filename']}"
    dest.write_bytes(data)
    return {
        "variant": variant, "fixture": fixture, "cold": cold,
        "phase": "cold" if cold else "warm", "repeat": repeat,
        "latency_s": elapsed, "png": dest.name,
        "png_sha256": hashlib.sha256(data).hexdigest(),
        "execution": evidence,
        "cache_disabled": bool(getattr(daemon, "cache_disabled", False)),
        "resources": resources,
    }


def _compare_decodes(results, out_dir):
    comparison = {}
    for fixture in results["fixtures"]:
        a_rows = [d for d in results["decodes"]
                  if d["variant"] == "a_fp32_vae"
                  and d["fixture"] == fixture]
        b_rows = [d for d in results["decodes"]
                  if d["variant"] == "b_fp16_vae_compute_fp32"
                  and d["fixture"] == fixture]
        if len(a_rows) < 2 or not b_rows:
            comparison[fixture] = {"error": "insufficient paired decodes"}
            continue
        aa = compare_png_bytes((out_dir / a_rows[0]["png"]).read_bytes(),
                               (out_dir / a_rows[1]["png"]).read_bytes())
        ab = compare_png_bytes((out_dir / a_rows[0]["png"]).read_bytes(),
                               (out_dir / b_rows[0]["png"]).read_bytes())
        comparison[fixture] = {"aa_png": aa, "ab_png": ab,
                               "tolerance": derive_tolerance(aa, "png")}
    return comparison


def _gate_evidence(results):
    """B gate evidence aggregated over ALL fixtures (never first-only)."""
    probe = results.get("probe") or {}
    fixtures = probe.get("fixtures") or {}
    b_matches = [f.get("b_state_match") for f in fixtures.values()]
    b_decode_dtypes = [
        ((f.get("variants") or {}).get("b_fp16_then_compute_fp32") or {})
        .get("configured_vae_dtype") for f in fixtures.values()]
    comparisons = [c for c in (results.get("comparison") or {}).values()
                   if "ab_png" in c]
    worst_ab = max((c["ab_png"] for c in comparisons),
                   key=lambda m: m["mae"], default=None)
    worst_aa = max((c["aa_png"] for c in comparisons),
                   key=lambda m: m["mae"], default=None)
    return {
        "checkpoint_match": bool(results.get("vae_sha256")),
        "latent_match": bool(results.get("fixtures")) and
        not results.get("failures"),
        "schema_supported": (results.get(
            "vae_compute_dtype_schema") or {}).get("supports_fp32"),
        "dtype_evidence": {
            "a_decode_dtype": next(
                (f.get("a_decode_dtype") for f in fixtures.values()
                 if f.get("a_decode_dtype")), None),
            "b_decode_dtype": next(
                (d for d in b_decode_dtypes if d), None),
            "b_weight_storage_dtype": None,
            # Any fixture mismatch is a mismatch; all must match.
            "b_effective_weights_match_a": (
                all(m is True for m in b_matches)
                if b_matches and all(m is not None for m in b_matches)
                else None),
        },
        "aa_png": worst_aa, "ab_png": worst_ab,
        "failures": results.get("failures") or [],
    }


def _candidate_gate_evidence(results):
    """Gate-C evidence: every fixture, every repeat, post-reload.

    Metrics are float post-clamp scaled by 255 (labelled in the
    metrics themselves), never actual PNG. Checkpoint/latent hashes
    and shapes are cross-checked parent vs both workers.
    """
    probe = results.get("probe") or {}
    workers = probe.get("workers") or {}
    a_worker, c_worker = workers.get("a") or {}, workers.get("c") or {}
    fixtures = {}
    for name in EXPECTED_FIXTURES:
        entry = dict((probe.get("fixtures") or {}).get(name) or {})
        parent_latent_sha = (results.get("fixtures") or {}).get(
            name, {}).get("latent_sha256")
        entry["latent_hash_match"] = (
            entry.get("latent_sha256_a_worker") == parent_latent_sha
            and entry.get("latent_sha256_c_worker") == parent_latent_sha
        ) if parent_latent_sha and entry.get(
            "latent_sha256_a_worker") else None
        entry["checkpoint_hash_match"] = (
            a_worker.get("checkpoint_sha256") == results.get("vae_sha256")
            and c_worker.get("checkpoint_sha256")
            == results.get("vae_sha256")
        ) if results.get("vae_sha256") and a_worker.get(
            "checkpoint_sha256") else None
        entry["latent_shape_match"] = (
            entry.get("latent_shape") == entry.get("latent_shape_c_worker")
            and entry.get("latent_shape") == latent_shape(
                (results.get("sizes") or [768])[0])
        ) if entry.get("latent_shape") else None
        fixtures[name] = entry
    # Real unload->reload is derived ONLY from observed transitions
    # per fixture: exact patcher loaded before, absent after unload,
    # present again after the post-reload decode, same patcher id.
    # Missing observations -> None (PENDING); an observed no-op unload
    # -> False (FAIL). Hardcoded claims prove nothing.
    unload_rows = [(f.get("unload_reload") or {})
                   for f in fixtures.values() if f]
    transition_keys = ("loaded_before_unload", "loaded_after_unload",
                       "loaded_after_reload_decode",
                       "patcher_id_before_unload",
                       "patcher_id_after_reload")
    if not unload_rows or any(
            row.get(k) is None for row in unload_rows
            for k in transition_keys):
        real_unload = None
    else:
        real_unload = all(
            row["loaded_before_unload"] is True
            and row["loaded_after_unload"] is False
            and row["loaded_after_reload_decode"] is True
            and row["patcher_id_before_unload"]
            == row["patcher_id_after_reload"]
            for row in unload_rows)
    return {
        "checkpoint_match": bool(results.get("vae_sha256")),
        "latent_match": bool(results.get("fixtures"))
        and not results.get("failures"),
        "expected_repeats": results.get("repeats"),
        "dtype_evidence": {
            "a_global_flag": a_worker.get("global_flag"),
            "candidate_global_flag": c_worker.get("global_flag"),
            "a_args_parsing_enabled": a_worker.get(
                "args_parsing_enabled"),
            "candidate_args_parsing_enabled": c_worker.get(
                "args_parsing_enabled"),
            "a_parsed_fp32_vae": a_worker.get("parsed_fp32_vae"),
            "a_parsed_fp16_vae": a_worker.get("parsed_fp16_vae"),
            "candidate_parsed_fp32_vae": c_worker.get(
                "parsed_fp32_vae"),
            "candidate_parsed_fp16_vae": c_worker.get(
                "parsed_fp16_vae"),
            "a_global_vae_dtype": a_worker.get("global_vae_dtype"),
            "candidate_global_vae_dtype": c_worker.get(
                "global_vae_dtype"),
            "a_process_isolated": True if a_worker else None,
            "candidate_process_isolated": True if c_worker else None,
            "reload_factory_registered": c_worker.get(
                "reload_factory_registered"),
            "real_unload_reload": real_unload,
        },
        "fixtures": fixtures,
        "failures": results.get("failures") or [],
    }



def main(argv=None) -> int:
    if os.environ.get("P3A_PROBE_WORKER") == "1":
        return _probe_worker_main()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--comfy-dir", default=str(COMFY_DIR))
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--sizes", default="768",
                        help="768 first; 1024 only with VRAM headroom")
    parser.add_argument("--repeats", type=int, default=3,
                        help="paired decodes per variant (>=3 warm target)")
    parser.add_argument("--probe-inprocess", action="store_true",
                        help="float/dtype probe inside this process")
    args = parser.parse_args(argv)
    args.sizes = [int(s) for s in str(args.sizes).split(",") if s.strip()]
    if args.sizes and args.sizes[0] != 768:
        print("P3A runs 768 first; refusing other first size.")
        return 2
    if len(args.sizes) > 1:
        print("1024 is a separate follow-up run after 768 headroom is "
              "observed; run 768 only in this invocation.")
        return 2
    results = run_lab(args)
    print(json.dumps({"gate": results["gate"],
                      "failures": results["failures"]}, indent=2))
    return 0 if results["gate"]["gate"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
