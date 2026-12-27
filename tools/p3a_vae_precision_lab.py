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
       (P3A.1; in-process probe only, no permanent node, no monkey-patch
       of the global flag). B already FAILED on T4 (weights rounded at
       load); C is unproven until a separately approved T4 run.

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
import time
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


def execution_evidence(history_entry: dict,
                       decode_node: str = DECODE_NODE_ID) -> dict:
    """Executed vs cached node IDs from a ComfyUI history entry.

    A repeat that ComfyUI serves from its execution cache is not a
    re-decode: A-vs-A repeatability and warm latency would be fiction.
    """
    status = (history_entry or {}).get("status") or {}
    cached, executed = [], []
    for message in status.get("messages") or []:
        if not (isinstance(message, (list, tuple)) and len(message) == 2
                and isinstance(message[1], dict)):
            continue
        kind, payload = message
        nodes = [str(n) for n in payload.get("nodes") or []]
        if kind == "execution_cached":
            cached.extend(nodes)
        elif kind in ("execution_success", "executed"):
            executed.extend(nodes)
    outputs = (history_entry or {}).get("outputs") or {}
    return {
        "cached_nodes": sorted(set(cached)),
        "executed_nodes": sorted(set(executed)),
        "decode_node": str(decode_node),
        "decode_cached": str(decode_node) in cached,
        # Output presence alone never proves execution; only an explicit
        # executed record does. Absence of a cached record is recorded
        # separately so old ComfyUI builds stay PENDING, not PASS.
        "decode_executed": str(decode_node) in executed,
        "has_outputs": bool(outputs),
    }


def require_decode_executed(evidence: dict) -> None:
    if evidence.get("decode_cached"):
        raise LabError(
            "false cache hit: VAEDecode node "
            f"{evidence.get('decode_node')} served from execution cache; "
            "repeat is not a re-decode")
    if not evidence.get("decode_executed"):
        raise LabError(
            "decode execution unproven: no executed record for VAEDecode "
            f"node {evidence.get('decode_node')} in history status")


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


def evaluate_candidate_gate(evidence: dict) -> dict:
    """Per-fixture gate for candidate C (and re-checks of B).

    Every expected fixture is compared, not just the worst MAE.
    Missing fixture, incomplete metrics or missing dtype evidence is
    PENDING; NaN/Inf, max-error or MAE outside the unchanged
    pre-registered tolerance, non-FP32 decode dtype, or any
    parameter/buffer mismatch (at load, during decode, or after
    reload) is FAIL.
    """
    if evidence.get("failures"):
        return {"gate": "PENDING",
                "reasons": [f"recorded failure: {f}"
                            for f in evidence["failures"]]}
    reasons = []
    for key in ("checkpoint_match", "latent_match"):
        if evidence.get(key) is not True:
            reasons.append(f"{key} not proven")
    dtype_ev = evidence.get("dtype_evidence") or {}
    for key in ("a_decode_dtype", "candidate_decode_dtype",
                "candidate_state_match", "candidate_state_match_during_decode",
                "candidate_state_match_after_reload",
                "reload_factory_preserves_dtype"):
        if dtype_ev.get(key) is None:
            reasons.append(f"{key} unobserved")
    cand_dtype = str(dtype_ev.get("candidate_decode_dtype") or "")
    if cand_dtype and not (cand_dtype.endswith("float32")
                           or cand_dtype == "fp32"):
        return {"gate": "FAIL",
                "reasons": [f"candidate decode dtype is {cand_dtype}, "
                            "not fp32"]}
    for key in ("candidate_state_match",
                "candidate_state_match_during_decode",
                "candidate_state_match_after_reload",
                "reload_factory_preserves_dtype"):
        if dtype_ev.get(key) is False:
            return {"gate": "FAIL",
                    "reasons": [f"{key} is False (parameter/buffer or "
                                "reload dtype mismatch vs A)"]}
    fixtures = evidence.get("fixtures") or {}
    per_fixture = {}
    for name in EXPECTED_FIXTURES:
        entry = fixtures.get(name)
        if not entry:
            reasons.append(f"fixture {name} missing")
            continue
        aa, ac = entry.get("aa_png"), entry.get("ac_png")
        if not aa or not ac or "mae" not in aa or "max_abs" not in aa \
                or "mae" not in ac or "max_abs" not in ac:
            reasons.append(f"fixture {name} metrics incomplete")
            continue
        tol = derive_tolerance(aa, "png")
        per_fixture[name] = {"tolerance": tol, "ac_png": ac}
        nan_inf = ac.get("nan_inf") or {}
        if any(nan_inf.values()):
            return {"gate": "FAIL", "per_fixture": per_fixture,
                    "reasons": [f"fixture {name} NaN/Inf: {nan_inf}"]}
        if ac["mae"] > tol["mae"] or ac["max_abs"] > tol["max_abs"]:
            return {"gate": "FAIL", "per_fixture": per_fixture,
                    "reasons": [f"fixture {name} mae={ac['mae']} "
                                f"max={ac['max_abs']} outside unchanged "
                                f"pre-registered tolerance {tol}"]}
    if reasons:
        return {"gate": "PENDING", "per_fixture": per_fixture,
                "reasons": reasons}
    return {"gate": "PASS", "per_fixture": per_fixture,
            "reasons": ["all fixtures within tolerance, FP32 decode "
                        "observed, all parameters/buffers match A at "
                        "load, during decode and after reload"]}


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
        body = json.dumps({"prompt": graph}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/prompt", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                prompt_id = json.loads(resp.read().decode())["prompt_id"]
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:2000]
            raise LabError(
                f"prompt rejected HTTP {exc.code}: {body}") from exc
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            history = self._get(f"/history/{prompt_id}")
            entry = history.get(prompt_id)
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise LabError(
                        f"graph execution error: {status.get('messages')}")
                if entry.get("outputs"):
                    return entry
            time.sleep(0.5)
        raise LabError(f"graph {prompt_id} timed out after {timeout}s")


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


def _state_snapshot(vae):
    return {n: t.detach().cpu().clone()
            for n, t in vae.first_stage_model.state_dict().items()}


def _dtype_hist(state):
    hist = {}
    for tensor in state.values():
        hist[str(tensor.dtype)] = hist.get(str(tensor.dtype), 0) + 1
    return hist


def _decode_observed(torch, vae, samples):
    """Decode while observing parameter dtype inside the forward pass."""
    observed = {}

    def hook(module, _inputs, _output):
        for name, param in module.named_parameters(recurse=False):
            observed.setdefault("first_param", name)
            observed["first_param_dtype_during_decode"] = str(param.dtype)
            break

    handles = [m.register_forward_hook(hook)
               for m in vae.first_stage_model.modules()
               if any(True for _ in m.parameters(recurse=False))]
    try:
        with torch.no_grad():
            image = vae.decode(samples.clone())
    finally:
        for handle in handles:
            handle.remove()
    observed["hook_fired"] = bool(observed)
    return image, observed


def probe_inprocess(vae_path: Path, latent_path: Path,
                    comfy_dir: Path = COMFY_DIR) -> dict:
    """Decode one fixed latent A/B/C inside this process.

    A: explicit FP32 (global FP32 equivalent). B: FP16 load then
    compute-FP32 clone (known FAIL). C: explicit FP32 loader under a
    global FP16 setting, plus a reload through the same factory.
    Records all-parameter+buffer state equality vs A at load, during
    decode (forward hook) and after reload. Actual dtype evidence
    only; log lines and output dtype alone prove nothing.
    """
    try:
        sys.path.insert(0, str(comfy_dir))
        import torch
        from comfy import sd as comfy_sd
        from safetensors import safe_open
        from safetensors.torch import load_file
    except Exception as exc:  # noqa: BLE001 - evidence, not a crash
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        sd = load_file(str(vae_path))
        with safe_open(str(vae_path), framework="pt") as handle:
            metadata = handle.metadata()
        latent = load_file(str(latent_path))
        samples = latent.get("latent_tensor", latent.get("samples"))
        if samples is None:
            return {"available": False,
                    "error": f"no latent tensor in {latent_path.name}: "
                             f"{sorted(latent)}"}
        builders = {
            "a_fp32": lambda: comfy_sd.VAE(
                sd=dict(sd), metadata=metadata, dtype=torch.float32),
            "b_fp16_then_compute_fp32": lambda: _b_clone(
                comfy_sd, torch, sd, metadata),
            "c_explicit_fp32_loader": lambda: explicit_fp32_vae_factory(
                comfy_sd, torch, sd, metadata),
        }
        results, states = {}, {}
        for label, build in builders.items():
            vae = build()
            state_at_load = _state_snapshot(vae)
            image, observed = _decode_observed(torch, vae, samples)
            state_during = _state_snapshot(vae)
            entry = {
                "configured_vae_dtype": str(getattr(vae, "vae_dtype", None)),
                "patcher_class": type(getattr(vae, "patcher", None)).__name__,
                "state_dtype_histogram": _dtype_hist(state_at_load),
                "normalization_buffer_dtypes": {
                    n: str(t.dtype) for n, t in state_at_load.items()
                    if any(tok in n.lower()
                           for tok in ("norm", "bn", "running"))},
                "observed_during_decode": observed,
                "decode_output_dtype": str(image.dtype),
                "float": image.detach().cpu().float().numpy(),
            }
            if label.startswith("c_"):
                # Reload/offload cycle: drop the instance, reconstruct
                # only through the explicit factory, decode again.
                del vae
                reloaded = explicit_fp32_vae_factory(
                    comfy_sd, torch, sd, metadata)
                state_reload = _state_snapshot(reloaded)
                image2, observed2 = _decode_observed(
                    torch, reloaded, samples)
                entry["reload"] = {
                    "factory": "explicit_fp32_vae_factory",
                    "configured_vae_dtype": str(
                        getattr(reloaded, "vae_dtype", None)),
                    "state_dtype_histogram": _dtype_hist(state_reload),
                    "observed_during_decode": observed2,
                    "decode_output_dtype": str(image2.dtype),
                    "float": image2.detach().cpu().float().numpy(),
                }
                states[label + "_after_reload"] = state_reload
            results[label] = entry
            states[label] = state_at_load
            states[label + "_during_decode"] = state_during
        a_state = states["a_fp32"]
        comparisons = {}
        for label in ("b_fp16_then_compute_fp32", "c_explicit_fp32_loader"):
            comparisons[label] = {
                "state_vs_a": compare_state_dicts(a_state, states[label]),
                "state_during_decode_vs_a": compare_state_dicts(
                    a_state, states[label + "_during_decode"]),
                "float_metrics_vs_a": compare_arrays(
                    results["a_fp32"]["float"][0],
                    results[label]["float"][0]),
            }
        comparisons["c_explicit_fp32_loader"]["state_after_reload_vs_a"] = \
            compare_state_dicts(
                a_state, states["c_explicit_fp32_loader_after_reload"])
        comparisons["c_explicit_fp32_loader"]["float_metrics_reload_vs_a"] = \
            compare_arrays(results["a_fp32"]["float"][0],
                           results["c_explicit_fp32_loader"]
                           ["reload"]["float"][0])
        reload_hist = results["c_explicit_fp32_loader"]["reload"][
            "state_dtype_histogram"]
        preserves = bool(reload_hist) and set(reload_hist) <= {
            "torch.float32", "torch.int64"}
        for entry in results.values():
            entry.pop("float", None)
            if "reload" in entry:
                entry["reload"].pop("float", None)
        return {
            "available": True, "variants": results,
            "comparisons": comparisons,
            "effective_weights_match_a": comparisons[
                "b_fp16_then_compute_fp32"]["state_vs_a"]["match"],
            "c_state_match_a": comparisons[
                "c_explicit_fp32_loader"]["state_vs_a"]["match"],
            "c_state_match_during_decode": comparisons[
                "c_explicit_fp32_loader"]
                ["state_during_decode_vs_a"]["match"],
            "c_state_match_after_reload": comparisons[
                "c_explicit_fp32_loader"]
                ["state_after_reload_vs_a"]["match"],
            "reload_factory_preserves_dtype": preserves,
            "float_metrics": comparisons[
                "b_fp16_then_compute_fp32"]["float_metrics_vs_a"],
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _b_clone(comfy_sd, torch, sd, metadata):
    vae = comfy_sd.VAE(sd=dict(sd), metadata=metadata,
                       dtype=torch.float16).clone()
    vae.vae_dtype = torch.float32
    vae.patcher.set_model_compute_dtype(torch.float32)
    return vae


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
            # Every fixture, identical latent files; C lives here.
            results["probes"] = {}
            for name, (_, latent_path) in latent_files.items():
                if sha256_file(latent_path) != \
                        results["fixtures"][name]["latent_sha256"]:
                    raise LabError(f"latent {name} changed before probe")
                results["probes"][name] = probe_inprocess(
                    vae_path, latent_path, comfy_dir)
            results["probe"] = next(iter(results["probes"].values()), {})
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
    evidence = execution_evidence(entry)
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
    probe = results.get("probe") or {}
    variants = probe.get("variants") or {}
    dtype_evidence = {
        "a_decode_dtype": (variants.get("a_fp32") or {}).get(
            "decode_output_dtype"),
        "b_decode_dtype": (variants.get(
            "b_fp16_then_compute_fp32") or {}).get("decode_output_dtype"),
        "b_weight_storage_dtype": (variants.get(
            "b_fp16_then_compute_fp32") or {}).get("weight_storage_dtypes"),
        "b_effective_weights_match_a": probe.get(
            "effective_weights_match_a"),
    }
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
        "dtype_evidence": dtype_evidence,
        "aa_png": worst_aa, "ab_png": worst_ab,
        "failures": results.get("failures") or [],
    }


def _candidate_gate_evidence(results):
    """Gate-C evidence: per-fixture PNG parity + probe dtype/state proof.

    PNG parity for C comes from float probe metrics converted to PNG
    units only when the probe ran; otherwise fixtures stay incomplete
    and the gate is PENDING. Float MAE/max are scaled by 255, the same
    units as the pre-registered PNG floors; tolerance unchanged.
    """
    probes = results.get("probes") or {}
    comparison = results.get("comparison") or {}
    fixtures = {}
    for name in EXPECTED_FIXTURES:
        aa = (comparison.get(name) or {}).get("aa_png")
        probe = probes.get(name) or {}
        metrics = ((probe.get("comparisons") or {})
                   .get("c_explicit_fp32_loader") or {}).get(
                       "float_metrics_vs_a")
        ac = None
        if metrics:
            ac = {"mae": metrics["mae"] * 255.0,
                  "max_abs": metrics["max_abs"] * 255.0,
                  "nan_inf": metrics.get("nan_inf") or {}}
        fixtures[name] = {"aa_png": aa, "ac_png": ac}
    first = next((p for p in probes.values() if p.get("available")), {})
    variants = first.get("variants") or {}
    return {
        "checkpoint_match": bool(results.get("vae_sha256")),
        "latent_match": bool(results.get("fixtures"))
        and not results.get("failures"),
        "dtype_evidence": {
            "a_decode_dtype": (variants.get("a_fp32") or {}).get(
                "decode_output_dtype"),
            "candidate_decode_dtype": (
                variants.get("c_explicit_fp32_loader") or {}).get(
                    "decode_output_dtype"),
            "candidate_state_match": first.get("c_state_match_a"),
            "candidate_state_match_during_decode": first.get(
                "c_state_match_during_decode"),
            "candidate_state_match_after_reload": first.get(
                "c_state_match_after_reload"),
            "reload_factory_preserves_dtype": first.get(
                "reload_factory_preserves_dtype"),
        },
        "fixtures": fixtures,
        "failures": results.get("failures") or [],
    }



def main(argv=None) -> int:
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
