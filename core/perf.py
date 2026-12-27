# -*- coding: utf-8 -*-
"""P0/P1/P2 T4 performance lab: honest timings, telemetry, opt-in experiments.

Rules enforced here:
- Stage durations come only from observed monotonic marks. A stage that was
  never observed is reported as ``None`` (unavailable), never synthesized
  from a percentage of the total.
- Telemetry never imports torch/comfy_kitchen and never initializes a CUDA
  context in the Gradio process. GPU facts come from ComfyUI ``/system_stats``
  (passed in by the caller) and ``nvidia-smi`` subprocess queries.
- Resource peaks are *observed* peaks from periodic sampling, not exact
  CUDA allocator peaks.
- Stock PyTorch attention stays the default. Comfy Kitchen INT8 attention
  is opt-in per engine (MOSS, Qwen 2.1, Z-Image) and is only patched into
  the graph when the live ``/object_info/ModelAttentionBackend`` schema
  actually offers ``"comfy kitchen attention"``. That option only exists
  upstream when ``COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE`` is truthy
  (ComfyUI ``comfy_extras/nodes_model_advanced.py``), so schema presence is
  a capability signal -- but still not proof a kernel dispatched, which is
  why ``attention_effective`` stays ``"unverified"`` without log evidence.
"""

import copy
import os
import platform
import re
import subprocess
import sys
import threading
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ATTENTION_PYTORCH = "pytorch"
ATTENTION_COMFY_KITCHEN = "comfy_kitchen_int8"
CK_OPTION = "comfy kitchen attention"
PYTORCH_OPTION = "pytorch attention"
ATTENTION_NODE = "ModelAttentionBackend"
# P1 scope: only these engines may opt in. Others always keep baseline.
ATTENTION_ELIGIBLE_ENGINES = ("moss", "qwen21", "z_image")


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------

class StageTimer:
    """Monotonic marks; durations only between marks that were observed."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.marks: Dict[str, float] = {}

    def mark(self, name: str) -> float:
        now = self._clock()
        self.marks.setdefault(name, now)
        return self.marks[name]

    def remark(self, name: str) -> float:
        self.marks[name] = self._clock()
        return self.marks[name]

    def duration(self, start: str, end: str) -> Optional[float]:
        if start not in self.marks or end not in self.marks:
            return None
        delta = self.marks[end] - self.marks[start]
        return round(delta, 3) if delta >= 0 else None


def compute_stage_timings(timer: StageTimer) -> Dict[str, Optional[float]]:
    """Map observed marks to stage durations; unobserved stages stay None.

    Marks (all optional except entry/exit): ``entry``, ``daemon_ready``,
    ``prepared``, ``submitted``, ``first_executing``, ``sampler_start``,
    ``decode_start``, ``execution_end``, ``outputs_ready``.
    """
    return {
        # Validation + cold-start/restart + engine-transition guard.
        "daemon_start_sec": timer.duration("entry", "daemon_ready"),
        "prepare_sec": timer.duration("daemon_ready", "prepared"),
        # Submit -> first node executing: queue wait inside ComfyUI.
        "queue_wait_sec": timer.duration("submitted", "first_executing"),
        # Legacy stage fields, now strictly observed (None = unavailable).
        "t_stage1": timer.duration("first_executing", "sampler_start"),
        # Sampling end is only the observed decode boundary. Without it the
        # duration is unavailable; execution_end would fold in decode/save.
        "t_stage2": timer.duration("sampler_start", "decode_start"),
        "t_stage3": timer.duration("decode_start", "execution_end"),
        # First node -> execution finished: model load/encode + sampling + decode.
        "inference_sec": timer.duration("first_executing", "execution_end"),
        # History fetch + /view downloads of the finished outputs.
        "output_transfer_sec": timer.duration("execution_end", "outputs_ready"),
        "total_elapsed_sec": timer.duration("entry", "outputs_ready"),
    }


def fmt_seconds(value: Any) -> str:
    """UI formatting that keeps unavailable stages visibly unavailable."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.1f}s"
    return "n/a"


def sum_measured(values: List[Any]) -> Optional[float]:
    measured = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(measured), 3) if measured else None


def sum_measured_complete(values: List[Any]) -> Optional[float]:
    """Sum only when *every* value was observed.

    A partial sum masks an unobserved stage/item as if it took no time,
    so benchmark aggregates use this strict form: any missing value makes
    the aggregate unavailable (``None``), never a smaller partial total.
    """
    if not values or any(
            not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
        return None
    return round(sum(values), 3)


RESOURCE_PEAK_KEYS = ("ram_used_gib", "rss_gib", "cgroup_gib",
                      "vram_used_gib", "gpu_util_pct")


def aggregate_observed_peaks(resources_list: List[Any]) -> Dict[str, Any]:
    """Max observed RAM/VRAM peaks across renders/items/warm-up.

    ``unobserved`` counts, per peak key, how many entries had no observed
    value: a max over the rest is then only a lower bound, and callers
    gating on it (e.g. the 1024 safety gate) must fail closed.
    """
    peaks: Dict[str, Optional[float]] = {key: None for key in RESOURCE_PEAK_KEYS}
    unobserved = {key: 0 for key in RESOURCE_PEAK_KEYS}
    samples = 0
    for resources in resources_list:
        peak = (resources or {}).get("observed_peak") or {}
        if isinstance((resources or {}).get("samples"), int):
            samples += resources["samples"]
        for key in RESOURCE_PEAK_KEYS:
            value = peak.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                peaks[key] = value if peaks[key] is None else max(peaks[key], value)
            else:
                unobserved[key] += 1
    return {"observed_peak": peaks, "unobserved": unobserved,
            "samples": samples, "entries": len(resources_list)}


# --------------------------------------------------------------------------
# Environment snapshot (no torch import, no CUDA context)
# --------------------------------------------------------------------------

def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except Exception:
        return None


def _run(argv: List[str], timeout: float = 2.0) -> Optional[str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def nvidia_smi_gpu() -> Dict[str, Any]:
    """GPU name / driver / compute capability / utilization via nvidia-smi."""
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return {}
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 6:
        return {}
    def _num(text: str) -> Optional[float]:
        try:
            return float(text)
        except ValueError:
            return None
    return {
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "compute_capability": parts[2],
        "gpu_util_pct": _num(parts[3]),
        "vram_used_mib": _num(parts[4]),
        "vram_total_mib": _num(parts[5]),
    }


def comfyui_commit(comfy_dir: Path) -> Optional[str]:
    if not (Path(comfy_dir) / ".git").exists():
        return None
    return _run(["git", "-C", str(comfy_dir), "rev-parse", "HEAD"], timeout=5.0)


def environment_snapshot(
    comfy_dir: Path,
    system_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Versions + device facts, with explicit mismatch notes.

    Torch/CUDA versions come from package metadata and ComfyUI's own
    ``/system_stats`` payload, never from importing torch here.
    """
    stats = system_stats or {}
    system = stats.get("system", {}) if isinstance(stats, dict) else {}
    devices = stats.get("devices", []) if isinstance(stats, dict) else []
    gpu = nvidia_smi_gpu()
    device = next((d for d in devices if isinstance(d, dict) and d.get("type") not in ("cpu", "mps")), {})
    torch_version = _pkg_version("torch")
    kitchen_version = _pkg_version("comfy-kitchen") or _pkg_version("comfy_kitchen")
    mismatches: List[str] = []
    if torch_version:
        match = re.match(r"(\d+)\.(\d+)", torch_version)
        if match and (int(match.group(1)), int(match.group(2))) < (2, 7):
            mismatches.append(
                f"torch {torch_version} < 2.7.0 required by comfy-kitchen; not upgraded automatically"
            )
    driver = gpu.get("driver_version")
    if driver:
        major = re.match(r"(\d+)", driver)
        if major and int(major.group(1)) < 580:
            mismatches.append(
                f"NVIDIA driver {driver} < r580 required by comfy-kitchen CUDA wheels"
            )
    cap = gpu.get("compute_capability")
    if cap:
        try:
            major, minor = (int(p) for p in cap.split("."))
            if (major, minor) < (7, 5):
                mismatches.append(f"compute capability {cap} < SM75 required for INT8 attention")
        except ValueError:
            pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch_version,
        "torch_cuda": system.get("pytorch_version") or None,
        "comfyui_commit": comfyui_commit(Path(comfy_dir)),
        "comfyui_version": system.get("comfyui_version"),
        "comfy_kitchen": kitchen_version,
        "gpu_name": gpu.get("gpu_name") or device.get("name"),
        "driver_version": driver,
        "compute_capability": cap,
        "version_mismatches": mismatches,
    }


# --------------------------------------------------------------------------
# Resource sampling (observed peaks)
# --------------------------------------------------------------------------

def _rss_bytes(pid: int) -> Optional[int]:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _cgroup_current_bytes() -> Optional[int]:
    for candidate in ("/sys/fs/cgroup/memory.current",
                      "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(Path(candidate).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return None


class ResourceSampler:
    """Periodic RAM/RSS/cgroup + VRAM/GPU-util sampling in a daemon thread.

    Peaks are the maximum *observed* at the sampling interval; short-lived
    spikes between samples are not claimed.
    """

    def __init__(
        self,
        interval_sec: float = 0.5,
        gpu_probe: Optional[Callable[[], Dict[str, Any]]] = None,
        pids: Optional[List[int]] = None,
    ) -> None:
        self.interval_sec = max(0.1, interval_sec)
        self._gpu_probe = gpu_probe or nvidia_smi_gpu
        self._pids = pids or [os.getpid()]
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = 0
        self.peak: Dict[str, Optional[float]] = {
            "ram_used_gib": None, "rss_gib": None, "cgroup_gib": None,
            "vram_used_gib": None, "gpu_util_pct": None,
        }

    def _observe(self, key: str, value: Optional[float]) -> None:
        if value is None:
            return
        current = self.peak[key]
        self.peak[key] = value if current is None else max(current, value)

    def sample_once(self) -> None:
        self.samples += 1
        try:
            from core.memory_manager import ram_budget

            budget = ram_budget()
            if budget is not None:
                self._observe("ram_used_gib", round(budget.total - budget.available, 3))
        except Exception:
            pass
        rss = [r for r in (_rss_bytes(pid) for pid in self._pids) if r]
        if rss:
            self._observe("rss_gib", round(sum(rss) / 1024 ** 3, 3))
        cgroup = _cgroup_current_bytes()
        if cgroup:
            self._observe("cgroup_gib", round(cgroup / 1024 ** 3, 3))
        try:
            gpu = self._gpu_probe() or {}
        except Exception:
            gpu = {}
        if gpu.get("vram_used_mib") is not None:
            self._observe("vram_used_gib", round(gpu["vram_used_mib"] / 1024, 3))
        elif gpu.get("vram_used_gib") is not None:
            self._observe("vram_used_gib", gpu["vram_used_gib"])
        self._observe("gpu_util_pct", gpu.get("gpu_util_pct"))

    def _run(self) -> None:
        # First sample happens in the sampler thread, never on the caller's
        # critical path (nvidia-smi can block for hundreds of ms).
        while not self._stop.is_set():
            self.sample_once()
            if self._stop.wait(self.interval_sec):
                break

    def start(self) -> "ResourceSampler":
        self._thread = threading.Thread(target=self._run, name="perf-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            # Bounded join only; no final synchronous sample on the hot path.
            self._thread.join(timeout=1.0)
        return {
            "interval_sec": self.interval_sec,
            "samples": self.samples,
            "coverage": {
                "pids": list(self._pids),
                "scope": "listed PIDs RSS + host/cgroup RAM + nvidia-smi GPU/VRAM",
                "interval_sec": self.interval_sec,
                "samples": self.samples,
                "blocking_on_caller": False,
            },
            "observed_peak": dict(self.peak),
            "note": "observed peaks at sampling interval, not exact CUDA allocator peaks",
        }


# --------------------------------------------------------------------------
# Attention opt-in (P1)
# --------------------------------------------------------------------------

def requested_attention(engine_id: str, explicit: Optional[str] = None) -> str:
    """Per-engine opt-in: explicit arg > AI_STUDIO_ATTENTION_<ENGINE> > global.

    Default is always stock PyTorch attention. Accepted opt-in values:
    ``comfy-kitchen``, ``comfy_kitchen``, ``comfy_kitchen_int8``, ``ck``.
    """
    raw = explicit
    if raw is None:
        raw = os.environ.get(f"AI_STUDIO_ATTENTION_{engine_id.upper()}")
    if raw is None:
        raw = os.environ.get("AI_STUDIO_ATTENTION")
    if raw and str(raw).strip().lower() in (
        "comfy-kitchen", "comfy_kitchen", "comfy_kitchen_int8", "ck",
        "comfy kitchen attention",
    ):
        return ATTENTION_COMFY_KITCHEN
    return ATTENTION_PYTORCH


def parse_combo_options(spec: Any) -> List[str]:
    """Combo options from either /object_info schema format.

    Legacy: ``[[options...], {meta}]``. Current io.Combo (verified live on
    ComfyUI 0.50.0): ``["COMBO", {options: [...], ...}]``. Parsing only
    the legacy shape silently hides every current option.
    """
    if isinstance(spec, (list, tuple)) and spec:
        if isinstance(spec[0], (list, tuple)):
            return [str(o) for o in spec[0]]
        if len(spec) > 1 and isinstance(spec[1], dict):
            raw = spec[1].get("options")
            if isinstance(raw, (list, tuple)):
                return [str(o) for o in raw]
    return []


def _node_required_inputs(object_info: Any, node_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    node = {}
    if isinstance(object_info, dict):
        node = object_info.get(node_name) or {}
    required = ((node.get("input") or {}).get("required") or {}) if isinstance(node, dict) else {}
    return (node if isinstance(node, dict) else {}), required


def parse_attention_schema(object_info: Any) -> Dict[str, Any]:
    """Extract ModelAttentionBackend capability from /object_info payload."""
    node, required = _node_required_inputs(object_info, ATTENTION_NODE)
    options = parse_combo_options(required.get("attention"))
    return {
        "node_available": bool(node),
        "options": options,
        "supports_comfy_kitchen": CK_OPTION in options,
        "has_model_input": "model" in required,
    }


# --------------------------------------------------------------------------
# P2B: QwenImage21Cache experiment schema (isolated from P2A staging)
# --------------------------------------------------------------------------

QWEN_CACHE_NODE = "QwenImage21Cache"
# A = current Qwen edit behavior; B = the T2I pair applied to edits too.
QWEN_CACHE_EXPERIMENTS = {
    "cpu_int8": ("cpu", "int8"),
    "auto_default": ("auto", "default"),
}


def parse_qwen_cache_schema(object_info: Any) -> Dict[str, Any]:
    """Extract QwenImage21Cache device/dtype capability, both combo formats."""
    node, required = _node_required_inputs(object_info, QWEN_CACHE_NODE)
    device_options = parse_combo_options(required.get("device"))
    dtype_options = parse_combo_options(required.get("dtype"))
    return {
        "node_available": bool(node),
        "has_model_input": "model" in required,
        "device_options": device_options,
        "dtype_options": dtype_options,
        "supports": {
            name: device in device_options and dtype in dtype_options
            for name, (device, dtype) in QWEN_CACHE_EXPERIMENTS.items()
        },
    }


# --------------------------------------------------------------------------
# P2 execution-cache evidence
# --------------------------------------------------------------------------

def history_cached_nodes(status_messages: Any) -> Optional[List[str]]:
    """Node IDs from the history ``execution_cached`` message, if present.

    ComfyUI records ``("execution_cached", {"nodes": [...], ...})`` in
    ``/history`` status messages and also broadcasts it on the websocket.
    ``None`` means no such message was observed -- unknown, not "no cache".
    """
    if not isinstance(status_messages, (list, tuple)):
        return None
    for entry in status_messages:
        if isinstance(entry, (list, tuple)) and len(entry) == 2 and entry[0] == "execution_cached":
            data = entry[1] if isinstance(entry[1], dict) else {}
            nodes = data.get("nodes")
            if isinstance(nodes, (list, tuple)):
                return [str(n) for n in nodes]
    return None


def execution_evidence(workflow: Dict[str, Any],
                       cached_nodes: Optional[List[str]],
                       executed_node_ids: Optional[List[str]]) -> Dict[str, Any]:
    """Classify reference-encoding execution from runtime evidence only.

    File/staging reuse is never treated as execution-cache proof: without
    an observed ``execution_cached`` node list or ``executing`` events for
    the encode node, the state stays ``"unknown"``.
    """
    def ids_of(class_type: str) -> List[str]:
        return [str(nid) for nid, node in (workflow or {}).items()
                if isinstance(node, dict) and node.get("class_type") == class_type]

    encode_ids = ids_of("TextEncodeQwenImage21")
    load_ids = ids_of("LoadImage")
    cached = [str(n) for n in cached_nodes] if cached_nodes is not None else None
    executed = [str(n) for n in executed_node_ids] if executed_node_ids is not None else None

    def state(node_ids: List[str]) -> str:
        if not node_ids:
            return "not_applicable"
        if cached is not None and all(n in cached for n in node_ids):
            return "cached"
        if executed is not None and any(n in executed for n in node_ids):
            return "executed"
        if cached is not None and executed is not None:
            return "unknown"
        return "unknown"

    return {
        "execution_cached_nodes": cached,
        "executed_node_ids": executed,
        "text_encode_node_ids": encode_ids,
        "load_image_node_ids": load_ids,
        "text_encode_state": state(encode_ids),
        "load_image_state": state(load_ids),
    }


def apply_attention_patch(workflow: Dict[str, Any], option: str = CK_OPTION) -> Dict[str, Any]:
    """Insert ModelAttentionBackend on the final MODEL path into each sampler.

    Returns a patched copy; the input graph is untouched. Only the sampler
    ``model`` link is rewired, so LoRA/DMD, ModelSampling, Qwen KV cache,
    SLG and LazyCache chains upstream are preserved verbatim. Raises
    ValueError when no sampler MODEL input exists to patch.
    """
    patched = copy.deepcopy(workflow)
    sampler_ids = [
        nid for nid, node in patched.items()
        if "Sampler" in str(node.get("class_type", ""))
        and isinstance(node.get("inputs", {}).get("model"), (list, tuple))
    ]
    if not sampler_ids:
        raise ValueError("No sampler MODEL input found to patch with ModelAttentionBackend.")
    numeric = [int(nid) for nid in patched if str(nid).isdigit()]
    next_id = (max(numeric) + 1) if numeric else 1
    inserted: Dict[Tuple[str, Any], str] = {}
    for sampler_id in sampler_ids:
        model_ref = patched[sampler_id]["inputs"]["model"]
        key = (str(model_ref[0]), model_ref[1] if len(model_ref) > 1 else 0)
        if key not in inserted:
            while str(next_id) in patched:
                next_id += 1
            node_id = str(next_id)
            next_id += 1
            patched[node_id] = {
                "class_type": ATTENTION_NODE,
                "inputs": {"model": [key[0], key[1]], "attention": option},
            }
            inserted[key] = node_id
        patched[sampler_id]["inputs"]["model"] = [inserted[key], 0]
    return patched


# Attention runtime states. Requested != configured != effective: a patched
# graph only proves configuration. Effective INT8 requires explicit per-job
# dispatch evidence in the daemon log delta for that job.
ATTENTION_STATE_FALLBACK = "fallback"
ATTENTION_STATE_UNVERIFIED = "unverified"
ATTENTION_STATE_MIXED = "mixed"
ATTENTION_STATE_EFFECTIVE = "effective"

# Explicit dispatch proof only. "backend enabled", fallback warnings, and
# mere INT8/attention word occurrences are NOT dispatch evidence.
_DISPATCH_PATTERNS = (
    r"comfy[_ ]kitchen[^\n]*(int8[^\n]*attention|attention[^\n]*int8)[^\n]*"
    r"(dispatch(ed)?|kernel (executed|launched|ran)|executed on)",
    r"(int8[^\n]*attention|attention[^\n]*int8)[^\n]*"
    r"(dispatch(ed)?|kernel (executed|launched|ran))[^\n]*comfy[_ ]kitchen",
)
_FALLBACK_PATTERNS = (
    r"fallback[^\n]*(pytorch|sdpa|stock) attention",
    r"(pytorch|sdpa|stock) attention[^\n]*fallback",
    r"comfy[_ ]kitchen[^\n]*(unavailable|not available|disabled|failed)[^\n]*"
    r"(fallback|pytorch|sdpa)",
    r"warning[^\n]*comfy[_ ]kitchen[^\n]*(fallback|unavailable|disabled)",
)
_PYTORCH_DISPATCH_PATTERNS = (
    r"(pytorch|sdpa|stock) attention[^\n]*(dispatch(ed)?|kernel (executed|launched|ran)|executed on)",
)


def _any_match(patterns, lowered: str) -> bool:
    return any(re.search(pat, lowered) for pat in patterns)


def classify_attention_evidence(log_text: str) -> Dict[str, Any]:
    """Classify a per-job daemon log delta.

    Returns state effective only with explicit INT8 dispatch lines and no
    fallback/PyTorch dispatch signals; mixed when both appear; fallback when
    only fallback signals appear; otherwise unverified.
    """
    lowered = (log_text or "").lower()
    dispatch = _any_match(_DISPATCH_PATTERNS, lowered)
    fallback = _any_match(_FALLBACK_PATTERNS, lowered)
    pytorch_dispatch = _any_match(_PYTORCH_DISPATCH_PATTERNS, lowered)
    if dispatch and (fallback or pytorch_dispatch):
        state = ATTENTION_STATE_MIXED
    elif dispatch:
        state = ATTENTION_STATE_EFFECTIVE
    elif fallback or pytorch_dispatch:
        state = ATTENTION_STATE_FALLBACK
    else:
        state = ATTENTION_STATE_UNVERIFIED
    return {
        "state": state,
        "dispatch_evidence": dispatch,
        "fallback_signal": fallback,
        "pytorch_dispatch_signal": pytorch_dispatch,
    }


def attention_log_evidence(log_text: str) -> bool:
    """True only for explicit INT8 dispatch proof (see classify_*)."""
    return classify_attention_evidence(log_text)["state"] == ATTENTION_STATE_EFFECTIVE


def _median(values: List[Any]) -> Optional[float]:
    nums = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not nums:
        return None
    mid = len(nums) // 2
    value = nums[mid] if len(nums) % 2 else (nums[mid - 1] + nums[mid]) / 2
    return round(value, 3)


def benchmark_comparison(baseline_rows: List[Dict[str, Any]],
                         ck_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validity-gated INT8 comparison.

    Raw medians are always kept. Speedup/target are null (pending) unless
    every CK render proves effective INT8 dispatch, the sampler actually ran
    (observed t_stage2) in both variants, and no render failed/fell back.
    Visual quality approval is a separate human decision, never inferred
    from latency or pixel heuristics.
    """
    reasons: List[str] = []
    if not baseline_rows or not ck_rows:
        reasons.append("missing renders for one or both variants")
    for label, rows in (("baseline", baseline_rows), ("ck", ck_rows)):
        for row in rows:
            if row.get("error"):
                reasons.append(f"{label} seed={row.get('seed')} failed: {row['error']}")
            if row.get("t_stage2") is None:
                reasons.append(
                    f"{label} seed={row.get('seed')} sampler end unobserved "
                    "(t_stage2 null); sampling not proven to have run")
            if row.get("output_dimensions_ok") is False:
                reasons.append(f"{label} seed={row.get('seed')} output dimensions mismatch")
    for row in ck_rows:
        state = row.get("attention_state")
        effective = row.get("attention_effective")
        if row.get("attention_fallback_reason"):
            reasons.append(f"ck seed={row.get('seed')} fell back: "
                           f"{row['attention_fallback_reason']}")
        elif state != ATTENTION_STATE_EFFECTIVE or effective != ATTENTION_COMFY_KITCHEN:
            reasons.append(
                f"ck seed={row.get('seed')} INT8 dispatch not proven "
                f"(state={state or 'unknown'}, effective={effective or 'unknown'})")
    for row in baseline_rows:
        if row.get("attention_effective") not in (ATTENTION_PYTORCH, None):
            reasons.append(f"baseline seed={row.get('seed')} was not stock PyTorch attention")
    base = _median([r.get("cli_wall_sec", r.get("wall_sec")) for r in baseline_rows])
    ck = _median([r.get("cli_wall_sec", r.get("wall_sec")) for r in ck_rows])
    valid = not reasons and bool(base) and bool(ck)
    if not valid and not reasons:
        reasons.append("median CLI wall-clock unavailable for one or both variants")
    speedup = round(100 * (base - ck) / base, 2) if valid else None
    return {
        "comparison_valid": valid,
        "comparison_status": "valid" if valid else "pending",
        "invalid_reasons": reasons,
        "median_cli_wall_sec": {"baseline": base, "ck": ck},
        "speedup_pct": speedup,
        "target_10pct_met": (speedup >= 10) if speedup is not None else None,
        "visual_quality_approved": None,
        "visual_quality_note": "separate human approval from paired images; "
                               "not inferred from latency or pixel flags",
    }


def _p2_items(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every render item behind a row (batch rows carry ``items``)."""
    items = row.get("items")
    if isinstance(items, list) and items:
        return items
    return [row]


def _p2_ref_hashes(item: Dict[str, Any]) -> Optional[List[str]]:
    """Content hashes for an item's refs, or None when unrecorded.

    Prefer the benchmark-recorded source-content hashes (available for
    legacy staging too); fall back to stable staging's per-ref SHA-256.
    """
    recorded = item.get("ref_content_sha256")
    if isinstance(recorded, list) and recorded and all(
            isinstance(h, str) and h for h in recorded):
        return list(recorded)
    refs = (item.get("ref_staging") or {}).get("refs") or []
    hashes = [r.get("sha256") for r in refs if isinstance(r, dict)]
    if hashes and all(isinstance(h, str) and h for h in hashes):
        return hashes
    return None


def benchmark_comparison_p2(baseline_rows: List[Dict[str, Any]],
                            variant_rows: List[Dict[str, Any]],
                            kind: str,
                            case: str = "edit1_same_ref",
                            warmup_baseline: Optional[List[Dict[str, Any]]] = None,
                            warmup_variant: Optional[List[Dict[str, Any]]] = None,
                            ) -> Dict[str, Any]:
    """Validity-gated P2 comparison; P2A and P2B are never combined.

    Every item behind every row is validated (batch4 included): sampling
    observed, output dimensions, attention, staging mode/measured staging,
    cache experiment and the *actual* submitted QwenImage21Cache node
    configuration, recorded params, and TextEncode execution evidence.
    Any item failed or unknown keeps the speedup null; the last item
    never speaks for the rest.

    ``kind="p2a_staging"``: baseline stages legacy, variant stable, both
    locked to the production Qwen cache config (cpu+int8 with refs,
    auto+default T2I), and a speedup needs every measured variant item
    proven execution-cached while baseline items prove re-execution.

    ``kind="p2b_cache_config"``: baseline cpu+int8, variant auto+default,
    legacy staging in both variants, live schema validated.

    Correctness/control cases (changed prompt/content, T2I) claim no
    speedup (``speedup_status="not_claimed"``) and report a separate
    ``correctness_status`` of pass/fail/unverified: changed content must
    show a new content hash, a staging miss and TextEncode re-execution;
    changed prompt must show staging reuse (stable) with the same hash
    yet TextEncode re-execution. Raw medians are always kept.
    """
    # (state, message): state "fail" = contradicted, "unverified" = unknown.
    checks: List[Tuple[str, str]] = []

    def fail(message: str) -> None:
        checks.append(("fail", message))

    def unverified(message: str) -> None:
        checks.append(("unverified", message))

    correctness_case = case in ("changed_prompt", "changed_content_same_path")
    control_case = correctness_case or case == "t2i_control"
    expected_refs = {"t2i_control": 0, "edit1_same_ref": 1, "edit3_same_ref": 3,
                     "changed_prompt": 1, "changed_content_same_path": 1,
                     "batch4_same_ref": 1}.get(case)
    if kind not in ("p2a_staging", "p2b_cache_config"):
        fail(f"unknown P2 comparison kind {kind!r}")
    if not baseline_rows or not variant_rows:
        unverified("missing renders for one or both variants")
    # Expected staging/experiment/actual cache config per variant.
    production_pair = (("auto", "default") if case == "t2i_control"
                       else ("cpu", "int8"))
    if kind == "p2a_staging":
        expected = {
            "baseline": {"mode": "legacy", "experiment": None,
                         "pair": production_pair},
            "variant": {"mode": "stable", "experiment": None,
                        "pair": production_pair},
        }
    else:
        expected = {
            "baseline": {"mode": "legacy", "experiment": "cpu_int8",
                         "pair": QWEN_CACHE_EXPERIMENTS["cpu_int8"]},
            "variant": {"mode": "legacy", "experiment": "auto_default",
                        "pair": QWEN_CACHE_EXPERIMENTS["auto_default"]},
        }

    def check_item(label: str, row: Dict[str, Any], item: Dict[str, Any],
                   index: int) -> None:
        where = f"{label} seed={row.get('seed')} item={index}"
        want = expected[label]
        if item.get("error") or item.get("status") == "failed":
            fail(f"{where} failed: {item.get('error') or 'status=failed'}")
        if not isinstance(item.get("t_stage2"), (int, float)) \
                or isinstance(item.get("t_stage2"), bool):
            unverified(f"{where} sampler end unobserved (t_stage2 null); "
                       "sampling not proven to have run")
        if item.get("output_dimensions_ok") is not True:
            state = fail if item.get("output_dimensions_ok") is False else unverified
            state(f"{where} output dimensions "
                  f"{'mismatch' if state is fail else 'unverified'}")
        if item.get("attention_effective") != ATTENTION_PYTORCH:
            unverified(f"{where} stock PyTorch attention not proven "
                       f"(effective={item.get('attention_effective')!r})")
        staging = item.get("ref_staging") or {}
        if staging.get("mode") != want["mode"]:
            fail(f"{where} staging mode={staging.get('mode')!r}, "
                 f"expected {want['mode']!r}")
        refs = staging.get("refs")
        if expected_refs is not None:
            if not isinstance(refs, list):
                unverified(f"{where} has no staging record")
                refs = []
            elif len(refs) != expected_refs:
                fail(f"{where} staged {len(refs)} refs, expected {expected_refs}")
        for ref in refs or []:
            if not isinstance(ref, dict) \
                    or not isinstance(ref.get("staging_sec"), (int, float)) \
                    or not isinstance(ref.get("bytes_copied"), (int, float)):
                unverified(f"{where} staging time/bytes unmeasured for a ref")
                continue
            if want["mode"] == "legacy":
                if ref.get("reused") is not False or not ref["bytes_copied"] > 0:
                    fail(f"{where} legacy staging must copy every ref "
                         f"(reused={ref.get('reused')!r}, "
                         f"bytes_copied={ref.get('bytes_copied')!r})")
            elif ref.get("reused") is True and ref["bytes_copied"] != 0:
                fail(f"{where} stable reuse claimed but bytes were copied")
            elif ref.get("reused") is False and not ref["bytes_copied"] > 0:
                fail(f"{where} stable staging miss copied no bytes")
            elif ref.get("reused") not in (True, False):
                unverified(f"{where} staging reuse/miss unknown")
        experiment = item.get("qwen_cache_experiment", row.get("qwen_cache_experiment"))
        if experiment != want["experiment"]:
            fail(f"{where} qwen_cache_experiment={experiment!r}, "
                 f"expected {want['experiment']!r} "
                 "(P2A locks production; P2B pins its pair)")
        config = item.get("qwen_cache_config") or {}
        if (config.get("device"), config.get("dtype")) != want["pair"]:
            fail(f"{where} actual QwenImage21Cache node config "
                 f"{config.get('device')}/{config.get('dtype')} != "
                 f"{want['pair'][0]}/{want['pair'][1]}")
        if kind == "p2b_cache_config" and (
                item.get("qwen_cache_schema_validated",
                         row.get("qwen_cache_schema_validated")) is not True):
            unverified(f"{where} QwenImage21Cache live schema was not "
                       "validated before submit")
        if case != "t2i_control":
            state = (item.get("execution_evidence") or {}).get("text_encode_state")
            if state not in ("cached", "executed"):
                unverified(f"{where} TextEncode execution evidence unknown "
                           f"(state={state!r}); staging reuse is not proof")
            elif correctness_case and state != "executed":
                fail(f"{where} TextEncode state={state}; changed prompt/content "
                     "must re-execute, never serve stale conditioning")
            elif not control_case and kind == "p2a_staging":
                if label == "variant" and state != "cached":
                    fail(f"{where} TextEncode execution-cache hit not proven "
                         f"(state={state}); staging reuse is not proof")
                if label == "baseline" and state != "executed":
                    fail(f"{where} baseline TextEncode state={state}; legacy "
                         "staging must re-execute for a staging speedup claim")

    for label, rows in (("baseline", baseline_rows), ("variant", variant_rows)):
        seeds = [r.get("seed") for r in rows]
        if len(set(seeds)) != len(seeds):
            fail(f"{label} seeds are not distinct; sampler cache could skip work")
        for row in rows:
            if row.get("error") or row.get("status") == "failed":
                fail(f"{label} seed={row.get('seed')} failed: "
                     f"{row.get('error') or 'status=failed'}")
            items = _p2_items(row)
            if case == "batch4_same_ref" and len(items) != 4:
                fail(f"{label} seed={row.get('seed')} batch has {len(items)} "
                     "items, expected 4")
            for index, item in enumerate(items):
                check_item(label, row, item, index)
            # Configuration must be identical across a batch's items.
            snapshots = [item.get("params") for item in items]
            if any(not isinstance(s, dict) or not s for s in snapshots):
                unverified(f"{label} seed={row.get('seed')} params unrecorded "
                           "for an item")
            elif any(s != snapshots[0] for s in snapshots[1:]):
                fail(f"{label} seed={row.get('seed')} item params differ "
                     "within the batch")
    if baseline_rows and variant_rows:
        if [r.get("seed") for r in baseline_rows] != [r.get("seed") for r in variant_rows]:
            fail("seed lists are not paired between variants")
        if [r.get("seeds") for r in baseline_rows] != [r.get("seeds") for r in variant_rows]:
            fail("batch item seed lists are not paired between variants")
        # Paired configuration: everything but the experiment's own knob.
        for base_row, var_row in zip(baseline_rows, variant_rows):
            for base_item, var_item in zip(_p2_items(base_row), _p2_items(var_row)):
                base_params = {k: v for k, v in (base_item.get("params") or {}).items()
                               if k not in ("qwen_ref_staging", "qwen_cache_experiment")}
                var_params = {k: v for k, v in (var_item.get("params") or {}).items()
                              if k not in ("qwen_ref_staging", "qwen_cache_experiment")}
                if base_params and var_params and base_params != var_params:
                    fail(f"seed={base_row.get('seed')} paired item params differ "
                         "outside the experiment knob")
    if not control_case and kind == "p2a_staging":
        # Speedup case: warm-up must have primed stable staging, so every
        # measured variant item is a full reuse.
        for row in variant_rows:
            for index, item in enumerate(_p2_items(row)):
                refs = (item.get("ref_staging") or {}).get("refs") or []
                if refs and any(r.get("reused") is not True for r in refs):
                    fail(f"variant seed={row.get('seed')} item={index} staging "
                         "was not fully reused in a measured render "
                         "(warm-up should have primed it)")
    if correctness_case:
        warmups = {"baseline": warmup_baseline or [], "variant": warmup_variant or []}
        for label, rows in (("baseline", baseline_rows), ("variant", variant_rows)):
            sequence = list(warmups[label]) + [item for row in rows
                                               for item in _p2_items(row)]
            measured = sequence[len(warmups[label]):]
            hashes = [_p2_ref_hashes(item) for item in sequence]
            if any(h is None for h in hashes):
                unverified(f"{label} ref content hash unrecorded; "
                           f"{case} cannot be proven")
            elif case == "changed_content_same_path":
                for previous, current in zip(hashes, hashes[1:]):
                    if previous == current:
                        fail(f"{label} changed content kept the same hash; "
                             "new content must stage under a new hash")
            else:  # changed_prompt: same content throughout
                if any(h != hashes[0] for h in hashes[1:]):
                    fail(f"{label} changed-prompt ref hash changed; "
                         "only the prompt may change")
            prompts = [item.get("prompt") for item in sequence]
            if all(isinstance(p, str) and p for p in prompts):
                if case == "changed_prompt" and len(set(prompts)) != len(prompts):
                    fail(f"{label} changed-prompt prompts are not all distinct")
                if case == "changed_content_same_path" and len(set(prompts)) != 1:
                    fail(f"{label} changed-content prompt changed; "
                         "only the content may change")
            for item in measured:
                refs = (item.get("ref_staging") or {}).get("refs") or []
                if case == "changed_content_same_path":
                    if any(r.get("reused") is not False for r in refs):
                        fail(f"{label} changed content was staging-reused; "
                             "new hash must be a staging miss")
                elif expected[label]["mode"] == "stable" and refs and \
                        any(r.get("reused") is not True for r in refs):
                    fail(f"{label} changed prompt was not staging-reused; "
                         "same content must reuse the staged file")
    base = _median([r.get("cli_wall_sec", r.get("wall_sec")) for r in baseline_rows])
    variant = _median([r.get("cli_wall_sec", r.get("wall_sec")) for r in variant_rows])
    if not control_case and (not base or not variant):
        unverified("median CLI wall-clock unavailable for one or both variants")
    if correctness_case:
        correctness_status = ("fail" if any(s == "fail" for s, _ in checks)
                              else "unverified" if checks else "pass")
        speedup_status = "not_claimed"
        valid = False
        invalid_reasons: List[str] = []
        correctness_reasons = [message for _, message in checks]
    elif case == "t2i_control":
        correctness_status = "not_applicable"
        speedup_status = "not_claimed"
        valid = False
        invalid_reasons = [message for _, message in checks]
        correctness_reasons = []
    else:
        correctness_status = "not_applicable"
        valid = not checks and bool(base) and bool(variant)
        speedup_status = "valid" if valid else "pending"
        invalid_reasons = [message for _, message in checks]
        correctness_reasons = []
    speedup = round(100 * (base - variant) / base, 2) if valid else None
    return {
        "comparison_kind": kind,
        "case": case,
        "comparison_valid": valid,
        "comparison_status": speedup_status,
        "speedup_status": speedup_status,
        "correctness_status": correctness_status,
        "correctness_reasons": correctness_reasons,
        "invalid_reasons": invalid_reasons,
        "median_cli_wall_sec": {"baseline": base, "variant": variant},
        "speedup_pct": speedup,
        "target_10pct_met": (speedup >= 10) if speedup is not None else None,
        "visual_quality_approved": None,
        "visual_quality_note": "separate human approval from paired images; "
                               "not inferred from latency or pixel flags",
    }
