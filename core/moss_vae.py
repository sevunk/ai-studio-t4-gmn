# -*- coding: utf-8 -*-
"""P3B: opt-in per-workflow FP32 VAE loader for MOSS.

P3A.1 candidate C proved on a Tesla T4 that, under a global
``--fp16-vae`` daemon, loading the MOSS VAE through an explicit
``comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32)`` loader
reproduces the global ``--fp32-vae`` baseline exactly (9/9 repeats,
251 parameters/buffers identical, real unload/reload). Candidate B
(FP16 load + FP32 compute) FAILED and stays forbidden: weights rounded
at load cannot be un-rounded by a compute-dtype node.

This module is the policy layer only. It never imports torch or
ComfyUI; the Studio-owned node package under
``studio_nodes/ai_studio_moss_vae`` does the actual load inside the
daemon. Default behaviour is legacy (global ``--fp32-vae`` for MOSS,
with the daemon restart that implies). Rollback is unsetting
``AI_STUDIO_MOSS_VAE_LOADER``.
"""

import copy
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ENV_VAR = "AI_STUDIO_MOSS_VAE_LOADER"
EXPLICIT_FP32 = "explicit_fp32"
LEGACY = "legacy"
NODE_CLASS = "AIStudioMossFP32VAELoader"
NODE_DIR_NAME = "ai_studio_moss_vae"
_MARKER = ".ai-studio-owned"
_MARKER_TEXT = "ai-studio-t4-gmn studio node: ai_studio_moss_vae\n"
_SOURCE_DIR = Path(__file__).resolve().parent.parent / "studio_nodes" / NODE_DIR_NAME

# The node logs exactly one line per actual load. Runtime evidence is
# bound to that line plus the workflow's vae_name; generic ComfyUI
# "VAE load device" lines from other VAEs are never read as MOSS proof.
_LOG_RE = re.compile(
    r"\[AIStudioMossVAE\] loaded vae_name=(?P<name>\S+) "
    r"load_dtype=(?P<load>[a-z0-9]+)"
)


def requested_loader(env: Optional[Dict[str, str]] = None) -> Tuple[str, Optional[str]]:
    """(requested policy, fallback reason for an unrecognised value)."""
    raw = (os.environ if env is None else env).get(ENV_VAR)
    if raw is None or not str(raw).strip():
        return LEGACY, None
    value = str(raw).strip().lower()
    if value == EXPLICIT_FP32:
        return EXPLICIT_FP32, None
    if value == LEGACY:
        return LEGACY, None
    return LEGACY, f"{ENV_VAR}={raw!r} is not supported; using legacy FP32 VAE"


def parse_loader_schema(object_info: Any) -> Dict[str, Any]:
    """Capability of the Studio loader node from a live /object_info payload.

    Supported means: node present, a required ``vae_name`` combo/string
    input, and a ``VAE`` return type. Anything else is unsupported and
    the caller falls back to legacy before submit.
    """
    node = {}
    if isinstance(object_info, dict):
        candidate = object_info.get(NODE_CLASS)
        if isinstance(candidate, dict):
            node = candidate
    required = ((node.get("input") or {}).get("required") or {}) if node else {}
    if not isinstance(required, dict):
        required = {}
    vae_spec = required.get("vae_name")
    has_vae_name = isinstance(vae_spec, (list, tuple)) and bool(vae_spec)
    options = []
    options_valid = True
    if has_vae_name:
        raw_options = None
        if isinstance(vae_spec[0], (list, tuple)):
            raw_options = list(vae_spec[0])
        elif isinstance(vae_spec[0], str) and vae_spec[0] in ("COMBO", "STRING"):
            if len(vae_spec) > 1 and isinstance(vae_spec[1], dict):
                raw = vae_spec[1].get("options")
                if isinstance(raw, (list, tuple)):
                    raw_options = list(raw)
                elif raw is not None:
                    options_valid = False
        else:
            options_valid = False
        if raw_options is not None:
            if all(isinstance(o, str) and o for o in raw_options):
                options = raw_options
            else:
                options_valid = False
    returns = node.get("output") or node.get("RETURN_TYPES") or []
    returns_vae = isinstance(returns, (list, tuple)) and "VAE" in [str(r) for r in returns]
    supported = bool(node) and has_vae_name and options_valid and returns_vae
    reason = None
    if not node:
        reason = f"{NODE_CLASS} node unavailable in /object_info"
    elif not has_vae_name or not options_valid:
        reason = f"{NODE_CLASS} schema lacks valid required vae_name input"
    elif not returns_vae:
        reason = f"{NODE_CLASS} schema does not return VAE"
    return {
        "node_available": bool(node),
        "supported": supported,
        "vae_options": options,
        "reason": reason,
    }


def apply_loader_patch(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of the MOSS workflow with node 3 swapped to the Studio loader.

    Only node ``3`` changes, and only when it is the stock VAELoader
    feeding VAEDecode node ``10``. Sampler, LoRA, preset, VAE override
    filename and upscale nodes are untouched. Raises ValueError on any
    other shape so the caller can fall back before submit.
    """
    if not isinstance(workflow, dict):
        raise ValueError("workflow is not a dict")
    node3 = workflow.get("3")
    node10 = workflow.get("10")
    if not isinstance(node3, dict) or node3.get("class_type") != "VAELoader":
        raise ValueError("MOSS node 3 is not the stock VAELoader")
    vae_name = (node3.get("inputs") or {}).get("vae_name")
    if not isinstance(vae_name, str) or not vae_name:
        raise ValueError("MOSS node 3 has no vae_name")
    if not isinstance(node10, dict) or node10.get("class_type") != "VAEDecode":
        raise ValueError("MOSS node 10 is not VAEDecode")
    if (node10.get("inputs") or {}).get("vae") != ["3", 0]:
        raise ValueError("VAEDecode node 10 is not fed by node 3")
    patched = copy.deepcopy(workflow)
    patched["3"] = {"class_type": NODE_CLASS, "inputs": {"vae_name": vae_name}}
    return patched


def install_studio_node(comfy_dir: Path) -> Path:
    """Install/update only the Studio-owned node directory, safely.

    Refuses symlinks and refuses to touch a pre-existing non-empty
    directory that does not carry the Studio ownership marker, so a
    third-party node with the same name is never clobbered. Writes go
    through a temporary sibling directory and per-file os.replace.
    """
    comfy_dir = Path(comfy_dir)
    custom_nodes = comfy_dir / "custom_nodes"
    if custom_nodes.is_symlink():
        raise RuntimeError(f"Refusing to install Studio node through symlink {custom_nodes}")
    custom_nodes.mkdir(parents=True, exist_ok=True)
    target = custom_nodes / NODE_DIR_NAME
    if target.is_symlink():
        raise RuntimeError(f"Refusing to install Studio node through symlink {target}")
    if target.exists():
        if not target.is_dir():
            raise RuntimeError(f"{target} exists and is not a directory")
        marker = target / _MARKER
        if marker.is_symlink():
            raise RuntimeError(f"Refusing Studio ownership marker symlink {marker}")
        if any(target.iterdir()) and not (
            marker.is_file() and marker.read_text(encoding="utf-8", errors="replace") == _MARKER_TEXT
        ):
            raise RuntimeError(
                f"{target} exists without the Studio ownership marker; not touching it"
            )
    if not _SOURCE_DIR.is_dir():
        raise RuntimeError(f"Studio node source missing at {_SOURCE_DIR}")
    # Unique staging per invocation; cleanup removes only this
    # invocation's directory, never a fixed name another process or
    # the user may own.
    staging = Path(tempfile.mkdtemp(
        prefix=f".{NODE_DIR_NAME}.staging-", dir=str(custom_nodes)))
    try:
        for source in sorted(_SOURCE_DIR.iterdir()):
            if source.is_file() and source.suffix in (".py", ".md"):
                shutil.copyfile(source, staging / source.name)
        (staging / _MARKER).write_text(_MARKER_TEXT, encoding="utf-8")
        target.mkdir(parents=True, exist_ok=True)
        for staged in sorted(staging.iterdir()):
            os.replace(staged, target / staged.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def classify_runtime_evidence(
    log_delta: str,
    vae_name: Optional[str],
    loader_executed: bool,
) -> Dict[str, Any]:
    """Effective load dtype evidence bound to this prompt's loader.

    The loader log proves load dtype only. Compute is configured
    FP32 by the explicit loader, but effective compute dtype stays
    ``unverified`` without actual decode-operation evidence.

    Proven only when node 3 actually executed in this prompt and the
    daemon log delta carries the Studio loader line for the exact
    vae_name. A cache hit, a missing line, or another VAE's log line
    proves nothing and stays ``unverified``. A bound line reporting a
    non-FP32 dtype is a hard mismatch the caller must reject.
    """
    evidence: Dict[str, Any] = {
        "load_dtype_effective": "unverified",
        "compute_dtype_configured": "float32",
        "compute_dtype_effective": "unverified",
        "mismatch": None,
    }
    if not loader_executed or not vae_name:
        return evidence
    matches = [m for m in _LOG_RE.finditer(log_delta or "") if m.group("name") == vae_name]
    if not matches:
        return evidence
    loads = {m.group("load") for m in matches}
    if loads != {"float32"}:
        evidence["mismatch"] = (
            f"Studio MOSS VAE loader logged load={sorted(loads)} "
            f"for {vae_name}; FP32 required"
        )
        return evidence
    evidence["load_dtype_effective"] = "float32"
    return evidence
