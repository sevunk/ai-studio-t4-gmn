# -*- coding: utf-8 -*-
"""Studio-owned MOSS FP32 VAE loader node (P3B, opt-in).

Installed by AI Studio into ``ComfyUI/custom_nodes/ai_studio_moss_vae``
only; upstream ComfyUI and third-party nodes are never modified.

Why this exists: P3A.1 candidate C proved on a Tesla T4 that under a
global ``--fp16-vae`` daemon, ``comfy.sd.VAE(sd=sd, metadata=metadata,
dtype=torch.float32)`` reproduces the global ``--fp32-vae`` MOSS VAE
exactly, including after a real unload/reload. Loading FP16 and then
casting compute to FP32 (candidate B) FAILED that gate and is not used
anywhere here.

The loader mirrors the stock VAELoader file path (folder_paths
resolution, ``comfy.utils.load_torch_file(..., return_metadata=True)``,
metadata passed through intact) and differs only in the explicit
``dtype=torch.float32``. The reload factory
(``patcher.cached_patcher_init``) carries the same explicit dtype, so
offload/reload and multigpu clones cannot silently fall back to the
global FP16 setting. No new cache is created.
"""

import logging

import torch

import comfy.sd
import comfy.utils
import folder_paths

log = logging.getLogger(__name__)


def _validate_fp32(vae, vae_name):
    """Fail at load, not at decode, if dtype is not really FP32."""
    vae.throw_exception_if_invalid()
    configured = getattr(vae, "vae_dtype", None)
    if configured is not None and configured != torch.float32:
        raise RuntimeError(
            f"AIStudioMossFP32VAELoader: {vae_name} configured dtype "
            f"{configured} is not float32"
        )
    model = getattr(vae, "first_stage_model", None)
    if model is not None:
        bad = sorted({
            str(t.dtype)
            for t in list(model.parameters()) + list(model.buffers())
            if t.is_floating_point() and t.dtype != torch.float32
        })
        if bad:
            raise RuntimeError(
                f"AIStudioMossFP32VAELoader: {vae_name} has non-float32 "
                f"parameters/buffers {bad}"
            )
    return vae


def _load_vae_patcher(vae_path, metadata, dtype, disable_dynamic=False):
    """Reload factory: same explicit dtype, metadata intact.

    Prefers upstream ``comfy.sd.load_vae_patcher`` (the factory the
    stock VAELoader registers, with ``None`` dtype) when present, so
    dynamic/non-dynamic patcher behaviour stays upstream's; otherwise
    rebuilds the VAE explicitly and returns its patcher.
    """
    native = getattr(comfy.sd, "load_vae_patcher", None)
    if callable(native):
        try:
            return native(vae_path, metadata, dtype,
                          disable_dynamic=disable_dynamic)
        except TypeError:
            return native(vae_path, metadata, dtype)
    sd, file_metadata = comfy.utils.load_torch_file(
        vae_path, return_metadata=True)
    vae = comfy.sd.VAE(
        sd=sd,
        metadata=file_metadata if file_metadata is not None else metadata,
        dtype=dtype,
    )
    _validate_fp32(vae, vae_path)
    return vae.patcher


class AIStudioMossFP32VAELoader:
    """Load a VAE with explicit FP32 weights regardless of global flags."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (folder_paths.get_filename_list("vae"),)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "ai-studio/loaders"
    DESCRIPTION = (
        "Loads the MOSS VAE with explicit float32 weights "
        "(P3B opt-in; proven exact vs global --fp32-vae in P3A.1)."
    )

    def load_vae(self, vae_name):
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        sd, metadata = comfy.utils.load_torch_file(
            vae_path, return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32)
        _validate_fp32(vae, vae_name)
        if getattr(vae, "patcher", None) is not None:
            vae.patcher.cached_patcher_init = (
                _load_vae_patcher, (vae_path, metadata, torch.float32))
        # One bound evidence line per actual load; the Studio backend
        # only claims effective FP32 when this line matches the
        # prompt's vae_name and node 3 executed.
        log.info(
            "[AIStudioMossVAE] loaded vae_name=%s load_dtype=float32 "
            "compute_dtype=float32", vae_name)
        return (vae,)


NODE_CLASS_MAPPINGS = {"AIStudioMossFP32VAELoader": AIStudioMossFP32VAELoader}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioMossFP32VAELoader": "AI Studio MOSS FP32 VAE Loader",
}
