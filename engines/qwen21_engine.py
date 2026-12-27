# -*- coding: utf-8 -*-
"""
3. Qwen-Image 2.1 Turbo 7B Engine (`engines/qwen21_engine.py`)
Spesifikasi Resmi (Comfy-Org/Qwen-Image-2.1):
- Resolusi WAJIB kelipatan 32. Default: steps=8, cfg=1.0, sampler="euler", scheduler="simple".
- Mendukung 1–3 gambar referensi (`ref_img1`, `ref_img2`, `ref_img3`).
- Jika ada gambar referensi, salin ke `ComfyUI/input/`, buat node `LoadImage` untuk masing-masing,
  dan hubungkan ke `TextEncodeQwenImage21` (`images.image_1`, dst., dengan `resolution=992` agar
  bebas bug noise #16435; jika tanpa gambar referensi set `resolution=0`).
"""

import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.catalog import COMFY_DIR, ENGINE_CATALOG
from engines.base import BaseEngine
from engines.qwen_ref_staging import (
    MODE_STABLE,
    QwenRefStager,
    release_staged,
    resolve_ref_staging_mode,
    validate_ref_image,
)

# P2B isolated experiment: QwenImage21Cache device/dtype. Production
# default (no experiment selected) is unchanged: cpu/int8 with references,
# auto/default for text-to-image. The experiment only selects one fixed
# pair for every Qwen workflow so A (cpu+int8, current edit behavior) can
# be benchmarked against B (auto+default) without touching staging.
QWEN_CACHE_EXPERIMENTS: Dict[str, Tuple[str, str]] = {
    "cpu_int8": ("cpu", "int8"),
    "auto_default": ("auto", "default"),
}
ENV_CACHE_EXPERIMENT = "AI_STUDIO_QWEN_CACHE_EXPERIMENT"


_UNSET = object()


def resolve_qwen_cache_experiment(explicit: Any = _UNSET) -> Optional[str]:
    """Resolve the P2B experiment selection.

    Absent (no argument) falls back to the env opt-in. An explicit
    ``None`` locks the production policy and never inherits
    ``AI_STUDIO_QWEN_CACHE_EXPERIMENT`` -- the P2A benchmark relies on
    this so a stray env value cannot turn a staging comparison into a
    combined staging+cache experiment.
    """
    if explicit is None:
        return None
    raw = explicit if explicit is not _UNSET else os.environ.get(ENV_CACHE_EXPERIMENT)
    if raw is None or str(raw).strip() == "":
        return None
    value = str(raw).strip().lower()
    if value in QWEN_CACHE_EXPERIMENTS:
        return value
    raise ValueError(
        f"Invalid Qwen cache experiment {raw!r}; expected one of "
        f"{sorted(QWEN_CACHE_EXPERIMENTS)} or unset for the production default."
    )

QWEN21_ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "1:1 Square T4 Recommended (768 × 768)": (768, 768),
    "1:1 Square HD (1024 × 1024)": (1024, 1024),
    "3:4 Portrait (768 × 1024)": (768, 1024),
    "4:3 Landscape (1024 × 768)": (1024, 768),
    "9:16 Vertical (768 × 1344)": (768, 1344),
    "16:9 Widescreen (1344 × 768)": (1344, 768),
}

QWEN21_DEFAULT_NEGATIVE = "worst quality, low quality, blurry, deformed, watermark, text artifacts"


class Qwen21Engine(BaseEngine):
    """Workflow Engine untuk Qwen-Image 2.1 Turbo 7B (INT8 ConvRot + W4A8 + 3-Ref Multi-Image Edit)."""

    engine_id = "qwen21"
    display_name = str(ENGINE_CATALOG["qwen21"]["display_name"])
    is_video = False
    supports_ref_images = True
    supports_negative_prompt = True

    def __init__(self, comfy_dir: Path = COMFY_DIR) -> None:
        super().__init__(comfy_dir=comfy_dir)
        # Fallback staging scope for callers without a session (CLI/tests):
        # reuse is bounded to this engine instance, never shared silently.
        self._ref_scope_fallback = uuid.uuid4().hex[:16]
        self.last_ref_staging: Dict[str, Any] = {}
        self.last_qwen_cache_config: Dict[str, Any] = {}

    def release_ref_staging(self) -> None:
        """Mark the last build's stable refs known-inactive.

        Call only after the job using them finished; until then eviction
        must treat them as active however old they get. Legacy staging
        files are not registered and are never evicted by the stager.
        """
        staging = getattr(self, "last_ref_staging", {}) or {}
        if staging.get("mode") != MODE_STABLE:
            return
        for ref in staging.get("refs") or []:
            staged_name = ref.get("staged_name") or ""
            if "/" in staged_name:
                release_staged(self.input_dir / str(Path(staged_name).parent),
                               [staged_name])

    @property
    def default_params(self) -> Dict[str, Any]:
        defaults = self.get_catalog_defaults()
        return {
            "unet_name": defaults["unet"],
            "clip_name": defaults["text_encoder"],
            "vae_name": defaults["vae"],
            "default_preset": "⚡ Extreme Turbo (8-Step / 4-Step LoRA)",
            "steps": 8,
            "cfg": 1.0,
            "shift": 1.0,
            "sampler": "euler",
            "scheduler": "simple",
            "width": 768,
            "height": 768,
            "use_lazycache": False,
            "use_slg": False,
            "skip_layer": 22,
            "lock_ref_size": True,
            "ref_resolution": 992,
            "negative_prompt": QWEN21_DEFAULT_NEGATIVE,
            "aspect_ratios": QWEN21_ASPECT_RATIOS,
            "default_aspect": "1:1 Square T4 Recommended (768 × 768)",
            "presets": {
                "⚡ Extreme Turbo (8-Step / 4-Step LoRA)": {
                    "steps": 8,
                    "cfg": 1.0,
                    "shift": 1.0,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "use_lazycache": False,
                    "use_slg": False,
                },
                "🚀 Speed (Balanced + LazyCache)": {
                    "steps": 10,
                    "cfg": 1.0,
                    "shift": 1.0,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "use_lazycache": False,
                    "use_slg": False,
                },
                "🎯 High Quality": {
                    "steps": 12,
                    "cfg": 1.0,
                    "shift": 1.0,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "use_lazycache": False,
                    "use_slg": False,
                },
            },
            "placeholder": (
                "Untuk T2I: deskripsikan adegan detail. Untuk Multi-Image Edit: unggah gambar di tab "
                "Input Image lalu gunakan tag <image1>, <image2>, atau <image3> di dalam kalimat prompt."
            ),
        }

    def sanitize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        clean = dict(self.default_params)
        clean.update({k: v for k, v in params.items() if v is not None})
        # Explicit None is meaningful here (lock production cache policy,
        # ignore the env experiment); absent still means env/default.
        if "qwen_cache_experiment" in params:
            clean["qwen_cache_experiment"] = params["qwen_cache_experiment"]

        # Qwen-Image 2.1 WAJIB kelipatan 32 piksel
        clean["width"] = self.snap_multiple(int(clean.get("width", 768)), mult=32)
        clean["height"] = self.snap_multiple(int(clean.get("height", 768)), mult=32)
        clean["steps"] = max(1, min(100, int(clean.get("steps", 8))))
        clean["cfg"] = max(1.0, min(10.0, float(clean.get("cfg", 1.0))))
        clean["ref_resolution"] = self.snap_multiple(
            int(clean.get("ref_resolution", 992)), mult=32, min_val=0, max_val=1536
        )
        clean["seed"] = int(clean.get("seed", 42))
        return clean

    def build_workflow(self, params: Dict[str, Any]) -> Dict[str, Any]:
        p = self.sanitize_params(params)
        prompt = str(p.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Prompt tidak boleh kosong.")
        negative = str(p.get("negative_prompt", "")).strip()

        unet_name = str(p["unet_name"])
        clip_name = str(p["clip_name"])
        vae_name = str(p["vae_name"])

        is_gguf = unet_name.lower().endswith(".gguf")
        unet_node = (
            {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_name}}
            if is_gguf
            else {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}}
        )

        nodes: Dict[str, Any] = {
            "1": unet_node,
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": clip_name,
                    "type": "qwen_image",
                    "device": "default",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": vae_name,
                },
            },
            "6": {
                "class_type": "EmptyLatentImage",
                "inputs": {
                    "width": p["width"],
                    "height": p["height"],
                    "batch_size": 1,
                },
            },
        }

        model_ref: List[Any] = ["1", 0]
        clip_ref: List[Any] = ["2", 0]

        custom_loras = self.filter_custom_loras(p.get("lora_slots", []))
        for idx, (lora_name, strength) in enumerate(custom_loras):
            node_id = str(20 + idx)
            nodes[node_id] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "lora_name": lora_name,
                    "strength_model": float(strength),
                    "strength_clip": float(strength),
                    "model": model_ref,
                    "clip": clip_ref,
                },
            }
            model_ref = [node_id, 0]
            clip_ref = [node_id, 1]

        raw_refs = p.get("ref_images") or [
            p.get("ref_img1"),
            p.get("ref_img2"),
            p.get("ref_img3"),
        ]
        # A supplied reference that is missing or corrupt is an explicit
        # error, never a silent fall-through from edit mode to T2I. Empty
        # slots compact in order (legacy slot mapping is preserved).
        supplied_refs = [
            r for r in raw_refs
            if r is not None and not (isinstance(r, (str, Path)) and not str(r).strip())
        ]
        if len(supplied_refs) > 3:
            raise ValueError(
                f"Qwen-Image 2.1 supports at most 3 reference images, got {len(supplied_refs)}."
            )
        staging_mode = resolve_ref_staging_mode(p.get("qwen_ref_staging"))
        for ref in supplied_refs:
            # Legacy keeps accepting any PIL-decodable format; stable
            # staging additionally needs an allow-listed extension.
            validate_ref_image(ref, restrict_format=staging_mode == MODE_STABLE)
        valid_refs = supplied_refs

        ref_res = int(p.get("ref_resolution", 992)) if valid_refs else 0
        if valid_refs and ref_res <= 0:
            ref_res = 992

        encode_inputs: Dict[str, Any] = {
            "clip": clip_ref,
            "prompt": prompt,
            "negative_prompt": negative,
            "resolution": ref_res,
        }

        ref_stats: List[Dict[str, Any]] = []
        if valid_refs:
            encode_inputs["vae"] = ["3", 0]
            stager = None
            if staging_mode == MODE_STABLE:
                stager = QwenRefStager(
                    self.input_dir,
                    session=p.get("ref_staging_session"),
                    scope_fallback=self._ref_scope_fallback,
                )
            for idx, ref_item in enumerate(valid_refs, start=1):
                load_node_id = str(30 + idx)
                if stager is not None:
                    staged_name, stats = stager.stage(ref_item)
                    stats = {"slot": idx, **stats}
                else:
                    # Legacy staging is measured, not defaulted to 0: time
                    # the copy and report the bytes actually written.
                    started = time.monotonic()
                    staged_name = self.stage_input_image(ref_item, prefix=f"qwen21_ref{idx}")
                    copied = (self.input_dir / staged_name).stat().st_size
                    stats = {"slot": idx, "mode": staging_mode,
                             "staged_name": staged_name, "reused": False,
                             "sha256": None, "bytes": copied,
                             "bytes_copied": copied,
                             "staging_sec": round(time.monotonic() - started, 6)}
                ref_stats.append(stats)
                nodes[load_node_id] = {
                    "class_type": "LoadImage",
                    "inputs": {
                        "image": staged_name,
                    },
                }
                encode_inputs[f"images.image_{idx}"] = [load_node_id, 0]
            if stager is not None:
                eviction = stager.evict_stale([s["staged_name"] for s in ref_stats])
            else:
                eviction = None
        else:
            eviction = None
        # Aggregates are null when any ref went unmeasured; a partial sum
        # would mask the unobserved ref as free. No refs = measured zero.
        def _total(key: str, cast: Any) -> Any:
            if not ref_stats:
                return cast(0)
            if any(not isinstance(s.get(key), (int, float)) for s in ref_stats):
                return None
            return cast(sum(s[key] for s in ref_stats))

        self.last_ref_staging = {
            "mode": staging_mode,
            "refs": ref_stats,
            "reuse_count": sum(1 for s in ref_stats if s.get("reused")),
            "miss_count": sum(1 for s in ref_stats if not s.get("reused")),
            "bytes_copied": _total("bytes_copied", int),
            "staging_sec": (round(_total("staging_sec", float), 6)
                            if _total("staging_sec", float) is not None else None),
            "eviction": eviction,
        }

        nodes["4"] = {
            "class_type": "TextEncodeQwenImage21",
            "inputs": encode_inputs,
        }

        sampler_model_ref = model_ref
        cache_experiment = resolve_qwen_cache_experiment(
            p["qwen_cache_experiment"] if "qwen_cache_experiment" in p else _UNSET)
        if cache_experiment is not None:
            cache_device, cache_dtype = QWEN_CACHE_EXPERIMENTS[cache_experiment]
        elif valid_refs:
            cache_device, cache_dtype = "cpu", "int8"
        else:
            cache_device, cache_dtype = "auto", "default"
        self.last_qwen_cache_config = {
            "experiment": cache_experiment,
            "device": cache_device,
            "dtype": cache_dtype,
            "node_present": bool(p.get("has_qwen_cache", True)),
        }
        if p.get("has_qwen_cache", True):
            nodes["15"] = {
                "class_type": "QwenImage21Cache",
                "inputs": {
                    "model": sampler_model_ref,
                    "device": cache_device,
                    "dtype": cache_dtype,
                },
            }
            sampler_model_ref = ["15", 0]

        if p.get("use_lazycache", False) and int(p["steps"]) >= 12 and p.get("has_lazycache", True):
            nodes["12"] = {
                "class_type": "LazyCache",
                "inputs": {
                    "model": sampler_model_ref,
                    "reuse_threshold": float(p.get("cache_threshold", 0.20)),
                    "start_percent": 0.15,
                    "end_percent": 0.95,
                    "verbose": False,
                },
            }
            sampler_model_ref = ["12", 0]

        latent_source = ["4", 2] if (valid_refs and p.get("lock_ref_size", True)) else ["6", 0]
        nodes["9"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(p["seed"]),
                "steps": int(p["steps"]),
                "cfg": float(p["cfg"]),
                "sampler_name": str(p["sampler"]),
                "scheduler": str(p["scheduler"]),
                "denoise": 1.0,
                "model": sampler_model_ref,
                "positive": ["4", 0],
                "negative": ["4", 1],
                "latent_image": latent_source,
            },
        }
        nodes["10"] = {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["9", 0],
                "vae": ["3", 0],
            },
        }
        return self.attach_final_save_or_upscale(
            nodes=nodes,
            decoded_image_ref=["10", 0],
            params=p,
            filename_prefix="Qwen21_Studio",
            save_node_id="11",
        )
