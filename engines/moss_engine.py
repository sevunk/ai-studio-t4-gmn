# -*- coding: utf-8 -*-
"""
2. OpenMOSS MOSS-Image-SFT 5B Engine (`engines/moss_engine.py`)
Native ComfyUI, shift 5, LazyCache off. Turbo uses Euler/sgm_uniform,
8 steps, CFG 1 (no negative conditioning), automatic DMD latest 0.7 or legacy 1.0.
One explicit DMD slot overrides the automatic choice, including zero to disable.
Balanced follows the 25-step er_sde/simple template without SLG.
Quality uses 50 Euler steps, CFG 3 and negative-branch layer 22.
sgm_uniform approximates the SFT schedule, without claiming Diffusers parity.
"""

import math
from typing import Any, Dict, List, Tuple

from config.catalog import ENGINE_CATALOG
from engines.base import BaseEngine

MOSS_DMD_LORA = "moss_sft_8step_dmd_latest.safetensors"
MOSS_DMD_LORA_LEGACY = "moss_sft_8step_dmd.safetensors"
MOSS_DMD_DEFAULT_STRENGTH = 0.7
MOSS_DMD_NAMES = (MOSS_DMD_LORA, MOSS_DMD_LORA_LEGACY)

MOSS_ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "1:1 Square T4 Recommended (768 × 768)": (768, 768),
    "1:1 Square HD (1024 × 1024)": (1024, 1024),
    "3:4 Portrait (768 × 1024)": (768, 1024),
    "4:3 Landscape (1024 × 768)": (1024, 768),
    "2:3 Poster Portrait (1024 × 1536)": (1024, 1536),
    "3:2 Wide Landscape (1536 × 1024)": (1536, 1024),
}

MOSS_DEFAULT_NEGATIVE = (
    "worst quality, low quality, blurry, distorted, deformed anatomy, watermark, oversaturated, banding"
)


class MossEngine(BaseEngine):
    """Workflow Engine untuk OpenMOSS MOSS-Image-SFT 5B (INT8 ConvRot + Qwen3.5 9B W4A8 + 8-Step DMD LoRA)."""

    engine_id = "moss"
    display_name = str(ENGINE_CATALOG["moss"]["display_name"])
    is_video = False
    supports_ref_images = False
    supports_negative_prompt = True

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
            "shift": 5.0,
            "sampler": "euler",
            "scheduler": "sgm_uniform",
            "width": 768,
            "height": 768,
            "use_lazycache": False,
            "use_slg": False,
            "skip_layer": 22,
            "negative_prompt": MOSS_DEFAULT_NEGATIVE,
            "aspect_ratios": MOSS_ASPECT_RATIOS,
            "default_aspect": "1:1 Square T4 Recommended (768 × 768)",
            "presets": {
                "⚡ Extreme Turbo (8-Step / 4-Step LoRA)": {
                    "steps": 8,
                    "cfg": 1.0,
                    "shift": 5.0,
                    "sampler": "euler",
                    "scheduler": "sgm_uniform",
                    "use_dmd_lora": True,
                    "use_slg": False,
                    "skip_layer": 22,
                    "use_lazycache": False,
                },
                "🚀 Speed (Balanced + LazyCache)": {
                    "steps": 25,
                    "cfg": 2.5,
                    "shift": 5.0,
                    "sampler": "er_sde",
                    "scheduler": "simple",
                    "use_dmd_lora": False,
                    "use_slg": False,
                    "skip_layer": 22,
                    "use_lazycache": False,
                },
                "🎯 High Quality": {
                    "steps": 50,
                    "cfg": 3.0,
                    "shift": 5.0,
                    "sampler": "euler",
                    "scheduler": "sgm_uniform",
                    "use_dmd_lora": False,
                    "use_slg": True,
                    "skip_layer": 22,
                    "use_lazycache": False,
                },
            },
            "placeholder": (
                "A cinematic editorial photograph of a small independent bookstore on a rainy evening, "
                "warm amber light inside, wet pavement reflecting the shop windows, realistic materials, fine detail."
            ),
        }

    def sanitize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        clean = dict(self.default_params)
        clean.update({k: v for k, v in params.items() if v is not None})

        clean["width"] = self.snap_multiple(int(clean.get("width", 768)), mult=16)
        clean["height"] = self.snap_multiple(int(clean.get("height", 768)), mult=16)
        clean["steps"] = max(1, min(100, int(clean.get("steps", 8))))
        clean["cfg"] = max(1.0, min(10.0, float(clean.get("cfg", 1.0))))
        clean["shift"] = max(1.0, min(10.0, float(clean.get("shift", 5.0))))
        clean["skip_layer"] = max(0, min(41, int(clean.get("skip_layer", 22))))
        clean["seed"] = int(clean.get("seed", 42))

        preset_mode = str(clean.get("preset_mode", "⚡ Extreme Turbo"))
        # Resolve before filtering: zero is an explicit opt-out, not an empty slot.
        selected = [(name, float(weight)) for name, weight in clean.get("lora_slots", [])
                    if name in MOSS_DMD_NAMES]
        if len(selected) > 1:
            raise ValueError("Select MOSS DMD in only one LoRA slot, including zero-strength slots.")
        if selected:
            if "Turbo" not in preset_mode:
                raise ValueError("MOSS DMD requires Turbo. Clear the DMD slot or select Turbo.")
            strength = selected[0][1]
            if not math.isfinite(strength) or not -100 <= strength <= 100:
                raise ValueError("MOSS DMD strength must be a finite number between -100 and 100.")
            clean["use_dmd_lora"] = strength != 0
            if strength == 0:
                clean["dmd_warning"] = "DMD disabled by strength 0. 8-step Turbo may be unsuitable without DMD."
        elif "Turbo" in preset_mode and clean["steps"] <= 10 and clean["cfg"] <= 1.2:
            clean["use_dmd_lora"] = bool(clean.get("use_dmd_lora", True))
        else:
            clean["use_dmd_lora"] = False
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
                    "type": "moss_image",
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
                "class_type": "EmptyFlux2LatentImage",
                "inputs": {
                    "width": p["width"],
                    "height": p["height"],
                    "batch_size": 1,
                },
            },
        }

        model_ref: List[Any] = ["1", 0]
        clip_ref: List[Any] = ["2", 0]

        slots = p.get("lora_slots", [])
        # Keep the original DMD node ID and chain manual LoRAs in slot order.
        manual = any(name in MOSS_DMD_NAMES for name, _ in slots)
        if not manual and p["use_dmd_lora"]:
            folder = self.models_dir / "loras"
            if (folder / MOSS_DMD_LORA).is_file():
                slots = [(MOSS_DMD_LORA, MOSS_DMD_DEFAULT_STRENGTH), *slots]
            elif (folder / MOSS_DMD_LORA_LEGACY).is_file():
                slots = [(MOSS_DMD_LORA_LEGACY, 1.0), *slots]
            elif p.get("assume_turbo_lora", False):
                slots = [(MOSS_DMD_LORA, MOSS_DMD_DEFAULT_STRENGTH), *slots]

        seen = set()
        custom_id = 20
        for lora_name, strength in slots:
            if lora_name in MOSS_DMD_NAMES:
                if float(strength) == 0:
                    continue
                node_id = "19"
            else:
                if lora_name in seen or not self.filter_custom_loras([(lora_name, strength)]):
                    continue
                seen.add(lora_name)
                node_id = str(custom_id)
                custom_id += 1
            nodes[node_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": lora_name,
                    "strength_model": float(strength),
                    "model": model_ref,
                },
            }
            model_ref = [node_id, 0]

        nodes["4"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": clip_ref,
            },
        }
        if float(p["cfg"]) <= 1.0:
            nodes["5"] = {
                "class_type": "ConditioningZeroOut",
                "inputs": {
                    "conditioning": ["4", 0],
                },
            }
        else:
            nodes["5"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": negative,
                    "clip": clip_ref,
                },
            }
        # Native ComfyUI MOSS-Image wajib menggunakan ModelSamplingAuraFlow (bukan ModelSamplingSD3)
        nodes["7"] = {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {
                "shift": float(p["shift"]),
                "model": model_ref,
            },
        }

        sampler_model_ref: List[Any] = ["7", 0]
        if p["use_slg"] and p["cfg"] > 1.0:
            nodes["8"] = {
                "class_type": "SkipLayerGuidanceDiTSimple",
                "inputs": {
                    "double_layers": "",
                    "single_layers": str(p["skip_layer"]),
                    "start_percent": 0.0,
                    "end_percent": 1.0,
                    "model": sampler_model_ref,
                },
            }
            sampler_model_ref = ["8", 0]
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
                "negative": ["5", 0],
                "latent_image": ["6", 0],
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
            filename_prefix="MOSS_Studio",
            save_node_id="11",
        )

    @staticmethod
    def workflow_metadata(workflow: Dict[str, Any]) -> Dict[str, Any]:
        """Follow the submitted sampler chain, excluding unused override slots."""
        sampler = workflow["9"]["inputs"]
        node = workflow[sampler["model"][0]]
        loras = []
        skip_layer = None
        while "model" in node["inputs"]:
            inputs = node["inputs"]
            if node["class_type"] == "LoraLoaderModelOnly":
                loras.append({"name": inputs["lora_name"], "strength": inputs["strength_model"]})
            elif node["class_type"] == "SkipLayerGuidanceDiTSimple":
                skip_layer = int(inputs["single_layers"])
            node = workflow[inputs["model"][0]]
        return {
            "loras": loras[::-1], "steps": sampler["steps"], "cfg": sampler["cfg"],
            "sampler": sampler["sampler_name"], "scheduler": sampler["scheduler"],
            "shift": workflow["7"]["inputs"]["shift"], "use_slg": skip_layer is not None,
            "skip_layer": skip_layer, "negative_prompt_active": sampler["cfg"] > 1,
            "vae_name": workflow["3"]["inputs"]["vae_name"],
            "vae_precision_requested": "float32",
            # Configured loader only; effective dtype is runtime
            # evidence recorded by the backend, never claimed here.
            "moss_vae_loader_configured": (
                "explicit_fp32"
                if workflow["3"]["class_type"] == "AIStudioMossFP32VAELoader"
                else "legacy"),
        }
