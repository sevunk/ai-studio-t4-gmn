"""Pure UI helpers, constants, theme utilities, and HTML renderers for AI Studio T4."""
import inspect
from functools import wraps
from html import escape
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr

from config.catalog import (
    BASE_DIR,
    COMFY_DIR,
    ENGINE_CATALOG,
    GALLERY_DIR,
    MODELS_DIR,
    MOSS_SMALL_VAE,
    check_engine_installed,
    get_disk_usage_gb,
    get_other_engine_exclusive_files,
    list_local_models,
)
from core.backend import HeadlessComfyManager
from core.memory_manager import WANGP_PROFILES
from ui import results_feed as feed
from ui.strings import english, redact

THEME_CSS_PATH = Path(__file__).resolve().parent / "theme.css"

# Daftar Lengkap 45 Sampler Resmi ComfyUI (comfy/samplers.py -> KSampler.SAMPLERS)
SAMPLER_CHOICES: List[str] = [
    "euler",
    "er_sde",
    "euler_ancestral",
    "uni_pc",
    "uni_pc_bh2",
    "heun",
    "heunpp2",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "dpmpp_2s_ancestral",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "res_multistep",
    "res_multistep_ancestral",
    "lcm",
    "ddim",
    "ddpm",
    "dpm_2",
    "dpm_2_ancestral",
    "lms",
    "dpm_fast",
    "dpm_adaptive",
    "ipndm",
    "ipndm_v",
    "deis",
    "exp_heun_2_x0",
    "exp_heun_2_x0_sde",
    "gradient_estimation",
    "seeds_2",
    "seeds_3",
    "sa_solver",
    "sa_solver_pece",
    "euler_cfg_pp",
    "euler_ancestral_cfg_pp",
    "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_2m_cfg_pp",
    "res_multistep_cfg_pp",
    "res_multistep_ancestral_cfg_pp",
    "gradient_estimation_cfg_pp",
    "cfgpp_ud10_ab",
]

# Daftar Lengkap 9 Scheduler Resmi ComfyUI (comfy/samplers.py -> KSampler.SCHEDULERS)
SCHEDULER_CHOICES: List[str] = [
    "simple",
    "sgm_uniform",
    "beta",
    "normal",
    "karras",
    "exponential",
    "ddim_uniform",
    "linear_quadratic",
    "kl_optimal",
]

PRESET_MODES: List[str] = [
    "⚡ Extreme Turbo (8-Step / 4-Step LoRA)",
    "🚀 Speed (Balanced + LazyCache)",
    "🎯 High Quality",
]


def preset_choices(engine_id: str):
    labels = ["Turbo", "Balanced", "Quality"] if engine_id == "moss" else ["Turbo", "Speed", "Quality"]
    return list(zip(labels, PRESET_MODES))


def preset_title(engine_id: str, value: str) -> str:
    if engine_id == "moss":
        return {key: label for label, key in preset_choices(engine_id)}.get(value, value)
    return value.split(" ", 1)[-1]


def get_gradio_allowed_paths(
    base_dir: Optional[Path] = None,
    comfy_dir: Optional[Path] = None,
    gallery_dir: Optional[Path] = None,
) -> List[str]:
    """Media directories Gradio may serve — and nothing broader.

    Only the gallery (history/preview/ZIP exports), ComfyUI output, and
    ComfyUI input (staged Qwen/Wan uploads) are exposed. Never the base
    dir, repo root, ComfyUI root, /content, /tmp, or Drive.
    """
    c_dir = Path(comfy_dir or COMFY_DIR).resolve()
    g_dir = Path(gallery_dir or GALLERY_DIR).resolve()
    candidates = [g_dir, g_dir / "exports", c_dir / "output", c_dir / "input"]
    deduped: List[str] = []
    for path in candidates:
        text = str(path)
        if text not in deduped:
            deduped.append(text)
    return deduped


def load_theme_css(css_path: Path = THEME_CSS_PATH) -> str:
    """Membaca isi file `ui/theme.css`."""
    if css_path.exists():
        return css_path.read_text(encoding="utf-8", errors="ignore")
    return ""


def _safe_component(cls: Any, **kwargs: Any) -> Any:
    """
    Helper lintas versi Gradio 4/5/6: memfilter argumen yang tidak didukung oleh
    `inspect.signature(cls.__init__)` agar aplikasi tidak pernah crash karena perbedaan versi.
    """
    try:
        sig = inspect.signature(cls.__init__)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not has_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        pass
    return cls(**kwargs)


def present_as_history(callback: Callable):
    """Keep the original five results in Python, defer media to the history event.

    Gradio copies full Gallery/Video values to its cache even on hidden controls.
    Only replace these two updates at the browser boundary.
    """
    @wraps(callback)
    def present(*args, **kwargs):
        _, _, last_image, stages, telemetry = callback(*args, **kwargs)
        return gr.update(), gr.update(), last_image, stages, telemetry

    return present


def studio_styles(target: Any, css_loader: Callable[[], str] = load_theme_css) -> Dict[str, str]:
    """Gradio 6 scopes css= and drops @supports. Keep the local stylesheet intact."""
    css = css_loader()
    if "head" in inspect.signature(target).parameters:
        return {"head": f"<style>{css}</style>"}
    return {"css": css}


def studio_theme():
    return gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])


def aspects(values):
    return [(v.split(" — ")[0].replace("Resmi", "Official"), v) for v in values]


def render_telemetry_bar_html(
    backend: HeadlessComfyManager,
    engine_id: str,
    base_dir: Optional[Path] = None,
) -> str:
    snap = backend.get_telemetry_snapshot(current_engine_label=feed.ENGINES.get(engine_id, engine_id))
    _, free, total = get_disk_usage_gb(base_dir or BASE_DIR)
    status = "Online" if snap["online"] else "Standby"
    profile = WANGP_PROFILES[backend.memory_manager.profile_for_engine(engine_id)].short_badge
    metrics = [
        ("VRAM", snap["vram_used_gb"], snap["vram_total_gb"]),
        (f"{snap.get('ram_source', 'System')} RAM", snap["ram_used_gb"], snap["ram_total_gb"]),
        ("Disk", total - free, total),
    ]
    bars = "".join(
        (
            f'<span>{name} <b>{used:.1f} / {capacity:.1f} GiB</b>'
            f'<meter value="{used}" max="{capacity}" aria-label="{name}"></meter></span>'
        )
        if used is not None and capacity
        else f'<span>{name} <b>N/A</b></span>'
        for name, used, capacity in metrics
    )
    return (
        f'<div class="metrics"><span class="{status}" title="Backend · {escape(profile)}">{status}</span>'
        f'<span>GPU <b>{escape(redact(snap["gpu_name"]))}</b></span>{bars}</div>'
    )


def render_stepper_html(
    s1_state: str = "idle", s1_val: str = "", s1_sub: str = "Text / vision",
    s2_state: str = "idle", s2_val: str = "", s2_sub: str = "DiT / UNet",
    s3_state: str = "idle", s3_val: str = "", s3_sub: str = "VAE / tiled upscale",
    banner_msg: str = "",
) -> str:
    stages = (
        ("Conditioning", s1_state, s1_val, s1_sub),
        ("Sampling", s2_state, s2_val, s2_sub),
        ("Decode", s3_state, s3_val, s3_sub),
    )
    steps = "".join(
        f'<span class="{escape(state)}" title="{escape(redact(sub))}"><i>{n}</i>'
        f'{name} {escape(value)}</span>'
        for n, (name, state, value, sub) in enumerate(stages, 1)
    )
    # Preserve the machine-readable Phase 2/4 failure markers for callback consumers.
    code = ""
    if banner_msg.startswith("Generation failed"):
        code = "gagal:tidak didukung" if "unsupported" in banner_msg else "gagal"
    return (
        f'<div class="stages">{steps}</div>'
        f'<div role="status" data-error="{code}">{escape(english(banner_msg))}</div>'
    )


def format_on_demand_status_md(
    engine_id: str,
    models_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> str:
    """Menampilkan status ketersediaan file bobot engine yang sedang dipilih beserta sisa ruang disk."""
    m_dir = models_dir or MODELS_DIR
    b_dir = base_dir or BASE_DIR
    meta = ENGINE_CATALOG.get(engine_id, ENGINE_CATALOG["anima"])
    all_ok, missing_specs = check_engine_installed(engine_id, m_dir)
    _, free_gb, total_gb = get_disk_usage_gb(b_dir)
    removable = get_other_engine_exclusive_files(engine_id, m_dir)
    removable_gb = sum(p.stat().st_size for p in removable if p.is_file()) / (1024**3)

    status = "Installed" if all_ok else "Missing files " + ", ".join(f"`{s.filename}`" for s in missing_specs)
    return (
        f"**{meta['short_name']}** (~{meta['approx_size_gb']} GB) · {status}\n\n"
        f"Free disk space {free_gb:.2f} / {total_gb:.1f} GiB. "
        f"Cleaning other models would remove {len(removable)} files (~{removable_gb:.2f} GiB)."
    )


def get_file_dropdown_choices(
    engine_id: str,
    models_dir: Optional[Path] = None,
) -> Tuple[List[str], str, List[str], str, List[str], str, List[str]]:
    """Mengembalikan pilihan dropdown (Diffusion, Text Encoder, VAE, LoRAs) untuk engine aktif."""
    m_dir = models_dir or MODELS_DIR
    defaults = ENGINE_CATALOG.get(engine_id, ENGINE_CATALOG["anima"])["defaults"]  # type: ignore[index]
    def_unet = str(defaults.get("unet", ""))
    def_te = str(defaults.get("text_encoder", ""))
    def_vae = str(defaults.get("vae", ""))

    disk_unets = list_local_models("diffusion", m_dir)
    disk_tes = list_local_models("text_encoder", m_dir)
    disk_vaes = list_local_models("vae", m_dir)
    disk_loras = ["(None)"] + list_local_models("loras", m_dir)

    if def_unet and def_unet not in disk_unets:
        disk_unets = [def_unet] + disk_unets
    if def_te and def_te not in disk_tes:
        disk_tes = [def_te] + disk_tes
    if engine_id == "moss" and MOSS_SMALL_VAE.filename not in disk_vaes:
        disk_vaes.append(MOSS_SMALL_VAE.filename)
    if def_vae and def_vae not in disk_vaes:
        disk_vaes = [def_vae] + disk_vaes

    return (
        disk_unets or ["(No files)"],
        def_unet or (disk_unets[0] if disk_unets else "(No files)"),
        disk_tes or ["(No files)"],
        def_te or (disk_tes[0] if disk_tes else "(No files)"),
        disk_vaes or ["(No files)"],
        def_vae or (disk_vaes[0] if disk_vaes else "(No files)"),
        disk_loras,
    )
