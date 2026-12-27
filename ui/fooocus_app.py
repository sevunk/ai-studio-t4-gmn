"""AI Studio T4 — Gradio workspace and existing engine callbacks."""
import inspect
import os
import random
import re
import shutil
import threading
import time
import traceback
from functools import wraps
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import imageio.v3 as iio
from PIL import Image

from ui import results_feed as feed
from ui.strings import english, redact, safe_errors
from config.catalog import (
    BASE_DIR,
    COMFY_DIR,
    ENGINE_CATALOG,
    GALLERY_DIR,
    MODELS_DIR,
    MOSS_SMALL_VAE,
    UPSCALER_CATALOG,
    check_engine_installed,
    check_file_installed,
    get_disk_usage_gb,
    get_other_engine_exclusive_files,
    list_local_models,
)
from core import perf
from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from core.memory_manager import WANGP_PROFILES, trim_native_memory
from engines import (
    MAIN_ENGINE_IDS,
    QUICK_MOTION_TAGS,
    WAN21_FPS_CHOICES,
    BaseEngine,
    Wan21Engine,
    create_engine_registry,
    resolve_engine_id,
)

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


def preset_choices(engine_id):
    labels = ["Turbo", "Balanced", "Quality"] if engine_id == "moss" else ["Turbo", "Speed", "Quality"]
    return list(zip(labels, PRESET_MODES))


def preset_title(engine_id, value):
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


# Daftarkan GRADIO_ALLOWED_PATHS sejak modul diimpor
os.environ["GRADIO_ALLOWED_PATHS"] = ",".join(get_gradio_allowed_paths())


def load_theme_css() -> str:
    """Membaca isi file `ui/theme.css`."""
    if THEME_CSS_PATH.exists():
        return THEME_CSS_PATH.read_text(encoding="utf-8", errors="ignore")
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


def present_as_history(callback):
    """Keep the original five results in Python, defer media to the history event.

    Gradio copies full Gallery/Video values to its cache even on hidden controls.
    Only replace these two updates at the browser boundary.
    """
    @wraps(callback)
    def present(*args, **kwargs):
        _, _, last_image, stages, telemetry = callback(*args, **kwargs)
        return gr.update(), gr.update(), last_image, stages, telemetry

    return present


def studio_styles(target):
    """Gradio 6 scopes css= and drops @supports. Keep the local stylesheet intact."""
    css = load_theme_css()
    if "head" in inspect.signature(target).parameters:
        return {"head": f"<style>{css}</style>"}
    return {"css": css}


def studio_theme():
    return gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])


def aspects(values):
    return [(v.split(" — ")[0].replace("Resmi", "Official"), v) for v in values]


def render_telemetry_bar_html(backend: HeadlessComfyManager, engine_id: str) -> str:
    snap = backend.get_telemetry_snapshot(current_engine_label=feed.ENGINES.get(engine_id, engine_id))
    _, free, total = get_disk_usage_gb(BASE_DIR)
    status = "Online" if snap["online"] else "Standby"
    profile = WANGP_PROFILES[backend.memory_manager.profile_for_engine(engine_id)].short_badge
    metrics = [("VRAM", snap["vram_used_gb"], snap["vram_total_gb"]),
               (f"{snap.get('ram_source', 'System')} RAM", snap["ram_used_gb"], snap["ram_total_gb"]), ("Disk", total - free, total)]
    bars = "".join(
        (f'<span>{name} <b>{used:.1f} / {capacity:.1f} GiB</b>'
         f'<meter value="{used}" max="{capacity}" aria-label="{name}"></meter></span>')
        if used is not None and capacity else f'<span>{name} <b>N/A</b></span>'
        for name, used, capacity in metrics)
    return (f'<div class="metrics"><span class="{status}" title="Backend · {escape(profile)}">{status}</span>'
            f'<span>GPU <b>{escape(redact(snap["gpu_name"]))}</b></span>{bars}</div>')


def render_stepper_html(
    s1_state="idle", s1_val="", s1_sub="Text / vision",
    s2_state="idle", s2_val="", s2_sub="DiT / UNet",
    s3_state="idle", s3_val="", s3_sub="VAE / tiled upscale",
    banner_msg="",
):
    stages = (("Conditioning", s1_state, s1_val, s1_sub), ("Sampling", s2_state, s2_val, s2_sub),
              ("Decode", s3_state, s3_val, s3_sub))
    steps = "".join(f'<span class="{escape(state)}" title="{escape(redact(sub))}"><i>{n}</i>'
                    f'{name} {escape(value)}</span>' for n, (name, state, value, sub) in enumerate(stages, 1))
    # Preserve the machine-readable Phase 2/4 failure markers for callback consumers.
    code = ""
    if banner_msg.startswith("Generation failed"):
        code = "gagal:tidak didukung" if "unsupported" in banner_msg else "gagal"
    return (f'<div class="stages">{steps}</div>'
            f'<div role="status" data-error="{code}">{escape(english(banner_msg))}</div>')


def format_on_demand_status_md(engine_id: str) -> str:
    """Menampilkan status ketersediaan file bobot engine yang sedang dipilih beserta sisa ruang disk."""
    meta = ENGINE_CATALOG.get(engine_id, ENGINE_CATALOG["anima"])
    all_ok, missing_specs = check_engine_installed(engine_id, MODELS_DIR)
    _, free_gb, total_gb = get_disk_usage_gb(BASE_DIR)
    removable = get_other_engine_exclusive_files(engine_id, MODELS_DIR)
    removable_gb = sum(p.stat().st_size for p in removable if p.is_file()) / (1024**3)

    status = "Installed" if all_ok else "Missing files " + ", ".join(f"`{s.filename}`" for s in missing_specs)
    return (f"**{meta['short_name']}** (~{meta['approx_size_gb']} GB) · {status}\n\n"
            f"Free disk space {free_gb:.2f} / {total_gb:.1f} GiB. "
            f"Cleaning other models would remove {len(removable)} files (~{removable_gb:.2f} GiB).")


def get_file_dropdown_choices(engine_id: str) -> Tuple[List[str], str, List[str], str, List[str], str, List[str]]:
    """Mengembalikan pilihan dropdown (Diffusion, Text Encoder, VAE, LoRAs) untuk engine aktif."""
    defaults = ENGINE_CATALOG.get(engine_id, ENGINE_CATALOG["anima"])["defaults"]  # type: ignore[index]
    def_unet = str(defaults.get("unet", ""))
    def_te = str(defaults.get("text_encoder", ""))
    def_vae = str(defaults.get("vae", ""))

    disk_unets = list_local_models("diffusion", MODELS_DIR)
    disk_tes = list_local_models("text_encoder", MODELS_DIR)
    disk_vaes = list_local_models("vae", MODELS_DIR)
    disk_loras = ["(None)"] + list_local_models("loras", MODELS_DIR)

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


def build_fooocus_studio_app(
    backend: Optional[HeadlessComfyManager] = None,
    downloader: Optional[UniversalDownloader] = None,
    gallery: Optional[GalleryManager] = None,
) -> gr.Blocks:
    """Build the six-engine studio and standalone upscaler."""
    backend_mgr = backend or HeadlessComfyManager(comfy_dir=COMFY_DIR)
    dl_mgr = downloader or UniversalDownloader(models_root=MODELS_DIR)
    gal_mgr = gallery or GalleryManager(gallery_dir=GALLERY_DIR)
    engines = create_engine_registry(comfy_dir=COMFY_DIR)

    allowed_paths = get_gradio_allowed_paths(
        base_dir=BASE_DIR,
        comfy_dir=backend_mgr.comfy_dir,
        gallery_dir=gal_mgr.gallery_dir,
    )
    os.environ["GRADIO_ALLOWED_PATHS"] = ",".join(allowed_paths)

    # Pilih engine awal: utamakan engine yang sudah terinstal di disk, default ke 'anima'
    initial_engine_id = "anima"
    for eid in MAIN_ENGINE_IDS:
        ok, _ = check_engine_installed(eid, MODELS_DIR)
        if ok:
            initial_engine_id = eid
            break

    init_eng = engines[initial_engine_id]
    init_def = init_eng.default_params
    init_preset_val = str(init_def.get("default_preset", PRESET_MODES[0]))
    init_unets, init_u, init_tes, init_t, init_vaes, init_v, init_loras = get_file_dropdown_choices(
        initial_engine_id
    )
    init_aspects = list(init_def["aspect_ratios"].keys()) + ["Custom"]
    init_aspect_val = init_def["default_aspect"]
    init_w, init_h = init_def["aspect_ratios"][init_aspect_val]

    engine_radio_choices = [
        (feed.ENGINES[eid], eid) for eid in MAIN_ENGINE_IDS
    ]
    wangp_profile_choices = [("Auto", "auto")] + [
        (prof.display_name.split(" (")[0], pid) for pid, prof in WANGP_PROFILES.items()
    ]

    blocks_kwargs: Dict[str, Any] = {
        "title": "AI Studio T4",
        "analytics_enabled": False,
    }
    try:
        gr_major = int(str(getattr(gr, "__version__", "5.0.0")).split(".")[0])
    except Exception:
        gr_major = 5

    if gr_major < 6:
        blocks_kwargs.update(studio_styles(gr.Blocks))
        try:
            blocks_kwargs["theme"] = studio_theme()
        except Exception:
            pass

    with _safe_component(gr.Blocks, **blocks_kwargs) as demo:
        demo._studio_allowed_paths = allowed_paths
        last_rendered_image_state = gr.State("")
        # Preserve the five callback slots. The .then listener presents saved
        # results via thumbnails, so these targets never stream original media.
        with gr.Column(visible=False):
            main_image_gallery = gr.Gallery(visible=not init_eng.is_video)
            main_video_player = gr.Video(visible=init_eng.is_video, autoplay=False)
        with gr.Column(elem_id="studio-root"):
            with gr.Row(elem_id="topbar"):
                gr.HTML(feed.NAV, elem_id="navigation")
                telemetry_html = gr.HTML(render_telemetry_bar_html(backend_mgr, initial_engine_id), elem_id="metrics")

            with gr.Row(elem_id="workspace"):
                with gr.Column(min_width=0, elem_id="sidebar"):
                    gr.HTML(f'<h2>{feed.icon("settings")} Generation settings</h2>')
                    engine_selector = gr.Dropdown(engine_radio_choices, value=initial_engine_id,
                                                  label="Model / engine", elem_id="engine")
                    preset_mode_radio = gr.Radio(
                        preset_choices(initial_engine_id),
                        value=init_preset_val, label="Preset", elem_id="preset")
                    aspect_dropdown = gr.Dropdown(aspects(init_aspects), value=init_aspect_val, label="Aspect ratio")
                    with gr.Row():
                        width_slider = gr.Slider(320, 1536, step=16, value=init_w, label="Width", min_width=110)
                        height_slider = gr.Slider(320, 1536, step=16, value=init_h, label="Height", min_width=110)
                    with gr.Group(visible=init_eng.is_video) as video_specific_group:
                        wan_frames_slider = gr.Slider(17, 81, step=4, value=49, label="Source frames")
                        wan_fps_dropdown = gr.Dropdown(
                            [(v.split(" (")[0], v) for v in WAN21_FPS_CHOICES],
                            value=WAN21_FPS_CHOICES[0], label="Frame rate")
                    with gr.Row():
                        steps_slider = gr.Slider(1, 60, step=1, value=init_def["steps"], label="Steps", min_width=110)
                        cfg_slider = gr.Slider(1, 10, step=0.1, value=init_def["cfg"], label="CFG", min_width=110)
                    seed_number = gr.Textbox(value="-1", lines=1, max_lines=1, label="Seed  ·  −1 for random", elem_id="seed")
                    with gr.Row():
                        sampler_dd = gr.Dropdown(SAMPLER_CHOICES, value=init_def["sampler"], label="Sampler", min_width=110)
                        scheduler_dd = gr.Dropdown(SCHEDULER_CHOICES, value=init_def["scheduler"], label="Scheduler", min_width=110)
                    chk_auto_upscale = gr.Checkbox(value=False, label="Auto upscale")
                    with gr.Accordion("Advanced settings", open=False):
                        wangp_profile_dd = gr.Dropdown(wangp_profile_choices, label="Memory profile",
                                                       value=backend_mgr.memory_manager.manual_profile_id or "auto")
                        shift_slider = gr.Slider(0.5, 10, step=0.1, value=init_def["shift"], label="Shift",
                                                 visible=initial_engine_id in ("z_image", "moss", "wan21"))
                        with gr.Row(visible=not init_eng.is_video) as lazycache_arch_row:
                            use_lazycache_chk = gr.Checkbox(bool(init_def.get("use_lazycache", False)), label="LazyCache / Qwen cache")
                            lazycache_thresh_slider = gr.Slider(0.05, 0.50, step=0.05, value=0.20, label="Cache threshold")
                        with gr.Row(visible=initial_engine_id == "moss") as moss_arch_row:
                            moss_slg_chk = gr.Checkbox(bool(init_def.get("use_slg", False)), label="MOSS SLG",
                                                      info="At CFG 1, negative prompts and SLG are inactive.")
                            moss_skip_layer_num = gr.Number(value=int(init_def.get("skip_layer", 22)), precision=0, label="Skip layer")
                    with gr.Accordion("Model overrides", open=False):
                        unet_override_dd = gr.Dropdown(init_unets, value=init_u, label="Diffusion / UNet")
                        clip_override_dd = gr.Dropdown(init_tes, value=init_t, label="Text encoder")
                        vae_override_dd = gr.Dropdown(init_vaes, value=init_v, label="VAE")
                        btn_refresh_disk = gr.Button("Refresh local files")
                    with gr.Accordion("LoRA mixer", open=False):
                        slots = []
                        for number, weight in enumerate((0.8, 0.6, 0.5), 1):
                            slots.append((gr.Dropdown(init_loras, value="(None)", label=f"LoRA {number}"),
                                          gr.Slider(-2, 2, step=0.05, value=weight, label="Strength")))
                        (lora1_dd, lora1_str), (lora2_dd, lora2_str), (lora3_dd, lora3_str) = slots
                        with gr.Group(visible=init_eng.is_video) as wan_lora_Controls_group:
                            wan_lightx2v_slider = gr.Slider(0, 1.5, step=0.05, value=1.0, label="Lightx2v strength")
                            btn_wan_autotune = gr.Button("Auto-tune custom LoRA")
                        local_lora_file = gr.File(type="filepath", file_types=[".safetensors"], label="Local LoRA")
                        btn_upload_local_lora = gr.Button("Install in slot 1")
                    with gr.Accordion("Model downloads", open=False):
                        on_demand_status_md = gr.Markdown(format_on_demand_status_md(initial_engine_id))
                        btn_download_engine = gr.Button("Download this engine")
                        btn_clean_other_engines = gr.Button("Clean other models")
                        custom_dl_url_box = gr.Textbox(lines=2, label="Hugging Face, Civitai or ModelScope URLs")
                        custom_dl_folder_dd = gr.Dropdown(["loras", "diffusion_models", "text_encoders", "vae", "upscale_models"],
                                                          value="loras", label="Target folder")
                        custom_dl_overwrite_chk = gr.Checkbox(
                            False, label="Overwrite existing file (otherwise saved as name__2)")
                        btn_custom_dl = gr.Button("Download via aria2c")
                    with gr.Accordion("Backend & maintenance", open=False):
                        flush_btn = gr.Button("Flush RAM / VRAM")
                        btn_restart_daemon = gr.Button("Restart backend")
                        daemon_log_box = gr.Textbox(lines=10, label="ComfyUI log", interactive=False)
                        btn_refresh_log = gr.Button("Refresh log")

                with gr.Column(min_width=0, elem_id="canvas"):
                    with gr.Column(elem_id="composer"):
                        prompt_box = gr.Textbox(lines=2, max_lines=4, show_label=False, elem_id="prompt",
                                                placeholder="Describe what you want to create…")
                        with gr.Row(elem_id="tools"):
                            negative_toggle = gr.Checkbox(False, label="Negative prompt", min_width=130)
                            chk_input_image = gr.Checkbox(False, label="Upscaler", min_width=95, elem_id="toggle-upscale")
                            with gr.Group(visible=not init_eng.is_video, elem_classes=["batch-size"]) as image_specific_group:
                                batch_count_slider = gr.Slider(1, 4, step=1, value=1, label="Batch", min_width=88, elem_id="batch")
                            generate_btn = gr.Button("Generate", variant="primary", elem_id="generate", min_width=110)
                            stop_btn = gr.Button("Stop", elem_id="stop", min_width=68)
                        with gr.Column(elem_id="inputs"):
                            negative_prompt_box = gr.Textbox(
                                lines=2, label="Negative prompt", visible=False,
                                value=str(init_def.get("negative_prompt", "worst quality, low quality, blurry, deformed, bad anatomy, watermark, jpeg artifacts")))
                            with gr.Column(visible=False, elem_id="upscaler") as input_image_drawer:
                                gr.HTML("<h3>Standalone Upscaler</h3>")
                                with gr.Row():
                                    upscale_input_img = gr.Image(type="filepath", height=185, label="Upscale image", min_width=200)
                                    with gr.Column(min_width=200):
                                        upscaler_model_dropdown = gr.Dropdown(list(UPSCALER_CATALOG), value="4x-UltraSharp.safetensors", label="Upscaler model")
                                        upscale_scale_radio = gr.Radio(["1.5x", "2.0x", "4.0x"], value="2.0x", label="Scale")
                                        with gr.Row():
                                            send_last_to_upscaler_btn = gr.Button("Use last result", min_width=100)
                                            run_standalone_upscale_btn = gr.Button("Upscale", variant="primary", min_width=100)
                            with gr.Column(visible=init_eng.is_video, elem_id="wan-inputs") as wan_panel:
                                gr.HTML('<h3>Input Images <small>Wan 2.1 · Start Frame required</small></h3>')
                                with gr.Row():
                                    wan_start_img = gr.Image(type="pil", height=146, label="Start Frame", elem_id="start-frame", min_width=145)
                                    with gr.Column(min_width=200):
                                        wan_auto_crop_chk = gr.Checkbox(True, label="Auto-crop to 480p")
                                        wan_ratio_info_html = gr.HTML("Upload the first frame to calculate the target size.")
                                        with gr.Row(elem_id="motion-tags"):
                                            btn_motion_push, btn_motion_orbit, btn_motion_pan, btn_motion_wind, btn_motion_hand = [
                                                gr.Button(tag, size="sm", min_width=115) for tag in
                                                ("+ Slow Push-In", "+ Orbit Shot", "+ Smooth Pan", "+ Wind & Hair", "+ Handheld Realism")]
                            with gr.Column(visible=initial_engine_id == "qwen21", elem_id="qwen-inputs") as qwen_panel:
                                gr.HTML('<h3>Input Images <small>Qwen 2.1 · Optional</small></h3>'
                                        '<p>Use 1–3 references by name in your prompt, or leave empty for text only.</p>')
                                with gr.Row(elem_id="references"):
                                    qwen_ref1, qwen_ref2, qwen_ref3 = [
                                        _safe_component(gr.Image, type="filepath", height=122, label=f"<image{n}>",
                                                        placeholder="Upload", min_width=0,
                                                        elem_id=f"reference-{n}") for n in range(1, 4)]
                                with gr.Row(elem_id="ref-settings"):
                                    qwen_lock_ratio_chk = gr.Checkbox(True, label="Lock reference aspect ratio", min_width=210)
                                    qwen_ref_res_slider = gr.Slider(0, 1536, step=32, value=992, label="Reference resolution", min_width=200)
                    stepper_bar_html = gr.HTML(render_stepper_html(), elem_id="stepper")
                    with gr.Column(elem_id="history"):
                        gr.HTML('<h2>Generation feed</h2>')
                        timeline = gr.HTML("Loading results…", elem_id="timeline")
                        older = gr.Button("Load older results", visible=False, elem_id="older")
                        history_window = gr.State((feed.PAGE_SIZE, None))

            with gr.Column(elem_id="library"):
                with gr.Row(elem_id="library-tools"):
                    gr.HTML("<h2>Gallery</h2>")
                    kind = gr.Radio(["All", "Images", "Videos"], value="All", show_label=False, elem_id="kind", min_width=200)
                    model_filter = gr.Dropdown([("All engines", "All")] + [(v, k) for k, v in feed.ENGINES.items()],
                                               value="All", show_label=False, label="Engine", min_width=155)
                    sort = gr.Dropdown(["Newest first", "Oldest first"], value="Newest first", show_label=False, label="Order", min_width=135)
                    btn_refresh_history = gr.Button("Refresh", min_width=80)
                    btn_export_zip = gr.Button("Export ZIP", min_width=95)
                zip_download_file = gr.File(label="Gallery archive", visible=False, interactive=False)
                grid = gr.HTML("Loading gallery…", elem_id="grid")
                more = gr.Button("Load more", visible=False, elem_id="more")
                limit = gr.State(feed.PAGE_SIZE)
            viewer = gr.HTML(elem_id="viewer")
            with gr.Column(elem_id="media-events"):
                selected = gr.Textbox()
                inspect_item, btn_copy_params, btn_send_selected_to_upscaler, btn_delete_history_item = [
                    gr.Button(action, elem_id=f"action-{action}") for action in ("inspect", "reuse", "send", "delete")]

        def _get_merged_samplers_and_schedulers() -> Tuple[List[str], List[str]]:
            """Menggabungkan 45 Sampler & 9 Scheduler resmi dengan daftar dinamis dari server ComfyUI jika aktif."""
            samplers = list(SAMPLER_CHOICES)
            schedulers = list(SCHEDULER_CHOICES)
            dyn_s, dyn_sch = backend_mgr.get_samplers_and_schedulers()
            for s in dyn_s:
                if s not in samplers:
                    samplers.append(s)
            for sch in dyn_sch:
                if sch not in schedulers:
                    schedulers.append(sch)
            return samplers, schedulers

        def on_engine_change(selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            eng = engines[eng_id]
            d = eng.default_params
            unets, u_val, tes, t_val, vaes, v_val, loras = get_file_dropdown_choices(eng_id)
            aspect_keys = list(d["aspect_ratios"].keys()) + ["Custom"]
            def_aspect = d["default_aspect"]
            w_val, h_val = d["aspect_ratios"][def_aspect]

            def_preset = str(d.get("default_preset", PRESET_MODES[0]))
            p_cfg = d.get("presets", {}).get(def_preset, {})

            samplers, schedulers = _get_merged_samplers_and_schedulers()
            target_sampler = str(p_cfg.get("sampler", d["sampler"]))
            target_scheduler = str(p_cfg.get("scheduler", d["scheduler"]))
            if target_sampler not in samplers:
                samplers.append(target_sampler)
            if target_scheduler not in schedulers:
                schedulers.append(target_scheduler)

            show_shift = eng_id in ("z_image", "moss", "wan21")
            show_lazycache = eng_id in ("anima", "z_image", "moss", "qwen21", "krea2")
            show_moss = eng_id == "moss"

            return (
                # 1-2. Preserve output slots while the feed stays mounted.
                gr.update(visible=not eng.is_video),
                gr.update(visible=eng.is_video),
                # 3-5. Placeholder prompt, Negative prompt default, & Preset Mode default
                gr.update(placeholder=("Describe the scene or reference <image1>, <image2> or <image3>."
                                       if eng_id == "qwen21" else d["placeholder"])),
                gr.update(value=str(d.get("negative_prompt", ""))),
                gr.update(choices=preset_choices(eng_id), value=def_preset),
                # 6-8. Aspect ratio & ukuran
                gr.update(choices=aspects(aspect_keys), value=def_aspect),
                gr.update(value=w_val),
                gr.update(value=h_val),
                # 9-11. Grup kontrol Video vs Image
                gr.update(visible=eng.is_video),
                gr.update(visible=not eng.is_video),
                gr.update(visible=eng.is_video),
                # 12-16. Parameter sampling utama (Steps, CFG, Shift + visibilitas, Sampler, Scheduler)
                gr.update(value=int(p_cfg.get("steps", d["steps"]))),
                gr.update(value=float(p_cfg.get("cfg", d["cfg"]))),
                gr.update(value=float(p_cfg.get("shift", d["shift"])), visible=show_shift),
                gr.update(choices=samplers, value=target_sampler),
                gr.update(choices=schedulers, value=target_scheduler),
                # 17-20. Nilai parameter spesifik arsitektur
                gr.update(value=bool(p_cfg.get("use_lazycache", d.get("use_lazycache", False)))),
                gr.update(value=bool(p_cfg.get("use_slg", d.get("use_slg", False)))),
                gr.update(value=int(p_cfg.get("skip_layer", d.get("skip_layer", 22)))),
                gr.update(value=float(p_cfg.get("lightx2v_strength", d.get("lightx2v_strength", 1.0)))),
                # 21-22. Visibilitas baris spesifik arsitektur
                gr.update(visible=show_lazycache),
                gr.update(visible=show_moss),
                # 23-25. File overrides
                gr.update(choices=unets, value=u_val),
                gr.update(choices=tes, value=t_val),
                gr.update(choices=vaes, value=v_val),
                # 26-28. Reset ketiga slot Custom LoRA ke (None) agar bebas crash lintas arsitektur!
                gr.update(choices=loras, value="(None)"),
                gr.update(choices=loras, value="(None)"),
                gr.update(choices=loras, value="(None)"),
                # 29-32. Status On-Demand & WanGP Profile & Telemetry Bar & Stepper
                format_on_demand_status_md(eng_id),
                gr.update(value=backend_mgr.memory_manager.manual_profile_id or "auto"),
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(
                    banner_msg=(
                        f"{feed.ENGINES[eng_id]} · {preset_title(eng_id, def_preset)} "
                        f"({p_cfg.get('steps', d['steps'])} steps, CFG {p_cfg.get('cfg', d['cfg'])}, "
                        f"{target_sampler}/{target_scheduler}) applied."
                    )
                ),
            )

        def on_preset_change(selected_eng_val: str, preset_label: str):
            eng_id = resolve_engine_id(selected_eng_val)
            eng = engines[eng_id]
            d = eng.default_params
            presets = d.get("presets", {})
            p_cfg = presets.get(preset_label, {})
            if not p_cfg:
                return tuple(gr.update() for _ in range(10))

            samplers, schedulers = _get_merged_samplers_and_schedulers()
            target_sampler = str(p_cfg.get("sampler", d["sampler"]))
            target_scheduler = str(p_cfg.get("scheduler", d["scheduler"]))
            if target_sampler not in samplers:
                samplers.append(target_sampler)
            if target_scheduler not in schedulers:
                schedulers.append(target_scheduler)

            steps_v = int(p_cfg.get("steps", d["steps"]))
            cfg_v = float(p_cfg.get("cfg", d["cfg"]))
            shift_v = float(p_cfg.get("shift", d["shift"]))

            return (
                gr.update(value=steps_v),
                gr.update(value=cfg_v),
                gr.update(value=shift_v),
                gr.update(choices=samplers, value=target_sampler),
                gr.update(choices=schedulers, value=target_scheduler),
                gr.update(value=bool(p_cfg.get("use_lazycache", False))),
                gr.update(value=bool(p_cfg.get("use_slg", False))),
                gr.update(value=int(p_cfg.get("skip_layer", d.get("skip_layer", 22)))),
                gr.update(value=float(p_cfg.get("lightx2v_strength", d.get("lightx2v_strength", 1.0)))),
                render_stepper_html(
                    banner_msg=(
                        f"{preset_title(eng_id, preset_label)} applied to {eng_id.upper()} · "
                        f"Steps={steps_v}, CFG={cfg_v}, Sampler={target_sampler}, Scheduler={target_scheduler}."
                    )
                ),
            )

        def on_aspect_change(selected_eng_val: str, aspect_key: str):
            eng_id = resolve_engine_id(selected_eng_val)
            ratios = engines[eng_id].default_params.get("aspect_ratios", {})
            if aspect_key in ratios:
                w, h = ratios[aspect_key]
                return gr.update(value=w), gr.update(value=h)
            return gr.update(), gr.update()

        def on_wan_start_image_change(pil_img: Optional[Image.Image], auto_crop: bool, cur_w: int, cur_h: int):
            if pil_img is None:
                return gr.update(), gr.update(), "Upload a start frame first."
            ow, oh = pil_img.size
            rec_w, rec_h = Wan21Engine.compute_optimal_480p_size(ow, oh, target_pixels=int(cur_w) * int(cur_h))
            new_w, new_h = (rec_w, rec_h) if auto_crop else (int(cur_w), int(cur_h))
            mode = "Auto" if auto_crop else "Manual"
            info = f"Original {ow}×{oh} px · Target {new_w}×{new_h} px ({mode} · Lanczos center crop)"
            return gr.update(value=new_w), gr.update(value=new_h), info

        def append_tag_to_prompt(cur_prompt: str, tag_key: str) -> str:
            phrase = QUICK_MOTION_TAGS.get(tag_key, "")
            cur = (cur_prompt or "").strip().rstrip(",")
            if not cur:
                return phrase
            if phrase.lower() in cur.lower():
                return cur_prompt
            return f"{cur}, {phrase}"

        @safe_errors
        def on_download_active_engine(selected_eng_val: str, progress=gr.Progress(track_tqdm=True)):
            eng_id = resolve_engine_id(selected_eng_val)
            progress(0.05, desc=f"Downloading {eng_id} weights with aria2c...")
            dl_mgr.download_engine(eng_id)
            unets, u_val, tes, t_val, vaes, v_val, loras = get_file_dropdown_choices(eng_id)
            return (
                format_on_demand_status_md(eng_id),
                gr.update(choices=unets, value=u_val),
                gr.update(choices=tes, value=t_val),
                gr.update(choices=vaes, value=v_val),
                gr.update(choices=loras),
                gr.update(choices=loras),
                gr.update(choices=loras),
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(banner_msg=f"{eng_id.upper()} weights downloaded."),
            )

        def on_clean_other_engines(selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            backend_mgr.free_memory(unload_models=True)
            removable = get_other_engine_exclusive_files(eng_id, MODELS_DIR)
            freed_bytes = 0
            removed_count = 0
            for p in removable:
                if p.is_file():
                    try:
                        freed_bytes += p.stat().st_size
                        p.unlink(missing_ok=True)
                        removed_count += 1
                    except Exception:
                        pass
            trim_native_memory()
            freed_gb = freed_bytes / (1024**3)
            unets, u_val, tes, t_val, vaes, v_val, loras = get_file_dropdown_choices(eng_id)
            return (
                format_on_demand_status_md(eng_id),
                gr.update(choices=unets, value=u_val),
                gr.update(choices=tes, value=t_val),
                gr.update(choices=vaes, value=v_val),
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(
                    banner_msg=f"Removed {removed_count} files and freed {freed_gb:.2f} GiB."
                ),
            )

        def on_refresh_disk(selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            unets, u_val, tes, t_val, vaes, v_val, loras = get_file_dropdown_choices(eng_id)
            return (
                format_on_demand_status_md(eng_id),
                gr.update(choices=unets, value=u_val),
                gr.update(choices=tes, value=t_val),
                gr.update(choices=vaes, value=v_val),
                gr.update(choices=loras),
                gr.update(choices=loras),
                gr.update(choices=loras),
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(banner_msg="Local models and LoRAs refreshed."),
            )

        @safe_errors
        def on_custom_url_download(raw_urls: str, target_folder: str, selected_eng_val: str,
                                   overwrite_existing: bool = False):
            eng_id = resolve_engine_id(selected_eng_val)
            entries = UniversalDownloader.parse_entries(raw_urls)
            if not entries:
                raise gr.Error("Enter a Hugging Face, Civitai or ModelScope URL.")
            downloaded_names: List[str] = []
            for item in entries:
                paths = dl_mgr.download_custom_url(
                    item, target_subdir=target_folder,
                    overwrite=bool(overwrite_existing))
                downloaded_names.extend(p.name for p in paths)
            unets, u_val, tes, t_val, vaes, v_val, loras = get_file_dropdown_choices(eng_id)
            first_lora = downloaded_names[0] if (target_folder == "loras" and downloaded_names) else "(None)"
            return (
                gr.update(choices=unets, value=u_val),
                gr.update(choices=tes, value=t_val),
                gr.update(choices=vaes, value=v_val),
                gr.update(choices=loras, value=first_lora if first_lora in loras else "(None)"),
                gr.update(choices=loras),
                gr.update(choices=loras),
                format_on_demand_status_md(eng_id),
                render_stepper_html(
                    banner_msg=f"Downloaded {len(downloaded_names)} files to `{target_folder}`: {', '.join(downloaded_names)}"
                ),
            )

        @safe_errors
        def on_upload_local_lora(filepath: Optional[str], selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            if not filepath:
                raise gr.Error("Choose a .safetensors file.")
            src = Path(filepath)
            if src.suffix.lower() != ".safetensors":
                raise gr.Error("Only .safetensors files are supported.")
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", src.name)
            dst = MODELS_DIR / "loras" / safe_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            _, _, _, _, _, _, loras = get_file_dropdown_choices(eng_id)
            return (
                gr.update(choices=loras, value=dst.name),
                gr.update(choices=loras),
                gr.update(choices=loras),
                render_stepper_html(banner_msg=f"Installed {dst.name} in slot 1."),
            )

        def on_wan_autotune():
            return (
                gr.update(value=0.85),
                gr.update(value=6),
                gr.update(value=1.0),
                render_stepper_html(
                    banner_msg="Wan 2.1 auto-tune enabled · Lightx2v Strength = 0.85, Steps = 6, CFG = 1.0."
                ),
            )

        def on_wangp_profile_change(profile_id: str, selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            mm = backend_mgr.memory_manager
            mm.set_profile(profile_id)
            mm.active_profile_id = mm.profile_for_engine(eng_id)
            prof = mm.active_profile
            return (
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(banner_msg=f"Memory profile · {prof.display_name.split(' (')[0]}"),
            )

        # Satu token per pekerjaan aktif. Jangan biarkan interrupt terlambat mengenai job berikutnya.
        active_jobs = {}
        job_lock = threading.Lock()

        def on_stop_execution(selected_eng_val: str, request: gr.Request = None):
            eng_id = resolve_engine_id(selected_eng_val)
            with job_lock:
                cancelled = active_jobs.get(request.session_hash if request else None)
                if cancelled is None:
                    msg = "No active job in this session."
                else:
                    cancelled.set()
                    msg = backend_mgr.interrupt()
            return (
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(banner_msg=f"{msg}"),
            )

        def on_flush_memory(selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            msg = backend_mgr.free_memory(unload_models=True)
            return (
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(banner_msg=f"{msg}"),
            )

        @safe_errors
        def on_restart_daemon(selected_eng_val: str):
            eng_id = resolve_engine_id(selected_eng_val)
            msg = backend_mgr.restart(engine_id=eng_id)
            return (
                english(backend_mgr.get_recent_logs(40)),
                render_telemetry_bar_html(backend_mgr, eng_id),
                render_stepper_html(banner_msg=f"{msg}"),
            )

        @present_as_history
        @safe_errors
        def on_run_standalone_upscale(
            img_path: Optional[str],
            upscaler_model: str,
            scale_str: str,
            selected_eng_val: str,
            progress=gr.Progress(track_tqdm=False),
            request: gr.Request = None,
        ):
            eng_id = resolve_engine_id(selected_eng_val)
            if not img_path or not Path(img_path).is_file():
                raise gr.Error("Upload an image or choose Use last result.")
            if upscaler_model not in UPSCALER_CATALOG:
                raise gr.Error("Choose an available upscaler.")

            session = request.session_hash if request else None
            cancelled = threading.Event()
            with job_lock:
                active_jobs[session] = cancelled
            try:
                up_eng = engines["upscaler"]
                wf = up_eng.build_workflow(
                    {
                        "input_image": img_path,
                        "upscaler_model": upscaler_model,
                        "upscale_factor": scale_str,
                    }
                )
                # Pastikan model upscaler terunduh
                spec = UPSCALER_CATALOG[upscaler_model]
                ok, _ = check_file_installed(spec, MODELS_DIR)
                if not ok:
                    progress(0.05, desc=f"Downloading upscaler {upscaler_model}...")
                    if cancelled.is_set():
                        raise InterruptedError("Upscale cancelled.")
                    dl_mgr.download_upscaler(upscaler_model)

                if cancelled.is_set():
                    raise InterruptedError("Upscale cancelled.")
                out_bytes_list, timings = backend_mgr.execute_workflow(
                    engine_id="upscaler",
                    workflow=wf,
                    progress_cb=lambda r, d: progress(r, desc=english(d)),
                    cancelled=cancelled,
                )
            finally:
                with job_lock:
                    active_jobs.pop(session, None)
            if not out_bytes_list:
                raise RuntimeError("Upscaler returned no images.")

            saved_img, _ = gal_mgr.save_image_item(
                image_bytes=out_bytes_list[0],
                engine_id="upscaler",
                seed=0,
                metadata={
                    "engine_display": f"Standalone Tiled Upscaler ({upscaler_model})",
                    "prompt": f"Standalone Upscale ({scale_str}) using {upscaler_model}",
                    "upscale_info": f"{upscaler_model} ({scale_str} Lanczos)",
                    **timings,
                },
            )
            stepper_done = render_stepper_html(
                s1_state="done",
                s1_val=perf.fmt_seconds(timings.get("t_stage1")),
                s1_sub="Load Image & Spandrel Model",
                s2_state="done",
                s2_val=perf.fmt_seconds(timings.get("t_stage2")),
                s2_sub="512×512 Tiled Super-Resolution",
                s3_state="done",
                s3_val=perf.fmt_seconds(timings.get("t_stage3")),
                s3_sub=f"Lanczos {scale_str} Output",
                banner_msg=f"Standalone Upscale ({scale_str} · {upscaler_model}) completed in {timings['total_elapsed_sec']}s.",
            )
            return (
                gr.update(visible=True, value=[(str(saved_img), f"Upscaled {scale_str} ({timings['total_elapsed_sec']}s)")]),
                gr.update(visible=False),
                str(saved_img),
                stepper_done,
                render_telemetry_bar_html(backend_mgr, eng_id),
            )

        def missing_workflow_models(eng_id, workflow):
            # Validasi semua override sebelum mengunduh bobot bawaan yang dipakai.
            specs = list(ENGINE_CATALOG[eng_id]["files"]) + list(UPSCALER_CATALOG.values())
            if eng_id == "moss":
                specs.append(MOSS_SMALL_VAE)
            required = set()
            for node in workflow.values():
                for key, folder in (
                    ("unet_name", "diffusion_models"),
                    ("clip_name", "clip_vision" if node["class_type"] == "CLIPVisionLoader" else "text_encoders"),
                    ("clip_name1", "text_encoders"), ("clip_name2", "text_encoders"),
                    ("vae_name", "vae"), ("lora_name", "loras"), ("model_name", "upscale_models"),
                ):
                    if key in node["inputs"]:
                        required.add((folder, node["inputs"][key]))

            missing = []
            for spec in specs:
                key = (spec.subdir, spec.filename)
                if key in required:
                    required.remove(key)
                    if not check_file_installed(spec, MODELS_DIR)[0]:
                        if spec == MOSS_SMALL_VAE and spec.resolve_local_path(MODELS_DIR).exists():
                            raise ValueError(f"Existing {spec.filename} is incomplete. Check it before retrying.")
                        missing.append(spec)
            for folder, name in required:
                if name not in list_local_models(folder, MODELS_DIR):
                    raise FileNotFoundError(f"Local model missing or incomplete: {folder}/{name}")
            return missing

        def download_missing(missing, progress, cancelled):
            started = time.monotonic()
            for spec in missing:
                if cancelled.is_set():
                    raise InterruptedError("Generation cancelled.")
                progress(0.02, desc=f"Downloading {spec.filename}...")
                if cancelled.is_set():
                    raise InterruptedError("Generation cancelled.")
                dl_mgr.download_spec(spec)
            return round(time.monotonic() - started, 3)

        @present_as_history
        def on_main_generate(
            selected_eng_val: str,
            preset_mode: str,
            prompt: str,
            negative_prompt: str,
            width: int,
            height: int,
            batch_count: int,
            seed: str,
            steps: int,
            cfg: float,
            shift: float,
            sampler: str,
            scheduler: str,
            unet_name: str,
            clip_name: str,
            vae_name: str,
            lora1: str,
            str1: float,
            lora2: str,
            str2: float,
            lora3: str,
            str3: float,
            use_lazycache: bool,
            cache_thresh: float,
            moss_slg: bool,
            moss_skip_layer: int,
            auto_upscale: bool,
            upscaler_model: str,
            upscale_scale_str: str,
            wan_start_pil: Optional[Image.Image],
            wan_auto_crop: bool,
            wan_frames: int,
            wan_fps_choice: str,
            wan_lightx2v_str: float,
            qwen_img1: Optional[str],
            qwen_img2: Optional[str],
            qwen_img3: Optional[str],
            qwen_lock_ratio: bool,
            qwen_ref_res: int,
            progress=gr.Progress(track_tqdm=False),
            request: gr.Request = None,
        ):
            click_timer = perf.StageTimer()
            click_timer.mark("click")
            eng_id = resolve_engine_id(selected_eng_val)
            eng = engines[eng_id]

            session = request.session_hash if request else None
            cancelled = threading.Event()
            with job_lock:
                active_jobs[session] = cancelled
            rendered_gallery_items: List[Tuple[str, str]] = []
            last_img_path_str = ""
            try:
                if not prompt or not prompt.strip():
                    raise ValueError("Enter a prompt first.")
                if eng.is_video and wan_start_pil is None:
                    raise ValueError("Wan 2.1 I2V requires a start frame.")

                lora_slots = [(lora1, float(str1)), (lora2, float(str2)), (lora3, float(str3))]
                count = 1 if eng.is_video else max(1, min(4, int(batch_count)))
                if isinstance(seed, float):
                    if not seed.is_integer() or abs(seed) >= 2**53:
                        raise ValueError("Imprecise seed. Enter a decimal integer as text.")
                    seed = int(seed)
                if not re.fullmatch(r"-1|[0-9]+", str(seed).strip()):
                    raise ValueError("Use a nonnegative integer seed or -1 for random.")
                base_seed = int(seed)
                if base_seed + count - 1 > 2**64 - 1:
                    raise ValueError("Final batch seed exceeds the ComfyUI limit (18446744073709551615).")

                # ==============================================================
                # CABANG A: ENGINE VIDEO (WAN 2.1 I2V 14B 480P)
                # ==============================================================
                if eng.is_video:
                    actual_seed = random.randint(1, 2**31 - 1) if base_seed == -1 else base_seed
                    params = {
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "width": width,
                        "height": height,
                        "frames": wan_frames,
                        "fps_choice": wan_fps_choice,
                        "steps": steps,
                        "cfg": cfg,
                        "shift": shift,
                        "sampler": sampler,
                        "scheduler": scheduler,
                        "seed": actual_seed,
                        "unet_name": unet_name,
                        "clip_name": clip_name,
                        "vae_name": vae_name,
                        "lightx2v_strength": wan_lightx2v_str,
                        "lora_slots": lora_slots,
                        "start_image": wan_start_pil,
                        "auto_aspect_crop": wan_auto_crop,
                    }
                    workflow = eng.build_workflow(params)
                    video_node = workflow["8"]["inputs"]
                    sampler_node = workflow["11"]["inputs"]
                    actual_seed = sampler_node["seed"]
                    click_timer.mark("preprocessed")
                    download_sec = download_missing(missing_workflow_models(eng_id, workflow), progress, cancelled)

                    if cancelled.is_set():
                        raise InterruptedError("Generation cancelled.")
                    frame_bytes_list, timings = backend_mgr.execute_workflow(
                        engine_id=eng_id,
                        workflow=workflow,
                        cancelled=cancelled,
                        progress_cb=lambda r, d: progress(r, desc=english(d)),
                    )
                    encode_started = time.monotonic()
                    target_fps = Wan21Engine.parse_target_fps(wan_fps_choice)
                    progress(0.94, desc=f"Encoding MP4 ({target_fps} FPS True-Duration)...")
                    mp4_tmp, jpg_tmp, true_dur = Wan21Engine.encode_frames_to_mp4(
                        frame_bytes_list=frame_bytes_list,
                        target_fps=target_fps,
                        output_dir=gal_mgr.gallery_dir,
                        seed=actual_seed,
                    )
                    video_info = iio.immeta(mp4_tmp, plugin="FFMPEG")
                    actual_fps = round(video_info["fps"])
                    output_w, output_h = video_info["size"]
                    # MP4 CFR 16–32 FPS. Durasi header FFmpeg presisi 0,01 s (< setengah frame).
                    output_frames = round(video_info.get("duration", true_dur) * actual_fps)
                    true_dur = output_frames / actual_fps
                    if actual_fps != target_fps:
                        gr.Warning(f"Interpolation to {target_fps} FPS failed. Saved at {actual_fps} FPS.")

                    active_loras = [
                        {"name": node["inputs"]["lora_name"], "strength": node["inputs"]["strength_model"]}
                        for node in workflow.values() if node["class_type"] == "LoraLoaderModelOnly"
                    ]
                    lightx2v = workflow.get("19", {}).get("inputs", {}).get("strength_model", 0.0)
                    video_encode_sec = round(time.monotonic() - encode_started, 3)
                    timings.update({
                        "download_sec": download_sec,
                        "video_encode_sec": video_encode_sec,
                        "preprocess_sec": click_timer.duration("click", "preprocessed"),
                    })
                    save_started = time.monotonic()
                    saved_mp4, saved_jpg, saved_json = gal_mgr.save_video_item(
                        mp4_src_path=mp4_tmp,
                        thumbnail_jpg_src_path=jpg_tmp,
                        engine_id=eng_id,
                        seed=actual_seed,
                        metadata={
                            "engine_display": eng.display_name,
                            "prompt": prompt,
                            "negative_prompt": negative_prompt,
                            "requested": {
                                "width": width, "height": height, "frames": wan_frames,
                                "fps": target_fps, "seed": base_seed, "lightx2v_strength": wan_lightx2v_str,
                                "loras": [{"name": n, "strength": s} for n, s in lora_slots if n and n != "(None)"],
                            },
                            "workflow": {
                                "width": video_node["width"], "height": video_node["height"],
                                "frames": video_node["length"],
                            },
                            "source_frames": len(frame_bytes_list),
                            "width": output_w,
                            "height": output_h,
                            "frames": output_frames,
                            "fps": actual_fps,
                            "duration_sec": true_dur,
                            "steps": sampler_node["steps"],
                            "cfg": sampler_node["cfg"],
                            "shift": workflow["10"]["inputs"]["shift"],
                            "sampler": sampler_node["sampler_name"],
                            "scheduler": sampler_node["scheduler"],
                            "unet_name": workflow["9"]["inputs"]["unet_name"],
                            "clip_name": workflow["1"]["inputs"]["clip_name"],
                            "vae_name": workflow["7"]["inputs"]["vae_name"],
                            "lightx2v_strength": lightx2v,
                            "loras": active_loras,
                            **timings,
                        },
                    )
                    gal_mgr.update_metadata(saved_json, {
                        "gallery_save_sec": round(time.monotonic() - save_started, 3),
                        "end_to_end_sec": click_timer.duration("click", "done") or round(
                            time.monotonic() - click_timer.marks["click"], 3),
                    })
                    stepper_done = render_stepper_html(
                        s1_state="done",
                        s1_val=perf.fmt_seconds(timings.get("t_stage1")),
                        s1_sub=f"UMT5-XXL + CLIP Vision ({output_w}×{output_h})",
                        s2_state="done",
                        s2_val=perf.fmt_seconds(timings.get("t_stage2")),
                        s2_sub=f"Wan 14B ({sampler_node['steps']} Steps, Lightx2v {lightx2v})",
                        s3_state="done",
                        s3_val=perf.fmt_seconds(timings.get("t_stage3")),
                        s3_sub=f"{true_dur:.6g}s Video @ {actual_fps} FPS",
                        banner_msg=(
                            f"Wan 2.1 video completed in {timings['total_elapsed_sec']}s · "
                            f"Duration {true_dur:.6g}s ({actual_fps} FPS) · Seed: {actual_seed}"
                        ),
                    )
                    return (
                        gr.update(visible=False),
                        gr.update(visible=True, value=str(saved_mp4)),
                        str(saved_jpg) if saved_jpg else "",
                        stepper_done,
                        render_telemetry_bar_html(backend_mgr, eng_id),
                    )

                # ==============================================================
                # CABANG B: 5 ENGINE GAMBAR (ANIMA, Z-IMAGE, MOSS, QWEN 2.1, KREA 2)
                # ==============================================================
                stage_totals = {"t_stage1": [], "t_stage2": [], "t_stage3": [], "total_elapsed_sec": []}
                download_sec = 0.0
                used_seeds: List[int] = []

                has_lazy = use_lazycache
                has_qwen_c = eng_id == "qwen21"
                if has_qwen_c:
                    for ref in (qwen_img1, qwen_img2, qwen_img3):
                        if isinstance(ref, (str, Path)) and ref and not Path(ref).is_file():
                            raise FileNotFoundError(f"Reference image not found: {ref}")

                for idx in range(count):
                    if cancelled.is_set():
                        raise InterruptedError("Generation cancelled.")
                    this_seed = (
                        random.randint(1, 2**31 - 1)
                        if base_seed == -1
                        else base_seed + idx
                    )
                    used_seeds.append(this_seed)

                    params = {
                        "preset_mode": preset_mode,
                        # Sertakan LoRA bawaan aktif dalam workflow meski belum diunduh.
                        "assume_turbo_lora": eng_id == "moss",
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "width": width,
                        "height": height,
                        "steps": steps,
                        "cfg": cfg,
                        "shift": shift,
                        "flow_shift": shift,
                        "sampler": sampler,
                        "scheduler": scheduler,
                        "seed": this_seed,
                        "unet_name": unet_name,
                        "clip_name": clip_name,
                        "vae_name": vae_name,
                        "lora_slots": lora_slots,
                        "use_lazycache": use_lazycache,
                        "cache_threshold": cache_thresh,
                        "has_lazycache": has_lazy,
                        "has_qwen_cache": has_qwen_c,
                        "use_slg": moss_slg,
                        "skip_layer": moss_skip_layer,
                        "ref_img1": qwen_img1,
                        "ref_img2": qwen_img2,
                        "ref_img3": qwen_img3,
                        # P2A stable staging scope (opt-in via env); the
                        # session hash is hashed again before any path use.
                        "ref_staging_session": session,
                        "lock_ref_size": qwen_lock_ratio,
                        "ref_resolution": qwen_ref_res,
                        "auto_upscale": auto_upscale,
                        "upscaler_model": upscaler_model,
                        "upscale_factor": upscale_scale_str,
                    }
                    clean_p = eng.sanitize_params(params)
                    if idx == 0 and eng_id == "moss" and clean_p.get("dmd_warning"):
                        gr.Warning(clean_p["dmd_warning"])
                    if idx == 0 and (has_lazy or has_qwen_c):
                        if not backend_mgr.is_ready():
                            # Validasi lokal tanpa menyalin gambar referensi dua kali.
                            preview = eng.build_workflow(dict(params, ref_img1=None, ref_img2=None, ref_img3=None))
                            missing_workflow_models(eng_id, preview)
                            if cancelled.is_set():
                                raise InterruptedError("Generation cancelled.")
                            backend_mgr.start(engine_id=eng_id)
                            if cancelled.is_set():
                                raise InterruptedError("Generation cancelled.")
                        has_lazy = has_lazy and backend_mgr.has_node("LazyCache")
                        has_qwen_c = has_qwen_c and backend_mgr.has_node("QwenImage21Cache")
                        params.update(has_lazycache=has_lazy, has_qwen_cache=has_qwen_c)
                    workflow = eng.build_workflow(params)
                    if idx == 0:
                        click_timer.mark("preprocessed")
                        download_sec = download_missing(missing_workflow_models(eng_id, workflow), progress, cancelled)

                    if cancelled.is_set():
                        raise InterruptedError("Generation cancelled.")
                    out_bytes_list, timings = backend_mgr.execute_workflow(
                        engine_id=eng_id,
                        workflow=workflow,
                        cancelled=cancelled,
                        progress_cb=lambda r, d, b_idx=idx: progress(
                            (b_idx + r) / count,
                            desc=f"[Batch {b_idx+1}/{count}] {english(d)}",
                        ),
                    )
                    # Job finished: Qwen stable refs are known-inactive
                    # for eviction. Cancel/failure never reaches here, so
                    # those refs stay protected as unknown-status.
                    if eng_id == "qwen21":
                        eng.release_ref_staging()
                    for _key in stage_totals:
                        stage_totals[_key].append(timings.get(_key))
                    timings.update({
                        "download_sec": download_sec if idx == 0 else 0.0,
                        "preprocess_sec": click_timer.duration("click", "preprocessed") if idx == 0 else None,
                    })

                    active_loras = [
                        {"name": n, "strength": s}
                        for n, s in BaseEngine.filter_custom_loras(lora_slots)
                    ]
                    upscale_note = (
                        f"Tiled {upscale_scale_str} ({upscaler_model})"
                        if auto_upscale
                        else "Native Resolution"
                    )
                    for img_bytes in out_bytes_list:
                        save_started = time.monotonic()
                        saved_img, saved_json = gal_mgr.save_image_item(
                            image_bytes=img_bytes,
                            engine_id=eng_id,
                            seed=this_seed,
                            metadata={
                                "engine_display": eng.display_name,
                                "prompt": prompt,
                                "negative_prompt": negative_prompt,
                                "width": clean_p["width"],
                                "height": clean_p["height"],
                                "steps": clean_p["steps"],
                                "cfg": clean_p["cfg"],
                                "shift": clean_p.get("shift", 1.0),
                                "sampler": clean_p["sampler"],
                                "scheduler": clean_p["scheduler"],
                                "unet_name": unet_name,
                                "clip_name": clip_name,
                                "vae_name": vae_name,
                                "loras": active_loras,
                                "upscale_info": upscale_note,
                                **(eng.workflow_metadata(workflow) if eng_id == "moss" else {}),
                                **({"ref_staging": getattr(eng, "last_ref_staging", {}),
                                    "qwen_cache_config": getattr(eng, "last_qwen_cache_config", {})}
                                   if eng_id == "qwen21" else {}),
                                **timings,
                            },
                        )
                        gal_mgr.update_metadata(saved_json, {
                            "gallery_save_sec": round(time.monotonic() - save_started, 3),
                            "end_to_end_sec": round(time.monotonic() - click_timer.marks["click"], 3),
                        })
                        last_img_path_str = str(saved_img)
                        rendered_gallery_items.append(
                            (str(saved_img), f"{eng_id.upper()} · seed {this_seed} ({timings['total_elapsed_sec']}s)")
                        )

                stepper_done = render_stepper_html(
                    s1_state="done",
                    s1_val=perf.fmt_seconds(perf.sum_measured(stage_totals["t_stage1"])),
                    s1_sub=f"WanGP Guard + {clip_name[:22]}",
                    s2_state="done",
                    s2_val=perf.fmt_seconds(perf.sum_measured(stage_totals["t_stage2"])),
                    s2_sub=f"{unet_name[:24]} ({steps} Steps)",
                    s3_state="done",
                    s3_val=perf.fmt_seconds(perf.sum_measured(stage_totals["t_stage3"])),
                    s3_sub="VAE Decode + Tiled Upscale" if auto_upscale else "VAE Decode",
                    banner_msg=(
                        f"Rendered {len(rendered_gallery_items)} image(s) in {perf.fmt_seconds(perf.sum_measured(stage_totals['total_elapsed_sec']))} · "
                        f"Engine: {eng_id.upper()} · Seed: {', '.join(map(str, used_seeds))}"
                    ),
                )
                return (
                    gr.update(visible=True, value=rendered_gallery_items),
                    gr.update(visible=False),
                    last_img_path_str,
                    stepper_done,
                    render_telemetry_bar_html(backend_mgr, eng_id),
                )
            except Exception as exc:
                if cancelled.is_set():
                    return (
                        gr.update(visible=True, value=rendered_gallery_items) if rendered_gallery_items else gr.update(),
                        gr.update(), last_img_path_str,
                        render_stepper_html(banner_msg="Generation cancelled."),
                        render_telemetry_bar_html(backend_mgr, eng_id),
                    )
                tb = traceback.format_exc()
                print(redact(tb), flush=True)
                precision_note = " · MOSS VAE requested FP32" if eng_id == "moss" else ""
                err_stepper = render_stepper_html(
                    s1_state="idle",
                    s2_state="idle",
                    s3_state="idle",
                    banner_msg=f"Generation failed{precision_note} · {type(exc).__name__}: {exc}",
                )
                return (
                    gr.update(),
                    gr.update(),
                    "",
                    err_stepper,
                    render_telemetry_bar_html(backend_mgr, eng_id),
                )
            finally:
                with job_lock:
                    active_jobs.pop(session, None)

        def use_last_result(path):
            for item in feed.items(gal_mgr, gal_mgr.list_items()):
                image = item.preview if item.video else item.path
                if image and str(image) == path:
                    return gr.update(value=path)
            gr.Info("No recent image available.")
            return gr.update()

        def on_inspect_history_item(key):
            return feed.detail(feed.lookup(gal_mgr, key))

        def on_copy_history_params(selected_media_path: str):
            item = feed.lookup(gal_mgr, selected_media_path)
            if not item:
                return (*[gr.update() for _ in range(8)], render_stepper_html(banner_msg="Media no longer available."))
            meta = item.meta
            fields = ("prompt", "negative_prompt", "width", "height", "steps", "cfg", "shift", "seed")
            updates = [gr.update(value=str(meta[k]) if k == "seed" else meta[k])
                       if meta.get(k) is not None else gr.update() for k in fields]
            applied = ", ".join(k.replace("_", " ") for k in fields if meta.get(k) is not None)
            message = (f"Reused: {applied}." if applied else "No reusable parameters available.")
            if item.retired:
                message += (f" Warning: this result was made with the retired "
                            f"{feed.HISTORICAL_ENGINES[item.engine]} engine, which is no longer "
                            f"available; parameters were applied to the currently selected engine only.")
            return (*updates, render_stepper_html(banner_msg=(
                message + " Engine, models, LoRAs, sampler and scheduler unchanged.")))

        def on_send_selected_to_upscaler(selected_media_path: str):
            item = feed.lookup(gal_mgr, selected_media_path)
            if not item or item.video:
                return gr.update(), gr.update(), render_stepper_html(banner_msg="Select an available image.")
            return gr.update(value=True), gr.update(value=str(item.path)), render_stepper_html(banner_msg="Image sent to Upscaler.")

        def on_delete_history_item(key):
            item = feed.lookup(gal_mgr, key)
            if not item or not gal_mgr.delete_item(str(item.path)):
                gr.Warning("Media unavailable or could not be deleted.")
            return "", gr.update(visible=False, value=None)

        def on_export_gallery_zip():
            zp = gal_mgr.export_all_to_zip()
            if not zp:
                gr.Info("There are no results to export.")
            return gr.update(visible=bool(zp), value=str(zp) if zp else None)

        def render_page(records, media, engine, order, count):
            shown, total = feed.page(records, media, engine, order, count)
            return feed.render(shown, grid=True), gr.update(visible=len(shown) < total), count

        def history_page(records, window, extend=False):
            count, last_key = window
            # New results can arrive between pages. Keep the loaded tail in view.
            if last_key:
                count = max(count, next((n for n, item in enumerate(records, 1)
                                         if item.key == last_key), 0))
            if extend:
                count += feed.PAGE_SIZE
            shown = records[:count]
            return (feed.render(shown), gr.update(visible=len(records) > count),
                    (count, shown[-1].key if shown else None))

        def load_older(window):
            return history_page(list(feed.items(gal_mgr, gal_mgr.list_items())), window, extend=True)

        def refresh(tuples, paths, summary, media, engine, order, count, window=(feed.PAGE_SIZE, None)):
            records = list(feed.items(gal_mgr, (tuples, paths, summary)))
            return (*history_page(records, window), *render_page(records, media, engine, order, count))

        def filter_gallery(media, engine, order, count=0):
            records = feed.items(gal_mgr, gal_mgr.list_items())
            return render_page(records, media, engine, order, count + feed.PAGE_SIZE)

        filters = [kind, model_filter, sort]
        gallery_outputs = [grid, more, limit]
        listing = [gr.State(), gr.State(), gr.State()]
        instant = dict(queue=False, show_progress="hidden")

        history_outputs = [timeline, older, history_window]
        older.click(load_older, history_window, history_outputs, **instant)

        def bind_history(event):
            event(gal_mgr.list_items, [], listing, **instant).then(
                refresh, [*listing, *filters, limit, history_window], [*history_outputs, *gallery_outputs], **instant)

        negative_toggle.change(lambda v: gr.update(visible=v), negative_toggle, negative_prompt_box, **instant)
        # The composer stays fixed while only its attachments scroll.
        chk_input_image.change(
            lambda v: gr.update(visible=v), chk_input_image, input_image_drawer, **instant
        ).then(fn=None, js="() => document.getElementById('inputs')?.scrollTo(0, 0)", **instant)
        engine_selector.change(
            lambda v: (gr.update(visible=v == "wan21"), gr.update(visible=v == "qwen21")),
            engine_selector, [wan_panel, qwen_panel], **instant
        ).then(fn=None, js="""() => {
            const area = document.getElementById('inputs');
            const panel = area?.querySelector('#wan-inputs, #qwen-inputs');
            if (panel) area.scrollTop += panel.getBoundingClientRect().top - area.getBoundingClientRect().top;
        }""", **instant)

        engine_selector.change(
            fn=on_engine_change,
            inputs=[engine_selector],
            outputs=[
                main_image_gallery,
                main_video_player,
                prompt_box,
                negative_prompt_box,
                preset_mode_radio,
                aspect_dropdown,
                width_slider,
                height_slider,
                video_specific_group,
                image_specific_group,
                wan_lora_Controls_group,
                steps_slider,
                cfg_slider,
                shift_slider,
                sampler_dd,
                scheduler_dd,
                use_lazycache_chk,
                moss_slg_chk,
                moss_skip_layer_num,
                wan_lightx2v_slider,
                lazycache_arch_row,
                moss_arch_row,
                unet_override_dd,
                clip_override_dd,
                vae_override_dd,
                lora1_dd,
                lora2_dd,
                lora3_dd,
                on_demand_status_md,
                wangp_profile_dd,
                telemetry_html,
                stepper_bar_html,
            ],
            queue=False,
        )

        preset_mode_radio.change(
            fn=on_preset_change,
            inputs=[engine_selector, preset_mode_radio],
            outputs=[
                steps_slider,
                cfg_slider,
                shift_slider,
                sampler_dd,
                scheduler_dd,
                use_lazycache_chk,
                moss_slg_chk,
                moss_skip_layer_num,
                wan_lightx2v_slider,
                stepper_bar_html,
            ],
            queue=False,
        )

        aspect_dropdown.change(
            fn=on_aspect_change,
            inputs=[engine_selector, aspect_dropdown],
            outputs=[width_slider, height_slider],
            queue=False,
        )

        gr.on(
            triggers=[wan_start_img.change, wan_auto_crop_chk.input],
            fn=on_wan_start_image_change,
            inputs=[wan_start_img, wan_auto_crop_chk, width_slider, height_slider],
            outputs=[width_slider, height_slider, wan_ratio_info_html],
            **instant,
        )

        # Quick Motion Tags untuk Wan 2.1
        btn_motion_push.click(lambda p: append_tag_to_prompt(p, "+ Slow Push-In"), inputs=[prompt_box], outputs=[prompt_box], queue=False)
        btn_motion_orbit.click(lambda p: append_tag_to_prompt(p, "+ Orbit Shot"), inputs=[prompt_box], outputs=[prompt_box], queue=False)
        btn_motion_pan.click(lambda p: append_tag_to_prompt(p, "+ Smooth Pan"), inputs=[prompt_box], outputs=[prompt_box], queue=False)
        btn_motion_wind.click(lambda p: append_tag_to_prompt(p, "+ Wind & Hair"), inputs=[prompt_box], outputs=[prompt_box], queue=False)
        btn_motion_hand.click(lambda p: append_tag_to_prompt(p, "+ Handheld Realism"), inputs=[prompt_box], outputs=[prompt_box], queue=False)

        # Standalone Upscaler (Non-Blocking terhadap History Gallery)
        send_last_to_upscaler_btn.click(
            fn=use_last_result,
            inputs=[last_rendered_image_state],
            outputs=[upscale_input_img],
            queue=False,
        )
        # Older Gradio versions do not expose show_progress_on.
        progress_target = ({"show_progress_on": [stepper_bar_html]}
                           if "show_progress_on" in inspect.signature(generate_btn.click).parameters else {})
        upscale_evt = run_standalone_upscale_btn.click(
            fn=on_run_standalone_upscale,
            inputs=[
                upscale_input_img,
                upscaler_model_dropdown,
                upscale_scale_radio,
                engine_selector,
            ],
            outputs=[
                main_image_gallery,
                main_video_player,
                last_rendered_image_state,
                stepper_bar_html,
                telemetry_html,
            ],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
            show_progress="minimal",
            **progress_target,
        )
        bind_history(upscale_evt.then)

        # Models & LoRA Tab Events
        btn_download_engine.click(
            fn=on_download_active_engine,
            inputs=[engine_selector],
            outputs=[
                on_demand_status_md,
                unet_override_dd,
                clip_override_dd,
                vae_override_dd,
                lora1_dd,
                lora2_dd,
                lora3_dd,
                telemetry_html,
                stepper_bar_html,
            ],
        )
        btn_clean_other_engines.click(
            fn=on_clean_other_engines,
            inputs=[engine_selector],
            outputs=[
                on_demand_status_md,
                unet_override_dd,
                clip_override_dd,
                vae_override_dd,
                telemetry_html,
                stepper_bar_html,
            ],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )
        btn_refresh_disk.click(
            fn=on_refresh_disk,
            inputs=[engine_selector],
            outputs=[
                on_demand_status_md,
                unet_override_dd,
                clip_override_dd,
                vae_override_dd,
                lora1_dd,
                lora2_dd,
                lora3_dd,
                telemetry_html,
                stepper_bar_html,
            ],
            queue=False,
        )
        btn_custom_dl.click(
            fn=on_custom_url_download,
            inputs=[custom_dl_url_box, custom_dl_folder_dd, engine_selector,
                    custom_dl_overwrite_chk],
            outputs=[
                unet_override_dd,
                clip_override_dd,
                vae_override_dd,
                lora1_dd,
                lora2_dd,
                lora3_dd,
                on_demand_status_md,
                stepper_bar_html,
            ],
        )
        btn_upload_local_lora.click(
            fn=on_upload_local_lora,
            inputs=[local_lora_file, engine_selector],
            outputs=[lora1_dd, lora2_dd, lora3_dd, stepper_bar_html],
            queue=False,
        )
        btn_wan_autotune.click(
            fn=on_wan_autotune,
            inputs=[],
            outputs=[wan_lightx2v_slider, steps_slider, cfg_slider, stepper_bar_html],
            queue=False,
        )

        # Sampler & Developer Tab Events
        # Pembaruan dropdown dari on_engine_change bukan pilihan manual.
        wangp_profile_dd.input(
            fn=on_wangp_profile_change,
            inputs=[wangp_profile_dd, engine_selector],
            outputs=[telemetry_html, stepper_bar_html],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )
        btn_refresh_log.click(
            fn=lambda: english(backend_mgr.get_recent_logs(40)),
            inputs=[],
            outputs=[daemon_log_box],
            queue=False,
        )
        btn_restart_daemon.click(
            fn=on_restart_daemon,
            inputs=[engine_selector],
            outputs=[daemon_log_box, telemetry_html, stepper_bar_html],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )

        # Main Generate / Stop / Flush Events
        # Refresh history separately to keep navigation available during generation.
        gen_evt = generate_btn.click(
            fn=on_main_generate,
            inputs=[
                engine_selector,
                preset_mode_radio,
                prompt_box,
                negative_prompt_box,
                width_slider,
                height_slider,
                batch_count_slider,
                seed_number,
                steps_slider,
                cfg_slider,
                shift_slider,
                sampler_dd,
                scheduler_dd,
                unet_override_dd,
                clip_override_dd,
                vae_override_dd,
                lora1_dd,
                lora1_str,
                lora2_dd,
                lora2_str,
                lora3_dd,
                lora3_str,
                use_lazycache_chk,
                lazycache_thresh_slider,
                moss_slg_chk,
                moss_skip_layer_num,
                chk_auto_upscale,
                upscaler_model_dropdown,
                upscale_scale_radio,
                wan_start_img,
                wan_auto_crop_chk,
                wan_frames_slider,
                wan_fps_dropdown,
                wan_lightx2v_slider,
                qwen_ref1,
                qwen_ref2,
                qwen_ref3,
                qwen_lock_ratio_chk,
                qwen_ref_res_slider,
            ],
            outputs=[
                main_image_gallery,
                main_video_player,
                last_rendered_image_state,
                stepper_bar_html,
                telemetry_html,
            ],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
            show_progress="minimal",
            **progress_target,
        )
        bind_history(gen_evt.then)

        stop_btn.click(
            fn=on_stop_execution,
            inputs=[engine_selector],
            outputs=[telemetry_html, stepper_bar_html],
            queue=False,
        )
        flush_btn.click(
            fn=on_flush_memory,
            inputs=[engine_selector],
            outputs=[telemetry_html, stepper_bar_html],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )

        demo.load(fn=None, js=feed.BIND_UI, queue=False)
        bind_history(demo.load)
        bind_history(btn_refresh_history.click)
        for control in filters:
            control.input(filter_gallery, filters, gallery_outputs, **instant)
        more.click(filter_gallery, [*filters, limit], gallery_outputs, **instant)
        inspect_item.click(on_inspect_history_item, selected, viewer, **instant)
        btn_copy_params.click(on_copy_history_params, selected,
                              [prompt_box, negative_prompt_box, width_slider, height_slider, steps_slider,
                               cfg_slider, shift_slider, seed_number, stepper_bar_html], **instant)
        btn_send_selected_to_upscaler.click(on_send_selected_to_upscaler, selected,
                                            [chk_input_image, upscale_input_img, stepper_bar_html], **instant)
        deleted = btn_delete_history_item.click(on_delete_history_item, selected, [viewer, zip_download_file], **instant)
        bind_history(deleted.then)
        btn_export_zip.click(on_export_gallery_zip, [], zip_download_file, queue=False)

    return demo
