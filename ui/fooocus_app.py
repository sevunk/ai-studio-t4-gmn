"""Colab T4 Diffusion — Gradio workspace facade and declarative event wiring."""
import inspect
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from config.catalog import (
    BASE_DIR,
    COMFY_DIR,
    ENGINE_CATALOG,
    GALLERY_DIR,
    MODELS_DIR,
    check_engine_installed,
)
from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from engines import (
    MAIN_ENGINE_IDS,
    QUICK_MOTION_TAGS,
    Wan21Engine,
    create_engine_registry,
)
from ui import results_feed as feed
from ui import strings
from ui.context import StudioContext
from ui.gallery_handlers import create_gallery_handlers
from ui.generation_handlers import create_generation_handlers
from ui.helpers import (
    PRESET_MODES,
    SAMPLER_CHOICES,
    SCHEDULER_CHOICES,
    THEME_CSS_PATH,
    _safe_component,
    aspects,
    format_on_demand_status_md as _format_on_demand_status_md,
    get_file_dropdown_choices as _get_file_dropdown_choices,
    get_gradio_allowed_paths,
    load_theme_css as _load_theme_css,
    present_as_history,
    preset_choices,
    preset_title,
    render_stepper_html,
    render_telemetry_bar_html as _render_telemetry_bar_html,
    studio_styles as _studio_styles,
    studio_theme,
)
from ui.layout import build_studio_layout
from ui.settings_handlers import create_settings_handlers
from ui.strings import english

# Daftarkan GRADIO_ALLOWED_PATHS sejak modul diimpor
os.environ["GRADIO_ALLOWED_PATHS"] = ",".join(get_gradio_allowed_paths())


def load_theme_css() -> str:
    """Membaca isi file `ui/theme.css`."""
    return _load_theme_css(THEME_CSS_PATH)


def studio_styles(target: Any) -> Dict[str, str]:
    """Gradio 6 scopes css= and drops @supports. Keep the local stylesheet intact."""
    return _studio_styles(target, css_loader=load_theme_css)


def render_telemetry_bar_html(backend: HeadlessComfyManager, engine_id: str) -> str:
    return _render_telemetry_bar_html(backend, engine_id, base_dir=BASE_DIR)


def format_on_demand_status_md(engine_id: str) -> str:
    return _format_on_demand_status_md(engine_id, models_dir=MODELS_DIR, base_dir=BASE_DIR)


def get_file_dropdown_choices(
    engine_id: str,
) -> Tuple[List[str], str, List[str], str, List[str], str, List[str]]:
    return _get_file_dropdown_choices(engine_id, models_dir=MODELS_DIR)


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

    ctx = StudioContext(
        backend=backend_mgr,
        downloader=dl_mgr,
        gallery=gal_mgr,
        engines=engines,
        get_models_dir=lambda: MODELS_DIR,
        get_base_dir=lambda: BASE_DIR,
        randint_fn=lambda a, b: random.randint(a, b),
        render_telemetry_fn=lambda b, eid: render_telemetry_bar_html(b, eid),
    )

    blocks_kwargs: Dict[str, Any] = {
        "title": "Colab T4 Diffusion",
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
        ui_c = build_studio_layout(ctx, initial_engine_id)

        settings_h = create_settings_handlers(ctx)
        gen_h = create_generation_handlers(ctx)
        gal_h = create_gallery_handlers(ctx)

        on_engine_change = settings_h["on_engine_change"]
        on_preset_change = settings_h["on_preset_change"]
        on_aspect_change = settings_h["on_aspect_change"]
        on_wan_start_image_change = settings_h["on_wan_start_image_change"]
        append_tag_to_prompt = settings_h["append_tag_to_prompt"]
        on_download_active_engine = settings_h["on_download_active_engine"]
        on_clean_other_engines = settings_h["on_clean_other_engines"]
        on_refresh_disk = settings_h["on_refresh_disk"]
        on_custom_url_download = settings_h["on_custom_url_download"]
        on_upload_local_lora = settings_h["on_upload_local_lora"]
        on_wan_autotune = settings_h["on_wan_autotune"]
        on_wangp_profile_change = settings_h["on_wangp_profile_change"]
        on_stop_execution = settings_h["on_stop_execution"]
        on_flush_memory = settings_h["on_flush_memory"]
        on_restart_daemon = settings_h["on_restart_daemon"]

        on_run_standalone_upscale = gen_h["on_run_standalone_upscale"]
        on_main_generate = gen_h["on_main_generate"]

        use_last_result = gal_h["use_last_result"]
        on_inspect_history_item = gal_h["on_inspect_history_item"]
        on_copy_history_params = gal_h["on_copy_history_params"]
        on_send_selected_to_upscaler = gal_h["on_send_selected_to_upscaler"]
        on_delete_history_item = gal_h["on_delete_history_item"]
        on_export_gallery_zip = gal_h["on_export_gallery_zip"]
        load_older = gal_h["load_older"]
        refresh = gal_h["refresh"]
        filter_gallery = gal_h["filter_gallery"]

        filters = [ui_c.kind, ui_c.model_filter, ui_c.sort]
        gallery_outputs = [ui_c.grid, ui_c.more, ui_c.limit]
        listing = [gr.State(), gr.State(), gr.State()]
        instant = dict(queue=False, show_progress="hidden")

        history_outputs = [ui_c.timeline, ui_c.older, ui_c.history_window]
        ui_c.older.click(load_older, ui_c.history_window, history_outputs, **instant)

        def bind_history(event):
            event(gal_mgr.list_items, [], listing, **instant).then(
                refresh, [*listing, *filters, ui_c.limit, ui_c.history_window], [*history_outputs, *gallery_outputs], **instant
            )

        ui_c.negative_toggle.change(lambda v: gr.update(visible=v), ui_c.negative_toggle, ui_c.negative_prompt_box, **instant)
        # The composer stays fixed while only its attachments scroll.
        ui_c.chk_input_image.change(
            lambda v: gr.update(visible=v), ui_c.chk_input_image, ui_c.input_image_drawer, **instant
        ).then(fn=None, js="() => document.getElementById('inputs')?.scrollTo(0, 0)", **instant)
        ui_c.engine_selector.change(
            lambda v: (gr.update(visible=v == "wan21"), gr.update(visible=v == "qwen21")),
            ui_c.engine_selector,
            [ui_c.wan_panel, ui_c.qwen_panel],
            **instant,
        ).then(
            fn=None,
            js="""() => {
            const area = document.getElementById('inputs');
            const panel = area?.querySelector('#wan-inputs, #qwen-inputs');
            if (panel) area.scrollTop += panel.getBoundingClientRect().top - area.getBoundingClientRect().top;
        }""",
            **instant,
        )

        ui_c.engine_selector.change(
            fn=on_engine_change,
            inputs=[ui_c.engine_selector],
            outputs=[
                ui_c.main_image_gallery,
                ui_c.main_video_player,
                ui_c.prompt_box,
                ui_c.negative_prompt_box,
                ui_c.preset_mode_radio,
                ui_c.aspect_dropdown,
                ui_c.width_slider,
                ui_c.height_slider,
                ui_c.video_specific_group,
                ui_c.image_specific_group,
                ui_c.wan_lora_Controls_group,
                ui_c.steps_slider,
                ui_c.cfg_slider,
                ui_c.shift_slider,
                ui_c.sampler_dd,
                ui_c.scheduler_dd,
                ui_c.use_lazycache_chk,
                ui_c.moss_slg_chk,
                ui_c.moss_skip_layer_num,
                ui_c.wan_lightx2v_slider,
                ui_c.lazycache_arch_row,
                ui_c.moss_arch_row,
                ui_c.unet_override_dd,
                ui_c.clip_override_dd,
                ui_c.vae_override_dd,
                ui_c.lora1_dd,
                ui_c.lora2_dd,
                ui_c.lora3_dd,
                ui_c.on_demand_status_md,
                ui_c.wangp_profile_dd,
                ui_c.telemetry_html,
                ui_c.stepper_bar_html,
            ],
            queue=False,
        )

        ui_c.preset_mode_radio.change(
            fn=on_preset_change,
            inputs=[ui_c.engine_selector, ui_c.preset_mode_radio],
            outputs=[
                ui_c.steps_slider,
                ui_c.cfg_slider,
                ui_c.shift_slider,
                ui_c.sampler_dd,
                ui_c.scheduler_dd,
                ui_c.use_lazycache_chk,
                ui_c.moss_slg_chk,
                ui_c.moss_skip_layer_num,
                ui_c.wan_lightx2v_slider,
                ui_c.stepper_bar_html,
            ],
            queue=False,
        )

        ui_c.aspect_dropdown.change(
            fn=on_aspect_change,
            inputs=[ui_c.engine_selector, ui_c.aspect_dropdown],
            outputs=[ui_c.width_slider, ui_c.height_slider],
            queue=False,
        )

        gr.on(
            triggers=[ui_c.wan_start_img.change, ui_c.wan_auto_crop_chk.input],
            fn=on_wan_start_image_change,
            inputs=[ui_c.wan_start_img, ui_c.wan_auto_crop_chk, ui_c.width_slider, ui_c.height_slider],
            outputs=[ui_c.width_slider, ui_c.height_slider, ui_c.wan_ratio_info_html],
            **instant,
        )

        # Quick Motion Tags untuk Wan 2.1
        ui_c.btn_motion_push.click(lambda p: append_tag_to_prompt(p, "+ Slow Push-In"), inputs=[ui_c.prompt_box], outputs=[ui_c.prompt_box], queue=False)
        ui_c.btn_motion_orbit.click(lambda p: append_tag_to_prompt(p, "+ Orbit Shot"), inputs=[ui_c.prompt_box], outputs=[ui_c.prompt_box], queue=False)
        ui_c.btn_motion_pan.click(lambda p: append_tag_to_prompt(p, "+ Smooth Pan"), inputs=[ui_c.prompt_box], outputs=[ui_c.prompt_box], queue=False)
        ui_c.btn_motion_wind.click(lambda p: append_tag_to_prompt(p, "+ Wind & Hair"), inputs=[ui_c.prompt_box], outputs=[ui_c.prompt_box], queue=False)
        ui_c.btn_motion_hand.click(lambda p: append_tag_to_prompt(p, "+ Handheld Realism"), inputs=[ui_c.prompt_box], outputs=[ui_c.prompt_box], queue=False)

        # Standalone Upscaler (Non-Blocking terhadap History Gallery)
        ui_c.send_last_to_upscaler_btn.click(
            fn=use_last_result,
            inputs=[ui_c.last_rendered_image_state],
            outputs=[ui_c.upscale_input_img],
            queue=False,
        )
        # Older Gradio versions do not expose show_progress_on.
        progress_target = (
            {"show_progress_on": [ui_c.stepper_bar_html]}
            if "show_progress_on" in inspect.signature(ui_c.generate_btn.click).parameters
            else {}
        )
        upscale_evt = ui_c.run_standalone_upscale_btn.click(
            fn=on_run_standalone_upscale,
            inputs=[
                ui_c.upscale_input_img,
                ui_c.upscaler_model_dropdown,
                ui_c.upscale_scale_radio,
                ui_c.engine_selector,
            ],
            outputs=[
                ui_c.main_image_gallery,
                ui_c.main_video_player,
                ui_c.last_rendered_image_state,
                ui_c.stepper_bar_html,
                ui_c.telemetry_html,
            ],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
            show_progress="minimal",
            **progress_target,
        )
        bind_history(upscale_evt.then)

        # Models & LoRA Tab Events
        ui_c.btn_download_engine.click(
            fn=on_download_active_engine,
            inputs=[ui_c.engine_selector],
            outputs=[
                ui_c.on_demand_status_md,
                ui_c.unet_override_dd,
                ui_c.clip_override_dd,
                ui_c.vae_override_dd,
                ui_c.lora1_dd,
                ui_c.lora2_dd,
                ui_c.lora3_dd,
                ui_c.telemetry_html,
                ui_c.stepper_bar_html,
            ],
        )
        ui_c.btn_clean_other_engines.click(
            fn=on_clean_other_engines,
            inputs=[ui_c.engine_selector],
            outputs=[
                ui_c.on_demand_status_md,
                ui_c.unet_override_dd,
                ui_c.clip_override_dd,
                ui_c.vae_override_dd,
                ui_c.telemetry_html,
                ui_c.stepper_bar_html,
            ],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )
        ui_c.btn_refresh_disk.click(
            fn=on_refresh_disk,
            inputs=[ui_c.engine_selector],
            outputs=[
                ui_c.on_demand_status_md,
                ui_c.unet_override_dd,
                ui_c.clip_override_dd,
                ui_c.vae_override_dd,
                ui_c.lora1_dd,
                ui_c.lora2_dd,
                ui_c.lora3_dd,
                ui_c.telemetry_html,
                ui_c.stepper_bar_html,
            ],
            queue=False,
        )
        ui_c.btn_custom_dl.click(
            fn=on_custom_url_download,
            inputs=[
                ui_c.custom_dl_url_box,
                ui_c.custom_dl_folder_dd,
                ui_c.engine_selector,
                ui_c.custom_dl_overwrite_chk,
            ],
            outputs=[
                ui_c.unet_override_dd,
                ui_c.clip_override_dd,
                ui_c.vae_override_dd,
                ui_c.lora1_dd,
                ui_c.lora2_dd,
                ui_c.lora3_dd,
                ui_c.on_demand_status_md,
                ui_c.stepper_bar_html,
            ],
        )
        ui_c.btn_upload_local_lora.click(
            fn=on_upload_local_lora,
            inputs=[ui_c.local_lora_file, ui_c.engine_selector],
            outputs=[ui_c.lora1_dd, ui_c.lora2_dd, ui_c.lora3_dd, ui_c.stepper_bar_html],
            queue=False,
        )
        ui_c.btn_wan_autotune.click(
            fn=on_wan_autotune,
            inputs=[],
            outputs=[ui_c.wan_lightx2v_slider, ui_c.steps_slider, ui_c.cfg_slider, ui_c.stepper_bar_html],
            queue=False,
        )

        # Sampler & Developer Tab Events
        # Pembaruan dropdown dari on_engine_change bukan pilihan manual.
        ui_c.wangp_profile_dd.input(
            fn=on_wangp_profile_change,
            inputs=[ui_c.wangp_profile_dd, ui_c.engine_selector],
            outputs=[ui_c.telemetry_html, ui_c.stepper_bar_html],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )
        ui_c.btn_refresh_log.click(
            fn=lambda: english(backend_mgr.get_recent_logs(40)),
            inputs=[],
            outputs=[ui_c.daemon_log_box],
            queue=False,
        )
        ui_c.btn_restart_daemon.click(
            fn=on_restart_daemon,
            inputs=[ui_c.engine_selector],
            outputs=[ui_c.daemon_log_box, ui_c.telemetry_html, ui_c.stepper_bar_html],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )

        # Main Generate / Stop / Flush Events
        # Refresh history separately to keep navigation available during generation.
        gen_evt = ui_c.generate_btn.click(
            fn=on_main_generate,
            inputs=[
                ui_c.engine_selector,
                ui_c.preset_mode_radio,
                ui_c.prompt_box,
                ui_c.negative_prompt_box,
                ui_c.width_slider,
                ui_c.height_slider,
                ui_c.batch_count_slider,
                ui_c.seed_number,
                ui_c.steps_slider,
                ui_c.cfg_slider,
                ui_c.shift_slider,
                ui_c.sampler_dd,
                ui_c.scheduler_dd,
                ui_c.unet_override_dd,
                ui_c.clip_override_dd,
                ui_c.vae_override_dd,
                ui_c.lora1_dd,
                ui_c.lora1_str,
                ui_c.lora2_dd,
                ui_c.lora2_str,
                ui_c.lora3_dd,
                ui_c.lora3_str,
                ui_c.use_lazycache_chk,
                ui_c.lazycache_thresh_slider,
                ui_c.moss_slg_chk,
                ui_c.moss_skip_layer_num,
                ui_c.chk_auto_upscale,
                ui_c.upscaler_model_dropdown,
                ui_c.upscale_scale_radio,
                ui_c.wan_start_img,
                ui_c.wan_auto_crop_chk,
                ui_c.wan_frames_slider,
                ui_c.wan_fps_dropdown,
                ui_c.wan_lightx2v_slider,
                ui_c.qwen_ref1,
                ui_c.qwen_ref2,
                ui_c.qwen_ref3,
                ui_c.qwen_lock_ratio_chk,
                ui_c.qwen_ref_res_slider,
            ],
            outputs=[
                ui_c.main_image_gallery,
                ui_c.main_video_player,
                ui_c.last_rendered_image_state,
                ui_c.stepper_bar_html,
                ui_c.telemetry_html,
            ],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
            show_progress="minimal",
            **progress_target,
        )
        bind_history(gen_evt.then)

        ui_c.stop_btn.click(
            fn=on_stop_execution,
            inputs=[ui_c.engine_selector],
            outputs=[ui_c.telemetry_html, ui_c.stepper_bar_html],
            queue=False,
        )
        ui_c.flush_btn.click(
            fn=on_flush_memory,
            inputs=[ui_c.engine_selector],
            outputs=[ui_c.telemetry_html, ui_c.stepper_bar_html],
            concurrency_id="comfy_backend",
            concurrency_limit=1,
        )

        demo.load(fn=None, js=feed.BIND_UI, queue=False)
        bind_history(demo.load)
        bind_history(ui_c.btn_refresh_history.click)
        for control in filters:
            control.input(filter_gallery, filters, gallery_outputs, **instant)
        ui_c.more.click(filter_gallery, [*filters, ui_c.limit], gallery_outputs, **instant)
        ui_c.inspect_item.click(on_inspect_history_item, ui_c.selected, ui_c.viewer, **instant)
        ui_c.btn_copy_params.click(
            on_copy_history_params,
            ui_c.selected,
            [
                ui_c.prompt_box,
                ui_c.negative_prompt_box,
                ui_c.width_slider,
                ui_c.height_slider,
                ui_c.steps_slider,
                ui_c.cfg_slider,
                ui_c.shift_slider,
                ui_c.seed_number,
                ui_c.stepper_bar_html,
            ],
            **instant,
        )
        ui_c.btn_send_selected_to_upscaler.click(
            on_send_selected_to_upscaler,
            ui_c.selected,
            [ui_c.chk_input_image, ui_c.upscale_input_img, ui_c.stepper_bar_html],
            **instant,
        )
        deleted = ui_c.btn_delete_history_item.click(
            on_delete_history_item, ui_c.selected, [ui_c.viewer, ui_c.zip_download_file], **instant
        )
        bind_history(deleted.then)
        ui_c.btn_export_zip.click(on_export_gallery_zip, [], ui_c.zip_download_file, queue=False)

    return demo
