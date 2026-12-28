"""Modular Gradio layout builders for Colab T4 Diffusion."""
from typing import Dict, List, Tuple

import gradio as gr

from config.catalog import UPSCALER_CATALOG
from core.memory_manager import WANGP_PROFILES
from engines import MAIN_ENGINE_IDS, WAN21_FPS_CHOICES
from ui import results_feed as feed
from ui.context import StudioComponents, StudioContext
from ui.helpers import (
    PRESET_MODES,
    SAMPLER_CHOICES,
    SCHEDULER_CHOICES,
    _safe_component,
    aspects,
    format_on_demand_status_md,
    get_file_dropdown_choices,
    preset_choices,
    render_stepper_html,
    render_telemetry_bar_html,
)


def build_studio_layout(ctx: StudioContext, initial_engine_id: str) -> StudioComponents:
    """Construct the full Gradio workspace DOM inside the active gr.Blocks context."""
    init_eng = ctx.engines[initial_engine_id]
    init_def = init_eng.default_params
    init_preset_val = str(init_def.get("default_preset", PRESET_MODES[0]))
    init_unets, init_u, init_tes, init_t, init_vaes, init_v, init_loras = get_file_dropdown_choices(
        initial_engine_id, models_dir=ctx.models_dir
    )
    init_aspects = list(init_def["aspect_ratios"].keys()) + ["Custom"]
    init_aspect_val = init_def["default_aspect"]
    init_w, init_h = init_def["aspect_ratios"][init_aspect_val]

    engine_radio_choices: List[Tuple[str, str]] = [
        (feed.ENGINES[eid], eid) for eid in MAIN_ENGINE_IDS
    ]
    wangp_profile_choices: List[Tuple[str, str]] = [("Auto", "auto")] + [
        (prof.display_name.split(" (")[0], pid) for pid, prof in WANGP_PROFILES.items()
    ]

    last_rendered_image_state = gr.State("")
    # Preserve the five callback slots. The .then listener presents saved
    # results via thumbnails, so these targets never stream original media.
    with gr.Column(visible=False):
        main_image_gallery = gr.Gallery(visible=not init_eng.is_video)
        main_video_player = gr.Video(visible=init_eng.is_video, autoplay=False)

    with gr.Column(elem_id="studio-root"):
        with gr.Row(elem_id="topbar"):
            gr.HTML(feed.NAV, elem_id="navigation")
            telemetry_html = gr.HTML(
                ctx.render_telemetry(initial_engine_id),
                elem_id="metrics",
            )

        with gr.Row(elem_id="workspace"):
            sidebar = _build_sidebar(
                ctx=ctx,
                initial_engine_id=initial_engine_id,
                init_eng=init_eng,
                init_def=init_def,
                init_preset_val=init_preset_val,
                init_aspects=init_aspects,
                init_aspect_val=init_aspect_val,
                init_w=init_w,
                init_h=init_h,
                init_unets=init_unets,
                init_u=init_u,
                init_tes=init_tes,
                init_t=init_t,
                init_vaes=init_vaes,
                init_v=init_v,
                init_loras=init_loras,
                engine_radio_choices=engine_radio_choices,
                wangp_profile_choices=wangp_profile_choices,
            )
            canvas = _build_canvas(
                initial_engine_id=initial_engine_id,
                init_eng=init_eng,
                init_def=init_def,
            )

        library = _build_gallery_library()

    return StudioComponents(
        last_rendered_image_state=last_rendered_image_state,
        main_image_gallery=main_image_gallery,
        main_video_player=main_video_player,
        telemetry_html=telemetry_html,
        **sidebar,
        **canvas,
        **library,
    )


def _build_sidebar(
    *,
    ctx: StudioContext,
    initial_engine_id: str,
    init_eng,
    init_def: Dict,
    init_preset_val: str,
    init_aspects: List[str],
    init_aspect_val: str,
    init_w: int,
    init_h: int,
    init_unets: List[str],
    init_u: str,
    init_tes: List[str],
    init_t: str,
    init_vaes: List[str],
    init_v: str,
    init_loras: List[str],
    engine_radio_choices: List[Tuple[str, str]],
    wangp_profile_choices: List[Tuple[str, str]],
) -> Dict[str, object]:
    with gr.Column(min_width=0, elem_id="sidebar"):
        gr.HTML(f'<h2>{feed.icon("settings")} Generation settings</h2>')
        engine_selector = gr.Dropdown(
            engine_radio_choices, value=initial_engine_id, label="Model / engine", elem_id="engine"
        )
        preset_mode_radio = gr.Radio(
            preset_choices(initial_engine_id), value=init_preset_val, label="Preset", elem_id="preset"
        )
        aspect_dropdown = gr.Dropdown(aspects(init_aspects), value=init_aspect_val, label="Aspect ratio")
        with gr.Row():
            width_slider = gr.Slider(320, 1536, step=16, value=init_w, label="Width", min_width=110)
            height_slider = gr.Slider(320, 1536, step=16, value=init_h, label="Height", min_width=110)
        with gr.Group(visible=init_eng.is_video) as video_specific_group:
            wan_frames_slider = gr.Slider(17, 81, step=4, value=49, label="Source frames")
            wan_fps_dropdown = gr.Dropdown(
                [(v.split(" (")[0], v) for v in WAN21_FPS_CHOICES],
                value=WAN21_FPS_CHOICES[0],
                label="Frame rate",
            )
        with gr.Row():
            steps_slider = gr.Slider(1, 60, step=1, value=init_def["steps"], label="Steps", min_width=110)
            cfg_slider = gr.Slider(1, 10, step=0.1, value=init_def["cfg"], label="CFG", min_width=110)
        seed_number = gr.Textbox(value="-1", lines=1, max_lines=1, label="Seed  ·  −1 for random", elem_id="seed")
        with gr.Row():
            sampler_dd = gr.Dropdown(SAMPLER_CHOICES, value=init_def["sampler"], label="Sampler", min_width=110)
            scheduler_dd = gr.Dropdown(SCHEDULER_CHOICES, value=init_def["scheduler"], label="Scheduler", min_width=110)
        chk_auto_upscale = gr.Checkbox(value=False, label="Auto upscale")
        with gr.Accordion("Advanced settings", open=False):
            wangp_profile_dd = gr.Dropdown(
                wangp_profile_choices,
                label="Memory profile",
                value=ctx.backend.memory_manager.manual_profile_id or "auto",
            )
            shift_slider = gr.Slider(
                0.5,
                10,
                step=0.1,
                value=init_def["shift"],
                label="Shift",
                visible=initial_engine_id in ("z_image", "moss", "wan21"),
            )
            with gr.Row(visible=not init_eng.is_video) as lazycache_arch_row:
                use_lazycache_chk = gr.Checkbox(
                    bool(init_def.get("use_lazycache", False)), label="LazyCache / Qwen cache"
                )
                lazycache_thresh_slider = gr.Slider(0.05, 0.50, step=0.05, value=0.20, label="Cache threshold")
            with gr.Row(visible=initial_engine_id == "moss") as moss_arch_row:
                moss_slg_chk = gr.Checkbox(
                    bool(init_def.get("use_slg", False)),
                    label="MOSS SLG",
                    info="At CFG 1, negative prompts and SLG are inactive.",
                )
                moss_skip_layer_num = gr.Number(
                    value=int(init_def.get("skip_layer", 22)), precision=0, label="Skip layer"
                )
        with gr.Accordion("Model overrides", open=False):
            unet_override_dd = gr.Dropdown(init_unets, value=init_u, label="Diffusion / UNet")
            clip_override_dd = gr.Dropdown(init_tes, value=init_t, label="Text encoder")
            vae_override_dd = gr.Dropdown(init_vaes, value=init_v, label="VAE")
            btn_refresh_disk = gr.Button("Refresh local files")
        with gr.Accordion("LoRA mixer", open=False):
            slots = []
            for number, weight in enumerate((0.8, 0.6, 0.5), 1):
                slots.append((
                    gr.Dropdown(init_loras, value="(None)", label=f"LoRA {number}"),
                    gr.Slider(-2, 2, step=0.05, value=weight, label="Strength"),
                ))
            (lora1_dd, lora1_str), (lora2_dd, lora2_str), (lora3_dd, lora3_str) = slots
            with gr.Group(visible=init_eng.is_video) as wan_lora_Controls_group:
                wan_lightx2v_slider = gr.Slider(0, 1.5, step=0.05, value=1.0, label="Lightx2v strength")
                btn_wan_autotune = gr.Button("Auto-tune custom LoRA")
            local_lora_file = gr.File(type="filepath", file_types=[".safetensors"], label="Local LoRA")
            btn_upload_local_lora = gr.Button("Install in slot 1")
        with gr.Accordion("Model downloads", open=False):
            on_demand_status_md = gr.Markdown(
                format_on_demand_status_md(initial_engine_id, models_dir=ctx.models_dir, base_dir=ctx.base_dir)
            )
            btn_download_engine = gr.Button("Download this engine")
            btn_clean_other_engines = gr.Button("Clean other models")
            custom_dl_url_box = gr.Textbox(lines=2, label="Hugging Face, Civitai or ModelScope URLs")
            custom_dl_folder_dd = gr.Dropdown(
                ["loras", "diffusion_models", "text_encoders", "vae", "upscale_models"],
                value="loras",
                label="Target folder",
            )
            custom_dl_overwrite_chk = gr.Checkbox(
                False, label="Overwrite existing file (otherwise saved as name__2)"
            )
            btn_custom_dl = gr.Button("Download via aria2c")
        with gr.Accordion("Backend & maintenance", open=False):
            flush_btn = gr.Button("Flush RAM / VRAM")
            btn_restart_daemon = gr.Button("Restart backend")
            daemon_log_box = gr.Textbox(lines=10, label="ComfyUI log", interactive=False)
            btn_refresh_log = gr.Button("Refresh log")

    return {
        "engine_selector": engine_selector,
        "preset_mode_radio": preset_mode_radio,
        "aspect_dropdown": aspect_dropdown,
        "width_slider": width_slider,
        "height_slider": height_slider,
        "video_specific_group": video_specific_group,
        "wan_frames_slider": wan_frames_slider,
        "wan_fps_dropdown": wan_fps_dropdown,
        "steps_slider": steps_slider,
        "cfg_slider": cfg_slider,
        "seed_number": seed_number,
        "sampler_dd": sampler_dd,
        "scheduler_dd": scheduler_dd,
        "chk_auto_upscale": chk_auto_upscale,
        "wangp_profile_dd": wangp_profile_dd,
        "shift_slider": shift_slider,
        "lazycache_arch_row": lazycache_arch_row,
        "use_lazycache_chk": use_lazycache_chk,
        "lazycache_thresh_slider": lazycache_thresh_slider,
        "moss_arch_row": moss_arch_row,
        "moss_slg_chk": moss_slg_chk,
        "moss_skip_layer_num": moss_skip_layer_num,
        "unet_override_dd": unet_override_dd,
        "clip_override_dd": clip_override_dd,
        "vae_override_dd": vae_override_dd,
        "btn_refresh_disk": btn_refresh_disk,
        "lora1_dd": lora1_dd,
        "lora1_str": lora1_str,
        "lora2_dd": lora2_dd,
        "lora2_str": lora2_str,
        "lora3_dd": lora3_dd,
        "lora3_str": lora3_str,
        "wan_lora_Controls_group": wan_lora_Controls_group,
        "wan_lightx2v_slider": wan_lightx2v_slider,
        "btn_wan_autotune": btn_wan_autotune,
        "local_lora_file": local_lora_file,
        "btn_upload_local_lora": btn_upload_local_lora,
        "on_demand_status_md": on_demand_status_md,
        "btn_download_engine": btn_download_engine,
        "btn_clean_other_engines": btn_clean_other_engines,
        "custom_dl_url_box": custom_dl_url_box,
        "custom_dl_folder_dd": custom_dl_folder_dd,
        "custom_dl_overwrite_chk": custom_dl_overwrite_chk,
        "btn_custom_dl": btn_custom_dl,
        "flush_btn": flush_btn,
        "btn_restart_daemon": btn_restart_daemon,
        "daemon_log_box": daemon_log_box,
        "btn_refresh_log": btn_refresh_log,
    }


def _build_canvas(*, initial_engine_id: str, init_eng, init_def: Dict) -> Dict[str, object]:
    with gr.Column(min_width=0, elem_id="canvas"):
        with gr.Column(elem_id="composer"):
            prompt_box = gr.Textbox(
                lines=2,
                max_lines=4,
                show_label=False,
                elem_id="prompt",
                placeholder="Describe what you want to create…",
            )
            with gr.Row(elem_id="tools"):
                negative_toggle = gr.Checkbox(False, label="Negative prompt", min_width=130)
                chk_input_image = gr.Checkbox(False, label="Upscaler", min_width=95, elem_id="toggle-upscale")
                with gr.Group(visible=not init_eng.is_video, elem_classes=["batch-size"]) as image_specific_group:
                    batch_count_slider = gr.Slider(1, 4, step=1, value=1, label="Batch", min_width=88, elem_id="batch")
                generate_btn = gr.Button("Generate", variant="primary", elem_id="generate", min_width=110)
                stop_btn = gr.Button("Stop", elem_id="stop", min_width=68)
            with gr.Column(elem_id="inputs"):
                negative_prompt_box = gr.Textbox(
                    lines=2,
                    label="Negative prompt",
                    visible=False,
                    value=str(
                        init_def.get(
                            "negative_prompt",
                            "worst quality, low quality, blurry, deformed, bad anatomy, watermark, jpeg artifacts",
                        )
                    ),
                )
                with gr.Column(visible=False, elem_id="upscaler") as input_image_drawer:
                    gr.HTML("<h3>Standalone Upscaler</h3>")
                    with gr.Row():
                        upscale_input_img = gr.Image(type="filepath", height=185, label="Upscale image", min_width=200)
                        with gr.Column(min_width=200):
                            upscaler_model_dropdown = gr.Dropdown(
                                list(UPSCALER_CATALOG), value="4x-UltraSharp.safetensors", label="Upscaler model"
                            )
                            upscale_scale_radio = gr.Radio(["1.5x", "2.0x", "4.0x"], value="2.0x", label="Scale")
                            with gr.Row():
                                send_last_to_upscaler_btn = gr.Button("Use last result", min_width=100)
                                run_standalone_upscale_btn = gr.Button("Upscale", variant="primary", min_width=100)
                with gr.Column(visible=init_eng.is_video, elem_id="wan-inputs") as wan_panel:
                    gr.HTML('<h3>Input Images <small>Wan 2.1 · Start Frame required</small></h3>')
                    with gr.Row():
                        wan_start_img = gr.Image(
                            type="pil", height=146, label="Start Frame", elem_id="start-frame", min_width=145
                        )
                        with gr.Column(min_width=200):
                            wan_auto_crop_chk = gr.Checkbox(True, label="Auto-crop to 480p")
                            wan_ratio_info_html = gr.HTML("Upload the first frame to calculate the target size.")
                            with gr.Row(elem_id="motion-tags"):
                                btn_motion_push, btn_motion_orbit, btn_motion_pan, btn_motion_wind, btn_motion_hand = [
                                    gr.Button(tag, size="sm", min_width=115)
                                    for tag in (
                                        "+ Slow Push-In",
                                        "+ Orbit Shot",
                                        "+ Smooth Pan",
                                        "+ Wind & Hair",
                                        "+ Handheld Realism",
                                    )
                                ]
                with gr.Column(visible=initial_engine_id == "qwen21", elem_id="qwen-inputs") as qwen_panel:
                    gr.HTML(
                        '<h3>Input Images <small>Qwen 2.1 · Optional</small></h3>'
                        '<p>Use 1–3 references by name in your prompt, or leave empty for text only.</p>'
                    )
                    with gr.Row(elem_id="references"):
                        qwen_ref1, qwen_ref2, qwen_ref3 = [
                            _safe_component(
                                gr.Image,
                                type="filepath",
                                height=122,
                                label=f"<image{n}>",
                                placeholder="Upload",
                                min_width=0,
                                elem_id=f"reference-{n}",
                            )
                            for n in range(1, 4)
                        ]
                    with gr.Row(elem_id="ref-settings"):
                        qwen_lock_ratio_chk = gr.Checkbox(True, label="Lock reference aspect ratio", min_width=210)
                        qwen_ref_res_slider = gr.Slider(
                            0, 1536, step=32, value=992, label="Reference resolution", min_width=200
                        )
        stepper_bar_html = gr.HTML(render_stepper_html(), elem_id="stepper")
        with gr.Column(elem_id="history"):
            gr.HTML("<h2>Generation feed</h2>")
            timeline = gr.HTML("Loading results…", elem_id="timeline")
            older = gr.Button("Load older results", visible=False, elem_id="older")
            history_window = gr.State((feed.PAGE_SIZE, None))

    return {
        "prompt_box": prompt_box,
        "negative_toggle": negative_toggle,
        "chk_input_image": chk_input_image,
        "image_specific_group": image_specific_group,
        "batch_count_slider": batch_count_slider,
        "generate_btn": generate_btn,
        "stop_btn": stop_btn,
        "negative_prompt_box": negative_prompt_box,
        "input_image_drawer": input_image_drawer,
        "upscale_input_img": upscale_input_img,
        "upscaler_model_dropdown": upscaler_model_dropdown,
        "upscale_scale_radio": upscale_scale_radio,
        "send_last_to_upscaler_btn": send_last_to_upscaler_btn,
        "run_standalone_upscale_btn": run_standalone_upscale_btn,
        "wan_panel": wan_panel,
        "wan_start_img": wan_start_img,
        "wan_auto_crop_chk": wan_auto_crop_chk,
        "wan_ratio_info_html": wan_ratio_info_html,
        "btn_motion_push": btn_motion_push,
        "btn_motion_orbit": btn_motion_orbit,
        "btn_motion_pan": btn_motion_pan,
        "btn_motion_wind": btn_motion_wind,
        "btn_motion_hand": btn_motion_hand,
        "qwen_panel": qwen_panel,
        "qwen_ref1": qwen_ref1,
        "qwen_ref2": qwen_ref2,
        "qwen_ref3": qwen_ref3,
        "qwen_lock_ratio_chk": qwen_lock_ratio_chk,
        "qwen_ref_res_slider": qwen_ref_res_slider,
        "stepper_bar_html": stepper_bar_html,
        "timeline": timeline,
        "older": older,
        "history_window": history_window,
    }


def _build_gallery_library() -> Dict[str, object]:
    with gr.Column(elem_id="library"):
        with gr.Row(elem_id="library-tools"):
            gr.HTML("<h2>Gallery</h2>")
            kind = gr.Radio(["All", "Images", "Videos"], value="All", show_label=False, elem_id="kind", min_width=200)
            model_filter = gr.Dropdown(
                [("All engines", "All")] + [(v, k) for k, v in feed.ENGINES.items()],
                value="All",
                show_label=False,
                label="Engine",
                min_width=155,
            )
            sort = gr.Dropdown(
                ["Newest first", "Oldest first"], value="Newest first", show_label=False, label="Order", min_width=135
            )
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
            gr.Button(action, elem_id=f"action-{action}") for action in ("inspect", "reuse", "send", "delete")
        ]

    return {
        "kind": kind,
        "model_filter": model_filter,
        "sort": sort,
        "btn_refresh_history": btn_refresh_history,
        "btn_export_zip": btn_export_zip,
        "zip_download_file": zip_download_file,
        "grid": grid,
        "more": more,
        "limit": limit,
        "viewer": viewer,
        "selected": selected,
        "inspect_item": inspect_item,
        "btn_copy_params": btn_copy_params,
        "btn_send_selected_to_upscaler": btn_send_selected_to_upscaler,
        "btn_delete_history_item": btn_delete_history_item,
    }
