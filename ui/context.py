"""Shared studio runtime context and typed Gradio component registry."""
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from engines import BaseEngine


@dataclass
class StudioContext:
    """Holds shared backend, downloader, gallery, engine registry, and job cancellation state."""

    backend: HeadlessComfyManager
    downloader: UniversalDownloader
    gallery: GalleryManager
    engines: Dict[str, BaseEngine]
    get_models_dir: Callable[[], Path]
    get_base_dir: Callable[[], Path]
    randint_fn: Callable[[int, int], int]
    render_telemetry_fn: Optional[Callable[[HeadlessComfyManager, str], str]] = None
    active_jobs: Dict[Optional[str], threading.Event] = field(default_factory=dict)
    job_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def models_dir(self) -> Path:
        return self.get_models_dir()

    @property
    def base_dir(self) -> Path:
        return self.get_base_dir()

    def render_telemetry(self, engine_id: str) -> str:
        if self.render_telemetry_fn is not None:
            return self.render_telemetry_fn(self.backend, engine_id)
        from ui.helpers import render_telemetry_bar_html
        return render_telemetry_bar_html(self.backend, engine_id, base_dir=self.base_dir)


@dataclass
class StudioComponents:
    """Typed registry of Gradio components built by ui/layout.py."""

    # Hidden state & compatibility output slots
    last_rendered_image_state: Any
    main_image_gallery: Any
    main_video_player: Any

    # Top bar
    telemetry_html: Any

    # Sidebar — core controls
    engine_selector: Any
    preset_mode_radio: Any
    aspect_dropdown: Any
    width_slider: Any
    height_slider: Any
    video_specific_group: Any
    wan_frames_slider: Any
    wan_fps_dropdown: Any
    steps_slider: Any
    cfg_slider: Any
    seed_number: Any
    sampler_dd: Any
    scheduler_dd: Any
    chk_auto_upscale: Any

    # Sidebar — advanced / overrides / LoRA / downloads / maintenance
    wangp_profile_dd: Any
    shift_slider: Any
    lazycache_arch_row: Any
    use_lazycache_chk: Any
    lazycache_thresh_slider: Any
    moss_arch_row: Any
    moss_slg_chk: Any
    moss_skip_layer_num: Any
    unet_override_dd: Any
    clip_override_dd: Any
    vae_override_dd: Any
    btn_refresh_disk: Any
    lora1_dd: Any
    lora1_str: Any
    lora2_dd: Any
    lora2_str: Any
    lora3_dd: Any
    lora3_str: Any
    wan_lora_Controls_group: Any
    wan_lightx2v_slider: Any
    btn_wan_autotune: Any
    local_lora_file: Any
    btn_upload_local_lora: Any
    on_demand_status_md: Any
    btn_download_engine: Any
    btn_clean_other_engines: Any
    custom_dl_url_box: Any
    custom_dl_folder_dd: Any
    custom_dl_overwrite_chk: Any
    btn_custom_dl: Any
    flush_btn: Any
    btn_restart_daemon: Any
    daemon_log_box: Any
    btn_refresh_log: Any

    # Composer, drawers & engine-specific input panels
    prompt_box: Any
    negative_toggle: Any
    chk_input_image: Any
    image_specific_group: Any
    batch_count_slider: Any
    generate_btn: Any
    stop_btn: Any
    negative_prompt_box: Any
    input_image_drawer: Any
    upscale_input_img: Any
    upscaler_model_dropdown: Any
    upscale_scale_radio: Any
    send_last_to_upscaler_btn: Any
    run_standalone_upscale_btn: Any
    wan_panel: Any
    wan_start_img: Any
    wan_auto_crop_chk: Any
    wan_ratio_info_html: Any
    btn_motion_push: Any
    btn_motion_orbit: Any
    btn_motion_pan: Any
    btn_motion_wind: Any
    btn_motion_hand: Any
    qwen_panel: Any
    qwen_ref1: Any
    qwen_ref2: Any
    qwen_ref3: Any
    qwen_lock_ratio_chk: Any
    qwen_ref_res_slider: Any

    # Stepper, feed & gallery
    stepper_bar_html: Any
    timeline: Any
    older: Any
    history_window: Any
    kind: Any
    model_filter: Any
    sort: Any
    btn_refresh_history: Any
    btn_export_zip: Any
    zip_download_file: Any
    grid: Any
    more: Any
    limit: Any
    viewer: Any
    selected: Any
    inspect_item: Any
    btn_copy_params: Any
    btn_send_selected_to_upscaler: Any
    btn_delete_history_item: Any
