"""Engine settings, model management, LoRA upload, and runtime maintenance callbacks."""
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image

from config.catalog import get_other_engine_exclusive_files
from core.downloader import UniversalDownloader
from core.memory_manager import trim_native_memory
from engines import QUICK_MOTION_TAGS, Wan21Engine, resolve_engine_id
from ui import results_feed as feed
from ui.context import StudioContext
from ui.helpers import (
    PRESET_MODES,
    SAMPLER_CHOICES,
    SCHEDULER_CHOICES,
    aspects,
    format_on_demand_status_md,
    get_file_dropdown_choices,
    preset_choices,
    preset_title,
    render_stepper_html,
    render_telemetry_bar_html,
)
from ui.strings import english, safe_errors


def create_settings_handlers(ctx: StudioContext) -> Dict[str, Callable]:
    """Build callbacks for engine/preset switching, model downloads, LoRA uploads, and daemon control."""
    backend_mgr = ctx.backend
    dl_mgr = ctx.downloader
    engines = ctx.engines

    def _telemetry(eng_id: str) -> str:
        return ctx.render_telemetry(eng_id)

    def _status_md(eng_id: str) -> str:
        return format_on_demand_status_md(eng_id, models_dir=ctx.models_dir, base_dir=ctx.base_dir)

    def _dropdown_choices(eng_id: str):
        return get_file_dropdown_choices(eng_id, models_dir=ctx.models_dir)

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
        unets, u_val, tes, t_val, vaes, v_val, loras = _dropdown_choices(eng_id)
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
            gr.update(
                placeholder=(
                    "Describe the scene or reference <image1>, <image2> or <image3>."
                    if eng_id == "qwen21"
                    else d["placeholder"]
                )
            ),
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
            _status_md(eng_id),
            gr.update(value=backend_mgr.memory_manager.manual_profile_id or "auto"),
            _telemetry(eng_id),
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
        unets, u_val, tes, t_val, vaes, v_val, loras = _dropdown_choices(eng_id)
        return (
            _status_md(eng_id),
            gr.update(choices=unets, value=u_val),
            gr.update(choices=tes, value=t_val),
            gr.update(choices=vaes, value=v_val),
            gr.update(choices=loras),
            gr.update(choices=loras),
            gr.update(choices=loras),
            _telemetry(eng_id),
            render_stepper_html(banner_msg=f"{eng_id.upper()} weights downloaded."),
        )

    def on_clean_other_engines(selected_eng_val: str):
        eng_id = resolve_engine_id(selected_eng_val)
        backend_mgr.free_memory(unload_models=True)
        removable = get_other_engine_exclusive_files(eng_id, ctx.models_dir)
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
        unets, u_val, tes, t_val, vaes, v_val, _ = _dropdown_choices(eng_id)
        return (
            _status_md(eng_id),
            gr.update(choices=unets, value=u_val),
            gr.update(choices=tes, value=t_val),
            gr.update(choices=vaes, value=v_val),
            _telemetry(eng_id),
            render_stepper_html(banner_msg=f"Removed {removed_count} files and freed {freed_gb:.2f} GiB."),
        )

    def on_refresh_disk(selected_eng_val: str):
        eng_id = resolve_engine_id(selected_eng_val)
        unets, u_val, tes, t_val, vaes, v_val, loras = _dropdown_choices(eng_id)
        return (
            _status_md(eng_id),
            gr.update(choices=unets, value=u_val),
            gr.update(choices=tes, value=t_val),
            gr.update(choices=vaes, value=v_val),
            gr.update(choices=loras),
            gr.update(choices=loras),
            gr.update(choices=loras),
            _telemetry(eng_id),
            render_stepper_html(banner_msg="Local models and LoRAs refreshed."),
        )

    @safe_errors
    def on_custom_url_download(
        raw_urls: str,
        target_folder: str,
        selected_eng_val: str,
        overwrite_existing: bool = False,
    ):
        eng_id = resolve_engine_id(selected_eng_val)
        entries = UniversalDownloader.parse_entries(raw_urls)
        if not entries:
            raise gr.Error("Enter a Hugging Face, Civitai or ModelScope URL.")
        downloaded_names: List[str] = []
        for item in entries:
            paths = dl_mgr.download_custom_url(
                item, target_subdir=target_folder, overwrite=bool(overwrite_existing)
            )
            downloaded_names.extend(p.name for p in paths)
        unets, u_val, tes, t_val, vaes, v_val, loras = _dropdown_choices(eng_id)
        first_lora = downloaded_names[0] if (target_folder == "loras" and downloaded_names) else "(None)"
        return (
            gr.update(choices=unets, value=u_val),
            gr.update(choices=tes, value=t_val),
            gr.update(choices=vaes, value=v_val),
            gr.update(choices=loras, value=first_lora if first_lora in loras else "(None)"),
            gr.update(choices=loras),
            gr.update(choices=loras),
            _status_md(eng_id),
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
        dst = ctx.models_dir / "loras" / safe_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        _, _, _, _, _, _, loras = _dropdown_choices(eng_id)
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
            _telemetry(eng_id),
            render_stepper_html(banner_msg=f"Memory profile · {prof.display_name.split(' (')[0]}"),
        )

    def on_stop_execution(selected_eng_val: str, request: gr.Request = None):
        eng_id = resolve_engine_id(selected_eng_val)
        with ctx.job_lock:
            cancelled = ctx.active_jobs.get(request.session_hash if request else None)
            if cancelled is None:
                msg = "No active job in this session."
            else:
                cancelled.set()
                msg = backend_mgr.interrupt()
        return _telemetry(eng_id), render_stepper_html(banner_msg=f"{msg}")

    def on_flush_memory(selected_eng_val: str):
        eng_id = resolve_engine_id(selected_eng_val)
        msg = backend_mgr.free_memory(unload_models=True)
        return _telemetry(eng_id), render_stepper_html(banner_msg=f"{msg}")

    @safe_errors
    def on_restart_daemon(selected_eng_val: str):
        eng_id = resolve_engine_id(selected_eng_val)
        msg = backend_mgr.restart(engine_id=eng_id)
        return (
            english(backend_mgr.get_recent_logs(40)),
            _telemetry(eng_id),
            render_stepper_html(banner_msg=f"{msg}"),
        )

    return {
        "on_engine_change": on_engine_change,
        "on_preset_change": on_preset_change,
        "on_aspect_change": on_aspect_change,
        "on_wan_start_image_change": on_wan_start_image_change,
        "append_tag_to_prompt": append_tag_to_prompt,
        "on_download_active_engine": on_download_active_engine,
        "on_clean_other_engines": on_clean_other_engines,
        "on_refresh_disk": on_refresh_disk,
        "on_custom_url_download": on_custom_url_download,
        "on_upload_local_lora": on_upload_local_lora,
        "on_wan_autotune": on_wan_autotune,
        "on_wangp_profile_change": on_wangp_profile_change,
        "on_stop_execution": on_stop_execution,
        "on_flush_memory": on_flush_memory,
        "on_restart_daemon": on_restart_daemon,
    }
