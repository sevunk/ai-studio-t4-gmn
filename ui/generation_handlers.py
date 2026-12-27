"""Generation and standalone upscaler execution handlers for AI Studio T4."""
import re
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
import imageio.v3 as iio
from PIL import Image

from config.catalog import (
    ENGINE_CATALOG,
    MOSS_SMALL_VAE,
    UPSCALER_CATALOG,
    check_file_installed,
    list_local_models,
)
from core import perf
from engines import BaseEngine, Wan21Engine, resolve_engine_id
from ui.context import StudioContext
from ui.helpers import present_as_history, render_stepper_html, render_telemetry_bar_html
from ui.strings import english, redact, safe_errors


def _validate_seed_and_batch(
    *,
    prompt: str,
    is_video: bool,
    wan_start_pil: Optional[Image.Image],
    batch_count: int,
    seed: Any,
) -> Tuple[int, int]:
    """Validate prompt, required video start frame, batch count, and ComfyUI seed bounds."""
    if not prompt or not prompt.strip():
        raise ValueError("Enter a prompt first.")
    if is_video and wan_start_pil is None:
        raise ValueError("Wan 2.1 I2V requires a start frame.")

    count = 1 if is_video else max(1, min(4, int(batch_count)))
    if isinstance(seed, float):
        if not seed.is_integer() or abs(seed) >= 2**53:
            raise ValueError("Imprecise seed. Enter a decimal integer as text.")
        seed = int(seed)
    if not re.fullmatch(r"-1|[0-9]+", str(seed).strip()):
        raise ValueError("Use a nonnegative integer seed or -1 for random.")
    base_seed = int(seed)
    if base_seed + count - 1 > 2**64 - 1:
        raise ValueError("Final batch seed exceeds the ComfyUI limit (18446744073709551615).")
    return base_seed, count


def create_generation_handlers(ctx: StudioContext) -> Dict[str, Callable]:
    """Build generation, standalone upscale, and on-demand model preflight callbacks."""
    backend_mgr = ctx.backend
    dl_mgr = ctx.downloader
    gal_mgr = ctx.gallery
    engines = ctx.engines

    def _telemetry(eng_id: str) -> str:
        return ctx.render_telemetry(eng_id)

    def missing_workflow_models(eng_id: str, workflow: Dict[str, Any]):
        # Validasi semua override sebelum mengunduh bobot bawaan yang dipakai.
        models_dir = ctx.models_dir
        specs = list(ENGINE_CATALOG[eng_id]["files"]) + list(UPSCALER_CATALOG.values())
        if eng_id == "moss":
            specs.append(MOSS_SMALL_VAE)
        required = set()
        for node in workflow.values():
            for key, folder in (
                ("unet_name", "diffusion_models"),
                ("clip_name", "clip_vision" if node["class_type"] == "CLIPVisionLoader" else "text_encoders"),
                ("clip_name1", "text_encoders"),
                ("clip_name2", "text_encoders"),
                ("vae_name", "vae"),
                ("lora_name", "loras"),
                ("model_name", "upscale_models"),
            ):
                if key in node["inputs"]:
                    required.add((folder, node["inputs"][key]))

        missing = []
        for spec in specs:
            key = (spec.subdir, spec.filename)
            if key in required:
                required.remove(key)
                if not check_file_installed(spec, models_dir)[0]:
                    if spec == MOSS_SMALL_VAE and spec.resolve_local_path(models_dir).exists():
                        raise ValueError(f"Existing {spec.filename} is incomplete. Check it before retrying.")
                    missing.append(spec)
        for folder, name in required:
            if name not in list_local_models(folder, models_dir):
                raise FileNotFoundError(f"Local model missing or incomplete: {folder}/{name}")
        return missing

    def download_missing(missing, progress, cancelled: threading.Event) -> float:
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
        with ctx.job_lock:
            ctx.active_jobs[session] = cancelled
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
            ok, _ = check_file_installed(spec, ctx.models_dir)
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
            with ctx.job_lock:
                ctx.active_jobs.pop(session, None)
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
            _telemetry(eng_id),
        )

    def _run_video_generation(
        *,
        eng_id: str,
        eng: BaseEngine,
        click_timer: perf.StageTimer,
        base_seed: int,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        wan_frames: int,
        wan_fps_choice: str,
        steps: int,
        cfg: float,
        shift: float,
        sampler: str,
        scheduler: str,
        unet_name: str,
        clip_name: str,
        vae_name: str,
        wan_lightx2v_str: float,
        lora_slots: List[Tuple[str, float]],
        wan_start_pil: Optional[Image.Image],
        wan_auto_crop: bool,
        progress,
        cancelled: threading.Event,
    ):
        actual_seed = ctx.randint_fn(1, 2**31 - 1) if base_seed == -1 else base_seed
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
            for node in workflow.values()
            if node["class_type"] == "LoraLoaderModelOnly"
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
                    "width": width,
                    "height": height,
                    "frames": wan_frames,
                    "fps": target_fps,
                    "seed": base_seed,
                    "lightx2v_strength": wan_lightx2v_str,
                    "loras": [{"name": n, "strength": s} for n, s in lora_slots if n and n != "(None)"],
                },
                "workflow": {
                    "width": video_node["width"],
                    "height": video_node["height"],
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
        gal_mgr.update_metadata(
            saved_json,
            {
                "gallery_save_sec": round(time.monotonic() - save_started, 3),
                "end_to_end_sec": click_timer.duration("click", "done")
                or round(time.monotonic() - click_timer.marks["click"], 3),
            },
        )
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
            _telemetry(eng_id),
        )

    def _run_image_generation(
        *,
        eng_id: str,
        eng: BaseEngine,
        click_timer: perf.StageTimer,
        session: Optional[str],
        base_seed: int,
        count: int,
        preset_mode: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg: float,
        shift: float,
        sampler: str,
        scheduler: str,
        unet_name: str,
        clip_name: str,
        vae_name: str,
        lora_slots: List[Tuple[str, float]],
        use_lazycache: bool,
        cache_thresh: float,
        moss_slg: bool,
        moss_skip_layer: int,
        auto_upscale: bool,
        upscaler_model: str,
        upscale_scale_str: str,
        qwen_img1: Optional[str],
        qwen_img2: Optional[str],
        qwen_img3: Optional[str],
        qwen_lock_ratio: bool,
        qwen_ref_res: int,
        rendered_gallery_items: List[Tuple[str, str]],
        last_img_holder: List[str],
        progress,
        cancelled: threading.Event,
    ):
        stage_totals: Dict[str, List[Any]] = {
            "t_stage1": [],
            "t_stage2": [],
            "t_stage3": [],
            "total_elapsed_sec": [],
        }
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
            this_seed = ctx.randint_fn(1, 2**31 - 1) if base_seed == -1 else base_seed + idx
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
                        **(
                            {
                                "ref_staging": getattr(eng, "last_ref_staging", {}),
                                "qwen_cache_config": getattr(eng, "last_qwen_cache_config", {}),
                            }
                            if eng_id == "qwen21"
                            else {}
                        ),
                        **timings,
                    },
                )
                gal_mgr.update_metadata(
                    saved_json,
                    {
                        "gallery_save_sec": round(time.monotonic() - save_started, 3),
                        "end_to_end_sec": round(time.monotonic() - click_timer.marks["click"], 3),
                    },
                )
                last_img_holder[0] = str(saved_img)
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
                f"Rendered {len(rendered_gallery_items)} image(s) in "
                f"{perf.fmt_seconds(perf.sum_measured(stage_totals['total_elapsed_sec']))} · "
                f"Engine: {eng_id.upper()} · Seed: {', '.join(map(str, used_seeds))}"
            ),
        )
        return (
            gr.update(visible=True, value=rendered_gallery_items),
            gr.update(visible=False),
            last_img_holder[0],
            stepper_done,
            _telemetry(eng_id),
        )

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
        with ctx.job_lock:
            ctx.active_jobs[session] = cancelled
        rendered_gallery_items: List[Tuple[str, str]] = []
        last_img_holder = [""]
        try:
            base_seed, count = _validate_seed_and_batch(
                prompt=prompt,
                is_video=eng.is_video,
                wan_start_pil=wan_start_pil,
                batch_count=batch_count,
                seed=seed,
            )
            lora_slots = [(lora1, float(str1)), (lora2, float(str2)), (lora3, float(str3))]

            if eng.is_video:
                return _run_video_generation(
                    eng_id=eng_id,
                    eng=eng,
                    click_timer=click_timer,
                    base_seed=base_seed,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    wan_frames=wan_frames,
                    wan_fps_choice=wan_fps_choice,
                    steps=steps,
                    cfg=cfg,
                    shift=shift,
                    sampler=sampler,
                    scheduler=scheduler,
                    unet_name=unet_name,
                    clip_name=clip_name,
                    vae_name=vae_name,
                    wan_lightx2v_str=wan_lightx2v_str,
                    lora_slots=lora_slots,
                    wan_start_pil=wan_start_pil,
                    wan_auto_crop=wan_auto_crop,
                    progress=progress,
                    cancelled=cancelled,
                )

            return _run_image_generation(
                eng_id=eng_id,
                eng=eng,
                click_timer=click_timer,
                session=session,
                base_seed=base_seed,
                count=count,
                preset_mode=preset_mode,
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                shift=shift,
                sampler=sampler,
                scheduler=scheduler,
                unet_name=unet_name,
                clip_name=clip_name,
                vae_name=vae_name,
                lora_slots=lora_slots,
                use_lazycache=use_lazycache,
                cache_thresh=cache_thresh,
                moss_slg=moss_slg,
                moss_skip_layer=moss_skip_layer,
                auto_upscale=auto_upscale,
                upscaler_model=upscaler_model,
                upscale_scale_str=upscale_scale_str,
                qwen_img1=qwen_img1,
                qwen_img2=qwen_img2,
                qwen_img3=qwen_img3,
                qwen_lock_ratio=qwen_lock_ratio,
                qwen_ref_res=qwen_ref_res,
                rendered_gallery_items=rendered_gallery_items,
                last_img_holder=last_img_holder,
                progress=progress,
                cancelled=cancelled,
            )
        except Exception as exc:
            if cancelled.is_set():
                return (
                    gr.update(visible=True, value=rendered_gallery_items) if rendered_gallery_items else gr.update(),
                    gr.update(),
                    last_img_holder[0],
                    render_stepper_html(banner_msg="Generation cancelled."),
                    _telemetry(eng_id),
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
                _telemetry(eng_id),
            )
        finally:
            with ctx.job_lock:
                ctx.active_jobs.pop(session, None)

    return {
        "missing_workflow_models": missing_workflow_models,
        "download_missing": download_missing,
        "on_run_standalone_upscale": on_run_standalone_upscale,
        "on_main_generate": on_main_generate,
    }
