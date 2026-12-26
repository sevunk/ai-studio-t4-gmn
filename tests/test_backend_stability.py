"""Regresi antrean, memori, dan protokol ComfyUI tanpa GPU atau bobot model."""
import inspect
import io
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import websocket
from PIL import Image

from config.catalog import MOSS_SMALL_VAE, get_engine_files
from engines.moss_engine import MOSS_DMD_LORA, MOSS_DMD_LORA_LEGACY
from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from engines import create_engine_registry
from ui import fooocus_app as ui


class CallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = patch.multiple(ui, COMFY_DIR=root, MODELS_DIR=root / "models", BASE_DIR=root,
                               render_telemetry_bar_html=Mock(return_value=""))
        paths.start()
        cls.addClassCleanup(paths.stop)
        cls.backend = HeadlessComfyManager(comfy_dir=root)
        cls.backend.is_ready = Mock(return_value=False)
        cls.dl = UniversalDownloader(root / "models")
        cls.engines = create_engine_registry(root)
        app = ui.build_fooocus_studio_app(cls.backend, cls.dl, GalleryManager(root / "gallery"))
        cls.events = {f.name: f for f in app.fns.values()}
        img = io.BytesIO()
        Image.new("RGB", (64, 64)).save(img, "PNG")
        cls.result = ([img.getvalue()], dict(t_stage1=1, t_stage2=1, t_stage3=1, total_elapsed_sec=3))

    def setUp(self):
        self.backend._node_cache.clear()
        self.backend.is_ready.return_value = False
        self.backend.start = Mock()
        self.backend.execute_workflow = Mock(return_value=self.result)
        self.backend.interrupt = Mock(return_value="Stop")
        self.dl.download_spec = Mock()

    def generate(self, engine="anima", **kwargs):
        event = self.events["on_main_generate"]
        args = dict(zip(inspect.signature(event.fn).parameters, (i.value for i in event.inputs)))
        defaults = self.engines[engine].default_params
        args.update({k: defaults[k] for k in args if k in defaults})
        args.update(selected_eng_val=engine, prompt="test", progress=Mock(), batch_count=1)
        return event.fn(**{**args, **kwargs})

    def test_07_single_backend_queue(self):
        names = ("on_main_generate", "on_run_standalone_upscale", "on_restart_daemon",
                 "on_clean_other_engines", "on_flush_memory")
        self.assertEqual(len({self.events[n].concurrency_id for n in names}), 1)
        for name in names:
            self.assertTrue(self.events[name].queue)
            self.assertEqual(self.events[name].concurrency_limit, 1)
        for name in ("on_stop_execution", "list_items", "on_inspect_history_item", "on_export_gallery_zip"):
            self.assertFalse(self.events[name].queue)

    def test_19_stop_late_result_and_next_batch(self):
        def finish(**kwargs):
            self.events["on_stop_execution"].fn("anima")
            return self.result
        execute = self.backend.execute_workflow
        execute.side_effect = finish
        result = self.generate(batch_count=3)
        self.assertEqual(execute.call_count, 1)
        self.assertTrue(Path(result[2]).is_file())
        self.backend.interrupt.assert_called_once()
        execute.reset_mock(side_effect=True)
        self.generate(batch_count=2)
        self.assertEqual(execute.call_count, 2)

    def test_19_session_isolation(self):
        owner = ui.gr.Request(session_hash="A")
        other = ui.gr.Request(session_hash="B")
        def finish(**kwargs):
            self.events["on_stop_execution"].fn("anima", other)
            return self.result
        self.backend.execute_workflow.side_effect = finish
        self.generate(batch_count=2, request=owner)
        self.events["on_stop_execution"].fn("anima", owner)
        self.backend.interrupt.assert_not_called()
        self.assertEqual(self.backend.execute_workflow.call_count, 2)

    def test_19_stop_during_download(self):
        self.dl.download_spec.side_effect = lambda spec: self.events["on_stop_execution"].fn("anima")
        self.generate(batch_count=3)
        self.backend.execute_workflow.assert_not_called()

    def test_13_manual_profile_during_generate(self):
        self.events["on_wangp_profile_change"].fn("profile_2_lowram", "moss")
        self.events["on_engine_change"].fn("moss")
        def execute(**kw):
            self.backend.prepare_for_engine(kw["engine_id"])
            return self.result

        self.backend.execute_workflow.side_effect = execute
        self.generate("moss")
        self.backend.execute_workflow.assert_called_once()
        self.assertEqual(self.backend.memory_manager.active_profile_id, "profile_2_lowram")

    def test_moss_presets_and_saved_workflow(self):
        labels = self.events["on_engine_change"].fn("moss")[4]["choices"]
        self.assertEqual(labels, list(zip(["Turbo", "Balanced", "Quality"], ui.PRESET_MODES)))
        for preset, expected in zip(ui.PRESET_MODES, [
            (8, 1.0, "euler", "sgm_uniform", False),
            (25, 2.5, "er_sde", "simple", False),
            (50, 3.0, "euler", "sgm_uniform", True),
        ]):
            with self.subTest(preset=preset):
                values = [v["value"] for v in self.events["on_preset_change"].fn("moss", preset)[:8]]
                steps, cfg, shift, sampler, scheduler, cache, slg, layer = values
                self.assertEqual((steps, cfg, sampler, scheduler, slg), expected)
                self.assertEqual((shift, cache, layer), (5, False, 22))
                result = self.generate("moss", preset_mode=preset, seed=str(2**64-1),
                                       steps=steps, cfg=cfg, shift=shift, sampler=sampler, scheduler=scheduler,
                                       use_lazycache=cache, moss_slg=slg, moss_skip_layer=layer)
                graph = self.backend.execute_workflow.call_args.kwargs["workflow"]
                meta = json.loads(Path(result[2]).with_suffix(".json").read_text())
                self.assertEqual((meta["steps"], meta["cfg"], meta["sampler"], meta["scheduler"],
                                  meta["use_slg"]), expected)
                self.assertEqual(meta["seed"], 2**64-1)
                self.assertEqual(meta["vae_precision_requested"], "float32")
                self.assertIsNone(meta.get("vae_precision_effective"))
                self.assertEqual(meta["negative_prompt_active"], cfg > 1)
                self.assertEqual(meta["skip_layer"], 22 if slg else None)
                self.assertEqual(meta["vae_name"], "flux2-vae.safetensors")
                self.assertEqual(graph["2"]["inputs"]["type"], "moss_image")
                self.assertEqual(graph["6"]["class_type"], "EmptyFlux2LatentImage")
                self.assertEqual(graph["7"]["class_type"], "ModelSamplingAuraFlow")
                self.assertEqual(graph["7"]["inputs"]["shift"], 5)
                self.assertEqual(graph["9"]["inputs"]["model"], ["8" if slg else "7", 0])
                self.assertEqual(graph["5"]["class_type"], "CLIPTextEncode" if cfg > 1 else "ConditioningZeroOut")
                self.assertNotIn("12", graph)
                self.assertEqual("19" in graph, steps == 8)
                self.assertEqual(meta["loras"], [{"name": MOSS_DMD_LORA, "strength": .7}] if steps == 8 else [])

    def test_moss_legacy_and_duplicate_loras(self):
        eng = self.engines["moss"]
        legacy = eng.models_dir / "loras" / MOSS_DMD_LORA_LEGACY
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.touch()
        self.addCleanup(legacy.unlink)
        slots = [("off", 0), ("custom", .3), ("custom", .4)]
        graph = eng.build_workflow(dict(prompt="test", assume_turbo_lora=True, lora_slots=slots))
        self.assertEqual(eng.workflow_metadata(graph)["loras"],
                         [dict(name=legacy.name, strength=1), dict(name="custom", strength=.3)])
        self.assertEqual(sum(n["class_type"] == "LoraLoaderModelOnly" for n in graph.values()), 2)

    def test_moss_dmd_strength_reaches_sampler_and_saved_metadata(self):
        for weight in (1.0, .5, -.25, .00001):
            with self.subTest(weight=weight):
                result = self.generate("moss", lora1=MOSS_DMD_LORA, str1=weight)
                graph = self.backend.execute_workflow.call_args.kwargs["workflow"]
                self.assertEqual(graph["7"]["inputs"]["model"], ["19", 0])
                self.assertEqual(graph["19"]["inputs"], dict(model=["1", 0],
                                 lora_name=MOSS_DMD_LORA, strength_model=weight))
                self.assertEqual(sum(n["class_type"] == "LoraLoaderModelOnly" for n in graph.values()), 1)
                meta = json.loads(Path(result[2]).with_suffix(".json").read_text())
                self.assertEqual(meta["loras"], [dict(name=MOSS_DMD_LORA, strength=weight)])

    def test_moss_manual_legacy_preserves_slot_order(self):
        folder = ui.MODELS_DIR / "loras"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("first.safetensors", MOSS_DMD_LORA_LEGACY, "last.safetensors", MOSS_DMD_LORA):
            path = folder / name
            path.write_bytes(bytes(100_001))
            self.addCleanup(path.unlink)
        result = self.generate("moss", lora1="first.safetensors", str1=.2,
                               lora2=MOSS_DMD_LORA_LEGACY, str2=.85, lora3="last.safetensors", str3=.3)
        graph = self.backend.execute_workflow.call_args.kwargs["workflow"]
        self.assertEqual(sum(n["class_type"] == "LoraLoaderModelOnly" for n in graph.values()), 3)
        meta = json.loads(Path(result[2]).with_suffix(".json").read_text())
        self.assertEqual(meta["loras"], [dict(name="first.safetensors", strength=.2),
                                         dict(name=MOSS_DMD_LORA_LEGACY, strength=.85),
                                         dict(name="last.safetensors", strength=.3)])
        self.assertNotIn(MOSS_DMD_LORA, [c.args[0].filename for c in self.dl.download_spec.call_args_list])

    def test_moss_zero_dmd_warns_once_and_disables_download(self):
        with patch.object(ui.gr, "Warning") as warning:
            result = self.generate("moss", lora3=MOSS_DMD_LORA, str3=0, batch_count=2)
        warning.assert_called_once()
        self.assertIn("8-step Turbo", warning.call_args.args[0])
        self.assertEqual(self.backend.execute_workflow.call_count, 2)
        for call in self.backend.execute_workflow.call_args_list:
            self.assertNotIn("19", call.kwargs["workflow"])
        self.assertNotIn(MOSS_DMD_LORA, [c.args[0].filename for c in self.dl.download_spec.call_args_list])
        self.assertEqual(json.loads(Path(result[2]).with_suffix(".json").read_text())["loras"], [])

    def test_moss_rejects_ambiguous_or_incompatible_dmd_before_work(self):
        for options, reason in [
            (dict(lora2=MOSS_DMD_LORA), "only one"),
            (dict(lora3=MOSS_DMD_LORA_LEGACY, str3=0), "only one"),
            (dict(preset_mode=ui.PRESET_MODES[1]), "requires Turbo"),
            (dict(preset_mode=ui.PRESET_MODES[2]), "requires Turbo"),
            (dict(str1=float("nan")), "finite"),
        ]:
            with self.subTest(options=options):
                result = self.generate("moss", lora1=MOSS_DMD_LORA, **options)
                self.assertIn(reason, result[3])
                self.backend.start.assert_not_called()
                self.backend.execute_workflow.assert_not_called()
                self.dl.download_spec.assert_not_called()

    def test_moss_optional_vae_only_when_selected(self):
        self.assertNotIn(MOSS_SMALL_VAE, get_engine_files("moss"))
        self.assertIn(MOSS_SMALL_VAE.filename, ui.get_file_dropdown_choices("moss")[4])
        self.assertNotIn(MOSS_SMALL_VAE.filename, ui.get_file_dropdown_choices("anima")[4])
        result = self.generate("moss", vae_name=MOSS_SMALL_VAE.filename)
        vaes = [c.args[0] for c in self.dl.download_spec.call_args_list if c.args[0].role == "vae"]
        self.assertEqual(vaes, [MOSS_SMALL_VAE])
        meta = json.loads(Path(result[2]).with_suffix(".json").read_text())
        self.assertEqual(meta["vae_name"], MOSS_SMALL_VAE.filename)
        path = MOSS_SMALL_VAE.resolve_local_path(ui.MODELS_DIR)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"existing")
        self.addCleanup(path.unlink)
        self.dl.download_spec.reset_mock()
        self.backend.execute_workflow.reset_mock()
        self.assertIn("incomplete", self.generate("moss", vae_name=path.name)[3])
        self.assertEqual(path.read_bytes(), b"existing")
        self.dl.download_spec.assert_not_called()
        self.backend.execute_workflow.assert_not_called()

    def test_14_optional_cache_missing(self):
        self.backend.start.side_effect = lambda **kw: setattr(self.backend.is_ready, "return_value", True)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{}'
        with patch("urllib.request.urlopen", return_value=response):
            self.generate("qwen21")
        self.assertNotIn("15", self.backend.execute_workflow.call_args.kwargs["workflow"])

    def test_14_first_qwen_render(self):
        self.backend.start.side_effect = lambda **kw: setattr(self.backend.is_ready, "return_value", True)
        ref = self.backend.comfy_dir / "ref.png"
        Image.new("RGB", (64, 64)).save(ref)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"QwenImage21Cache":{}, "LazyCache":{}}'
        with patch("urllib.request.urlopen", return_value=response) as query:
            self.generate("qwen21", qwen_img1=str(ref), batch_count=2, use_lazycache=True, steps=16)
        self.assertEqual(self.backend.execute_workflow.call_count, 2)
        for call in self.backend.execute_workflow.call_args_list:
            graph = call.kwargs["workflow"]
            self.assertIn("15", graph)
            self.assertEqual(graph["15"]["inputs"], dict(model=["1", 0], device="cpu", dtype="int8"))
            self.assertEqual(graph["12"]["inputs"]["model"], ["15", 0])
        self.assertEqual(query.call_count, 2)

    def test_preflight_before_start(self):
        for engine, args in (("qwen21", dict(unet_name="missing.gguf")),
                             ("anima", dict(use_lazycache=True, steps=16, clip_name="missing.pt")),
                             ("qwen21", dict(width="invalid")),
                             ("qwen21", dict(qwen_img1="missing_reference.png"))):
            with self.subTest(engine=engine, args=args), patch("builtins.print"):
                self.backend.start.reset_mock()
                self.dl.download_spec.reset_mock()
                result = self.generate(engine, **args)
                self.backend.start.assert_not_called()
                self.dl.download_spec.assert_not_called()
                self.backend.execute_workflow.assert_not_called()
                self.assertIn("gagal", result[3])

    def test_stop_during_startup(self):
        def stop(**kw):
            self.backend.is_ready.return_value = True
            self.events["on_stop_execution"].fn("qwen21")
        self.backend.start.side_effect = stop
        with patch.object(self.backend, "has_node") as probe:
            self.generate("qwen21", use_lazycache=True, steps=16)
        self.backend.start.assert_called_once()
        self.backend.execute_workflow.assert_not_called()
        self.dl.download_spec.assert_not_called()
        probe.assert_not_called()

    def test_stop_before_next_download(self):
        self.dl.download_spec.side_effect = lambda spec: self.events["on_stop_execution"].fn("anima")
        self.generate(batch_count=2)
        self.dl.download_spec.assert_called_once()
        self.backend.execute_workflow.assert_not_called()

    def test_auto_dropdown_and_manual_override(self):
        event = self.events["on_wangp_profile_change"]
        dropdown = event.inputs[0]
        self.assertIn(("Auto", "auto"), dropdown.choices)
        self.assertEqual(dropdown.value, "auto")
        mm = self.backend.memory_manager
        self.addCleanup(mm.set_profile, "auto")
        event.fn("profile_2_lowram", "anima")
        for eng in ("anima", "wan21", "moss"):
            self.assertEqual(self.events["on_engine_change"].fn(eng)[33]["value"], "profile_2_lowram")
            self.assertIn("--lowvram", mm.get_comfy_launch_flags(eng))
        event.fn("auto", "wan21")
        self.assertIsNone(mm.manual_profile_id)
        self.assertEqual(mm.active_profile_id, "profile_2_lowram")
        for eng, low in (("anima", False), ("wan21", True), ("anima", False)):
            self.assertEqual(self.events["on_engine_change"].fn(eng)[33]["value"], "auto")
            self.assertEqual("--lowvram" in mm.get_comfy_launch_flags(eng), low)

    def test_stop_other_session_during_startup(self):
        def start(**kw):
            self.events["on_stop_execution"].fn("qwen21", ui.gr.Request(session_hash="other"))
            self.backend.is_ready.return_value = True
        self.backend.start.side_effect = start
        with patch.object(self.backend, "has_node", return_value=True):
            self.generate("qwen21", request=ui.gr.Request(session_hash="owner"))
        self.backend.interrupt.assert_not_called()
        self.backend.execute_workflow.assert_called_once()
        self.assertIn("15", self.backend.execute_workflow.call_args.kwargs["workflow"])

    def test_catalog_aliases_no_duplicate(self):
        from dataclasses import replace
        from config.catalog import check_file_installed
        catalog = ui.ENGINE_CATALOG["anima"]
        specs = [replace(spec, min_bytes=4) for spec in catalog["files"]]
        aliases = {"diffusion_models": "unet", "text_encoders": "clip"}
        for spec in specs:
            folder = aliases.get(spec.subdir, spec.subdir)
            dest = self.dl.models_root / folder / spec.filename
            dest.write_bytes(b"test")
            self.addCleanup(dest.unlink)
            self.assertEqual(check_file_installed(spec, self.dl.models_root), (True, dest))
        with patch.dict(catalog, files=specs):
            result = self.generate("anima")
        self.backend.execute_workflow.assert_called_once()
        self.assertTrue(result[2], result[3])
        self.dl.download_spec.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "Memerlukan FFmpeg untuk membandingkan dua mode")
    def test_16_wan_metadata_and_native_fallback(self):
        from engines.wan21_engine import LIGHTX2V_LORA
        from contextlib import nullcontext
        import imageio.v3 as iio

        # Simulasikan frame hasil backend yang berbeda dari permintaan dan graph.
        self.backend.execute_workflow.return_value = (self.result[0] * 17, self.result[1])
        for fallback in (False, True):
            offline = patch("shutil.which", return_value=None) if fallback else nullcontext()
            with self.subTest(fallback=fallback), offline, patch.object(ui.gr, "Warning") as warning:
                result = self.generate("wan21", width=640, height=368, wan_auto_crop=True,
                                       wan_start_pil=Image.new("RGB", (320, 480)), wan_frames=18,
                                       seed=str(2**64 - 1), wan_fps_choice="24 FPS",
                                       wan_lightx2v_str=0.85, lora1=LIGHTX2V_LORA, str1=0.25)
                graph = self.backend.execute_workflow.call_args.kwargs["workflow"]
                path = Path(result[2]).with_suffix(".mp4")
                meta = json.loads(path.with_suffix(".json").read_text())
                video = iio.immeta(path, plugin="FFMPEG")
                self.assertEqual((meta["width"], meta["height"]), video["size"])
                self.assertEqual(meta["seed"], graph["11"]["inputs"]["seed"])
                self.assertEqual(meta["seed"], 2**64 - 1)
                self.assertEqual(meta["fps"], video["fps"])
                self.assertEqual(meta["fps"], 16 if fallback else 24)
                self.assertEqual(meta["frames"], 17 if fallback else 26)
                self.assertEqual(meta["duration_sec"], meta["frames"] / meta["fps"])
                self.assertEqual(meta["source_frames"], 17)
                self.assertEqual(meta["workflow"], dict(width=400, height=592, frames=17))
                self.assertEqual(meta["workflow"]["width"], graph["8"]["inputs"]["width"])
                self.assertEqual(meta["loras"], [dict(name=LIGHTX2V_LORA, strength=0.85)])
                self.assertEqual(meta["lightx2v_strength"], graph["19"]["inputs"]["strength_model"])
                requested = meta["requested"]
                self.assertEqual((requested["width"], requested["height"]), (640, 368))
                self.assertEqual((requested["frames"], requested["fps"]), (18, 24))
                self.assertEqual(requested["loras"][0]["strength"], 0.25)
                self.assertEqual(warning.called, fallback)
                md = GalleryManager.format_metadata_markdown(meta)
                self.assertIn("64 × 64", md)
                self.assertIn(f'{meta["fps"]} FPS', md)
                self.assertIn(f'{meta["frames"]}', md)
                self.assertIn("0.85", md)
                self.assertIn("64×64", result[3])
                items, paths, _ = self.events["list_items"].fn()
                caption = items[paths.index(str(path))][1]
                self.assertIn(f'{meta["duration_sec"]:.6g}s @ {meta["fps"]}fps', caption)
                self.assertIn(str(meta["seed"]), caption)

    def test_17_seed_round_trip(self):
        event = self.events["on_main_generate"]
        field = event.inputs[list(inspect.signature(event.fn).parameters).index("seed")]
        self.assertIsInstance(field, ui.gr.Textbox)
        for seed in (0, 42, 2**31-1, 2**32, 2**53-1, 2**53, 2**53+1, 2**64-1):
            with self.subTest(seed=seed):
                result = self.generate(seed=field.preprocess(str(seed)))
                graph = self.backend.execute_workflow.call_args.kwargs["workflow"]
                node = next(n for n in graph.values() if n["class_type"] == "KSampler")
                self.assertEqual(node["inputs"]["seed"], seed)
                self.assertEqual(json.loads(Path(result[2]).with_suffix(".json").read_text())["seed"], seed)
                restored = self.events["on_copy_history_params"].fn(result[2])[7]["value"]
                self.assertEqual(restored, str(seed))

    def test_17_batch_and_random(self):
        for seed in (2**31-2, 2**53-1, 2**64-3):
            for _ in range(2):
                self.backend.execute_workflow.reset_mock()
                self.generate("chroma", seed=seed, batch_count=3)
                seeds = [c.kwargs["workflow"]["718"]["inputs"]["noise_seed"]
                         for c in self.backend.execute_workflow.call_args_list]
                self.assertEqual(seeds, [seed, seed+1, seed+2])
        self.backend.execute_workflow.reset_mock()
        with patch("ui.fooocus_app.random.randint", side_effect=[123, 456]):
            self.generate("chroma", seed="-1", batch_count=2)
        self.assertEqual([c.kwargs["workflow"]["718"]["inputs"]["noise_seed"]
                          for c in self.backend.execute_workflow.call_args_list], [123, 456])

    def test_17_invalid_batch_rejected_before_work(self):
        for seed, count in (("2.5", 1), (-2, 1), (2**64, 1), (2**64-1, 2), (float(2**53), 1)):
            with self.subTest(seed=seed, count=count), patch("builtins.print"):
                self.backend.execute_workflow.reset_mock()
                self.dl.download_spec.reset_mock()
                result = self.generate(seed=seed, batch_count=count)
                self.backend.execute_workflow.assert_not_called()
                self.dl.download_spec.assert_not_called()
                self.assertIn("seed", result[3].lower())
                self.assertIn("gagal", result[3])

    def test_18_unsupported_scheduler(self):
        with patch("builtins.print"):
            result = self.generate("chroma", scheduler="missing_scheduler")
        self.backend.execute_workflow.assert_not_called()
        self.dl.download_spec.assert_not_called()
        self.assertIn("tidak didukung", result[3])

    def test_18_chroma_schedulers(self):
        for scheduler in ui.SCHEDULER_CHOICES:
            with self.subTest(scheduler=scheduler):
                result = self.generate("chroma", scheduler=scheduler, chroma_alpha=.4, chroma_beta=.6)
                graph = self.backend.execute_workflow.call_args.kwargs["workflow"]
                node = graph["751"]
                self.assertEqual(graph["747"]["inputs"]["sigmas"], ["751", 0])
                if scheduler == "beta":
                    self.assertEqual(node["class_type"], "BetaSamplingScheduler")
                    self.assertEqual((node["inputs"]["alpha"], node["inputs"]["beta"]), (.4, .6))
                else:
                    self.assertEqual(node["class_type"], "BasicScheduler")
                    self.assertEqual(node["inputs"]["scheduler"], scheduler)
                    self.assertEqual(node["inputs"]["denoise"], 1.0)
                meta = json.loads(Path(result[2]).with_suffix(".json").read_text())
                self.assertEqual(meta["scheduler"], scheduler)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.backend = HeadlessComfyManager()
        self.mm = self.backend.memory_manager
        self.backend.is_ready = Mock(return_value=True)
        self.backend.stop = Mock()
        self.backend.free_memory = Mock()
        self.backend.start = Mock(side_effect=self.launch)
        self.launch("anima")

    def launch(self, engine_id, **kwargs):
        self.backend._launched_cli_flags = self.mm.get_comfy_launch_flags(engine_id)

    @patch("core.memory_manager.evict_models_page_cache")
    @patch("core.memory_manager.trim_native_memory")
    def test_12_transitions(self, *_):
        states = []
        for engine in ("anima", "wan21", "anima", "moss"):
            self.backend.free_memory.reset_mock()
            self.backend.prepare_for_engine(engine)
            states.append((self.backend.active_engine_id, self.mm.active_engine_id,
                           "--lowvram" in self.backend._launched_cli_flags, self.backend.free_memory.call_count))
        self.assertEqual(states, [("anima", "anima", False, 0), ("wan21", "wan21", True, 1),
                                  ("anima", "anima", False, 1), ("moss", "moss", False, 1)])

    def test_moss_precision_transitions_and_profiles(self):
        for profile in ("auto", "profile_1_speed", "profile_2_lowram"):
            self.mm.set_profile(profile)
            for engine in ("anima", "moss", "moss", "wan21", "moss", "anima"):
                with self.subTest(profile=profile, engine=engine):
                    low = engine == "wan21" if profile == "auto" else profile == "profile_2_lowram"
                    precision = "--fp32-vae" if engine == "moss" else "--fp16-vae"
                    before = self.backend._launched_cli_flags
                    self.backend.start.reset_mock()
                    self.backend.prepare_for_engine(engine)
                    flags = self.backend._launched_cli_flags
                    self.assertEqual([f for f in flags if f.endswith("-vae")], [precision])
                    self.assertEqual("--lowvram" in flags, low)
                    self.assertEqual(self.backend.start.call_count, int(before != flags))
                    self.assertEqual(self.mm.manual_profile_id, None if profile == "auto" else profile)
                    self.assertEqual(self.mm.active_engine_id, engine)
                    self.assertEqual(self.backend.active_engine_id, engine)

    def test_external_moss_requires_verified_fp32(self):
        self.backend._launched_cli_flags = []
        with patch("urllib.request.urlopen") as http:
            response = http.return_value.__enter__.return_value
            response.read.return_value = b'{"system":{"argv":["main.py","--fp16-vae"]}}'
            with self.assertRaisesRegex(RuntimeError, "fp32-vae"):
                self.backend.prepare_for_engine("moss")
            response.read.return_value = b'{"system":{"argv":["main.py","--fp32-vae"]}}'
            self.backend.prepare_for_engine("moss")
        self.backend.stop.assert_not_called()

    def test_cancel_moss_precision_change(self):
        self.backend.prepare_for_engine("anima")
        token = threading.Event()
        self.backend.free_memory.side_effect = lambda **kwargs: token.set()
        with self.assertRaises(InterruptedError):
            self.backend.prepare_for_engine("moss", cancelled=token)
        self.backend.stop.assert_not_called()
        self.assertEqual(self.mm.active_engine_id, "anima")
        self.assertIn("--fp16-vae", self.backend._launched_cli_flags)

    def test_12_failed_restart_clears_identity(self):
        self.backend.start.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.backend.prepare_for_engine("wan21")
        self.assertIsNone(self.backend.active_engine_id)
        self.assertIsNone(self.mm.active_engine_id)

    def test_13_manual_flags(self):
        self.mm.set_profile("profile_1_speed")
        self.backend.prepare_for_engine("wan21")
        self.assertNotIn("--lowvram", self.mm.get_comfy_launch_flags("wan21"))
        self.mm.set_profile("auto")
        self.backend.prepare_for_engine("wan21")
        self.assertIn("--lowvram", self.mm.get_comfy_launch_flags("wan21"))


def message(kind, node=None, prompt="p", **kwargs):
    return json.dumps(dict(type=kind, data=dict(prompt_id=prompt, node=node, **kwargs)))


class SocketTests(unittest.TestCase):
    def setUp(self):
        self.backend = HeadlessComfyManager()
        self.backend.is_ready = Mock(return_value=True)
        self.backend.prepare_for_engine = Mock()
        self.backend.start = Mock()
        self.backend.process = Mock()
        self.backend.process.poll.return_value = None
        self.backend._fetch_history_entry = Mock(return_value={
            "status": {"status_str": "success"}, "outputs": {"3": {"images": [{"filename": "ok"}]}}})
        self.ws = self.enterContext(patch("websocket.WebSocket"))
        self.http = self.enterContext(patch("urllib.request.urlopen"))
        self.http.return_value.__enter__.return_value.read.return_value = b'{"prompt_id":"p"}'
        self.enterContext(patch("core.backend.trim_native_memory"))
        self.enterContext(patch("core.backend.time.sleep"))
        self.progress = []

    def run_job(self, *events, engine="anima"):
        self.ws.return_value.recv.side_effect = events
        return self.backend.execute_workflow(engine, {"1": {"class_type": "KSampler"},
            "2": {"class_type": "VAEDecodeTiled"}, "3": {"class_type": "SaveImage"}},
            progress_cb=lambda r, s: self.progress.append((r, s)))

    def tearDown(self):
        posts = [c for c in self.http.call_args_list if getattr(c.args[0], "selector", "") == "/prompt"]
        self.assertEqual(len(posts), getattr(self, "expected_submissions", 1))

    def test_19_targeted_interrupt(self):
        def stop():
            if self.ws.return_value.recv.call_count > 1:
                self.fail("Interupsi harus segera menghentikan pemantauan.")
            self.backend.interrupt()
            return message("execution_interrupted")
        with self.assertRaisesRegex(RuntimeError, "dibatalkan"):
            self.ws.return_value.recv.side_effect = stop
            self.backend.execute_workflow("anima", {})
        self.backend.interrupt()
        interrupts = [c.args[0] for c in self.http.call_args_list if c.args[0].selector == "/interrupt"]
        self.assertEqual([json.loads(req.data) for req in interrupts], [{"prompt_id": "p"}])

    def test_11_handshake_dead_before_submit(self):
        self.expected_submissions = 0
        self.ws.return_value.connect.side_effect = ConnectionResetError()
        self.backend.process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "Auto-Healed"):
            self.run_job()
        self.backend.start.assert_called_once_with(engine_id="anima", force_restart=True)

    def test_11_closed_dead_daemon(self):
        self.backend.process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "Auto-Healed"):
            self.run_job(websocket.WebSocketConnectionClosedException())
        self.backend.start.assert_called_once_with(engine_id="anima", force_restart=True)

    def test_11_empty_live_daemon(self):
        self.assertTrue(self.run_job("")[0])
        self.backend.start.assert_not_called()

    def test_11_reconnect_same_prompt(self):
        self.backend._fetch_history_entry.side_effect = [{}, self.backend._fetch_history_entry.return_value]
        self.assertTrue(self.run_job(ConnectionResetError(), message("executing"))[0])
        connects = self.ws.return_value.connect.call_args_list
        self.assertEqual(len(connects), 2)
        self.assertEqual(connects[0].args[0], connects[1].args[0])
        self.backend.start.assert_not_called()

    def test_11_bounded_reconnect_then_history(self):
        success = self.backend._fetch_history_entry.return_value
        self.backend._fetch_history_entry.side_effect = [{}, {}, {}, success]
        self.assertTrue(self.run_job(b"", "", BrokenPipeError())[0])
        self.assertEqual(self.ws.return_value.connect.call_count, 3)
        self.backend.start.assert_not_called()

    def test_11_lost_post_response(self):
        self.http.side_effect = ConnectionResetError()
        with self.assertRaises(ConnectionResetError):
            self.run_job()
        self.backend.start.assert_not_called()

    def test_11_no_repost_on_unknown_status(self):
        self.backend._fetch_history_entry.return_value = {}
        with patch("core.backend.time.time", side_effect=range(0, 6000, 500)):
            with self.assertRaises(TimeoutError):
                self.run_job("", "", "")
        self.backend.start.assert_not_called()

    def test_11_terminal_error_on_timeout(self):
        self.backend._fetch_history_entry.return_value = {"status": {"status_str": "error", "messages": ["OOM"]}}
        with patch("core.backend.time.time", side_effect=range(0, 300, 21)):
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                self.run_job(websocket.WebSocketTimeoutException())

    def test_11_interrupted(self):
        with self.assertRaisesRegex(RuntimeError, "dibatalkan"):
            self.run_job(message("execution_interrupted"))

    def test_11_no_images(self):
        self.backend._fetch_history_entry.return_value = {"status": {"status_str": "success"}}
        with self.assertRaisesRegex(RuntimeError, "gambar"):
            self.run_job(message("executing"))

    def test_20_wan_decode_until_encoding(self):
        self.run_job(message("executing", "1"), message("progress", "1", value=9, max=10),
                     message("progress", "2", value=10, max=10), message("executing"), engine="wan21")
        self.assertEqual(self.progress[-1][0], 0.94)
        self.assertIn("3/3", self.progress[-1][1])

    def test_20_decode_monotonic(self):
        self.run_job(message("executing", "1"), message("executing", "2"),
                     message("progress", "2", value=1, max=10), message("executing", "1", "other"),
                     message("progress", "1", value=2, max=10), message("executing"))
        ratios = [r for r, _ in self.progress]
        self.assertEqual(ratios, sorted(ratios))
        self.assertGreater(ratios[-1], .90)
        self.assertTrue(all("3/3" in s for _, s in self.progress[2:]))

    def test_moss_fresh_vae_log(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        log = self.backend.log_file = Path(root) / "daemon.log"
        log.write_text("VAE load device: cuda:0, offload device: cpu, dtype: torch.float16\n")
        self.assertIsNone(self.backend._vae_log_precision(log.stat().st_size))

        def finish():
            with log.open("a") as fh:
                fh.write("VAE load device: cuda:0, offload device: cpu, dtype: torch.float32\n")
            return message("executing")

        self.ws.return_value.recv.side_effect = finish
        _, timings = self.backend.execute_workflow("moss", {})
        self.assertEqual(timings["vae_precision_effective"], "float32")

    def test_moss_oom_does_not_retry_fp16(self):
        self.backend._launched_cli_flags = self.backend.memory_manager.get_comfy_launch_flags("moss")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.run_job(message("execution_error", node_type="VAEDecode",
                                 exception_message="CUDA out of memory"), engine="moss")
        self.backend.start.assert_not_called()
        self.assertIn("--fp32-vae", self.backend._launched_cli_flags)
