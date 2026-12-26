"""CPU tests for the studio presentation and its Gradio event boundary."""
import inspect
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from engines import MAIN_ENGINE_IDS, create_engine_registry
from ui import fooocus_app as ui
from ui import results_feed as feed
from ui.strings import english

MAX_SEED = 2**64 - 1


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (96, 64), "navy").save(buffer, format="PNG")
    return buffer.getvalue()


class ResultsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manager = GalleryManager(self.root / "gallery")

    def records(self):
        return list(feed.items(self.manager, self.manager.list_items()))

    def test_filters_order_and_pagination(self):
        records = [feed.Item(Path(f"{n}.png"), None, {"engine_id": "anima"}) for n in range(29)]
        records.append(feed.Item(Path("clip.mp4"), None, {"engine_id": "wan21"}))
        shown, total = feed.page(records, "All", "All", "Newest first", feed.PAGE_SIZE)
        self.assertEqual((shown, total), (records[:24], 30))
        self.assertEqual(feed.page(records, "Images", "anima", "Oldest first", 48)[0], records[-2::-1])
        self.assertEqual(feed.page(records, "Videos", "All", "Newest first", 24)[0], records[-1:])
        self.assertEqual(feed.page(records, "All", "wan21", "Newest first", 24)[1], 1)
        self.assertIn("No results", feed.render([], grid=True))

    def test_legacy_image_and_untrusted_metadata(self):
        path = self.manager.gallery_dir / "old.png"
        path.write_bytes(png())
        path.with_suffix(".json").write_text(json.dumps({
            "prompt": '<img onerror="alert(1)">', "engine_id": "<svg>",
            "custom_loras": [{"name": "<b>", "strength": 0.7}], "elapsed_sec": 9,
            "media_path": "/not/trusted", "preview_path": "/not/trusted",
        }))
        item, = self.records()
        grid = feed.card(item, grid=True)
        self.assertIn("old.thumb.jpg", grid)
        self.assertNotIn("old.png", grid)
        for html in (feed.detail(item), feed.card(item)):
            self.assertNotIn("/not/trusted", html)
            self.assertNotIn("<img onerror", html)
            self.assertIn("&lt;img", html)
        self.assertIn("&lt;b&gt; (0.7)", feed.detail(item))
        self.assertIn("9s", feed.detail(item))

    def test_video_poster_and_effective_fallback(self):
        path = self.manager.gallery_dir / "old.mp4"
        path.write_bytes(b"video fixture")
        path.with_suffix(".json").write_text(json.dumps({
            "media_type": "video", "engine_id": "wan21", "fps": 16, "frames": 17,
            "duration_sec": 17/16, "width": 640, "height": 368, "seed": MAX_SEED,
            "requested": {"fps": 32, "width": 999, "loras": [{"name": "unused"}]},
            "loras": [{"name": "light", "strength": 0.85}],
        }))
        self.assertNotIn(".mp4", feed.card(self.records()[0], grid=True))
        Image.new("RGB", (64, 36)).save(path.with_suffix(".jpg"))
        item, = self.records()
        self.assertIn("old.jpg", feed.card(item, grid=True))
        self.assertNotIn("<video", feed.card(item))
        html = feed.detail(item)
        for value in ("<video controls", "640 × 368", str(MAX_SEED), "1.0625s",
                      "FPS</dt><dd>16", "Requested FPS</dt><dd>32", "light (0.85)"):
            self.assertIn(value, html)
        for value in ("unused", "autoplay", 'data-action="send"'):
            self.assertNotIn(value, html)

    def test_id_survives_reorder_then_expires_on_delete(self):
        first, _ = self.manager.save_image_item(png(), "moss", 3, {})
        key = self.records()[0].key
        other, _ = self.manager.save_image_item(png(), "anima", 4, {})
        self.assertEqual(feed.lookup(self.manager, key).path, first)
        self.assertIsNone(feed.lookup(self.manager, str(self.root / "outside.png")))
        self.manager.delete_item(str(first))
        self.assertIsNone(feed.lookup(self.manager, key))
        with patch("core.gallery.BASE_DIR", self.root):
            with ZipFile(self.manager.export_all_to_zip()) as z:
                self.assertEqual(set(z.namelist()), {other.name, other.with_suffix(".json").name})
        self.assertFalse(first.exists())

    def test_external_symlink_is_not_presented(self):
        external = self.root / "outside.png"
        external.write_bytes(png())
        link = self.manager.gallery_dir / "fake.png"
        link.symlink_to(external)
        link.with_suffix(".json").write_text("{}")
        self.assertIsNone(feed.lookup(self.manager, str(link)))

    def test_errors_preserve_diagnostics_without_secrets_or_html(self):
        message = ui.render_stepper_html(banner_msg="ComfyUI menolak workflow (HTTP 400): <script>?token=secret")
        self.assertIn("HTTP 400", message)
        self.assertNotIn("secret", message)
        self.assertNotIn("<script>", message)
        self.assertEqual(english("Tahap 3/3: Decoding (7 dtk)"), "Stage 3/3: Decoding (7s)")


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        env = patch.multiple(ui, BASE_DIR=root, COMFY_DIR=root, MODELS_DIR=root / "models",
                             render_telemetry_bar_html=Mock(return_value="online"))
        env.start()
        cls.addClassCleanup(env.stop)
        cls.manager = GalleryManager(root / "gallery")
        backend = HeadlessComfyManager(root)
        backend.is_ready = Mock(return_value=False)
        backend.start = Mock()
        backend.execute_workflow = Mock(return_value=([png()], dict(
            t_stage1=1, t_stage2=2, t_stage3=3, total_elapsed_sec=6)))
        dl = UniversalDownloader(root / "models")
        dl.download_spec = dl.download_upscaler = Mock()
        app = ui.build_fooocus_studio_app(backend, dl, cls.manager)
        cls.events = {f.name: f for f in app.fns.values()}
        cls.engines = create_engine_registry(root)

    def test_queue_and_shape(self):
        for name in ("on_main_generate", "on_run_standalone_upscale", "on_restart_daemon",
                     "on_wangp_profile_change", "on_flush_memory", "on_clean_other_engines"):
            event = self.events[name]
            self.assertEqual((event.concurrency_id, event.concurrency_limit), ("comfy_backend", 1))
        for name in ("on_stop_execution", "list_items", "refresh", "filter_gallery",
                     "on_copy_history_params", "on_inspect_history_item", "on_send_selected_to_upscaler",
                     "on_delete_history_item", "on_export_gallery_zip"):
            self.assertFalse(self.events[name].queue)
        for name, count in (("on_main_generate", 39), ("on_run_standalone_upscale", 4)):
            event = self.events[name]
            self.assertEqual(len(event.inputs), count)
            self.assertEqual([type(x).__name__ for x in event.outputs],
                             ["Gallery", "Video", "State", "HTML", "HTML"])

    def test_original_values_and_engine_defaults(self):
        event = self.events["on_main_generate"]
        self.assertEqual([v for _, v in event.inputs[0].choices], list(MAIN_ENGINE_IDS))
        self.assertEqual([v for _, v in event.inputs[1].choices], ui.PRESET_MODES)
        self.assertEqual(event.inputs[7].value, "-1")
        for engine in MAIN_ENGINE_IDS:
            values = self.events["on_engine_change"].fn(engine)
            defaults = self.engines[engine].default_params
            self.assertEqual(values[4]["value"], defaults["default_preset"])
            self.assertEqual(values[5]["value"], defaults["default_aspect"])
            self.assertEqual(len(values), 32)
            self.assertEqual(values[29]["value"], "auto")
            self.assertEqual([u["visible"] for u in values[8:11]],
                             [engine == "wan21", engine != "wan21", engine == "wan21"])
            for key in defaults["presets"]:
                preset = self.events["on_preset_change"].fn(engine, key)
                self.assertEqual(len(preset), 10)
                for index, name in ((0, "steps"), (1, "cfg"), (3, "sampler"), (4, "scheduler")):
                    self.assertEqual(preset[index]["value"], defaults["presets"][key].get(name, defaults[name]))

    def test_media_adapter_defers_only_the_two_media_values(self):
        for values in (([("full.png", "caption")], None), (None, "output.mp4")):
            original = (*values, "last.png", "stages", "telemetry")
            result = ui.present_as_history(lambda: original)()
            self.assertEqual(result[2:], original[2:])
            self.assertFalse(any("value" in update for update in result[:2]))

    def test_two_generations_and_upscale_keep_history(self):
        event = self.events["on_main_generate"]
        args = dict(zip(inspect.signature(event.fn).parameters, [i.value for i in event.inputs]))
        args.update(prompt="First", seed=str(MAX_SEED), progress=Mock())
        first = event.fn(**args)
        self.assertEqual(len(first), 5)
        second = event.fn(**{**args, "prompt": "Second"})
        self.assertNotEqual(first[2], second[2])
        records = list(feed.items(self.manager, self.manager.list_items()))
        source = next(i for i in records if str(i.path) == first[2])
        reused = self.events["on_copy_history_params"].fn(source.key)
        self.assertEqual((reused[0]["value"], reused[7]["value"]), ("First", str(MAX_SEED)))
        send = self.events["on_send_selected_to_upscaler"].fn(source.key)
        upscaled = self.events["on_run_standalone_upscale"].fn(
            send[1]["value"], "4x-UltraSharp.safetensors", "2.0x", "anima", progress=Mock())
        self.assertEqual(len(upscaled), 5)
        html, *_ = self.events["refresh"].fn(*self.manager.list_items(), "All", "All", "Newest first", 24)
        self.assertLess(html.index("Standalone Upscaler"), html.index("Second"))
        self.assertLess(html.index("Second"), html.index("First"))
        self.events["on_delete_history_item"].fn(source.key)
        self.assertIn("no longer available", self.events["on_inspect_history_item"].fn(source.key))
        self.assertTrue(Path(second[2]).is_file())

    def test_history_window_keeps_loaded_keys_on_refresh(self):
        refresh = self.events["refresh"].fn
        records = [feed.Item(Path(f"{n}.png"), None, {"engine_id": "anima"}) for n in range(51)]
        args = ([], [], "", "All", "All", "Newest first", 24)
        with patch.object(feed, "items", return_value=records):
            html, more, window, grid, *_ = refresh(*args)
            self.assertEqual(html.count("data-key="), 24)
            self.assertTrue(more["visible"])
            html, more, window = self.events["load_older"].fn(window)
            self.assertEqual(html.count("data-key="), 48)
            records.insert(0, feed.Item(Path("new.png"), None, {"engine_id": "anima"}))
            html, more, window, grid, *_ = refresh(*args, window)
            self.assertEqual(grid.count("data-key="), 24)
            self.assertEqual(html.count("data-key="), 49)
            self.assertLess(html.index(records[0].key), html.index(records[48].key))
            html, more, _ = self.events["load_older"].fn(window)
            self.assertFalse(more["visible"])
            self.assertEqual(html.count("data-key="), 52)

    def test_reuse_reports_only_available_fields(self):
        item = feed.Item(Path("legacy.png"), None, {"prompt": "Sketch", "seed": MAX_SEED})
        with patch.object(feed, "lookup", return_value=item):
            *updates, message = self.events["on_copy_history_params"].fn(item.key)
        self.assertIn("Reused: prompt, seed.", message)
        self.assertEqual(updates[-1]["value"], str(MAX_SEED))
        self.assertTrue(all("value" not in update for update in updates[1:-1]))
