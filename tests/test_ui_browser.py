"""Opt in with STUDIO_BROWSER=1 python -m pytest tests/test_ui_browser.py.
Requires Playwright and Chromium. Set STUDIO_SHOTS to save panel screenshots.
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from ui import fooocus_app as ui
from ui import results_feed as feed


@unittest.skipUnless(os.getenv("STUDIO_BROWSER"), "opt-in Chromium suite")
class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = cls.root = Path(temp.name)
        env = patch.multiple(ui, BASE_DIR=root, COMFY_DIR=root, MODELS_DIR=root / "models")
        env.start()
        cls.addClassCleanup(env.stop)
        gallery = GalleryManager(root / "gallery")
        cls.images = []
        for i, color in enumerate(["teal", "orange", "indigo"]):
            file = root / f"sample{i}.png"
            Image.new("RGB", (400 + i * 16, 300), color).save(file)
            cls.images.append(file)
        for i in range(52):
            gallery.save_image_item(cls.images[i % 3].read_bytes(), "anima", i,
                                    dict(prompt=f"Study {i}", width=400, height=300, steps=8))
        backend = cls.backend = HeadlessComfyManager(root)
        backend.is_ready = Mock(return_value=False)
        backend.start = Mock()
        backend.get_telemetry_snapshot = Mock(return_value=dict(
            online=False, gpu_name="Simulation", vram_used_gb=0, vram_total_gb=15,
            ram_used_gb=2, ram_total_gb=12.7))
        backend.execute_workflow = Mock(return_value=([cls.images[0].read_bytes()], dict(
            t_stage1=1, t_stage2=2, t_stage3=3, total_elapsed_sec=6)))
        dl = cls.dl = UniversalDownloader(root / "models")
        dl.download_spec = Mock()
        dl.download_upscaler = Mock()
        app = ui.build_fooocus_studio_app(backend, dl, gallery)
        app.queue(default_concurrency_limit=8)
        _, cls.url, _ = app.launch(prevent_thread_lock=True, allowed_paths=app._studio_allowed_paths,
                                  theme=ui.studio_theme(), **ui.studio_styles(app.launch))
        cls.addClassCleanup(app.close)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def test_panels(self):
        from playwright.sync_api import expect

        for width, height in [(1440, 900), (1280, 720), (390, 844)]:
            with self.subTest(width=width):
                page = self.browser.new_page(viewport=dict(width=width, height=height))
                try:
                    self.check_studio(page, width, expect)
                finally:
                    page.close()

    def check_studio(self, page, width, expect):
        page.set_default_timeout(5000)
        page.goto(self.url)
        loc = page.locator
        expect(loc("#timeline article")).to_have_count(24, timeout=15000)
        mobile = width < 800

        def switch(engine):
            if mobile:
                loc("#settings").click()
            loc("#engine input").first.click()
            page.get_by_role("option", name=feed.ENGINES[engine]).click()
            expect(loc("#stepper")).to_contain_text(feed.ENGINES[engine])
            if mobile:
                loc("#settings").click()
            for selector, active in [("#qwen-inputs", "qwen21"), ("#wan-inputs", "wan21")]:
                if engine == active:
                    expect(loc(selector)).to_be_in_viewport()
                else:
                    expect(loc(selector)).to_be_hidden()
            for selector in ["#generate", "#stop", "#history h2", "#toggle-upscale"]:
                expect(loc(selector)).to_be_in_viewport()
            if not mobile:
                loc("#sidebar").evaluate("el => el.scrollTop = 0")
            if engine != "anima":
                capture(engine)

        def capture(name):
            if os.getenv("STUDIO_SHOTS"):
                page.screenshot(path=f"{os.environ['STUDIO_SHOTS']}/{name}-{width}.png")

        def upload(selector, index):
            area = loc(selector)
            area.locator('input[type="file"]').first.set_input_files(self.images[index])
            expect(area.locator("img").first).to_be_visible()

        expect(loc("#wan-inputs")).to_be_hidden()
        expect(loc("#qwen-inputs")).to_be_hidden()
        switch("qwen21")
        expect(loc("#references input[type=file]")).to_have_count(3)
        for n in range(1, 4):
            expect(loc(f"#reference-{n}")).to_be_in_viewport()
            expect(loc(f"#reference-{n}")).to_contain_text(f"<image{n}>")
        for count in range(4):
            if count:
                upload(f"#reference-{count}", count - 1)
            prompt = f"Composition with {count} references"
            loc("#prompt textarea").fill(prompt)
            loc("#generate").click()
            expect(loc("#timeline article p").first).to_have_text(prompt, timeout=10000)
            wf = self.backend.execute_workflow.call_args.kwargs["workflow"]
            encoder = wf["4"]["inputs"]
            self.assertEqual(encoder["resolution"], 992 if count else 0)
            self.assertEqual(wf["9"]["inputs"]["latent_image"], ["4", 2] if count else ["6", 0])
            self.assertEqual(sum(n["class_type"] == "LoadImage" for n in wf.values()), count)
            for i in range(count):
                node, _ = encoder[f"images.image_{i+1}"]
                staged = self.root / "input" / wf[node]["inputs"]["image"]
                with Image.open(staged) as im:
                    self.assertEqual(im.size, (400 + i * 16, 300))

        capture("qwen-loaded")
        if mobile:
            label = loc("#reference-1 label").first.bounding_box()
            remove = loc("#reference-1").get_by_role("button", name="Remove").bounding_box()
            self.assertGreaterEqual(label["y"], remove["y"] + remove["height"])
        loc("#prompt textarea").fill("Slow camera movement over the water")
        switch("wan21")
        crop = loc("#wan-inputs input[type=checkbox]")
        expect(crop).to_be_checked()
        crop.uncheck()
        upload("#start-frame", 0)
        expect(loc("#wan-inputs")).to_contain_text("Original 400×300 px · Target 640×368 px (Manual")
        crop.check()
        w, h = ui.Wan21Engine.compute_optimal_480p_size(400, 300, 640 * 368)
        expect(loc("#wan-inputs")).to_contain_text(f"Original 400×300 px · Target {w}×{h}")
        capture("wan-loaded")
        for label, phrase in ui.QUICK_MOTION_TAGS.items():
            loc("#wan-inputs").get_by_text(label, exact=True).click()
            page.wait_for_function("s => document.querySelector('#prompt textarea').value.includes(s)", arg=phrase)
        loc("#start-frame").get_by_role("button", name="Remove").click()
        expect(loc("#wan-inputs")).to_contain_text("Upload a start frame first")
        calls = [self.backend.start, self.backend.execute_workflow, self.dl.download_spec]
        before = [m.call_count for m in calls]
        loc("#generate").click()
        expect(loc("#stepper")).to_contain_text("requires a start frame")
        self.assertEqual(before, [m.call_count for m in calls])

        loc("#toggle-upscale").click()
        expect(loc("#upscaler")).to_be_in_viewport()
        upload("#upscaler", 1)
        expect(loc("#upscaler")).to_contain_text("Use last result")
        loc("#upscaler").get_by_role("button", name="Upscale", exact=True).click()
        expect(loc("#timeline article h3").first).to_have_text("Standalone Upscaler")
        self.assertEqual(self.backend.execute_workflow.call_args.kwargs["engine_id"], "upscaler")
        loc("#toggle-upscale").click()
        switch("anima")

    def test_history_bridge(self):
        from playwright.sync_api import expect

        page = self.browser.new_page(viewport=dict(width=1280, height=720))
        self.addCleanup(page.close)
        page.set_default_timeout(5000)
        page.goto(self.url)
        loc = page.locator
        cards = loc("#timeline article")
        expect(cards).to_have_count(24, timeout=15000)
        keys = cards.evaluate_all("cards => cards.map(c => c.dataset.key)")
        history = loc("#history")
        loc("#older").scroll_into_view_if_needed()
        top = history.evaluate("el => el.scrollTop")
        loc("#older").click()
        expect(cards).to_have_count(48)
        self.assertEqual(keys, cards.evaluate_all("cards => cards.map(c => c.dataset.key)")[:24])
        self.assertAlmostEqual(history.evaluate("el => el.scrollTop"), top, delta=2)

        loc('nav [data-view="gallery"]').click()
        first = loc("#grid article").first
        key = first.get_attribute("data-key")
        loc("#library-tools input[role=combobox]").last.click()
        page.get_by_role("option", name="Oldest first").click()
        expect(first).not_to_have_attribute("data-key", key)
        for _ in range(2):
            count = loc("#grid article").count()
            loc("#more").click()
            page.wait_for_function("n => document.querySelectorAll('#grid article').length > n", arg=count)
        photo = loc(f'#grid article[data-key="{key}"] .photo')
        photo.scroll_into_view_if_needed()
        library = loc("#library")
        pos = library.evaluate("el => el.scrollTop")
        photo.click()
        dialog = loc("#viewer dialog[open]")
        expect(dialog).to_have_attribute("data-key", key)
        expect(dialog.locator("img")).to_be_visible()
        expect(loc("#media-events textarea, #media-events input").first).to_have_value(key)
        page.keyboard.press("Escape")
        expect(dialog).to_have_count(0)
        expect(photo).to_be_focused()
        self.assertAlmostEqual(library.evaluate("el => el.scrollTop"), pos, delta=2)
        loc('nav [data-view="studio"]').click()
        self.assertAlmostEqual(history.evaluate("el => el.scrollTop"), top, delta=2)
