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
        for folder in ("loras", "diffusion_models", "text_encoders", "vae"):
            directory = root / "models" / folder
            directory.mkdir(parents=True, exist_ok=True)
            for n in range(9):
                (directory / f"Example-{n}.safetensors").write_bytes(bytes(100_000))
        app = ui.build_fooocus_studio_app(backend, dl, gallery)
        app.queue(default_concurrency_limit=8)
        _, cls.url, _ = app.launch(prevent_thread_lock=True, allowed_paths=app._studio_allowed_paths,
                                  theme=ui.studio_theme(), **ui.studio_styles(app.launch))
        cls.addClassCleanup(app.close)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def test_dropdown_positioning(self):
        for width, height in [(1440, 900), (1280, 720), (390, 844)]:
            with self.subTest(width=width):
                page = self.browser.new_page(viewport=dict(width=width, height=height))
                try:
                    self.check_dropdowns(page, width, height)
                finally:
                    page.close()

    def check_dropdowns(self, page, width, height):
        from playwright.sync_api import expect

        page.set_default_timeout(4000)
        page.goto(self.url)
        loc = page.locator
        expect(loc("#timeline article").first).to_be_visible(timeout=15000)
        if width < 800:
            loc("#settings").click()
        for title in ("Advanced settings", "Model overrides", "LoRA mixer"):
            page.get_by_text(title, exact=True).click()

        def other_values(combo):
            return combo.evaluate("""current => Array.from(document.querySelectorAll(
                '#sidebar input, #seed textarea, #inputs input'
            )).filter(el => el !== current).map(el => [el.value, el.checked])""")

        def adjacent(combo):
            menu = loc("#" + combo.get_attribute("aria-controls"))
            expect(menu).to_be_visible()
            # Wait for Gradio's opening transition and hit-test both ends.
            page.wait_for_function("""id => {
              const box = document.getElementById(id)?.parentElement;
              return box && !box.getAnimations().length;
            }""", arg=menu.get_attribute("id"))
            popup = menu.locator("..")
            rect = popup.bounding_box()
            trigger = combo.locator("../..").bounding_box()
            gap = min(abs(rect["y"] + rect["height"] - trigger["y"]),
                      abs(trigger["y"] + trigger["height"] - rect["y"]))
            self.assertLess(gap, 2, (name, rect, trigger))
            self.assertAlmostEqual(rect["x"], trigger["x"], delta=2)
            self.assertAlmostEqual(rect["width"], trigger["width"], delta=2)
            self.assertTrue(popup.evaluate("""el => {
              const r = el.getBoundingClientRect();
              return r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth
                && [r.top+8,r.bottom-8].every(y =>
                  el.contains(document.elementFromPoint(r.left+r.width/2,y)));
            }"""), (name, rect))
            return menu

        for name in ("LoRA 1", "LoRA 2", "LoRA 3", "Sampler", "Scheduler",
                     "Diffusion / UNet", "Text encoder", "VAE", "Memory profile", "Upscaler model"):
            if name == "Upscaler model":
                if width < 800:
                    loc("#settings").click()
                loc("#toggle-upscale").click()
            combo = page.get_by_role("combobox", name=name, exact=True)
            expect(combo).to_be_visible()
            combo.evaluate("e => e.scrollIntoView({block:'center'})")
            before = other_values(combo)
            original = combo.input_value()
            combo.click()
            menu = adjacent(combo)
            if name == "LoRA 1":
                self.assertGreater(combo.bounding_box()["y"], height / 2)
                if os.getenv("STUDIO_SHOTS"):
                    page.screenshot(path=f"{os.environ['STUDIO_SHOTS']}/lora-{width}.png")
                page.set_viewport_size(dict(width=width-20, height=height-40))
                adjacent(combo)
                loc("#sidebar").evaluate("e => e.scrollTop += 150")
                expect(menu).to_be_hidden()
                page.set_viewport_size(dict(width=width, height=height))
                combo.click()
                self.assertLess(combo.bounding_box()["y"], height / 2)
                adjacent(combo)
            page.keyboard.press("Escape")
            expect(menu).to_be_hidden()
            expect(combo).to_be_visible()
            expect(combo).to_have_value(original)
            self.assertEqual(other_values(combo), before)
            combo.blur()
            combo.click()
            adjacent(combo)
            options = menu.get_by_role("option")
            if name == "LoRA 1":
                page.keyboard.press("ArrowDown")
                selected = "Example-0.safetensors"
                page.keyboard.press("Enter")
            else:
                option = options.nth(1)
                selected = option.get_attribute("aria-label")
                option.click()
            expect(menu).to_be_hidden()
            expect(combo).to_have_value(selected)
            self.assertEqual(other_values(combo), before)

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
