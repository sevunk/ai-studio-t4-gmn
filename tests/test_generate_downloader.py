"""Regresi Generate dan downloader tanpa GPU, pip atau transfer model."""
import inspect
import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

import bootstrap
from config.catalog import ENGINE_CATALOG, ModelFileSpec, check_file_installed, list_local_models
from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from engines import MAIN_ENGINE_IDS, create_engine_registry
from ui import fooocus_app as ui


class GenerateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.models = root / "models"
        paths = patch.multiple(ui, COMFY_DIR=root, MODELS_DIR=cls.models, BASE_DIR=root)
        paths.start()
        cls.addClassCleanup(paths.stop)
        cls.engines = create_engine_registry(root)
        cls.backend = HeadlessComfyManager(comfy_dir=root)
        cls.backend.is_ready = Mock(return_value=False)
        image = io.BytesIO()
        Image.new("RGB", (64, 64)).save(image, "PNG")
        cls.backend.execute_workflow = Mock(return_value=([image.getvalue()], dict(
            t_stage1=1, t_stage2=1, t_stage3=1, total_elapsed_sec=3)))
        cls.dl = UniversalDownloader(cls.models)
        cls.dl.download_spec = Mock()
        app = ui.build_fooocus_studio_app(cls.backend, cls.dl, GalleryManager(root / "gallery"))
        cls.event = next(f for f in app.fns.values() if f.name == "on_main_generate")

    def generate(self, engine, **overrides):
        self.dl.download_spec.reset_mock()
        self.backend.execute_workflow.reset_mock()
        fn = self.event.fn
        params = dict(zip(inspect.signature(fn).parameters, (i.value for i in self.event.inputs)))
        defaults = self.engines[engine].default_params
        params.update({k: defaults[k] for k in params if k in defaults})
        params.update(selected_eng_val=engine, prompt="test", progress=Mock())
        with redirect_stdout(io.StringIO()):
            result = fn(**{**params, **overrides})
        files = [c.args[0].filename for c in self.dl.download_spec.call_args_list]
        return files, result[3]

    def test_02_inline_scales(self):
        for engine in MAIN_ENGINE_IDS:
            if self.engines[engine].is_video:
                continue
            for scale in ("1.5x", "2.0x", "4.0x"):
                with self.subTest(engine=engine, scale=scale):
                    graph = self.engines[engine].build_workflow(
                        dict(prompt="test", auto_upscale=True, upscale_factor=scale))
                    self.assertEqual(graph["92"]["inputs"]["scale_by"], float(scale[:-1]) / 4)

    def test_03_krea2_overrides_keep_text_encoder(self):
        for folder, name in (("unet", "local.gguf"), ("vae", "local.bin")):
            (self.models / folder / name).write_bytes(b"x" * 100_001)
        files, banner = self.generate("krea2", unet_name="local.gguf",
                                      vae_name="local.bin")
        self.assertEqual(files, ["qwen3vl_4b_fp8_scaled.safetensors"])
        self.assertTrue(self.backend.execute_workflow.called, banner)

    def test_03_custom_unet_with_installed_encoders_and_vae(self):
        engine = ENGINE_CATALOG["krea2"]
        specs = [replace(spec, min_bytes=4) for spec in engine["files"]]
        for spec in specs:
            if spec.role != "diffusion":
                spec.resolve_local_path(self.models).write_bytes(b"test")
        (self.models / "unet" / "custom.gguf").write_bytes(b"x" * 100_001)
        with patch.dict(engine, files=specs):
            files, banner = self.generate("krea2", unet_name="custom.gguf")
            self.assertEqual(files, [])
            self.assertTrue(self.backend.execute_workflow.called, banner)
            self.assertEqual(self.generate("krea2")[0], [engine["defaults"]["unet"]])

    def test_03_missing_override_stops_before_download(self):
        files, banner = self.generate("anima", unet_name="missing.gguf")
        self.assertEqual(files, [])
        self.assertIn("missing.gguf", banner)
        self.backend.execute_workflow.assert_not_called()

    def test_03_only_active_loras(self):
        for engine in ("moss", "wan21"):
            with self.subTest(engine=engine):
                args = dict(wan_start_pil=Image.new("RGB", (64, 64)))
                lora = ENGINE_CATALOG[engine]["defaults"]["turbo_lora"]
                self.assertIn(lora, self.generate(engine, **args)[0])
                files, _ = self.generate(engine, **args, preset_mode="High Quality",
                                         cfg=3, steps=25, wan_lightx2v_str=0)
                self.assertNotIn(lora, files)
                self.backend.execute_workflow.assert_called_once()
                if engine == "wan21":
                    self.assertIn("clip_vision_h.safetensors", files)

    def test_08_wan_loaders(self):
        for ext, loader in (("gguf", "UnetLoaderGGUF"), ("safetensors", "UNETLoader")):
            node = self.engines["wan21"].build_workflow(dict(
                start_image=Image.new("RGB", (64, 64)), prompt="test", unet_name="wan." + ext))["9"]
            self.assertEqual(node["class_type"], loader)
            if ext == "safetensors":
                self.assertEqual(node["inputs"]["weight_dtype"], "default")

    def test_09_invalid_input_no_download(self):
        for engine, params in (("anima", dict(prompt="  ", auto_upscale=True)),
                               ("wan21", dict(wan_start_pil=None))):
            with self.subTest(engine=engine):
                files, banner = self.generate(engine, **params)
                self.assertEqual(files, [])
                self.assertIn("gagal", banner)
                self.backend.execute_workflow.assert_not_called()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dl = UniversalDownloader(self.root)
        self.spec = ModelFileSpec("diffusion", "diffusion_models", "test.gguf", "https://example.invalid/test", 4)
        self.dest = self.spec.resolve_local_path(self.root)

    def test_04_incomplete_aria_resume(self):
        self.dest.write_bytes(b"1234")
        Path(str(self.dest) + ".aria2").touch()
        self.assertFalse(check_file_installed(self.spec, self.root)[0])
        self.assertNotIn(self.dest.name, list_local_models("unet", self.root, 1))

        def resume(cmd, **kwargs):
            part = self.dest.parent / cmd[cmd.index("-o") + 1]
            self.assertEqual(part.name, "test.gguf.part")
            self.assertEqual(part.read_bytes(), b"1234")
            Path(str(part) + ".aria2").unlink()
            part.write_bytes(b"123456")
            return subprocess.CompletedProcess(cmd, 0)

        with patch("shutil.which", return_value="aria2c"), patch.object(self.dl, "_run_cmd", resume):
            self.assertEqual(self.dl.download_spec(self.spec).read_bytes(), b"123456")
            self.assertTrue(check_file_installed(self.spec, self.root)[0])

    def test_04_short_response_never_published(self):
        response = MagicMock()
        response.headers = {"Content-Length": "8"}
        response.iter_content.return_value = [b"12345"]
        with patch("shutil.which", return_value=None), patch("requests.get") as get:
            get.return_value.__enter__.return_value = response
            with self.assertRaises(RuntimeError):
                self.dl.download_spec(self.spec)
            self.assertFalse(self.dest.exists())

    @patch("shutil.which", return_value=None)
    def test_04_interrupted_custom_download_preserves_previous_file(self, _which):
        self.dest.write_bytes(b"old")

        def stream():
            yield b"first chunk"
            self.assertEqual(self.dest.read_bytes(), b"old")
            raise ConnectionError("offline")

        with patch("requests.get") as get:
            response = get.return_value.__enter__.return_value
            response.iter_content.return_value = stream()
            with self.assertRaises(ConnectionError):
                self.dl.download_custom_url(self.spec.url + "|test.gguf", "diffusion_models")
            self.assertEqual(self.dest.read_bytes(), b"old")
            response.iter_content.return_value = [b"complete"]
            response.headers = {"Content-Length": "8"}
            published = self.dl.download_custom_url(
                self.spec.url + "|test.gguf", "diffusion_models")[0]
            # Existing file is never overwritten without explicit opt-in.
            self.assertEqual(self.dest.read_bytes(), b"old")
            self.assertEqual(published.name, "test__2.gguf")
            self.assertEqual(published.read_bytes(), b"complete")

    @patch("shutil.which", return_value="aria2c")
    def test_04_hub_fallback_after_failed_aria(self, _which):
        def hub(url, path):
            self.assertFalse(self.dest.exists())
            self.assertEqual(path.suffix, ".part")
            path.write_bytes(b"complete")
            return True

        with patch.object(self.dl, "_run_cmd", return_value=subprocess.CompletedProcess([], 1)), \
                patch.object(self.dl, "_try_hf_hub_fallback", hub):
            self.assertEqual(self.dl.download_spec(self.spec).read_bytes(), b"complete")

    def test_10_pip_failure(self):
        (self.root / "requirements.txt").write_text("torch\n")
        with patch("core.reproducible_setup.guarded_pip_install",
                   side_effect=RuntimeError("Required dependency install failed: gradio==6.34.0")):
            with self.assertRaisesRegex(RuntimeError, "gradio"):
                bootstrap.install_python_requirements(self.root)

    def test_10_comfy_required_vs_optional(self):
        (self.root / "requirements.txt").write_text("torch\nrequired\n#non essential dependencies:\nextra\n")
        captured = {}
        def fake(reqs, **kwargs):
            captured["reqs"] = list(reqs); captured.update(kwargs)
            return {"skipped_optional": [], "preexisting_conflicts": []}
        with patch.object(bootstrap, "BASE_DIR", self.root), \
                patch("core.reproducible_setup.guarded_pip_install", side_effect=fake), \
                patch.object(bootstrap, "run_cmd", return_value=subprocess.CompletedProcess([], 0)):
            bootstrap.install_python_requirements(self.root)
        self.assertNotIn("torch", captured["reqs"])
        self.assertIn("required", captured["reqs"])
        self.assertIn("extra", captured["optional"])
        self.assertTrue(any("constraints-colab" in str(c) for c in captured["constraints"]))
        with patch("core.reproducible_setup.guarded_pip_install",
                   side_effect=RuntimeError("Required dependency install failed: required")):
            with self.assertRaisesRegex(RuntimeError, "required"):
                bootstrap.install_python_requirements(self.root)

    def test_10_comfy_required_vs_optional(self):
        (self.root / "requirements.txt").write_text("torch\nrequired\n#non essential dependencies:\nextra\n")
        failures = {"-r", "extra", "hf_xet>=1.2.0", "-U"}

        def run(cmd, **kwargs):
            self.assertNotIn("torch", cmd)
            return subprocess.CompletedProcess(cmd, int(bool(failures.intersection(cmd))))

        with patch.object(bootstrap, "BASE_DIR", self.root), patch.object(bootstrap, "run_cmd", side_effect=run) as pip:
            bootstrap.install_python_requirements(self.root)
            self.assertIn("-c", pip.call_args.args[0])
            failures.add("required")
            with self.assertRaisesRegex(RuntimeError, "required"):
                bootstrap.install_python_requirements(self.root)
