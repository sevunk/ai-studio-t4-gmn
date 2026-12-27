"""Regresi Phase 1 tanpa GPU, jaringan, atau bobot model."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import imageio.v3 as iio
from PIL import Image

import bootstrap
from core.gallery import GalleryManager
from engines.wan21_engine import Wan21Engine


class DataSafetyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "blue").save(buf, "PNG")
        self.frames = [buf.getvalue()] * 17

    def test_incomplete_comfy_keeps_models(self):
        model = self.root / "models" / "existing.gguf"
        model.parent.mkdir()
        model.write_bytes(b"keep")
        with patch.object(bootstrap, "run_cmd") as run, patch("shutil.rmtree") as remove:
            with self.assertRaises(RuntimeError):
                bootstrap.setup_comfyui_core(self.root)
            remove.assert_not_called()
            run.assert_not_called()
        self.assertEqual(model.read_bytes(), b"keep")

    def test_launcher_protects_cwd_and_incomplete_checkout(self):
        notebook = bootstrap.REPO_ROOT / "notebooks/AI_Studio_Colab_Launcher.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        source = "".join(next(c["source"] for c in cells if c.get("id") == "cell_1_setup"))
        source = source.replace('"/content"', '"missing_content"')
        target = self.root / "ai-studio-t4"
        marker = self.root / "keep.txt"
        marker.touch()
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.root)
        with patch("shutil.rmtree") as remove, patch("subprocess.run", side_effect=OSError) as run:
            with self.assertRaises(OSError):
                exec(source, {})
            self.assertEqual(Path(run.call_args.args[0][-1]), target)
            self.assertTrue(marker.is_file())
            target.mkdir()
            marker.rename(target / marker.name)
            with self.assertRaises(RuntimeError):
                exec(source, {})
            self.assertEqual(run.call_count, 1)
            remove.assert_not_called()
            self.assertTrue((target / marker.name).is_file())

    def test_delete_video_and_export_only_active_items(self):
        gallery = GalleryManager(self.root / "gallery")
        video, thumb, _ = Wan21Engine.encode_frames_to_mp4(self.frames, 16, gallery.gallery_dir)
        saved, jpg, meta = gallery.save_video_item(video, thumb, "wan21", 42, {})
        self.assertEqual(set(gallery.gallery_dir.iterdir()), {saved, jpg, meta})
        orphan = gallery.gallery_dir / "old.mp4"
        orphan.touch()
        with patch("core.gallery.BASE_DIR", self.root):
            with ZipFile(gallery.export_all_to_zip()) as archive:
                self.assertCountEqual(archive.namelist(), [saved.name, jpg.name, meta.name])
            self.assertTrue(gallery.delete_item(str(saved)))
            self.assertIsNone(gallery.export_all_to_zip())
            self.assertCountEqual(list(gallery.gallery_dir.iterdir()), [orphan, gallery.gallery_dir / "exports"])
            image, record = gallery.save_image_item(self.frames[0], "anima", 42, {})
            with ZipFile(gallery.export_all_to_zip()) as archive:
                self.assertCountEqual(archive.namelist(), [image.name, record.name])

    @patch("shutil.which", return_value="ffmpeg")
    def test_failed_interpolation_keeps_readable_native_video(self, _which):
        real_run = subprocess.run
        for content, status in [(b"", 1), (b"", 0), (b"broken", 1), (b"broken", 0)]:
            attempts = []

            def simulate(cmd, **kwargs):
                if "-vf" not in cmd:
                    return real_run(cmd, **kwargs)
                attempts.append(cmd[cmd.index("-vf") + 1])
                Path(cmd[-1]).write_bytes(content)
                if status and kwargs.get("check"):
                    raise subprocess.CalledProcessError(status, cmd)
                return subprocess.CompletedProcess(cmd, status)

            with self.subTest(content=content, status=status), patch("subprocess.run", side_effect=simulate):
                video, _, _ = Wan21Engine.encode_frames_to_mp4(self.frames, 32, self.root)
                self.assertEqual(len(attempts), 2)
                self.assertIn("mi_mode=blend", attempts[1])
                self.assertEqual(iio.immeta(video, plugin="FFMPEG")["fps"], 16)
                self.assertEqual(iio.imread(video, index=16, plugin="FFMPEG").shape, (64, 64, 3))
