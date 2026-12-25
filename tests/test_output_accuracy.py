"""Uji MP4 Wan dengan frame sintetis dan FFmpeg/ffprobe lokal."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from engines.wan21_engine import Wan21Engine


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Memerlukan ffmpeg dan ffprobe")
class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check_video(self, count, fps, actual_fps):
        frames = []
        for i in range(count):
            color = "red" if i == 0 else "blue" if i == count - 1 else "green"
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), color).save(buf, "PNG")
            frames.append(buf.getvalue())
        path, _, duration = Wan21Engine.encode_frames_to_mp4(frames, fps, self.root)
        stream = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames,avg_frame_rate,duration", "-of", "json", str(path)
        ]))["streams"][0]
        self.assertEqual(stream["avg_frame_rate"], f"{actual_fps}/1")
        self.assertEqual(int(stream["nb_read_frames"]), (count * actual_fps + 8) // 16)
        self.assertAlmostEqual(float(stream["duration"]), duration, delta=1e-6)
        self.assertLessEqual(abs(duration - count / 16), 1 / actual_fps)
        rgb = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=1:1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ])
        self.assertGreater(rgb[0], 235)
        self.assertGreater(rgb[-1], 235)
        self.assertFalse(list(self.root.glob("_raw_*.mp4")))

    def test_15_duration_and_endpoints(self):
        for count in (17, 49, 81):
            for fps in (16, 24, 32):
                with self.subTest(count=count, fps=fps):
                    self.check_video(count, fps, fps)

    def test_15_fallback_blend_and_native(self):
        run = subprocess.run

        def fail_mci(cmd, **kwargs):
            if "-vf" in cmd and "mi_mode=mci" in cmd[cmd.index("-vf") + 1]:
                raise subprocess.CalledProcessError(1, cmd)
            return run(cmd, **kwargs)

        with patch("subprocess.run", side_effect=fail_mci):
            self.check_video(17, 24, 24)
        with patch("shutil.which", return_value=None):
            self.check_video(17, 32, 16)

    def test_15_readable_but_short_interpolation_falls_back(self):
        run = subprocess.run

        def truncate(cmd, **kwargs):
            if "-frames:v" in cmd:
                cmd = list(cmd)
                cmd[cmd.index("-frames:v") + 1] = "8"
            return run(cmd, **kwargs)

        with patch("subprocess.run", side_effect=truncate):
            self.check_video(17, 32, 16)
