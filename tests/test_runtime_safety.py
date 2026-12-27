"""Tes lokal Phase 3.1. Seluruh transfer dan ukuran volume disimulasikan."""
import errno
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader, _source_identity


class StartupTests(unittest.TestCase):
    def test_cancel_before_and_during_startup(self):
        for before in (True, False):
            with self.subTest(before=before), patch("websocket.WebSocket") as ws, patch("urllib.request.urlopen") as http:
                b = HeadlessComfyManager()
                token = threading.Event()
                if before:
                    token.set()
                b.is_ready = Mock(return_value=False)
                b.start = Mock(side_effect=lambda **kwargs: token.set())
                b.prepare_for_engine = Mock()
                with self.assertRaises(InterruptedError):
                    b.execute_workflow("wan21", {}, cancelled=token)
                self.assertEqual(b.start.call_count, int(not before))
                b.prepare_for_engine.assert_not_called()
                ws.assert_not_called()
                http.assert_not_called()


    def test_cancel_before_profile_restart(self):
        backend = HeadlessComfyManager()
        token = threading.Event()
        backend._launched_cli_flags = backend.memory_manager.get_comfy_launch_flags("anima")
        backend.restart = Mock()
        backend.is_ready = Mock(side_effect=[True, True])
        backend.memory_manager.enforce_engine_transition = Mock(side_effect=lambda **kw: (token.set(), ""))
        with self.assertRaises(InterruptedError):
            backend.execute_workflow("wan21", {}, cancelled=token)
        backend.restart.assert_not_called()


class DiskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dl = UniversalDownloader(self.root)
        self.dest = self.root / "unet" / "model.gguf"
        self.part = Path(str(self.dest) + ".part")
        self.marker = Path(str(self.part) + ".aria2")
        self.dest.write_bytes(b"original")
        self.part.write_bytes(b"partial")
        self.marker.write_bytes(b"resume")
        self.enterContext(patch("shutil.which", return_value="aria2c"))
        self.dl._run_cmd = Mock(return_value=SimpleNamespace(returncode=1))
        self.space = self.enterContext(patch("shutil.disk_usage", return_value=SimpleNamespace(free=2**30)))
        self.get = self.enterContext(patch("requests.get"))
        self.response = self.get.return_value.__enter__.return_value
        self.response.headers = {"Content-Length": "8"}
        self.response.status_code = 200
        self.response.iter_content.return_value = [b"complete"]

    def download(self, url="https://example.invalid/model.gguf"):
        # The seeded partial belongs to this source (sidecar-bound), so it
        # may resume; the existing final file is never overwritten and a
        # successful download publishes as model__2.gguf.
        if self.part.exists():
            self.dl._write_sidecar(self.part, _source_identity(url))
        return self.dl.download_custom_url(url, "unet")[0]

    def intact(self):
        self.assertEqual(self.dest.read_bytes(), b"original")
        self.assertEqual(self.part.read_bytes(), b"partial")
        self.assertEqual(self.marker.read_bytes(), b"resume")

    def test_stream_no_space_then_resume(self):
        self.space.return_value.free = 7
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download()
        self.response.iter_content.assert_not_called()
        self.intact()

        def resume(cmd, **kwargs):
            self.assertIn("-c", cmd)
            self.intact()
            self.part.write_bytes(b"complete")
            self.marker.unlink()
            return SimpleNamespace(returncode=0)

        self.space.return_value.free = 2**30
        self.dl._run_cmd.side_effect = resume
        published = self.download()
        self.assertEqual(published.name, "model__2.gguf")
        self.assertEqual(published.read_bytes(), b"complete")
        self.assertEqual(self.dest.read_bytes(), b"original")
        self.get.assert_not_called()

    def test_stream_aborted_then_success_preserves_partial(self):
        self.response.iter_content.side_effect = ConnectionError("offline")
        with self.assertRaises(ConnectionError):
            self.download()
        self.intact()
        self.response.iter_content.side_effect = None
        self.assertEqual(self.download().read_bytes(), b"complete")
        self.assertEqual(self.part.read_bytes(), b"partial")
        self.assertEqual(self.marker.read_bytes(), b"resume")

    def test_unknown_size_not_assumed_safe(self):
        self.response.headers = {}
        self.space.return_value.free = 1024
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download()
        self.response.iter_content.assert_not_called()
        self.intact()

    def hub(self, size):
        self.enterContext(patch("huggingface_hub.constants.HF_HUB_CACHE", str(self.root / "cache")))
        self.enterContext(patch("huggingface_hub.get_hf_file_metadata",
                                return_value=SimpleNamespace(size=size, commit_hash="a"*40)))
        self.enterContext(patch("huggingface_hub.try_to_load_from_cache", return_value=None))
        return self.enterContext(patch("huggingface_hub.hf_hub_download"))

    url = "https://huggingface.co/org/model/resolve/main/model.gguf"

    def test_hub_same_volume_needs_cache_and_candidate(self):
        hub = self.hub(2**30)
        self.space.return_value.free = 1536 * 2**20
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download(self.url)
        hub.assert_not_called()
        self.get.assert_not_called()
        self.intact()

    def test_hub_cache_space_on_separate_volume(self):
        hub = self.hub(2**30)
        cache = self.root / "cache"
        cache.mkdir()
        real_stat = Path.stat
        def stat(path, **kw):
            info = real_stat(path, **kw)
            if path == cache:
                return SimpleNamespace(st_dev=info.st_dev + 1, st_mode=info.st_mode)
            return info
        self.space.side_effect = lambda path: SimpleNamespace(free=1024 if Path(path) == cache else 3 * 2**30)
        with patch.object(Path, "stat", stat), self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download(self.url)
        hub.assert_not_called()
        self.intact()

    def test_hub_enospc_no_second_transfer(self):
        hub = self.hub(8)
        hub.side_effect = OSError(errno.ENOSPC, "disk full")
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download(self.url)
        self.get.assert_not_called()
        self.intact()

    def test_hub_cached_copy_needs_only_one_candidate(self):
        hub = self.hub(8)
        blob = self.root / "blob"
        blob.write_bytes(b"complete")
        with patch("huggingface_hub.try_to_load_from_cache", return_value=str(blob)):
            self.assertEqual(self.download(self.url).read_bytes(), b"complete")
        hub.assert_not_called()
        self.get.assert_not_called()
        self.assertEqual(blob.read_bytes(), b"complete")
        self.assertEqual(self.part.read_bytes(), b"partial")

    def test_hub_space_changes_before_copy(self):
        hub = self.hub(8)
        def fetch(**kw):
            blob = self.root / "blob"
            blob.write_bytes(b"complete")
            self.space.return_value.free = 7
            return str(blob)
        hub.side_effect = fetch
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download(self.url)
        hub.assert_called_once()
        self.get.assert_not_called()
        self.intact()

    def test_hub_unknown_size_stream_checks_each_chunk(self):
        hub = self.hub(None)
        self.response.headers = {}
        def chunks(**kw):
            yield b"first"
            self.space.return_value.free = 1
            yield b"next"
        self.response.iter_content.side_effect = chunks
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download(self.url)
        hub.assert_not_called()
        self.intact()

    def test_hub_error_stream_rechecks_space(self):
        hub = self.hub(8)
        def fetch(**kw):
            self.space.return_value.free = 1
            raise ConnectionError("offline")
        hub.side_effect = fetch
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download(self.url)
        self.response.iter_content.assert_not_called()
        self.intact()

    def test_stream_declared_size_exceeds_free_space(self):
        self.response.headers = {"Content-Length": str(2**30)}
        with self.assertRaisesRegex(RuntimeError, "butuh.*tersedia"):
            self.download()
        self.response.iter_content.assert_not_called()
        self.intact()
