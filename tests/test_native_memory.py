"""Linux memory guard regressions. No GPU, model download or cgroup writes."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from core import memory_manager as mem
from core.backend import HeadlessComfyManager


GIB = 1024**3
LOW = mem.RamBudget("cgroup v2", .6, 8)
OK = mem.RamBudget("System", 4, 12)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++"), "Linux with g++")
class NativeABI(Fixture):
    def test_native_contract(self):
        lib = mem.load_or_compile_native_mem_lib()
        self.assertIsNotNone(lib)
        self.assertEqual(lib.studio_init_allocator(128, 128, 2), 1)
        self.assertEqual(lib.studio_init_allocator(2**31-1, 0, 0), 0)
        self.assertIn(lib.studio_aggressive_trim(0), (0, 1))
        total, avail = ctypes.c_long(), ctypes.c_long()
        self.assertEqual(lib.studio_read_meminfo_kib(ctypes.byref(total), ctypes.byref(avail)), 0)
        self.assertGreaterEqual(total.value, avail.value)
        self.assertGreater(total.value, 0)
        self.assertNotEqual(lib.studio_read_meminfo_kib(None, None), 0)
        model = self.root / "fixture.gguf"
        model.touch()
        for path in (None, b"", bytes(self.root / "missing"), bytes(self.root), bytes(model)):
            self.assertNotEqual(lib.studio_evict_file_cache(path), 0)
        model.write_bytes(b"unchanged")
        self.assertEqual(lib.studio_evict_file_cache(bytes(model)), 0)
        self.assertEqual(model.read_bytes(), b"unchanged")

    def test_fstat_failure_and_advice_errno_close_the_fd(self):
        model = self.root / "model"
        model.write_bytes(b"fixture")
        for symbol, body, expected in [
            ("fstat", "int __wrap_fstat(int, struct stat*) { return -1; }", -3),
            ("posix_fadvise", "int __wrap_posix_fadvise(int, off_t, off_t, int) { return 22; }", 22),
        ]:
            target = self.root / (symbol + ".so")
            subprocess.run(["g++", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                            "-shared", "-fPIC", str(mem._CPP_SRC_PATH), "-Wl,--wrap=" + symbol,
                            "-x", "c++", "-", "-o", str(target)], check=True, text=True,
                           input='#include <sys/stat.h>\nextern "C" ' + body)
            fn = ctypes.CDLL(str(target)).studio_evict_file_cache
            fn.argtypes = [ctypes.c_char_p]
            before = len(os.listdir("/proc/self/fd"))
            for _ in range(10):
                self.assertEqual(fn(bytes(model)), expected)
            self.assertEqual(len(os.listdir("/proc/self/fd")), before)
            self.assertEqual(model.read_bytes(), b"fixture")


class LocalTrim(Fixture):
    def test_caller_only_and_truthful_trim(self):
        fake_torch = MagicMock()
        lib = Mock()
        with patch.dict(sys.modules, torch=fake_torch), patch.object(mem, "load_or_compile_native_mem_lib", return_value=lib):
            for rc, expected in [(0, mem.TrimStatus.NO_OP), (1, mem.TrimStatus.RELEASED), (-1, mem.TrimStatus.ERROR)]:
                lib.studio_aggressive_trim.return_value = rc
                actual = mem.trim_native_memory()
                self.assertIs(actual, expected)
                self.assertEqual(bool(actual), rc == 1)
            lib.studio_aggressive_trim.side_effect = OSError("trim failed")
            self.assertIs(mem.trim_native_memory(), mem.TrimStatus.ERROR)
            mem.get_gpu_vram_metrics()
            self.assertEqual(fake_torch.mock_calls, [])

    def test_stale_binary_and_compile_failure(self):
        src = self.root / "studio_native_mem.cpp"
        src.touch()
        stale = self.root / "libstudio_mem.so"
        stale.write_bytes(b"stale")
        error = subprocess.CalledProcessError(1, "g++", stderr="bad source")
        with patch.object(mem, "_CPP_SRC_PATH", src), patch.object(subprocess, "run", side_effect=error), \
                patch.object(ctypes, "CDLL") as load, self.assertLogs(mem.log) as logs:
            self.assertIsNone(mem.load_or_compile_native_mem_lib.__wrapped__())
            load.assert_not_called()
        self.assertIn("bad source", str(logs.output))
        self.assertEqual(stale.read_bytes(), b"stale")

    def test_failed_mallopt_logged(self):
        with patch.object(subprocess, "run"), patch.object(ctypes, "CDLL") as load, self.assertLogs(mem.log) as logs:
            load.return_value.studio_init_allocator.return_value = 0
            self.assertIs(mem.load_or_compile_native_mem_lib.__wrapped__(), load.return_value)
        self.assertIn("mallopt", str(logs.output))

    def test_libc_fallback_and_unavailable(self):
        with patch.object(mem, "load_or_compile_native_mem_lib", return_value=None), patch.object(ctypes, "CDLL") as load:
            load.return_value.malloc_trim.side_effect = [0, 1]
            self.assertIs(mem.trim_native_memory(), mem.TrimStatus.NO_OP)
            self.assertIs(mem.trim_native_memory(), mem.TrimStatus.RELEASED)
            load.side_effect = OSError("missing")
            self.assertIs(mem.trim_native_memory(), mem.TrimStatus.UNAVAILABLE)


class Limits(Fixture):
    def setUp(self):
        super().setUp()
        self.proc = self.root / "proc"
        (self.proc / "self").mkdir(parents=True)
        self.mount = self.root / "test mount"
        self.mount.mkdir()
        self.host = self.enterContext(patch.object(mem, "get_system_ram_metrics", return_value=(2, 10, 12)))

    def mount_group(self, membership, root="/", v1=False):
        self.v1 = v1
        controller = "4:cpu,memory:" if v1 else "0::"
        fs = "cgroup cgroup rw,cpu,memory" if v1 else "cgroup2 cgroup rw"
        mount = str(self.mount).replace(" ", r"\040")
        (self.proc / "self/cgroup").write_text(controller + membership)
        (self.proc / "self/mountinfo").write_text(f"5 1 0:15 {root} {mount} ro - {fs}\n")

    def limit(self, relative, maximum, current, stat=""):
        group = self.mount / relative
        group.mkdir(parents=True, exist_ok=True)
        (group / ("memory.limit_in_bytes" if self.v1 else "memory.max")).write_text(str(maximum))
        (group / ("memory.usage_in_bytes" if self.v1 else "memory.current")).write_text(str(current))
        (group / "memory.stat").write_text(stat)

    def test_nested_v2_and_host_pressure(self):
        self.mount_group("/tenant/jobs/render", root="/tenant")
        self.limit("", "max", GIB)
        self.limit("jobs", 8*GIB, 8*GIB, f"inactive_file {GIB}\nfile_dirty {GIB//4}\nfile_writeback {GIB//4}")
        self.limit("jobs/render", 4*GIB, GIB)
        self.assertEqual(mem.ram_budget(self.proc), mem.RamBudget("cgroup v2", .5, 8))
        self.host.return_value = (11.75, .25, 12)
        self.assertEqual(mem.ram_budget(self.proc), mem.RamBudget("System", .25, 12))

    def test_nested_v1_and_unlimited(self):
        self.mount_group("/child", v1=True)
        self.limit("child", 9223372036854771712, GIB)
        self.limit("", 6*GIB, 5*GIB, f"total_inactive_file {GIB}\ninactive_file 0")
        self.assertEqual(mem.ram_budget(self.proc), mem.RamBudget("cgroup v1", 2, 6))
        self.limit("", -1, GIB)
        self.assertEqual(mem.ram_budget(self.proc).source, "System")

    def test_namespaced_child_requires_matching_membership(self):
        self.mount_group("/job", root="/hidden/container")
        self.limit("job", 3*GIB, 2*GIB)
        self.assertEqual(mem.ram_budget(self.proc).source, "System")
        (self.mount / "job/cgroup.procs").write_text(str(os.getpid()))
        self.assertEqual(mem.ram_budget(self.proc), mem.RamBudget("cgroup v2", 1, 3))

    def test_missing_invalid_and_namespace(self):
        self.assertEqual(mem.ram_budget(self.proc).source, "System")
        self.mount_group("/", root="/hidden/container")
        self.limit("", 3*GIB, 4*GIB, "inactive_file invalid")
        self.assertEqual(mem.ram_budget(self.proc).available, 0)
        self.limit("", "max", 123)
        self.assertEqual(mem.ram_budget(self.proc).source, "System")
        self.host.return_value = (None, None, None)
        self.limit("", "invalid", -1)
        self.assertIsNone(mem.ram_budget(self.proc))
        self.limit("", 8*GIB, "x"*1024)
        self.assertIsNone(mem.ram_budget(self.proc))

    def test_watchdog_bounded_recheck(self):
        mm = mem.WanGPMemoryManager()
        for after, phrase in [(LOW, "still low"), (OK, "recovered"), (None, "unverified")]:
            with patch.object(mem, "ram_budget", side_effect=[LOW, after]) as read, \
                    patch.object(mem, "trim_native_memory", return_value=mem.TrimStatus.NO_OP) as trim:
                recovered, message = mm.check_preflight_ram()
                self.assertEqual(recovered, after == OK)
                self.assertIn(phrase, message)
                self.assertIn("no release", message)
                self.assertEqual(read.call_count, 2)
                trim.assert_called_once()

    def test_watchdog_failure_and_cancellation(self):
        mm = mem.WanGPMemoryManager()
        with patch.object(mem, "ram_budget", return_value=LOW):
            recovered, message = mm.check_preflight_ram(Mock(side_effect=OSError("offline")))
            self.assertFalse(recovered)
            self.assertIn("cleanup failed", message)
            self.assertIn("still low", message)
            with self.assertRaises(InterruptedError):
                mm.check_preflight_ram(Mock(side_effect=InterruptedError()))


class BackendTests(Fixture):
    def setUp(self):
        super().setUp()
        self.b = HeadlessComfyManager(self.root)
        self.http = self.enterContext(patch("urllib.request.urlopen"))
        self.http.return_value.__enter__.return_value.status = 200
        self.trim = self.enterContext(patch("core.backend.trim_native_memory", return_value=mem.TrimStatus.NO_OP))
        self.sample = self.enterContext(patch.object(self.b, "_gpu_sample", return_value=(7, 1, 8, "GPU")))

    def test_accepted_then_observed(self):
        self.sample.side_effect = [(7, 1, 8, "GPU"), (7, 1, 8, "GPU"), (6, 2, 8, "GPU")]
        text = self.b.free_memory()
        self.assertIn("accepted", text)
        self.assertIn("unconfirmed", text)
        self.assertIn("+1024.0 MiB", text)
        self.assertIn("no release", text)
        self.http.assert_called_once()
        self.assertTrue(json.loads(self.http.call_args.args[0].data)["unload_models"])

    def test_unobserved_timeout_failure_and_warm_cache(self):
        self.b.free_memory(False)
        self.http.assert_not_called()
        self.assertIn("unconfirmed", self.b.free_memory())
        self.assertEqual(self.sample.call_count, 4)
        self.http.side_effect = OSError("offline")
        self.trim.return_value = mem.TrimStatus.UNAVAILABLE
        text = self.b.free_memory()
        self.assertIn("failed", text)
        self.assertIn("unavailable", text)
        self.assertNotIn("accepted", text)

    def test_cancel_during_verification(self):
        token = threading.Event()
        self.http.return_value.__exit__.side_effect = lambda *_: token.set()
        with self.assertRaises(InterruptedError):
            self.b.free_memory(cancelled=token)
        self.trim.assert_not_called()
        self.sample.assert_called_once()

    def test_telemetry_uses_backend_only(self):
        gpu = dict(type="cuda", name="GPU", vram_total=8*GIB, vram_free=3*GIB)
        with patch.object(self.b, "_device_stats", return_value=[gpu]), patch.dict(sys.modules, torch=None):
            self.assertEqual(self.b.get_telemetry_snapshot()["vram_used_gb"], 5)
        with patch.object(self.b, "_device_stats", return_value=[dict(gpu, type="cpu")]):
            self.assertIsNone(self.b.get_telemetry_snapshot()["vram_used_gb"])
        with patch.object(mem, "load_or_compile_native_mem_lib", return_value=None), patch.object(mem, "_read", return_value=""):
            self.assertIsNone(self.b.get_telemetry_snapshot()["ram_total_gb"])

    def test_missing_metrics_render_as_unavailable(self):
        from ui.fooocus_app import render_telemetry_bar_html

        with patch("core.backend.ram_budget", side_effect=[None, LOW]), \
                patch.object(self.b, "_device_stats", side_effect=OSError("offline")):
            html = render_telemetry_bar_html(self.b, "anima")
            self.assertIn("VRAM <b>N/A", html)
            self.assertIn("RAM <b>N/A", html)
            self.assertIn("cgroup v2 RAM", render_telemetry_bar_html(self.b, "anima"))

    def test_restart_does_not_imply_ram_recovery(self):
        self.b.is_ready = Mock(return_value=True)
        self.b._launched_cli_flags = self.b.memory_manager.get_comfy_launch_flags("wan21")
        with patch.object(mem, "ram_budget", return_value=LOW), patch.object(self.b, "restart") as restart:
            recovered, message = self.b.prepare_for_engine("anima")
        restart.assert_called_once()
        self.assertFalse(recovered)
        self.assertIn("still low", message)
        self.http.assert_not_called()


class AdviceTests(Fixture):
    def test_only_previous_exclusive_weights_after_exit_under_pressure(self):
        old, unused, shared = mem.ENGINE_CATALOG["anima"]["files"]
        new = mem.ENGINE_CATALOG["moss"]["files"][0]
        paths = [spec.resolve_local_path(self.root) for spec in (old, unused, shared, new)]
        for path in paths:
            path.parent.mkdir(exist_ok=True)
            with path.open("wb") as fh:
                fh.write(b"fixture")
                fh.seek(50_000_000)
                fh.write(b"end")
        kwargs = dict(previous="anima", incoming="moss", previous_weights={old.filename, shared.filename},
                      incoming_weights={new.filename})
        with patch.object(mem, "ram_budget", return_value=OK) as ram, \
                patch.object(mem, "evict_file_page_cache", return_value=True) as advise:
            self.assertEqual(mem.evict_models_page_cache(self.root, **kwargs), 0)
            ram.return_value = LOW
            self.assertEqual(mem.evict_models_page_cache(self.root), 0)
            self.assertEqual(mem.evict_models_page_cache(self.root, **dict(kwargs, incoming="anima")), 0)
            self.assertEqual(mem.evict_models_page_cache(self.root, **dict(kwargs, incoming_weights={old.filename})), 0)
            advise.assert_not_called()
            self.assertEqual(mem.evict_models_page_cache(self.root, **kwargs), 1)
            advise.assert_called_once_with(paths[0])
            alternate = old.candidate_paths(self.root)[1]
            alternate.parent.mkdir()
            alternate.touch()
            self.assertEqual(mem.evict_models_page_cache(self.root, **kwargs), 0)
            alternate.unlink()
            link = self.root / "alias"
            os.link(paths[0], link)
            self.assertEqual(mem.evict_models_page_cache(self.root, **kwargs), 0)
            link.unlink()
            advise.assert_called_once()
            for path in paths:
                with path.open("rb") as fh:
                    self.assertEqual(fh.read(7), b"fixture")
                    fh.seek(-3, 2)
                    self.assertEqual(fh.read(), b"end")
            paths[0].unlink()
            self.assertEqual(mem.evict_models_page_cache(self.root, **kwargs), 0)

    def test_no_advice_until_managed_process_exits(self):
        for exited in (False, True):
            b = HeadlessComfyManager(self.root)
            b.active_engine_id = b.memory_manager.active_engine_id = "anima"
            b._launched_cli_flags = b.memory_manager.get_comfy_launch_flags("anima")
            b.is_ready = Mock(return_value=True)
            b.process = Mock()
            b.process.poll.return_value = 0 if exited else None
            b.restart = Mock()
            b.free_memory = Mock(return_value="accepted")
            old = mem.ENGINE_CATALOG["anima"]["files"][0].filename
            new = mem.ENGINE_CATALOG["moss"]["files"][0].filename
            b._last_weights = mem.workflow_weights({"1": {"inputs": {"unet_name": old}}})
            workflow = {"1": {"inputs": {"unet_name": new, "clip": ["2", 0]}}}
            with patch("core.backend.evict_models_page_cache", return_value=0) as advice:
                b.prepare_for_engine("moss", workflow=workflow)
                self.assertEqual(advice.call_count, int(exited))
                if exited:
                    self.assertEqual(advice.call_args.kwargs["previous_weights"], {old})
                    self.assertEqual(advice.call_args.kwargs["incoming_weights"], {new})
