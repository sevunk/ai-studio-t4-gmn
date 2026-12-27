# -*- coding: utf-8 -*-
"""
Headless ComfyUI Daemon Manager & Smart WebSocket Client (`core/backend.py`)
Mengintegrasikan:
- WanGP-style Memory Manager + Native C++ RAM & VFS Page-Cache Controller (`WanGPMemoryManager`, `trim_native_memory()`, Pre-Flight RAM Watchdog)
- Async ComfyUI unload requests and local CPU heap trim on transitions
- In-Memory Node & Sampler Cache (`self._node_cache`, `self._samplers_cache`) agar klik Generate memiliki 0.0 detik overhead HTTP pre-flight
- Smart Phase-Aware WebSocket Client: membedakan fase `is_cold_loading` (baca bobot awal) vs fase `is_sampling` (Steps 1/N..N/N)
  sehingga tidak pernah menampilkan label 'Cold-load' palsu di tengah step maupun mengganggu ComfyUI dengan polling `/history` setiap 4 detik.
- Auto-Heal Daemon: otomatis mendeteksi jika proses ComfyUI mati dan menyalakannya kembali dengan `self.start()`.
"""

import copy
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import suppress
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.catalog import BASE_DIR, COMFY_DIR
from core import moss_vae, perf
from core.memory_manager import (
    WanGPMemoryManager,
    get_gpu_vram_metrics,
    ram_budget,
    evict_models_page_cache,
    workflow_weights,
    trim_native_memory,
)


class HeadlessComfyManager:
    """Mengelola siklus hidup server Headless ComfyUI, memori WanGP + C++, dan eksekusi workflow."""

    def __init__(
        self,
        comfy_dir: Path = COMFY_DIR,
        host: str = "127.0.0.1",
        port: int = 8188,
        memory_manager: Optional[WanGPMemoryManager] = None,
    ) -> None:
        self.comfy_dir = comfy_dir
        self.host = host
        self.port = port
        self.http_url = f"http://{host}:{port}"
        self.ws_url = f"ws://{host}:{port}/ws"
        self.log_file = BASE_DIR / "comfyui_headless.log"
        self.pid_file = BASE_DIR / "comfyui_headless.pid"
        self.process: Optional[subprocess.Popen] = None
        self.memory_manager = memory_manager or WanGPMemoryManager()
        self.active_engine_id: Optional[str] = None
        self._launched_cli_flags: List[str] = []
        self._last_weights = set()
        self._active_prompt_id: Optional[str] = None
        self._lock = threading.Lock()
        # Cache in-memory untuk menghindari request HTTP berulang ke /object_info pada setiap klik Generate
        self._node_cache: Dict[str, bool] = {}
        self._samplers_cache: Optional[Tuple[List[str], List[str]]] = None
        self._attention_schema_cache: Optional[Dict[str, Any]] = None
        self._qwen_cache_schema_cache: Optional[Dict[str, Any]] = None
        self._moss_vae_schema_cache: Optional[Dict[str, Any]] = None
        self._moss_vae_install_error: Optional[str] = None
        self._environment_cache: Optional[Dict[str, Any]] = None

    def is_ready(self) -> bool:
        """Memeriksa apakah endpoint `/system_stats` ComfyUI merespons HTTP 200."""
        try:
            req = urllib.request.Request(f"{self.http_url}/system_stats", method="GET")
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stop(self) -> None:
        """Menghentikan proses ComfyUI Headless dengan bersih."""
        with self._lock:
            self._node_cache.clear()
            self._samplers_cache = None
            self._attention_schema_cache = None
            self._qwen_cache_schema_cache = None
            self._moss_vae_schema_cache = None
            if self.process is not None and self.process.poll() is None:
                try:
                    self.process.terminate()
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                except Exception:
                    pass
                self.process = None
            self._launched_cli_flags = []
            self._last_weights = set()
            self.active_engine_id = self.memory_manager.active_engine_id = None

            if self.pid_file.exists():
                try:
                    old_pid = int(self.pid_file.read_text(encoding="utf-8").strip())
                    os.kill(old_pid, signal.SIGTERM)
                    time.sleep(1.0)
                except Exception:
                    pass
                try:
                    self.pid_file.unlink(missing_ok=True)
                except Exception:
                    pass

            trim_native_memory()

    def start(self, engine_id: Optional[str] = None, timeout_sec: int = 240, force_restart: bool = False,
              moss_vae_loader: Optional[str] = None) -> None:
        """Menyalakan daemon Headless ComfyUI dengan flag profil memori WanGP."""
        if force_restart:
            self.stop()

        with self._lock:
            if self.is_ready():
                return

            self._node_cache.clear()
            self._samplers_cache = None
            self._attention_schema_cache = None
            self._qwen_cache_schema_cache = None
            self._moss_vae_schema_cache = None
            self.active_engine_id = self.memory_manager.active_engine_id = None
            if not (self.comfy_dir / "main.py").exists():
                raise RuntimeError(
                    f"ComfyUI belum ditemukan di {self.comfy_dir}. Jalankan bootstrap.py terlebih dahulu."
                )

            if engine_id:
                self.memory_manager.active_profile_id = self.memory_manager.profile_for_engine(engine_id)
            if engine_id == "moss" and moss_vae_loader == moss_vae.EXPLICIT_FP32:
                # Studio-owned node only; failure here must not block
                # the legacy path, capability validation decides later.
                try:
                    moss_vae.install_studio_node(self.comfy_dir)
                    self._moss_vae_install_error = None
                except (OSError, RuntimeError) as exc:
                    # Fail closed: even if a stale node remains on
                    # disk, this job must use the legacy loader.
                    self._moss_vae_install_error = str(exc)
                    print(f"[MOSS-VAE] Studio node install failed: {exc}", flush=True)
            cli_flags = self.memory_manager.get_comfy_launch_flags(
                engine_id=engine_id, moss_vae_loader=moss_vae_loader)
            cmd = [
                sys.executable,
                "main.py",
                "--listen",
                self.host,
                "--port",
                str(self.port),
                *cli_flags,
                "--disable-auto-launch",
            ]
            print(f"[COMFYUI] Menyalakan Headless Daemon: {' '.join(cmd)}", flush=True)
            with open(self.log_file, "a", encoding="utf-8", errors="replace") as log_fh:
                print(f"[Studio] Launch: {' '.join(cmd)}", file=log_fh, flush=True)
                self.process = subprocess.Popen(
                    cmd,
                    cwd=str(self.comfy_dir),
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            self._launched_cli_flags = list(cli_flags)
            try:
                self.pid_file.write_text(str(self.process.pid), encoding="utf-8")
            except Exception:
                pass

            t0 = time.time()
            while time.time() - t0 < timeout_sec:
                if self.is_ready():
                    print(
                        f"[COMFYUI] Headless Backend siap di {self.http_url} ({time.time() - t0:.1f}s)!",
                        flush=True,
                    )
                    return
                if self.process.poll() is not None:
                    tail = self.get_recent_logs(50)
                    raise RuntimeError(f"Daemon ComfyUI berhenti mendadak saat startup:\n{tail}")
                time.sleep(1.0)

            raise TimeoutError(
                f"ComfyUI melewati batas waktu startup {timeout_sec}s. Log:\n{self.get_recent_logs(50)}"
            )

    def restart(self, engine_id: Optional[str] = None, cancelled: Optional[threading.Event] = None,
                moss_vae_loader: Optional[str] = None) -> str:
        """Restart the managed daemon without claiming a particular memory change."""
        self.stop()
        self.active_engine_id = None
        self.memory_manager.active_engine_id = None
        if cancelled is not None and cancelled.is_set():
            raise InterruptedError("Generate dibatalkan.")
        self.start(engine_id=engine_id, force_restart=False,
                   moss_vae_loader=moss_vae_loader)
        return "ComfyUI restarted."

    def get_recent_logs(self, lines: int = 40) -> str:
        """Membaca N baris terakhir dari file log daemon ComfyUI."""
        if not self.log_file.exists():
            return "File log ComfyUI belum tersedia."
        try:
            all_lines = self.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(all_lines[-lines:])
        except Exception as exc:
            return f"Gagal membaca log: {exc}"

    def interrupt(self) -> str:
        """Mengirim sinyal `POST /interrupt` ke ComfyUI untuk membatalkan generasi aktif."""
        prompt_id = self._active_prompt_id
        if not prompt_id:
            return "Pembatalan dicatat. Tidak ada prompt aktif untuk diinterupsi."
        try:
            req = urllib.request.Request(
                f"{self.http_url}/interrupt",
                data=json.dumps({"prompt_id": prompt_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as _:
                pass
            return "Sinyal pembatalan (Interrupt) berhasil dikirim ke ComfyUI."
        except Exception as exc:
            return f"Gagal mengirim sinyal interrupt: {exc}"

    def _device_stats(self, timeout=0.5):
        with urllib.request.urlopen(f"{self.http_url}/system_stats", timeout=timeout) as resp:
            return json.load(resp).get("devices", [])

    def _gpu_sample(self):
        """An observation, not an acknowledgement of /free completion."""
        try:
            return get_gpu_vram_metrics(self._device_stats())
        except (OSError, HTTPException, ValueError, TypeError, AttributeError):
            return None, None, None, "Unavailable"

    def free_memory(self, unload_models: bool = True, cancelled: Optional[threading.Event] = None) -> str:
        """Request asynchronous unload and briefly observe backend GPU headroom."""
        token = cancelled or threading.Event()
        if token.is_set():
            raise InterruptedError("Generate dibatalkan.")
        # ComfyUI only sets truthy flags and defaults unload_models to free_memory.
        note = "ComfyUI unload skipped (keep models warm)"
        if unload_models:
            _, before, total, name = self._gpu_sample()
            if token.is_set():
                raise InterruptedError("Generate dibatalkan.")
            try:
                req = urllib.request.Request(
                    f"{self.http_url}/free",
                    data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.0) as response:
                    if response.status != 200:
                        raise OSError(f"HTTP {response.status}")
                self.active_engine_id = self.memory_manager.active_engine_id = None
                note = "ComfyUI /free accepted. Memory release unconfirmed"
                if before is not None:
                    for delay in (0.05, 0.1, 0.2):
                        if token.wait(delay):
                            raise InterruptedError("Generate dibatalkan.")
                        _, after, capacity, device = self._gpu_sample()
                        if (capacity, device) != (total, name) or after is None:
                            break
                        if after > before:
                            note += f" (observed GPU headroom +{(after - before) * 1024:.1f} MiB)"
                            break
            except InterruptedError:
                raise
            except (OSError, HTTPException) as exc:
                note = f"ComfyUI /free failed: {exc}"
        if token.is_set():
            raise InterruptedError("Generate dibatalkan.")
        report = f"{note}. Studio local CPU trim ({trim_native_memory().value})."
        print(report, flush=True)
        return report

    def prepare_for_engine(
        self, requested_engine_id: str, cancelled: Optional[threading.Event] = None,
        workflow: Optional[Dict[str, Any]] = None,
        moss_vae_loader: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Apply the engine guard and reconcile the daemon's full managed flag list.

        ``moss_vae_loader`` is the already-validated P3B policy for this
        job: ``explicit_fp32`` only after live capability validation,
        otherwise legacy. It is never read from the environment here,
        so the FP32 guard is released only on validated capability.
        """
        previous, process, weights = self.active_engine_id, self.process, self._last_weights
        recovered, msg = self.memory_manager.enforce_engine_transition(
            requested_engine_id=requested_engine_id,
            free_comfy_cb=lambda unload: self.free_memory(unload_models=unload, cancelled=cancelled),
        )
        desired_flags = self.memory_manager.get_comfy_launch_flags(
            engine_id=requested_engine_id, moss_vae_loader=moss_vae_loader)
        if self.is_ready():
            if cancelled is not None and cancelled.is_set():
                self.memory_manager.active_engine_id = self.active_engine_id
                raise InterruptedError("Generate dibatalkan.")
            if not self._launched_cli_flags and requested_engine_id == "moss":
                # Never terminate a daemon started outside Studio.
                try:
                    with urllib.request.urlopen(f"{self.http_url}/system_stats", timeout=2.5) as response:
                        argv = json.load(response)["system"]["argv"]
                except (OSError, ValueError, KeyError, TypeError):
                    argv = []
                # Unmanaged daemon: mandatory legacy guard exactly
                # as baseline. The opt-in node is never used here,
                # even if its schema is available.
                if "--fp32-vae" not in argv or "--fp16-vae" in argv or "--bf16-vae" in argv:
                    self.memory_manager.active_engine_id = self.active_engine_id
                    raise RuntimeError("MOSS needs --fp32-vae. Check the external ComfyUI launch flags.")
            if self._launched_cli_flags and desired_flags != self._launched_cli_flags:
                print(f"[COMFYUI] Restart for {requested_engine_id}: {' '.join(desired_flags)}", flush=True)
                self.restart(engine_id=requested_engine_id, cancelled=cancelled,
                             moss_vae_loader=moss_vae_loader)
                if (process is not None and process.poll() is not None
                        and not (cancelled and cancelled.is_set())):
                    hints = evict_models_page_cache(
                        self.comfy_dir / "models", previous=previous, incoming=requested_engine_id,
                        previous_weights=weights, incoming_weights=workflow_weights(workflow),
                        threshold=self.memory_manager.min_available_ram_gib,
                    )
                    if hints:
                        print(f"Page-cache advice accepted for {hints} files. Eviction unverified.", flush=True)
                msg += f" | Restarted ComfyUI with {' '.join(desired_flags)}."
        self.active_engine_id = self.memory_manager.active_engine_id = requested_engine_id
        return recovered, msg

    def _vae_log_precision(self, offset: Optional[int]) -> Optional[str]:
        """Only a fresh, unambiguous ComfyUI VAE load line is runtime evidence."""
        if offset is None:
            return None
        try:
            with self.log_file.open("rb") as log:
                log.seek(offset)
                dtypes = {match[1].decode() for line in log
                          if (match := re.search(rb"VAE load device: .*dtype: torch\.([a-z0-9]+)", line))}
        except OSError:
            return None
        return dtypes.pop() if len(dtypes) == 1 else None

    def get_samplers_and_schedulers(self) -> Tuple[List[str], List[str]]:
        """Mengambil daftar sampler_name dan scheduler dinamis dari /object_info/KSampler (dengan in-memory cache)."""
        if self._samplers_cache is not None:
            return self._samplers_cache
        if not self.is_ready():
            return [], []
        try:
            req = urllib.request.Request(f"{self.http_url}/object_info/KSampler", method="GET")
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                req_in = data.get("KSampler", {}).get("input", {}).get("required", {})
                samplers = [str(s) for s in req_in.get("sampler_name", [[]])[0] if isinstance(s, str)]
                schedulers = [str(s) for s in req_in.get("scheduler", [[]])[0] if isinstance(s, str)]
                if samplers and schedulers:
                    self._samplers_cache = (samplers, schedulers)
                return samplers, schedulers
        except Exception:
            return [], []

    def has_node(self, node_class_name: str) -> bool:
        """Memeriksa apakah custom node tertentu terdaftar di `/object_info/{node}` (disimpan di cache memori)."""
        if node_class_name in self._node_cache:
            return self._node_cache[node_class_name]
        if not self.is_ready():
            return False
        try:
            req = urllib.request.Request(f"{self.http_url}/object_info/{node_class_name}", method="GET")
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                exists = node_class_name in data
                self._node_cache[node_class_name] = exists
                return exists
        except Exception:
            return False

    def get_telemetry_snapshot(self, current_engine_label: str = "Anima 2B") -> Dict[str, Any]:
        """Use backend GPU telemetry and the limiting host/cgroup RAM estimate."""
        budget = ram_budget()
        try:
            devices = self._device_stats(timeout=2.0)
            vram_used, _, vram_total, gpu_name = get_gpu_vram_metrics(devices)
            online = True
        except (OSError, HTTPException, ValueError, TypeError, AttributeError):
            online = False
            vram_used, vram_total, gpu_name = None, None, "Unavailable"

        ram_used = budget.total - budget.available if budget else None
        return {
            "online": online,
            "status_text": "ONLINE" if online else "STANDBY / OFFLINE",
            "gpu_name": gpu_name,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
            "vram_pct": int(100 * vram_used / vram_total) if vram_total else None,
            "ram_source": budget.source if budget else "Unknown",
            "ram_used_gb": ram_used,
            "ram_avail_gb": budget.available if budget else None,
            "ram_total_gb": budget.total if budget else None,
            "ram_pct": int(100 * ram_used / budget.total) if budget and budget.total else None,
            "active_engine": current_engine_label,
            "wangp_profile": self.memory_manager.active_profile.short_badge,
        }

    def _fetch_history_entry(self, prompt_id: str) -> Dict[str, Any]:
        """Mengambil entri riwayat eksekusi dari `/history/{prompt_id}`."""
        try:
            with urllib.request.urlopen(f"{self.http_url}/history/{prompt_id}", timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get(prompt_id, {})
        except Exception:
            return {}


    def attention_schema(self) -> Dict[str, Any]:
        """Live /object_info/ModelAttentionBackend capability (cached per daemon)."""
        if self._attention_schema_cache is not None:
            return self._attention_schema_cache
        schema = {"node_available": False, "options": [],
                  "supports_comfy_kitchen": False, "has_model_input": False}
        if self.is_ready():
            try:
                req = urllib.request.Request(
                    f"{self.http_url}/object_info/{perf.ATTENTION_NODE}", method="GET")
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    schema = perf.parse_attention_schema(json.loads(resp.read().decode("utf-8")))
                self._attention_schema_cache = schema
            except Exception:
                pass
        return schema

    def qwen_cache_schema(self) -> Dict[str, Any]:
        """Live /object_info/QwenImage21Cache capability (cached per daemon)."""
        if self._qwen_cache_schema_cache is not None:
            return self._qwen_cache_schema_cache
        schema = {"node_available": False, "has_model_input": False,
                  "device_options": [], "dtype_options": [],
                  "supports": {"cpu_int8": False, "auto_default": False}}
        if self.is_ready():
            try:
                req = urllib.request.Request(
                    f"{self.http_url}/object_info/{perf.QWEN_CACHE_NODE}", method="GET")
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    schema = perf.parse_qwen_cache_schema(json.loads(resp.read().decode("utf-8")))
                self._qwen_cache_schema_cache = schema
            except Exception:
                pass
        return schema

    def moss_vae_schema(self, force: bool = False) -> Dict[str, Any]:
        """Live /object_info capability of the Studio MOSS loader (cached)."""
        if force:
            self._moss_vae_schema_cache = None
        if self._moss_vae_schema_cache is not None:
            return self._moss_vae_schema_cache
        schema = {"node_available": False, "supported": False,
                  "vae_options": [],
                  "reason": f"{moss_vae.NODE_CLASS} node unavailable in /object_info"}
        if self.is_ready():
            try:
                req = urllib.request.Request(
                    f"{self.http_url}/object_info/{moss_vae.NODE_CLASS}", method="GET")
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    schema = moss_vae.parse_loader_schema(
                        json.loads(resp.read().decode("utf-8")))
                self._moss_vae_schema_cache = schema
            except Exception:
                pass
        return schema

    def _system_stats(self) -> Dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.http_url}/system_stats", timeout=2.0) as resp:
                return json.load(resp)
        except Exception:
            return {}

    def _log_delta(self, offset: Optional[int]) -> str:
        if offset is None:
            return ""
        try:
            with self.log_file.open("rb") as log:
                log.seek(offset)
                return log.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def execute_workflow(
        self,
        engine_id: str,
        workflow: Dict[str, Any],
        progress_cb: Optional[Callable[[float, str], None]] = None,
        timeout_sec: int = 2400,
        cancelled: Optional[threading.Event] = None,
        attention: Optional[str] = None,
    ) -> Tuple[List[bytes], Dict[str, Any]]:
        """
        Mengeksekusi workflow JSON ComfyUI dengan:
        1. Engine transition guard and bounded RAM preflight
        2. Smart Phase-Aware WebSocket Monitoring:
           - Membedakan fase pemuatan model (`is_sampling_phase = False`) vs fase perhitungan step (`is_sampling_phase = True`)
           - Tidak pernah menampilkan teks 'Cold-load' saat sudah masuk ke tahap Sampling Step 1/N..N/N
           - Cek riwayat saat koneksi terputus atau WebSocket diam selama >= 20 detik
        3. Auto-Heal Daemon: jika proses ComfyUI mati karena OOM, otomatis `self.start()` ulang
        4. Sequential Flush (jika `Profile 2: Low-RAM Sequential Stage` aktif)
        Mengembalikan `(daftar_bytes_output_image_atau_frame, dict_waktu_tahap)`.
        """
        def check_cancelled():
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Generate dibatalkan.")

        timer = perf.StageTimer()
        timer.mark("entry")
        check_cancelled()
        # P3B MOSS VAE loader policy: opt-in only, default legacy.
        # Capability is validated live BEFORE submit and before the
        # FP32 global-flag guard is released; unsupported falls back
        # to legacy FP32 (restart if managed) before any prompt is
        # sent. A submitted prompt is never retried.
        moss_loader_requested, moss_loader_fallback = (
            moss_vae.requested_loader() if engine_id == "moss"
            else (moss_vae.LEGACY, None))
        moss_loader_configured = moss_vae.LEGACY
        if not self.is_ready():
            check_cancelled()
            self.start(engine_id=engine_id,
                       moss_vae_loader=moss_loader_requested)
        check_cancelled()
        timer.mark("daemon_ready")
        if moss_loader_requested == moss_vae.EXPLICIT_FP32 and self._moss_vae_install_error:
            moss_loader_fallback = (
                f"Studio node install failed: {self._moss_vae_install_error}")
            print(f"[MOSS-VAE] Fallback to legacy FP32 VAE: "
                  f"{moss_loader_fallback}", flush=True)
        elif moss_loader_requested == moss_vae.EXPLICIT_FP32 and not self._launched_cli_flags:
            # Daemon was already running and not launched by Studio:
            # unmanaged, mandatory legacy guard, no opt-in node.
            moss_loader_fallback = "unmanaged daemon; legacy FP32 guard applies"
            print(f"[MOSS-VAE] Fallback to legacy FP32 VAE: "
                  f"{moss_loader_fallback}", flush=True)
        elif moss_loader_requested == moss_vae.EXPLICIT_FP32:
            schema = self.moss_vae_schema()
            vae_name = ((workflow.get("3") or {}).get("inputs") or {}).get("vae_name")
            if not schema["supported"]:
                moss_loader_fallback = schema["reason"]
            elif schema["vae_options"] and vae_name not in schema["vae_options"]:
                moss_loader_fallback = (
                    f"{vae_name!r} not offered by {moss_vae.NODE_CLASS} schema")
            else:
                try:
                    workflow = moss_vae.apply_loader_patch(workflow)
                    moss_loader_configured = moss_vae.EXPLICIT_FP32
                except ValueError as exc:
                    moss_loader_fallback = str(exc)
            if moss_loader_fallback:
                print(f"[MOSS-VAE] Fallback to legacy FP32 VAE: "
                      f"{moss_loader_fallback}", flush=True)

        # 1. Jalankan Engine Transition Guard & Pre-Flight System RAM Watchdog
        self.prepare_for_engine(engine_id, cancelled=cancelled, workflow=workflow,
                                moss_vae_loader=moss_loader_configured)
        check_cancelled()
        if moss_loader_configured == moss_vae.EXPLICIT_FP32:
            # Prepare may have restarted the daemon (profile change or
            # legacy FP32 -> FP16); revalidate on the daemon that will
            # actually receive the prompt, still before submit.
            schema = self.moss_vae_schema(force=True)
            vae_name = ((workflow.get("3") or {}).get("inputs") or {}).get("vae_name")
            if self._moss_vae_install_error:
                # Reinstall during the prepare restart failed; a stale
                # node may still answer schema, but opt-in must not
                # continue on it. Fail closed to legacy pre-submit.
                moss_loader_fallback = (
                    f"Studio node install failed after restart: "
                    f"{self._moss_vae_install_error}")
            elif not schema["supported"]:
                moss_loader_fallback = schema["reason"]
            elif not isinstance(vae_name, str) or not vae_name:
                moss_loader_fallback = "MOSS node 3 vae_name is not a valid string"
            elif schema["vae_options"] and vae_name not in schema["vae_options"]:
                moss_loader_fallback = (
                    f"{vae_name!r} not offered by {moss_vae.NODE_CLASS} schema after restart")
            if moss_loader_fallback:
                moss_loader_configured = moss_vae.LEGACY
                workflow = copy.deepcopy(workflow)
                workflow["3"] = {"class_type": "VAELoader",
                                 "inputs": workflow["3"]["inputs"]}
                print(f"[MOSS-VAE] Fallback to legacy FP32 VAE: "
                      f"{moss_loader_fallback}", flush=True)
                self.prepare_for_engine(engine_id, cancelled=cancelled,
                                        workflow=workflow,
                                        moss_vae_loader=moss_loader_configured)
                check_cancelled()
        timer.mark("prepared")

        # P1 attention opt-in: validate capability BEFORE submit. Unsupported
        # keeps the exact baseline graph with an explicit fallback reason.
        attention_requested = perf.requested_attention(engine_id, attention)
        attention_configured = perf.ATTENTION_PYTORCH
        attention_effective = perf.ATTENTION_PYTORCH
        attention_state = perf.ATTENTION_STATE_EFFECTIVE
        attention_fallback = None
        if attention_requested == perf.ATTENTION_COMFY_KITCHEN:
            if engine_id not in perf.ATTENTION_ELIGIBLE_ENGINES:
                attention_fallback = f"engine {engine_id} is not in the P1 opt-in scope (moss/qwen21/z_image)"
            else:
                schema = self.attention_schema()
                if not schema["node_available"]:
                    attention_fallback = "ModelAttentionBackend node unavailable in /object_info"
                elif not schema["supports_comfy_kitchen"]:
                    attention_fallback = (
                        "'comfy kitchen attention' not offered by live schema "
                        f"(options={schema['options']}); INT8 kernel unavailable on this runtime"
                    )
                elif not schema["has_model_input"]:
                    attention_fallback = "ModelAttentionBackend schema lacks model input"
                else:
                    try:
                        workflow = perf.apply_attention_patch(workflow)
                        # Patched graph = configured only. Kernel dispatch
                        # still needs per-job runtime evidence before any
                        # effective-INT8 claim.
                        attention_configured = perf.ATTENTION_COMFY_KITCHEN
                        attention_effective = "unverified"
                        attention_state = perf.ATTENTION_STATE_UNVERIFIED
                    except ValueError as exc:
                        attention_fallback = str(exc)
            if attention_fallback:
                attention_state = perf.ATTENTION_STATE_FALLBACK
                print(f"[ATTENTION] Fallback to PyTorch attention: {attention_fallback}", flush=True)
        log_offset = None
        if self.process is not None:
            with suppress(OSError):
                log_offset = self.log_file.stat().st_size
        sampler = perf.ResourceSampler(
            pids=[os.getpid()] + ([self.process.pid] if self.process is not None else [])
        ).start()

        vae_log_offset = None
        if engine_id == "moss" and self.process is not None:
            with suppress(OSError):
                vae_log_offset = self.log_file.stat().st_size

        import websocket

        client_id = uuid.uuid4().hex
        ws_url = f"{self.ws_url}?clientId={client_id}"
        ws = None
        attempts = 0
        hist_record = {}

        t_start = time.monotonic()
        last_ws_msg_time = t_start
        last_ratio = 0.04
        active_node = ""
        executed_node_ids: List[str] = []
        execution_cached_nodes: Optional[List[str]] = None
        decoding = False
        is_sampling_phase = False
        stage_desc = f"[{engine_id.upper()}] Menyiapkan model & menyandikan prompt..."

        def check_daemon():
            if self.process is not None and self.process.poll() is not None:
                tail_log = self.get_recent_logs(30)
                print("[AUTO-HEAL] Daemon ComfyUI terdeteksi berhenti! Menyalakan ulang...", flush=True)
                trim_native_memory()
                check_cancelled()
                self.start(engine_id=engine_id, force_restart=True,
                           **({"moss_vae_loader": moss_loader_configured}
                              if engine_id == "moss" else {}))
                raise RuntimeError(
                    "Daemon ComfyUI sempat terhenti (kemungkinan kehabisan memori/OOM) dan telah "
                    f"dinyalakan ulang secara otomatis (Auto-Healed). Silakan klik Generate lagi.\nLog:\n{tail_log}"
                )

        def connect():
            # Satu koneksi awal dan maksimal dua percobaan ulang untuk seluruh job.
            nonlocal attempts
            while attempts < 3:
                attempts += 1
                candidate = websocket.WebSocket()
                try:
                    candidate.connect(ws_url, timeout=30 if attempts == 1 else 8)
                    candidate.settimeout(15.0 if is_sampling_phase else 8.0)
                    return candidate
                except (websocket.WebSocketException, OSError):
                    with suppress(websocket.WebSocketException, OSError):
                        candidate.close()
                    check_daemon()
            return None

        try:
            ws = connect()
            if ws is None:
                raise ConnectionError("Gagal membuka WebSocket ComfyUI. Workflow belum dikirim.")
            check_cancelled()
            payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.http_url}/prompt",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            check_cancelled()
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    prompt_id = resp_data["prompt_id"]
                    timer.mark("submitted")
                    self._active_prompt_id = prompt_id
                    self._last_weights = workflow_weights(workflow)
                    if cancelled is not None and cancelled.is_set():
                        self.interrupt()
            except urllib.error.HTTPError as http_err:
                err_body = http_err.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"ComfyUI menolak workflow (HTTP {http_err.code}): {err_body}")

            if progress_cb is not None:
                progress_cb(last_ratio, stage_desc)

            while True:
                now = time.monotonic()
                elapsed_sec = now - t_start
                if elapsed_sec > timeout_sec:
                    raise TimeoutError(f"Eksekusi melebihi batas waktu {timeout_sec} detik.")

                raw_msg = None
                disconnected = True
                if ws is None:
                    # Batas reconnect tercapai. Pantau prompt lama tanpa POST baru.
                    time.sleep(5)
                else:
                    try:
                        raw_msg = ws.recv()
                    except (websocket.WebSocketTimeoutException, socket.timeout):
                        disconnected = False
                    except (websocket.WebSocketException, OSError):
                        pass

                if not raw_msg:
                    check_daemon()
                    if disconnected or time.monotonic() - last_ws_msg_time >= 20.0:
                        hist_entry = self._fetch_history_entry(prompt_id)
                        status = hist_entry.get("status", {})
                        if (status.get("status_str") in ("success", "error", "interrupted")
                                or status.get("completed") or hist_entry.get("outputs")):
                            hist_record = hist_entry
                            break

                    if disconnected and ws is not None:
                        with suppress(websocket.WebSocketException, OSError):
                            ws.close()
                        ws = connect()

                    if progress_cb is not None:
                        progress_cb(last_ratio, f"{stage_desc} ({int(elapsed_sec)} dtk)")
                    continue

                if isinstance(raw_msg, bytes):
                    continue

                msg = json.loads(raw_msg)
                msg_type = msg.get("type")
                data = msg.get("data", {})

                if data.get("prompt_id") != prompt_id:
                    continue
                last_ws_msg_time = time.monotonic()

                if msg_type == "execution_cached":
                    nodes = data.get("nodes")
                    if isinstance(nodes, (list, tuple)):
                        execution_cached_nodes = [str(n) for n in nodes]
                elif msg_type in ("executing", "progress"):
                    if msg_type == "executing":
                        if data.get("node") is None:
                            break
                        active_node = str(data["node"])
                        if active_node not in executed_node_ids:
                            executed_node_ids.append(active_node)
                    node_id = str(data["node"]) if data.get("node") is not None else active_node
                    node_cls = workflow.get(node_id, {}).get("class_type", "")
                    if msg_type == "executing" and data.get("node") is not None:
                        timer.mark("first_executing")
                    step = ""
                    fraction = 0.0
                    if msg_type == "progress":
                        val = float(data.get("value", 0))
                        max_val = float(data.get("max", 1))
                        if max_val <= 0:
                            continue
                        fraction = min(1.0, max(0.0, val / max_val))
                        step = f" {int(val)}/{int(max_val)}"

                    if "Decode" in node_cls or "Save" in node_cls or ("Upscale" in node_cls and "Loader" not in node_cls):
                        if not decoding:
                            timer.mark("decode_start")
                        decoding = True
                        stage_desc = f"Tahap 3/3: Decoding & Post-Processing ({node_cls}){step}"
                        # Wan mulai menyusun video pada 94%.
                        ceiling = 0.94 if engine_id == "wan21" else 0.99
                        last_ratio = max(last_ratio, 0.90 + (ceiling - 0.90) * fraction)
                    elif decoding:
                        continue
                    elif "Sampler" in node_cls:
                        if not is_sampling_phase:
                            is_sampling_phase = True
                            ws.settimeout(15.0)
                            timer.mark("sampler_start")
                        label = f"Step{step}" if step else f"Denoising ({node_cls})..."
                        stage_desc = f"Tahap 2/3: Sampling {label}"
                        last_ratio = max(last_ratio, 0.18, 0.15 + 0.73 * fraction)
                    elif not is_sampling_phase and ("Encode" in node_cls or "Loader" in node_cls):
                        stage_desc = f"Tahap 1/3: Menjalankan {node_cls}..."
                        last_ratio = max(last_ratio, 0.10)
                    else:
                        continue
                    if progress_cb is not None:
                        progress_cb(last_ratio, f"{stage_desc} ({int(elapsed_sec)} dtk)")

                elif msg_type == "execution_interrupted":
                    raise RuntimeError("Eksekusi ComfyUI dibatalkan.")

                elif msg_type == "execution_error":
                    exc_msg = data.get("exception_message", "Unknown error")
                    node_type = data.get("node_type", "UnknownNode")
                    raise RuntimeError(f"ComfyUI gagal pada node {node_type}: {exc_msg}")
        finally:
            timer.mark("execution_end")
            resources = sampler.stop()
            self._active_prompt_id = None
            try:
                if ws is not None:
                    ws.close()
            except Exception:
                pass

        # Ambil seluruh gambar/frame yang dihasilkan oleh node SaveImage
        hist_record = hist_record or self._fetch_history_entry(prompt_id)
        if not hist_record:
            raise RuntimeError("Eksekusi selesai tetapi output tidak ditemukan di /history ComfyUI.")

        status_info = hist_record.get("status", {})
        if status_info.get("status_str") == "interrupted":
            raise RuntimeError("Eksekusi ComfyUI dibatalkan.")
        if status_info.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI melaporkan error: {status_info.get('messages', [])}")

        output_bytes_list: List[bytes] = []
        outputs = hist_record.get("outputs", {})
        for _, node_out in outputs.items():
            for img_meta in node_out.get("images", []):
                q = urllib.parse.urlencode(
                    {
                        "filename": img_meta["filename"],
                        "subfolder": img_meta.get("subfolder", ""),
                        "type": img_meta.get("type", "output"),
                    }
                )
                with urllib.request.urlopen(f"{self.http_url}/view?{q}", timeout=60) as view_resp:
                    output_bytes_list.append(view_resp.read())

        if not output_bytes_list:
            raise RuntimeError("Eksekusi ComfyUI selesai tanpa gambar atau frame.")

        # Profile 2 trims Studio's heap after a workflow and keeps the daemon warm.
        if self.memory_manager.active_profile.sequential_stage_flush:
            self.free_memory(unload_models=False, cancelled=cancelled)

        timer.mark("outputs_ready")
        attention_evidence = None
        if attention_configured == perf.ATTENTION_COMFY_KITCHEN:
            # Per-job log delta only; enabled/fallback/keyword lines are not
            # dispatch proof (see perf.classify_attention_evidence).
            attention_evidence = perf.classify_attention_evidence(
                self._log_delta(log_offset))
            attention_state = attention_evidence["state"]
            if attention_state == perf.ATTENTION_STATE_EFFECTIVE:
                attention_effective = perf.ATTENTION_COMFY_KITCHEN
            elif attention_state == perf.ATTENTION_STATE_FALLBACK:
                attention_effective = perf.ATTENTION_PYTORCH
                attention_fallback = attention_fallback or (
                    "daemon log shows fallback/PyTorch attention for this job")
            elif attention_state == perf.ATTENTION_STATE_MIXED:
                attention_effective = "mixed"
            else:
                attention_effective = "unverified"
        if self._environment_cache is None:
            self._environment_cache = perf.environment_snapshot(
                self.comfy_dir, self._system_stats())
        timings: Dict[str, Any] = {
            **perf.compute_stage_timings(timer),
            "sampler_observed": "sampler_start" in timer.marks,
            "decode_observed": "decode_start" in timer.marks,
            "attention_requested": attention_requested,
            "attention_configured": attention_configured,
            "attention_effective": attention_effective,
            "attention_state": attention_state,
            "attention_evidence": attention_evidence,
            "attention_fallback_reason": attention_fallback,
            # P2 evidence: runtime execution-cache facts only. Staging file
            # reuse is recorded separately and never implies a cache hit.
            "execution_cached_nodes": (
                execution_cached_nodes
                if execution_cached_nodes is not None
                else perf.history_cached_nodes(status_info.get("messages"))
            ),
            "executed_node_ids": executed_node_ids,
            "execution_evidence": perf.execution_evidence(
                workflow,
                execution_cached_nodes
                if execution_cached_nodes is not None
                else perf.history_cached_nodes(status_info.get("messages")),
                executed_node_ids,
            ),
            "resources": resources,
            "environment": self._environment_cache,
        }
        if engine_id == "moss":
            timings["moss_vae_loader_requested"] = moss_loader_requested
            timings["moss_vae_loader_configured"] = moss_loader_configured
            timings["moss_vae_loader_fallback_reason"] = moss_loader_fallback
            if moss_loader_configured == moss_vae.EXPLICIT_FP32:
                # Bound evidence only: node 3 executed in this prompt
                # plus the Studio loader log line for this vae_name.
                # Generic VAE log lines (other VAEs, upscale) are not
                # read as MOSS proof, and a cache hit stays unverified.
                vae_name = ((workflow.get("3") or {}).get("inputs") or {}).get("vae_name")
                evidence = moss_vae.classify_runtime_evidence(
                    self._log_delta(vae_log_offset), vae_name,
                    loader_executed="3" in executed_node_ids)
                if evidence["mismatch"]:
                    raise RuntimeError(evidence["mismatch"])
                timings["vae_load_dtype_effective"] = evidence["load_dtype_effective"]
                timings["vae_compute_dtype_configured"] = evidence["compute_dtype_configured"]
                timings["vae_compute_dtype_effective"] = evidence["compute_dtype_effective"]
                timings["vae_precision_effective"] = (
                    "float32" if evidence["load_dtype_effective"] == "float32" else None)
            else:
                precision = self._vae_log_precision(vae_log_offset)
                if precision and precision != "float32":
                    raise RuntimeError(f"MOSS requested FP32 VAE but ComfyUI logged {precision}. Check daemon flags.")
                timings["vae_load_dtype_effective"] = precision or "unverified"
                timings["vae_compute_dtype_configured"] = "float32"
                # Load log does not prove decode compute dtype.
                timings["vae_compute_dtype_effective"] = "unverified"
                timings["vae_precision_effective"] = precision
        return output_bytes_list, timings
