"""Local glibc helpers, Linux memory headroom and ComfyUI launch profiles."""
import ctypes
import gc
import logging
import os
import re
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from config.catalog import ENGINE_CATALOG

log = logging.getLogger(__name__)
CUDA_ALLOC_CONF_VALUE = (
    "expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:512"
)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = CUDA_ALLOC_CONF_VALUE
PREFLIGHT_MIN_AVAILABLE_RAM_GIB = 1.2
_CPP_SRC_PATH = Path(__file__).with_name("studio_native_mem.cpp")
_GIB = 1024 ** 3


@lru_cache(maxsize=1)
def load_or_compile_native_mem_lib() -> Optional[ctypes.CDLL]:
    """Build once per process. Never load a stale or partially written checkout .so."""
    try:
        with tempfile.TemporaryDirectory(prefix="studio-mem-") as tmp:
            target = Path(tmp) / "libstudio_mem.so"
            subprocess.run(
                ["g++", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-shared", "-fPIC",
                 str(_CPP_SRC_PATH), "-o", str(target)],
                check=True, capture_output=True, text=True, timeout=20,
            )
            # Linux keeps the mapping alive after the temporary file is unlinked.
            lib = ctypes.CDLL(str(target))
        lib.studio_init_allocator.argtypes = [ctypes.c_int] * 3
        lib.studio_aggressive_trim.argtypes = [ctypes.c_size_t]
        lib.studio_evict_file_cache.argtypes = [ctypes.c_char_p]
        lib.studio_read_meminfo_kib.argtypes = [ctypes.POINTER(ctypes.c_long)] * 2
        for fn in (lib.studio_init_allocator, lib.studio_aggressive_trim,
                   lib.studio_evict_file_cache, lib.studio_read_meminfo_kib):
            fn.restype = ctypes.c_int
        if lib.studio_init_allocator(128, 128, 2) != 1:
            log.warning("Local mallopt rejected one or more settings")
        return lib
    except (OSError, AttributeError, subprocess.SubprocessError) as exc:
        log.warning("Native memory helper unavailable: %s %s", exc, (getattr(exc, "stderr", "") or "")[:500])
        return None


def configure_cuda_alloc_env() -> str:
    """Set inherited CUDA configuration without importing torch in Studio."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = CUDA_ALLOC_CONF_VALUE
    load_or_compile_native_mem_lib()
    return CUDA_ALLOC_CONF_VALUE


class TrimStatus(str, Enum):
    RELEASED = "released"
    NO_OP = "no release"
    UNAVAILABLE = "unavailable"
    ERROR = "error"

    def __bool__(self):
        return self is TrimStatus.RELEASED


def trim_native_memory() -> TrimStatus:
    """Collect and trim only the caller's CPU heap."""
    gc.collect()
    lib = load_or_compile_native_mem_lib()
    if lib is None:
        try:
            trim = ctypes.CDLL("libc.so.6").malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
        except (OSError, AttributeError):
            return TrimStatus.UNAVAILABLE
    else:
        trim = lib.studio_aggressive_trim
    try:
        return {0: TrimStatus.NO_OP, 1: TrimStatus.RELEASED}.get(trim(0), TrimStatus.ERROR)
    except (OSError, ctypes.ArgumentError, RuntimeError) as exc:
        log.warning("Local malloc_trim failed: %s", exc)
        return TrimStatus.ERROR


def evict_file_page_cache(filepath: Path) -> bool:
    """True only for accepted advice, with no assertion about reclaimed bytes."""
    lib = load_or_compile_native_mem_lib()
    if lib is None:
        return False
    try:
        return lib.studio_evict_file_cache(os.fsencode(filepath)) == 0
    except (OSError, ctypes.ArgumentError):
        return False


def workflow_weights(workflow):
    """Bounded list of weight references in a Studio graph, including overrides."""
    if not workflow or len(workflow) > 256:
        return set()
    keys = {"unet_name", "clip_name", "clip_name1", "clip_name2", "clip_vision_name",
            "vae_name", "lora_name", "model_name"}
    return {value for node in workflow.values() for key, value in node.get("inputs", {}).items()
            if key in keys and isinstance(value, str)}


def evict_models_page_cache(models_dir: Path, *, previous=None, incoming=None,
                            previous_weights=None, incoming_weights=None, threshold=PREFLIGHT_MIN_AVAILABLE_RAM_GIB) -> int:
    """Only call after confirmed daemon exit. Return a count of accepted hints."""
    if (previous == incoming or previous not in ENGINE_CATALOG or incoming not in ENGINE_CATALOG
            or not previous_weights or not incoming_weights):
        return 0
    budget = ram_budget()
    if not budget or budget.available >= threshold:
        return 0
    # Unknown overrides can alias another model. Skip the entire operation in that case.
    defaults = ENGINE_CATALOG[incoming]["files"]
    if not incoming_weights.issubset({s.filename for s in defaults}):
        return 0
    # A standard incoming filename may itself be a symlink to a previous weight.
    try:
        for spec in defaults:
            if spec.filename in incoming_weights:
                for path in spec.candidate_paths(models_dir):
                    if path.is_symlink() or path.parent.is_symlink():
                        return 0
    except OSError:
        return 0
    protected = {s.filename for key, engine in ENGINE_CATALOG.items() if key != previous
                 for s in engine["files"]}
    accepted = 0
    for spec in ENGINE_CATALOG[previous]["files"]:
        if spec.shared_with or spec.filename in protected or spec.filename not in previous_weights:
            continue
        try:
            paths = [p for p in spec.candidate_paths(models_dir) if p.exists()]
            if len(paths) != 1:  # missing or ambiguous loader search order
                continue
            path = paths[0]
            info = path.lstat()
            if (stat.S_ISREG(info.st_mode) and info.st_size >= 50_000_000
                    and info.st_nlink == 1 and not path.parent.is_symlink()):
                accepted += int(evict_file_page_cache(path))
        except OSError:
            continue
    return accepted


def _read(path: Path, limit=65536) -> str:
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        return os.fsdecode(data).strip() if len(data) <= limit else ""
    except (OSError, ValueError):
        return ""


def _number(value):
    if re.fullmatch(r"[0-9]{1,20}", value) and int(value) < 2**64:
        return int(value)
    return None


def _cgroup_dirs(proc: Path):
    """Map the process membership to a mounted subtree, including namespace-relative roots."""
    memberships = {}
    for line in _read(proc / "self/cgroup").splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[2].startswith("/") and ".." not in Path(parts[2]).parts:
            if parts[:2] == ["0", ""]:
                memberships["cgroup2"] = Path(parts[2])
            elif "memory" in parts[1].split(","):
                memberships["cgroup"] = Path(parts[2])
    seen = set()
    for line in _read(proc / "self/mountinfo", 1024 * 1024).splitlines():
        left, _, right = line.partition(" - ")
        fields, fs = left.split(), right.split()
        if len(fields) < 6 or len(fs) < 3 or fs[0] not in memberships:
            continue
        v1 = fs[0] == "cgroup"
        if v1 and "memory" not in fs[2].split(","):
            continue
        root, mount = [Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), x)) for x in fields[3:5]]
        if not root.is_absolute() or not mount.is_absolute():
            continue
        member = memberships[fs[0]]
        if member.is_relative_to(root):
            path = mount / member.relative_to(root)
        else:
            # Namespace-relative membership under a host subtree. For a nested
            # path verify the PID to avoid counting an unrelated bind mount.
            path = mount / member.relative_to("/")
            if member != Path("/") and str(os.getpid()) not in _read(path / "cgroup.procs").splitlines():
                continue
        for _ in range(64):
            if (path, v1) in seen:
                break
            seen.add((path, v1))
            yield path, v1
            if path == mount or len(seen) >= 128:
                break
            path = path.parent
        if len(seen) >= 128:
            return


@dataclass(frozen=True)
class RamBudget:
    source: str
    available: float
    total: float

    def describe(self):
        return f"{self.source} estimated headroom {self.available:.2f}/{self.total:.2f} GiB"


def _cgroup_budget(path, v1):
    limit = _number(_read(path / ("memory.limit_in_bytes" if v1 else "memory.max"), 64))
    if limit is None or limit >= 2**60:  # v2 max, missing, or v1 unlimited sentinel
        return None
    usage = _number(_read(path / ("memory.usage_in_bytes" if v1 else "memory.current"), 64))
    if usage is None:
        return None
    stats = {}
    for line in _read(path / "memory.stat").splitlines():
        pair = line.split()
        if len(pair) == 2:
            value = _number(pair[1])
            if value is not None:
                stats[pair[0]] = value
    # Credit only the clean inactive file estimate, never the entire file cache.
    prefix = "total_" if v1 and "total_inactive_file" in stats else ""
    inactive = stats.get(prefix + "inactive_file", 0)
    dirty = stats.get(prefix + ("dirty" if v1 else "file_dirty"), 0)
    writeback = stats.get(prefix + ("writeback" if v1 else "file_writeback"), 0)
    credit = max(0, inactive - dirty - writeback) if inactive <= usage else 0
    available = max(0, limit - usage + credit)
    return RamBudget("cgroup v1" if v1 else "cgroup v2", available / _GIB, limit / _GIB)


def get_system_ram_metrics() -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Host used, available and total GiB, or unknown."""
    lib = load_or_compile_native_mem_lib()
    if lib is not None:
        total, available = ctypes.c_long(), ctypes.c_long()
        try:
            rc = lib.studio_read_meminfo_kib(ctypes.byref(total), ctypes.byref(available))
            if rc == 0 and 0 <= available.value <= total.value and total.value > 0:
                return tuple(v / 1024**2 for v in (total.value - available.value, available.value, total.value))
        except (OSError, ctypes.ArgumentError):
            pass
    info = _read(Path("/proc/meminfo"))
    fields = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d{1,20}) kB", info, re.M))
    t, a = int(fields.get("MemTotal", 0)), int(fields.get("MemAvailable", -1))
    if t > 0 and 0 <= a <= t:
        return (t - a) / 1024**2, a / 1024**2, t / 1024**2
    return None, None, None


def ram_budget(proc=Path("/proc")) -> Optional[RamBudget]:
    """Use the tightest measured headroom across the host and visible ancestors."""
    _, available, total = get_system_ram_metrics()
    budgets = [RamBudget("System", available, total)] if available is not None else []
    for path, v1 in _cgroup_dirs(proc):
        budget = _cgroup_budget(path, v1)
        if budget is not None:
            budgets.append(budget)
    return min(budgets, key=lambda b: b.available, default=None)


def get_gpu_vram_metrics(devices=()):
    """Primary ComfyUI GPU estimate in GiB. CPU stats are not VRAM."""
    for dev in devices:
        if dev.get("type") in ("cpu", "mps"):
            continue
        total, free = dev.get("vram_total"), dev.get("vram_free")
        if isinstance(total, int) and isinstance(free, int) and total > 0 and 0 <= free <= total:
            return (total - free) / _GIB, free / _GIB, total / _GIB, dev.get("name") or "GPU"
    return None, None, None, "Unavailable"


@dataclass(frozen=True)
class WanGPMemoryProfile:
    """Definisi profil manajemen memori bergaya WanGP (`mmgp`)."""

    profile_id: str
    display_name: str
    short_badge: str
    comfy_cli_flags: Tuple[str, ...]
    sequential_stage_flush: bool
    description: str


# CATATAN PENTING HASIL AUDIT 8 ENGINE:
# - JANGAN memasang `--fp16-unet` agar model native BF16 (Anima), INT8 ConvRot (MOSS, Qwen 2.1, Z-Image),
#   dan GGUF (Krea 2, Wan 2.1) berjalan di presisi aslinya tanpa overhead konversi dtype.
# - Gunakan `--reserve-vram 0.4` (memberikan +200 MB ekstra ruang VRAM usable untuk UNet dibanding 0.6).
# - FP16 saves VRAM by default. MOSS requests FP32 independently of the profile.
WANGP_PROFILES: Dict[str, WanGPMemoryProfile] = {
    "profile_1_speed": WanGPMemoryProfile(
        profile_id="profile_1_speed",
        display_name="Profile 1: Speed / VRAM-Resident (Default Image Models)",
        short_badge="WanGP P1 · VRAM-Resident + C++ Guard",
        comfy_cli_flags=(
            "--reserve-vram",
            "0.4",
            "--fp16-vae",
            "--use-pytorch-cross-attention",
            "--preview-method",
            "none",
        ),
        sequential_stage_flush=False,
        description=(
            "Model DiT (3.9 GB - 7.9 GB) bertahan penuh di VRAM 15 GB T4 selama sampling "
            "tanpa konversi dtype paksa."
        ),
    ),
    "profile_2_lowram": WanGPMemoryProfile(
        profile_id="profile_2_lowram",
        display_name="Profile 2: Low-RAM Sequential Stage (Auto for Wan 2.1 14B)",
        short_badge="WanGP P2 · Low-RAM + C++ Guard",
        comfy_cli_flags=(
            "--lowvram",
            "--reserve-vram",
            "0.4",
            "--fp16-vae",
            "--use-pytorch-cross-attention",
            "--preview-method",
            "none",
        ),
        sequential_stage_flush=True,
        description=(
            "ComfyUI low-VRAM mode with local CPU heap trim after each workflow."
        ),
    ),
}


class WanGPMemoryManager:
    """
    Mengelola profil memori WanGP, Pre-Flight RAM Watchdog (< 1.2 GiB),
    C++ VFS Page-Cache Eviction, dan Engine Transition Guard saat pengguna berganti arsitektur model.
    """

    def __init__(
        self,
        default_profile_id: str = "profile_1_speed",
        min_available_ram_gib: float = PREFLIGHT_MIN_AVAILABLE_RAM_GIB,
    ) -> None:
        configure_cuda_alloc_env()
        self.active_profile_id: str = (
            default_profile_id if default_profile_id in WANGP_PROFILES else "profile_1_speed"
        )
        self.active_engine_id: Optional[str] = None
        self.manual_profile_id: Optional[str] = None
        self.min_available_ram_gib: float = min_available_ram_gib

    @property
    def active_profile(self) -> WanGPMemoryProfile:
        return WANGP_PROFILES[self.active_profile_id]

    def profile_for_engine(self, engine_id: Optional[str]) -> str:
        if self.manual_profile_id:
            return self.manual_profile_id
        return "profile_2_lowram" if engine_id == "wan21" else "profile_1_speed"

    def set_profile(self, profile_id_or_label: Optional[str]) -> WanGPMemoryProfile:
        """Input manual bertahan sampai pilihan dikosongkan atau kembali ke Auto."""
        if not profile_id_or_label or profile_id_or_label.lower() == "auto":
            self.manual_profile_id = None
        else:
            for pid, prof in WANGP_PROFILES.items():
                if profile_id_or_label in (pid, prof.display_name, prof.short_badge):
                    self.manual_profile_id = pid
                    break
            else:
                low = "2" in profile_id_or_label or "low" in profile_id_or_label.lower()
                self.manual_profile_id = "profile_2_lowram" if low else "profile_1_speed"
        self.active_profile_id = self.profile_for_engine(self.active_engine_id)
        return self.active_profile

    def get_comfy_launch_flags(
        self, engine_id: Optional[str] = None,
        moss_vae_loader: Optional[str] = None,
    ) -> List[str]:
        """Mengembalikan daftar CLI flags ComfyUI sesuai profil memori aktif.

        MOSS legacy (default) swaps the profile's ``--fp16-vae`` for
        ``--fp32-vae``. With the P3B opt-in explicit FP32 loader the
        profile flag stays ``--fp16-vae``: the per-workflow loader
        keeps MOSS VAE weights FP32, so Anima <-> MOSS no longer needs
        a daemon restart for the VAE flag alone. Profile differences
        (e.g. ``--lowvram``) still restart as before.
        """
        pid = self.profile_for_engine(engine_id) if engine_id else self.active_profile_id
        flags = list(WANGP_PROFILES[pid].comfy_cli_flags)
        if engine_id == "moss" and moss_vae_loader != "explicit_fp32":
            flags[flags.index("--fp16-vae")] = "--fp32-vae"
        return flags

    def check_preflight_ram(self, free_comfy_cb: Optional[Callable[[bool], str]] = None) -> Tuple[bool, str]:
        """One attempt under pressure. True means measured recovery, never just an attempt."""
        before = ram_budget()
        if before is None:
            return False, "RAM headroom unavailable"
        if before.available >= self.min_available_ram_gib:
            return False, before.describe()
        # The upstream /free endpoint cannot guarantee a cache-only operation.
        # Keep a same-engine model warm and only trim this process.
        try:
            action = free_comfy_cb(False) if free_comfy_cb else f"local CPU trim ({trim_native_memory().value})"
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as exc:
            action = f"cleanup failed ({exc})"
        after = ram_budget()
        recovered = after is not None and after.available >= self.min_available_ram_gib
        outcome = "recovered" if recovered else "still low" if after else "unverified"
        msg = (f"Low RAM | {before.describe()} | {action} | "
               f"{outcome} | {after.describe() if after else 'headroom unavailable'}")
        log.warning(msg)
        return recovered, msg

    def enforce_engine_transition(
        self,
        requested_engine_id: str,
        free_comfy_cb: Optional[Callable[[bool], str]] = None,
        models_dir: Optional[Path] = None,  # legacy callers, advice now requires process exit
    ) -> Tuple[bool, str]:
        """Request unload only on transitions. A request is not evidence of inactive weights."""
        previous = self.active_engine_id
        message = ""
        if previous and previous != requested_engine_id and free_comfy_cb:
            message = f"{previous} → {requested_engine_id}: {free_comfy_cb(True)}. "
        self.active_profile_id = self.profile_for_engine(requested_engine_id)
        self.active_engine_id = requested_engine_id
        recovered, report = self.check_preflight_ram(free_comfy_cb)
        return recovered, message + report
