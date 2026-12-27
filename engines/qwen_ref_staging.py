# -*- coding: utf-8 -*-
"""P2A: Qwen-only content-addressed reference staging (experimental, opt-in).

Legacy staging (`BaseEngine.stage_input_image`) copies every reference to a
fresh ``<prefix>_<timestamp>_<uid><ext>`` name on every workflow build, so a
batch of 4 with the same reference submits 4 different literal ``LoadImage``
inputs. ComfyUI's output-cache signature
(``comfy_execution/caching.py`` ``CacheKeySetInputSignature``, verified at
ComfyUI 3640a9fa) folds in the class type, the ``IS_CHANGED`` value, the
literal node inputs and the recursive ancestor signatures, so changing the
staged filename changes the signature of ``LoadImage`` and of everything
downstream of it (``TextEncodeQwenImage21`` included) and may re-execute
reference encoding even when the image bytes are identical.

Stable staging instead names the staged file by the SHA-256 of its exact
bytes inside a per-session scope directory::

    qwen21_refs/<scope16>/qwen21_ref_<sha256>.<ext>

Properties:

- Identical reference bytes in the same session scope always produce the
  same ``LoadImage`` name (batch reuse and cross-Generate reuse within the
  session), and the file is copied at most once; reuse is verified by
  re-hashing the staged file, never trusted from name/size/mtime.
- Changed content -- even at the same source path with the same size and
  mtime -- hashes differently and therefore stages under a new name, so
  ComfyUI can never serve stale conditioning for it.
- Original file bytes are preserved verbatim (no resize, recompress, color
  or alpha change). PIL inputs keep the legacy conversion exactly
  (``convert("RGB")`` saved as PNG); only the filename becomes stable.
- Writes are atomic (unique temp file in the scope directory + fsync +
  ``os.replace``), so a concurrent reader never sees a partial file and
  concurrent staging of identical content converges on identical bytes.
- Symlinks are never followed for the staging root, scope directory or
  destination file; destination names are constructed only from the hash,
  the hashed session scope and an allow-listed extension derived from the
  decoded image format, so no caller-controlled path component reaches the
  filesystem.
- Disk use is bounded per scope directory, but age alone never evicts:
  a file is removed only when it is *known inactive* -- staged by this
  process and explicitly released after its job finished -- plus stale
  and over the cap. Files still active (staged, not yet released; a job
  may sit in ComfyUI's queue far longer than the stale threshold) and
  unknown-status files (another process, a restart, never registered
  here) are preserved however old they are. Originals, the gallery and
  other scopes are never touched. The cap is therefore soft while jobs
  are active or unknown: a single reference larger than the cap, or a
  scope full of unknown files, still stages and simply stays over cap.
- Missing or corrupt references raise explicit errors; edit mode never
  silently degrades to text-to-image.

This module only stabilizes the ``LoadImage`` literal so ComfyUI's native
execution cache *can* hit. It adds no tensor/latent cache of its own, and
file reuse alone is not proof of an execution-cache hit -- that requires
runtime ``execution_cached`` evidence (see ``core/perf.py``).

Default remains legacy staging. Stable staging is opt-in via the
``qwen_ref_staging`` workflow param or ``AI_STUDIO_QWEN_REF_STAGING=stable``
until T4 benchmark evidence justifies changing the default.
"""

import hashlib
import io
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MODE_LEGACY = "legacy"
MODE_STABLE = "stable"
ENV_MODE = "AI_STUDIO_QWEN_REF_STAGING"
ENV_MAX_MB = "AI_STUDIO_QWEN_REF_CACHE_MAX_MB"
DEFAULT_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_STALE_AFTER_SEC = 3600.0
STAGING_ROOT_NAME = "qwen21_refs"
_FILE_RE = re.compile(r"^qwen21_ref_[0-9a-f]{64}\.(png|jpg|webp|bmp|gif|tiff)$")
_FORMAT_EXT = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "GIF": ".gif",
    "TIFF": ".tiff",
}
_CHUNK = 1024 * 1024

# One lock per destination path within this process; cross-process safety
# comes from atomic replace of identical bytes (see module docstring).
_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

# Job-status registry for eviction safety, keyed by (scope dir, file name).
# stage() marks a file active (refcounted: the same content may serve
# several queued jobs); release_staged() marks one use known-inactive
# after its job finished. Anything absent from this registry has unknown
# status and must never be evicted on age alone.
_JOB_STATUS: Dict[Tuple[str, str], int] = {}
_JOB_STATUS_GUARD = threading.Lock()


def _register_active(scope_dir: Path, name: str) -> None:
    key = (str(Path(scope_dir).absolute()), name)
    with _JOB_STATUS_GUARD:
        _JOB_STATUS[key] = _JOB_STATUS.get(key, 0) + 1


def release_staged(scope_dir: Path, names: List[str]) -> None:
    """Mark staged files known-inactive (their job finished).

    Callers release only on confirmed completion; a cancelled, failed or
    still-queued job is never released, so its references stay protected
    from eviction. Releasing more often than staging is clamped.
    """
    with _JOB_STATUS_GUARD:
        for name in names:
            key = (str(Path(scope_dir).absolute()), Path(name).name)
            if key in _JOB_STATUS:
                _JOB_STATUS[key] = max(0, _JOB_STATUS[key] - 1)


def _job_status(scope_dir: Path, name: str) -> str:
    """'active', 'released' (known inactive) or 'unknown'."""
    key = (str(Path(scope_dir).absolute()), name)
    with _JOB_STATUS_GUARD:
        count = _JOB_STATUS.get(key)
    if count is None:
        return "unknown"
    return "active" if count > 0 else "released"


def _lock_for(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def resolve_ref_staging_mode(explicit: Optional[str] = None) -> str:
    """Explicit param > env > legacy default. Invalid values fail loudly."""
    raw = explicit if explicit is not None else os.environ.get(ENV_MODE)
    if raw is None or str(raw).strip() == "":
        return MODE_LEGACY
    value = str(raw).strip().lower()
    if value in (MODE_LEGACY, "timestamp", "timestamped"):
        return MODE_LEGACY
    if value in (MODE_STABLE, "content", "content-addressed", "content_addressed"):
        return MODE_STABLE
    raise ValueError(
        f"Invalid Qwen reference staging mode {raw!r}; expected 'legacy' or 'stable'."
    )


def scope_id(session: Optional[Any]) -> Optional[str]:
    """Hash a session identifier; the raw value never reaches a path."""
    if session is None or str(session) == "":
        return None
    return hashlib.sha256(str(session).encode("utf-8")).hexdigest()[:16]


def _hash_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def validate_ref_image(ref: Any, restrict_format: bool = True) -> str:
    """Return the decoded image format, or raise an explicit error.

    A supplied-but-corrupt reference must fail here, in both staging modes,
    instead of silently degrading an edit into text-to-image downstream.
    """
    from PIL import Image

    if isinstance(ref, Image.Image):
        return "PNG"  # legacy PIL path re-encodes as PNG (convert RGB)
    src = Path(ref)
    if not src.is_file():
        raise ValueError(f"Reference image not found: {ref}")
    try:
        with Image.open(src) as im:
            fmt = im.format
            im.verify()
    except Exception as exc:  # noqa: BLE001 - re-raised as explicit error
        raise ValueError(f"Reference image is corrupt or unreadable: {ref} ({exc})") from exc
    if restrict_format and fmt not in _FORMAT_EXT:
        raise ValueError(
            f"Reference image format {fmt!r} is not supported for stable "
            f"Qwen staging: {ref}"
        )
    return fmt


def _pil_legacy_bytes(image: Any) -> bytes:
    """Exact legacy PIL conversion: convert('RGB') saved as PNG, no resize."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


class QwenRefStager:
    """Content-addressed staging for one session scope under ComfyUI/input."""

    def __init__(
        self,
        input_dir: Path,
        session: Optional[Any] = None,
        scope_fallback: Optional[str] = None,
        max_bytes: Optional[int] = None,
        stale_after_sec: float = DEFAULT_STALE_AFTER_SEC,
    ) -> None:
        self.input_dir = Path(input_dir)
        # Session scope when the caller provides one (Gradio session hash in
        # the UI, an explicit label in the benchmark); otherwise the engine
        # instance scope, so reuse is still bounded to one engine instance
        # and never silently shared across unrelated callers.
        self.scope = scope_id(session) or scope_fallback or uuid.uuid4().hex[:16]
        if max_bytes is None:
            raw = os.environ.get(ENV_MAX_MB)
            try:
                max_bytes = int(float(raw) * 1024 * 1024) if raw else DEFAULT_MAX_BYTES
            except ValueError:
                raise ValueError(f"Invalid {ENV_MAX_MB}={raw!r}; expected a number of MiB.")
        self.max_bytes = max(0, int(max_bytes))
        self.stale_after_sec = float(stale_after_sec)

    @property
    def scope_dir(self) -> Path:
        return self.input_dir / STAGING_ROOT_NAME / self.scope

    def _ensure_scope_dir(self) -> Path:
        for directory in (self.input_dir, self.input_dir / STAGING_ROOT_NAME, self.scope_dir):
            if directory.is_symlink():
                raise ValueError(f"Refusing to stage through symlinked directory: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(f"Staging directory is not a real directory: {directory}")
        # Constructed path must stay under the input directory.
        resolved_input = self.input_dir.resolve()
        if resolved_input not in self.scope_dir.resolve().parents:
            raise ValueError(f"Staging directory escapes input directory: {self.scope_dir}")
        return self.scope_dir

    def stage(self, ref: Any) -> Tuple[str, Dict[str, Any]]:
        """Stage one reference; return (LoadImage name, stats)."""
        started = time.monotonic()
        fmt = validate_ref_image(ref)
        ext = _FORMAT_EXT[fmt]
        pil_bytes: Optional[bytes] = None
        if isinstance(ref, (str, Path)):
            sha, size = _hash_file(Path(ref))
        else:
            pil_bytes = _pil_legacy_bytes(ref)
            sha = hashlib.sha256(pil_bytes).hexdigest()
            size = len(pil_bytes)
        scope_dir = self._ensure_scope_dir()
        dest = scope_dir / f"qwen21_ref_{sha}{ext}"
        name = f"{STAGING_ROOT_NAME}/{self.scope}/{dest.name}"
        stats: Dict[str, Any] = {
            "mode": MODE_STABLE,
            "scope": self.scope,
            "sha256": sha,
            "bytes": size,
            "staged_name": name,
            "reused": False,
            "bytes_copied": 0,
        }
        with _lock_for(dest):
            if dest.is_symlink():
                raise ValueError(f"Refusing to use symlinked staged reference: {dest}")
            if dest.is_file():
                existing_sha, existing_size = _hash_file(dest)
                if existing_sha == sha and existing_size == size:
                    stats["reused"] = True
                    try:
                        os.utime(dest, None)  # LRU touch; content/name unchanged
                    except OSError:
                        pass
                    stats["staging_sec"] = round(time.monotonic() - started, 6)
                    _register_active(scope_dir, dest.name)
                    return name, stats
                # Corrupt/tampered staged file: fall through and atomically
                # replace it with verified bytes (self-heal, never serve it).
            tmp = scope_dir / f".tmp-{os.getpid()}-{uuid.uuid4().hex}"
            try:
                copied_sha, copied = self._write_temp(ref, pil_bytes, tmp)
                if copied_sha != sha or copied != size:
                    raise ValueError(
                        "Reference image changed while staging; refusing to stage "
                        "bytes that do not match their content-addressed name."
                    )
                if dest.is_symlink():
                    raise ValueError(f"Refusing to replace symlinked staged reference: {dest}")
                os.replace(tmp, dest)
            finally:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            stats["bytes_copied"] = size
        stats["staging_sec"] = round(time.monotonic() - started, 6)
        _register_active(scope_dir, dest.name)
        return name, stats

    @staticmethod
    def _write_temp(ref: Any, pil_bytes: Optional[bytes], tmp: Path) -> Tuple[str, int]:
        digest = hashlib.sha256()
        total = 0
        with tmp.open("xb") as out:
            if pil_bytes is not None:
                out.write(pil_bytes)
                digest.update(pil_bytes)
                total = len(pil_bytes)
            else:
                with Path(ref).open("rb") as src:
                    while True:
                        chunk = src.read(_CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        total += len(chunk)
            out.flush()
            os.fsync(out.fileno())
        return digest.hexdigest(), total

    def release(self, names: List[str]) -> None:
        """Mark this scope's staged files known-inactive (job finished)."""
        release_staged(self.scope_dir, names)

    def evict_stale(self, active_names: List[str]) -> Dict[str, Any]:
        """Bound scope disk use without ever deleting a live reference.

        Only files that are known inactive -- staged by this process and
        explicitly released after their job finished -- stale, and over
        the cap are removed, oldest first. Active files (staged, not yet
        released: their job may still be queued/running however old the
        file is), unknown-status files (other process/restart), the
        current call's files, fresh files, symlinks, non-staging files
        and other scopes are preserved; the cap stays soft for them.
        """
        result = {"evicted_files": 0, "evicted_bytes": 0, "scope_bytes": 0,
                  "preserved_active_files": 0, "preserved_unknown_files": 0}
        scope_dir = self.scope_dir
        if scope_dir.is_symlink() or not scope_dir.is_dir():
            return result
        active = {Path(name).name for name in active_names}
        now = time.time()
        entries = []
        total = 0
        for entry in scope_dir.iterdir():
            if entry.is_symlink() or not entry.is_file():
                continue
            if not _FILE_RE.match(entry.name):
                continue
            try:
                stat = entry.stat()
            except OSError:
                continue
            total += stat.st_size
            entries.append((stat.st_mtime, entry, stat.st_size))
        result["scope_bytes"] = total
        if total <= self.max_bytes:
            return result
        for mtime, entry, size in sorted(entries):
            if total <= self.max_bytes:
                break
            if entry.name in active or now - mtime < self.stale_after_sec:
                continue
            status = _job_status(scope_dir, entry.name)
            if status != "released":
                # Age > stale threshold is not proof the job is done.
                result[f"preserved_{status}_files"] += 1
                continue
            try:
                entry.unlink()
            except OSError:
                continue
            with _JOB_STATUS_GUARD:
                _JOB_STATUS.pop((str(scope_dir.absolute()), entry.name), None)
            total -= size
            result["evicted_files"] += 1
            result["evicted_bytes"] += size
        result["scope_bytes"] = total
        return result
