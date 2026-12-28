"""S1 reproducible setup: pinned upstream checkouts + guarded pip installs.

Pure stdlib. Never deletes, hard-resets, or overwrites a foreign/dirty
checkout; existing installs that are not Studio-managed fail closed.
"""
from __future__ import annotations
import importlib.metadata as md, json, re, subprocess, sys
from pathlib import Path
from typing import Callable, Iterable, Optional

PROTECTED = ("torch", "torchvision", "torchaudio", "triton", "xformers")
Runner = Callable[..., subprocess.CompletedProcess]

def _run(cmd, runner=None, check=True, binary=False):
    print("$ " + " ".join(map(str, cmd)), flush=True)
    argv = [str(c) for c in cmd]
    if runner is None:
        return subprocess.run(argv, text=not binary, capture_output=True, check=check)
    if binary:
        # Preserve runner injection: pass text=False when the runner
        # accepts it (subprocess.run-compatible), else call legacy style.
        import inspect
        params = inspect.signature(runner).parameters
        if "text" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD
                                   for p in params.values()):
            return runner(argv, check=check, text=False)
    return runner(argv, check=check)

def load_manifest(root: Path) -> dict:
    data = json.loads((root / "config" / "upstream_manifest.json").read_text(encoding="utf-8"))
    for key in ("comfyui", "comfyui_gguf"):
        sha = data[key]["commit"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError(f"Manifest {key} commit is not a full SHA: {sha!r}")
    return data

def _marker(path: Path) -> Path:
    return path.parent / f".colab-t4-diffusion-managed-{path.name}.json"

def _git(path, *args, runner=None, check=True, binary=False):
    return _run(["git", "-C", str(path), *args], runner=runner, check=check,
                binary=binary)

def _head(path, runner=None):
    r = _git(path, "rev-parse", "HEAD", runner=runner, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""

def _dirty(path, runner=None, allowed=()):
    r = _git(path, "status", "--porcelain", runner=runner, check=False)
    if r.returncode != 0:
        return ["<git status failed>"]
    out = []
    for line in r.stdout.splitlines():
        name = line[3:].strip().strip('"')
        if name not in allowed:
            out.append(line)
    return out

def ensure_managed_checkout(path: Path, spec: dict, *, required_file: str,
                            runner=None, allowed_dirty=()) -> Path:
    """Fresh: fetch exact SHA, verify HEAD, write marker. Existing: only a
    clean Studio-managed checkout at the exact SHA is reused."""
    sha, repo = spec["commit"], spec["repository"]
    marker = _marker(path)
    if path.is_symlink() or marker.is_symlink():
        raise RuntimeError(
            f"Refusing symlinked managed checkout/marker {path}; "
            "replace it with a real directory yourself. Nothing was touched.")
    recovery = (f"Recovery: move {path} aside yourself (nothing was deleted or "
                f"overwritten) and re-run setup, or point the Studio at an empty folder.")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        owned = False
        if marker.is_file():
            try:
                m = json.loads(marker.read_text(encoding="utf-8"))
                owned = m.get("repository") == repo and m.get("commit") == sha
            except Exception:
                owned = False
        if not owned:
            raise RuntimeError(f"{path} exists but is not a Studio-managed checkout of {repo}@{sha}. {recovery}")
        if (path / required_file).is_symlink() or any((path / d).is_symlink() for d in allowed_dirty):
            raise RuntimeError(
                f"Managed checkout {path} contains a symlinked required/patched file; "
                f"refusing to follow it. {recovery}")
        if not (path / required_file).is_file():
            raise RuntimeError(f"Managed checkout {path} is incomplete (missing {required_file}). {recovery}")
        head = _head(path, runner)
        if head != sha:
            raise RuntimeError(f"Managed checkout {path} HEAD {head or 'unknown'} != pinned {sha}; refusing silent upgrade/downgrade. {recovery}")
        dirty = _dirty(path, runner, allowed_dirty)
        if dirty:
            raise RuntimeError(f"Managed checkout {path} has local changes {dirty[:5]}; refusing to overwrite. {recovery}")
        print(f"[OK] Pinned checkout verified: {path} @ {sha[:12]}", flush=True)
        return path
    path.mkdir(parents=True, exist_ok=True)
    try:
        _git(path, "init", "-q", runner=runner)
        _git(path, "remote", "add", "origin", repo, runner=runner)
        _git(path, "fetch", "--depth", "1", "origin", sha, runner=runner)
        _git(path, "checkout", "-q", "--detach", "FETCH_HEAD", runner=runner)
    except Exception as exc:
        raise RuntimeError(f"Clone/fetch of {repo}@{sha} failed ({exc}); no fallback to latest. {recovery}") from exc
    head = _head(path, runner)
    if head != sha or not (path / required_file).is_file():
        raise RuntimeError(f"Fresh checkout verification failed: HEAD={head or 'unknown'} expected {sha}, required {required_file}. {recovery}")
    marker.write_text(json.dumps({"repository": repo, "commit": sha}, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Pinned checkout installed: {path} @ {sha[:12]}", flush=True)
    return path

def _patched_loader(upstream: bytes) -> bytes:
    """Deterministic byte patch: CRLF and every other byte preserved."""
    if b'"krea2"' in upstream or b"'krea2'" in upstream:
        return upstream
    patched = upstream.replace(b"IMG_ARCH_LIST = {",
                               b'IMG_ARCH_LIST = {"krea2", ', 1)
    if patched == upstream:
        raise RuntimeError("GGUF loader.py IMG_ARCH_LIST not found; Krea2 patch cannot apply")
    return patched

def patch_krea2_allowlist(gguf_dir: Path, spec: dict, runner=None) -> bool:
    """Idempotent local patch, managed checkouts only.

    loader.py must byte-match either the upstream blob at HEAD or the
    exact deterministic Krea2 patch of that blob; anything else is a
    user modification and is rejected untouched.
    """
    marker = _marker(gguf_dir)
    loader = gguf_dir / "loader.py"
    if gguf_dir.is_symlink() or marker.is_symlink() or loader.is_symlink():
        raise RuntimeError(
            f"Refusing to patch symlinked GGUF checkout/loader {loader}; "
            "nothing was touched.")
    if not marker.is_file():
        raise RuntimeError(f"Refusing to patch unmanaged GGUF checkout {gguf_dir}")
    m = json.loads(marker.read_text(encoding="utf-8"))
    if m.get("commit") != spec["commit"]:
        raise RuntimeError("Refusing to patch GGUF checkout at unexpected commit")
    current = loader.read_bytes()
    # Binary mode: text mode would translate CRLF in the upstream blob
    # (pin 6ea2651 loader.py has 506 CRLF) and shrink it, breaking the
    # exact byte comparison against the fresh checkout.
    r = _git(gguf_dir, "show", "HEAD:loader.py", runner=runner, check=False,
             binary=True)
    if r.returncode != 0:
        raise RuntimeError("Cannot read upstream loader.py blob (git show HEAD:loader.py failed); refusing to patch")
    upstream = r.stdout.encode("utf-8") if isinstance(r.stdout, str) else r.stdout
    patched = _patched_loader(upstream)
    if current == patched:
        return False
    if current != upstream:
        raise RuntimeError(
            "GGUF loader.py differs from both the upstream blob and the exact "
            "Krea2 patch result; refusing to overwrite user changes")
    loader.write_bytes(patched)
    return True

def check_legacy_gguf_link(legacy: Path, gguf_dir: Path) -> None:
    """Detect a legacy ComfyUI-GGUF dir/symlink conflict without touching it."""
    if legacy.is_symlink():
        try:
            target = legacy.resolve(strict=False)
        except Exception:
            target = None
        if target != gguf_dir.resolve(strict=False):
            raise RuntimeError(
                f"Legacy GGUF symlink {legacy} points elsewhere ({target}); "
                "move it aside yourself and re-run. Nothing was touched.")
    elif legacy.exists():
        raise RuntimeError(
            f"Legacy GGUF directory {legacy} exists alongside {gguf_dir}; "
            "move it aside yourself and re-run. Nothing was touched.")

def legacy_moss_notice(custom_nodes_dir: Path):
    """Legacy moss-image is never auto-deleted; warn and leave it alone."""
    legacy = custom_nodes_dir / "moss-image"
    if legacy.exists() or legacy.is_symlink():
        return (f"[WARN] Legacy moss-image node found at {legacy}; MOSS is native "
                "in pinned ComfyUI. It was NOT deleted; remove it yourself if "
                "it conflicts.")
    return None

def _norm(name): return re.sub(r"[-_.]+", "-", name).lower()

def protected_snapshot() -> dict:
    snap = {}
    for dist in md.distributions():
        name = _norm(dist.metadata["Name"] or "")
        if name in PROTECTED or name.startswith("nvidia-"):
            snap[name] = dist.version
    return snap

def write_runtime_constraints(path: Path, snapshot: dict) -> Path:
    lines = [f"{n}=={v}" for n, v in sorted(snapshot.items())]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path

def audit_pip_report(report_path: Path, snapshot: dict) -> list:
    """Return protected packages the pip plan would install/reinstall.

    Fail closed: a missing or malformed report raises, and ANY install
    action for a protected package is rejected, even at the same version
    (a reinstall can still replace CUDA binaries). pip reports only
    packages it will install, so already-satisfied protected packages
    never appear here.
    """
    if not report_path.is_file():
        raise RuntimeError(f"pip dry-run report missing: {report_path}; refusing to install")
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"pip dry-run report is malformed JSON: {exc}; refusing to install") from exc
    if not isinstance(data, dict) or not isinstance(data.get("install"), list):
        raise RuntimeError("pip dry-run report malformed: expected object with 'install' list; refusing to install")
    bad = []
    for item in data["install"]:
        if not isinstance(item, dict) or not isinstance(item.get("metadata"), dict):
            raise RuntimeError("pip dry-run report malformed: install item without metadata; refusing to install")
        meta = item["metadata"]
        name, version = meta.get("name"), meta.get("version")
        if not isinstance(name, str) or not name.strip() or not isinstance(version, str) or not version.strip():
            raise RuntimeError("pip dry-run report malformed: install item missing name/version; refusing to install")
        n = _norm(name)
        if n in PROTECTED or n.startswith("nvidia-") or n in snapshot:
            bad.append(f"{n} would be installed/reinstalled ({version})")
    return bad

def pip_check(runner=None) -> set:
    r = _run([sys.executable, "-m", "pip", "check"], runner=runner, check=False)
    return {l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip() and "No broken" not in l}

def guarded_pip_install(requirements: Iterable[str], *, constraints: list,
                        work_dir: Path, runner=None, optional=(), mandatory=()) -> dict:
    """Guarded install with identical constraints on every path.

    The whole mandatory set is dry-run validated (report audited) before
    anything installs; if mandatory resolution fails, nothing is
    installed and there is no partial per-package retry. Optional
    packages are separated and attempted individually afterwards;
    failures are recorded, never silently substituted. Any protected
    install/reinstall in a plan aborts before installation.
    """
    reqs = list(requirements)
    # Mandatory wins: a Studio direct dependency that also appears in an
    # upstream "non essential" section (kornia, spandrel) is never
    # downgraded to optional/skippable by name matching.
    optional_names = {_norm(o) for o in optional} - {_norm(m) for m in mandatory}
    def req_name(r): return _norm(re.split(r"[<>=!~ \[]", r)[0])
    mandatory = [r for r in reqs if req_name(r) not in optional_names]
    optional_reqs = [r for r in reqs if req_name(r) in optional_names]
    snapshot = protected_snapshot()
    runtime_c = write_runtime_constraints(work_dir / "runtime-protected-constraints.txt", snapshot)
    all_c = [str(runtime_c)] + [str(c) for c in constraints]
    before_conflicts = pip_check(runner)
    skipped_optional = []

    def base_cmd():
        base = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed"]
        for c in all_c: base += ["-c", c]
        return base

    def validate(items) -> bool:
        report = work_dir / "pip-dry-run-report.json"
        if report.exists(): report.unlink()
        dry = _run(base_cmd() + ["--dry-run", "--report", str(report), *items], runner=runner, check=False)
        if dry.returncode != 0:
            return False
        bad = audit_pip_report(report, snapshot)  # raises on malformed/missing
        if bad:
            raise RuntimeError("pip plan would install/reinstall protected CUDA runtime: "
                               + "; ".join(bad) + ". Aborting; nothing installed.")
        return True

    def install(items) -> bool:
        res = _run(base_cmd() + ["-q", *items], runner=runner, check=False)
        return res.returncode == 0

    if mandatory:
        if not validate(mandatory):
            raise RuntimeError(
                "Mandatory dependency resolution failed; nothing installed and "
                "no partial retry attempted. Fix the resolution conflict and re-run.")
        if not install(mandatory):
            raise RuntimeError("Mandatory dependency install failed after validated plan: "
                               + ", ".join(mandatory))
    for req in optional_reqs:
        if validate([req]) and install([req]):
            continue
        skipped_optional.append(req)
        print(f"[WARN] Optional package unavailable, recorded: {req}", flush=True)
    after_snapshot = protected_snapshot()
    changed = [f"{n} {snapshot.get(n)} -> {after_snapshot.get(n)}" for n in set(snapshot) | set(after_snapshot)
               if snapshot.get(n) != after_snapshot.get(n)]
    if changed:
        raise RuntimeError("Protected CUDA runtime changed during install: " + "; ".join(changed))
    new_conflicts = pip_check(runner) - before_conflicts
    if new_conflicts:
        raise RuntimeError("New pip conflicts introduced: " + "; ".join(sorted(new_conflicts)))
    return {"protected": snapshot, "skipped_optional": skipped_optional,
            "preexisting_conflicts": sorted(before_conflicts)}
