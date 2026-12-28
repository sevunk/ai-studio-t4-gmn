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

def _run(cmd, runner=None, check=True):
    runner = runner or (lambda c, **kw: subprocess.run(c, text=True, capture_output=True, **kw))
    print("$ " + " ".join(map(str, cmd)), flush=True)
    return runner([str(c) for c in cmd], check=check)

def load_manifest(root: Path) -> dict:
    data = json.loads((root / "config" / "upstream_manifest.json").read_text(encoding="utf-8"))
    for key in ("comfyui", "comfyui_gguf"):
        sha = data[key]["commit"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError(f"Manifest {key} commit is not a full SHA: {sha!r}")
    return data

def _marker(path: Path) -> Path:
    return path.parent / f".colab-t4-diffusion-managed-{path.name}.json"

def _git(path, *args, runner=None, check=True):
    return _run(["git", "-C", str(path), *args], runner=runner, check=check)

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

def patch_krea2_allowlist(gguf_dir: Path, spec: dict) -> bool:
    """Idempotent local patch, managed checkouts only."""
    marker = _marker(gguf_dir)
    if not marker.is_file():
        raise RuntimeError(f"Refusing to patch unmanaged GGUF checkout {gguf_dir}")
    m = json.loads(marker.read_text(encoding="utf-8"))
    if m.get("commit") != spec["commit"]:
        raise RuntimeError("Refusing to patch GGUF checkout at unexpected commit")
    loader = gguf_dir / "loader.py"
    txt = loader.read_text(encoding="utf-8", errors="ignore")
    if '"krea2"' in txt or "'krea2'" in txt:
        return False
    patched = txt.replace("IMG_ARCH_LIST = {", 'IMG_ARCH_LIST = {"krea2", ', 1)
    if patched == txt:
        raise RuntimeError("GGUF loader.py IMG_ARCH_LIST not found; Krea2 patch cannot apply")
    loader.write_text(patched, encoding="utf-8")
    return True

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
    """Return protected packages the pip plan would install/change."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    bad = []
    for item in data.get("install", []):
        meta = item.get("metadata", {})
        name = _norm(meta.get("name", ""))
        if name in snapshot and meta.get("version") != snapshot[name]:
            bad.append(f"{name} {snapshot[name]} -> {meta.get('version')}")
        elif (name in PROTECTED or name.startswith("nvidia-")) and name not in snapshot:
            bad.append(f"{name} would be newly installed ({meta.get('version')})")
    return bad

def pip_check(runner=None) -> set:
    r = _run([sys.executable, "-m", "pip", "check"], runner=runner, check=False)
    return {l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip() and "No broken" not in l}

def guarded_pip_install(requirements: Iterable[str], *, constraints: list,
                        work_dir: Path, runner=None, optional=()) -> dict:
    """Dry-run + report audit before every install path; same constraints
    for the batch and any per-package retry. Protected CUDA stack changes
    abort before anything is installed."""
    reqs = list(requirements)
    snapshot = protected_snapshot()
    runtime_c = write_runtime_constraints(work_dir / "runtime-protected-constraints.txt", snapshot)
    all_c = [str(runtime_c)] + [str(c) for c in constraints]
    before_conflicts = pip_check(runner)
    failed, skipped_optional = [], []

    def attempt(items):
        report = work_dir / "pip-dry-run-report.json"
        base = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed"]
        for c in all_c: base += ["-c", c]
        dry = _run(base + ["--dry-run", "--report", str(report), *items], runner=runner, check=False)
        if dry.returncode != 0:
            return False, "dry-run resolution failed"
        bad = audit_pip_report(report, snapshot)
        if bad:
            raise RuntimeError("pip plan would change protected CUDA runtime: " + "; ".join(bad) + ". Aborting; nothing installed.")
        res = _run(base + ["-q", *items], runner=runner, check=False)
        return res.returncode == 0, "install failed"

    ok, why = attempt(reqs)
    if not ok:
        print(f"[WARN] Batch install failed ({why}); retrying per package with identical constraints.", flush=True)
        for req in reqs:
            ok1, _ = attempt([req])
            if not ok1:
                name = _norm(re.split(r"[<>=!~ \[]", req)[0])
                if name in {_norm(o) for o in optional}:
                    skipped_optional.append(req)
                    print(f"[WARN] Optional package unavailable, recorded: {req}", flush=True)
                else:
                    failed.append(req)
    after_snapshot = protected_snapshot()
    changed = [f"{n} {snapshot.get(n)} -> {after_snapshot.get(n)}" for n in set(snapshot) | set(after_snapshot)
               if snapshot.get(n) != after_snapshot.get(n)]
    if changed:
        raise RuntimeError("Protected CUDA runtime changed during install: " + "; ".join(changed))
    new_conflicts = pip_check(runner) - before_conflicts
    if new_conflicts:
        raise RuntimeError("New pip conflicts introduced: " + "; ".join(sorted(new_conflicts)))
    if failed:
        raise RuntimeError("Required dependency install failed: " + ", ".join(failed))
    return {"protected": snapshot, "skipped_optional": skipped_optional,
            "preexisting_conflicts": sorted(before_conflicts)}
