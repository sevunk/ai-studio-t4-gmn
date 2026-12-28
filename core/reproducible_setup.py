"""S1 reproducible setup: pinned upstream checkouts + guarded pip installs.

Pure stdlib. Never deletes, hard-resets, or overwrites a foreign/dirty
checkout; existing installs that are not Studio-managed fail closed.
"""
from __future__ import annotations
import functools, importlib.metadata as md, json, re, subprocess, sys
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

# --- S1.2 projected dependency gate -------------------------------------
# Overlay installed metadata with the pip dry-run report and evaluate every
# active requirement (marker-aware) BEFORE installing, so a pin that breaks
# a preinstalled package (datasets/numba/ydf in S2) aborts pre-install
# instead of failing the final pip check after the fact.

def _version_key(v):
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"malformed version {v!r}")
    s = v.strip().lower().split("+", 1)[0]
    m = re.fullmatch(r"(?:(\d+)!)?(\d+(?:\.\d+)*)"
                     r"(?:[-_.]?(a|alpha|b|beta|c|rc|pre|preview)[-_.]?(\d*))?"
                     r"(?:[-_.]?post[-_.]?(\d*))?(?:[-_.]?dev[-_.]?(\d*))?", s)
    if not m:
        raise ValueError(f"malformed version {v!r}")
    epoch, release, pre, pre_n, post, dev = m.groups()
    rel = tuple(int(x) for x in release.split("."))
    while rel and rel[-1] == 0:
        rel = rel[:-1]
    pre_rank = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2,
                "pre": 2, "preview": 2}
    if pre is None and post is None and dev is not None:
        phase = (0, 0)          # 1.0.devN sorts before any prerelease
    elif pre is not None:
        phase = (1, pre_rank[pre])
    elif post is None:
        phase = (2, 0)          # final
    else:
        phase = (3, 0)          # post
    return (int(epoch or 0), rel, phase, int(pre_n or 0),
            int(post or 0) if post is not None else -1,
            0 if dev is not None else 1, int(dev or 0))

def _spec_ok(version, spec):
    """Evaluate one PEP 440 specifier clause; malformed raises ValueError."""
    m = re.fullmatch(r"(===|==|!=|<=|>=|~=|<|>)\s*([^\s,;]+)", spec.strip())
    if not m:
        raise ValueError(f"malformed specifier {spec!r}")
    op, want = m.groups()
    if op == "===":
        return version.lower() == want.lower()
    if want.endswith(".*"):
        if op not in ("==", "!="):
            raise ValueError(f"malformed specifier {spec!r}")
        prefix = want[:-2].lower().split(".")
        got = version.lower().split("+", 1)[0].split(".")[:len(prefix)]
        # strip prerelease suffixes from the compared release segments
        got = [re.match(r"\d+", g).group(0) if re.match(r"\d+", g) else g
               for g in got]
        hit = got == prefix
        return hit if op == "==" else not hit
    kv, kw = _version_key(version), _version_key(want)
    if op == "==":
        # local version ignored unless the specifier carries one
        if "+" in want:
            return version.lower() == want.lower()
        return kv == kw
    if op == "!=":
        return kv != kw
    if op == "<":
        return kv < kw
    if op == "<=":
        return kv <= kw
    if op == ">":
        return kv > kw
    if op == ">=":
        return kv >= kw
    # ~= compatible release: >= want, == prefix of want minus last segment
    if kv < kw:
        return False
    rel = want.lower().split("+", 1)[0]
    rel = re.match(r"(?:\d+!)?(\d+(?:\.\d+)*)", rel).group(1).split(".")
    if len(rel) < 2:
        raise ValueError(f"malformed specifier {spec!r}")
    return _spec_ok(version, "==" + ".".join(rel[:-1]) + ".*")

def _marker_env(extra=""):
    import platform
    return {
        "os_name": __import__("os").name, "sys_platform": sys.platform,
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "platform_machine": platform.machine(),
        "platform_python_implementation": platform.python_implementation(),
        "python_version": ".".join(map(str, sys.version_info[:2])),
        "python_full_version": ".".join(map(str, sys.version_info[:3])),
        "implementation_name": sys.implementation.name,
        "implementation_version": ".".join(map(str, sys.version_info[:3])),
        "extra": extra,
    }

_VERSION_MARKERS = {"python_version", "python_full_version",
                    "implementation_version"}

@functools.lru_cache(maxsize=None)
def _marker_ok(marker, extra=""):
    """Evaluate an environment marker; malformed raises ValueError."""
    if marker is None or not str(marker).strip():
        return True
    env = _marker_env(extra)
    tokens = re.findall(r'"[^"]*"|\'[^\']*\'|\(|\)|===|==|!=|<=|>=|<|>'
                        r'|[A-Za-z_][A-Za-z0-9_.]*', str(marker))
    if "".join(tokens).replace(" ", "") != re.sub(r"\s+", "", str(marker)):
        raise ValueError(f"malformed marker {marker!r}")
    pos = [0]
    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None
    def take():
        t = peek(); pos[0] += 1; return t
    def operand():
        t = take()
        if t is None:
            raise ValueError(f"malformed marker {marker!r}")
        if t[:1] in "\"'":
            return ("str", t[1:-1])
        if t in env:
            return ("var", t)
        raise ValueError(f"unknown marker variable {t!r}")
    def compare():
        if peek() == "(":
            take(); val = parse_or()
            if take() != ")":
                raise ValueError(f"malformed marker {marker!r}")
            return val
        left = operand()
        op = take()
        if op == "not":
            if take() != "in":
                raise ValueError(f"malformed marker {marker!r}")
            op = "not in"
        if op not in ("==", "!=", "<", "<=", ">", ">=", "===", "in", "not in"):
            raise ValueError(f"malformed marker {marker!r}")
        right = operand()
        lv = env[left[1]] if left[0] == "var" else left[1]
        rv = env[right[1]] if right[0] == "var" else right[1]
        var = left[1] if left[0] == "var" else right[1] if right[0] == "var" else None
        if op in ("in", "not in"):
            hit = lv in rv
            return hit if op == "in" else not hit
        if var in _VERSION_MARKERS and op != "===":
            return _spec_ok(lv, op + rv)
        if op == "===":
            return lv == rv
        if op == "==" and rv.endswith(".*"):
            return _spec_ok(lv, "==" + rv)
        return {"==": lv == rv, "!=": lv != rv, "<": lv < rv,
                "<=": lv <= rv, ">": lv > rv, ">=": lv >= rv}[op]
    def parse_and():
        val = compare()
        while peek() == "and":
            take(); val = compare() and val
        return val
    def parse_or():
        val = parse_and()
        while peek() == "or":
            take(); val = parse_and() or val
        return val
    # 'not' prefix on a parenthesised/comparison expression
    def parse_top():
        if peek() == "not":
            take(); return not parse_top()
        return parse_or()
    val = parse_top()
    if pos[0] != len(tokens):
        raise ValueError(f"malformed marker {marker!r}")
    return val

@functools.lru_cache(maxsize=None)
def _parse_requirement(text):
    """(name, extras, spec_text, marker); malformed raises ValueError."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"malformed requirement {text!r}")
    head, _, marker = text.partition(";")
    m = re.fullmatch(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
                     r"\s*(?:\[([^\]]*)\])?\s*(@.*|\([^;]*\)|(?:[<>=!~][^;]*)?)\s*", head)
    if not m:
        raise ValueError(f"malformed requirement {text!r}")
    name, extras, rest = m.groups()
    extras = tuple(sorted({_norm(e.strip()) for e in (extras or "").split(",")
                           if e.strip()}))
    if extras and any(not re.fullmatch(r"[a-z0-9-]+", e) for e in extras):
        raise ValueError(f"malformed extras in {text!r}")
    rest = rest.strip()
    if rest.startswith("(") and rest.endswith(")"):
        rest = rest[1:-1].strip()  # legacy parenthesised specifier
    if rest.startswith("@"):
        spec = ""  # direct reference: presence/version from the plan itself
    else:
        spec = rest
        for clause in [c for c in spec.split(",") if c.strip()]:
            _spec_ok("0", clause)  # validate syntax (result ignored)
    if marker.strip():
        _marker_ok(marker)  # validate syntax
    return _norm(name), extras, spec, marker.strip()

def _meta_entry(name, version, requires, extras):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("metadata entry missing name")
    _version_key(version)  # malformed version raises
    if requires is None:
        requires = []
    if not isinstance(requires, (list, tuple)) or \
            any(not isinstance(r, str) for r in requires):
        raise ValueError(f"malformed requires_dist for {name}")
    if extras is None:
        extras = []
    if not isinstance(extras, (list, tuple, set)) or \
            any(not isinstance(e, str) for e in extras):
        raise ValueError(f"malformed provides_extra for {name}")
    return {"name": _norm(name), "version": version,
            "requires": list(requires),
            "extras": {_norm(e) for e in extras}}

def installed_metadata() -> dict:
    """Installed dist metadata for the projected gate; malformed raises."""
    state = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if not name:
            raise RuntimeError("Installed distribution without a Name; "
                               "refusing to guess its identity")
        entry = _meta_entry(name, dist.version, dist.requires,
                            dist.metadata.get_all("Provides-Extra") or [])
        prev = state.get(entry["name"])
        if prev and prev["version"] != entry["version"]:
            raise RuntimeError(
                f"Duplicate installed distributions for {entry['name']} "
                f"({prev['version']} and {entry['version']}); refusing to guess")
        if prev:
            prev["requires"] = sorted(set(prev["requires"]) | set(entry["requires"]))
            prev["extras"] |= entry["extras"]
        else:
            state[entry["name"]] = entry
    return state

def _conflicts(state, top_requirements=()):
    """Active-requirement conflicts in a (projected) state.

    Identity is (requirer, target, spec, extras) so a pre-existing
    conflict (e.g. ipython -> jedi) is not re-reported as new when an
    unrelated pin changes. Requested extras are only those explicitly
    demanded by the top-level requirements or by active requirements in
    the graph (fixpoint); installed extras are never invented.
    """
    requested = {}
    def note(name, extras):
        cur = requested.setdefault(name, set())
        new = set(extras) - cur
        cur |= set(extras)
        return bool(new)
    parsed_top = [_parse_requirement(r) for r in top_requirements]
    for name, extras, _spec, _marker in parsed_top:
        note(name, extras)
    found = {}
    def check(requirer, text, extra_ctx):
        name, extras, spec, marker = _parse_requirement(text)
        if not _marker_ok(marker, extra_ctx):
            return False
        changed = note(name, extras)
        target = state.get(name)
        key = (requirer, name, spec, extras)
        if target is None:
            found[key] = f"{requirer} requires {text.strip()} but it is not installed"
        elif spec and not all(_spec_ok(target["version"], c)
                              for c in spec.split(",") if c.strip()):
            found[key] = (f"{requirer} requires {text.strip()} but "
                          f"{name}=={target['version']} is projected")
        elif extras and not set(extras) <= target["extras"]:
            found[key] = (f"{requirer} requires {text.strip()} but {name} "
                          f"does not provide extra(s) "
                          f"{sorted(set(extras) - target['extras'])}")
        return changed
    for name, extras, spec, marker in parsed_top:
        text = name + (f"[{','.join(extras)}]" if extras else "") + spec
        if marker:
            text += f"; {marker}"
        check("<studio>", text, "")
    # Fixpoint: extras demanded by active requirements activate that
    # package's extra-gated requirements in turn.
    for _ in range(len(state) + 2):
        changed = False
        for entry in state.values():
            for extra_ctx in [""] + sorted(requested.get(entry["name"], ())):
                for req in entry["requires"]:
                    if check(entry["name"], req, extra_ctx):
                        changed = True
        if not changed:
            break
    return found

def projected_new_conflicts(report_path: Path, top_requirements=(),
                            installed=None) -> list:
    """New conflicts a dry-run plan would introduce, before installing.

    Malformed report/metadata raises (fail closed); pre-existing
    conflicts are excluded by identity.
    """
    if not report_path.is_file():
        raise RuntimeError(f"pip dry-run report missing: {report_path}; refusing to install")
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"pip dry-run report is malformed JSON: {exc}; refusing to install") from exc
    if not isinstance(data, dict) or not isinstance(data.get("install"), list):
        raise RuntimeError("pip dry-run report malformed: expected object with 'install' list; refusing to install")
    try:
        base = installed if installed is not None else installed_metadata()
        baseline = _conflicts(base)
        projected = {k: dict(v, requires=list(v["requires"]),
                             extras=set(v["extras"])) for k, v in base.items()}
        for item in data["install"]:
            if not isinstance(item, dict) or not isinstance(item.get("metadata"), dict):
                raise ValueError("install item without metadata")
            meta = item["metadata"]
            entry = _meta_entry(meta.get("name"), meta.get("version"),
                                meta.get("requires_dist"),
                                meta.get("provides_extra"))
            projected[entry["name"]] = entry
        after = _conflicts(projected, top_requirements)
    except ValueError as exc:
        raise RuntimeError(f"Malformed dependency metadata/report: {exc}; "
                           "refusing to install") from exc
    return sorted(after[k] for k in after if k not in baseline)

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

    def validate(items):
        """(ok, reason). Protected/malformed raise; resolution failure and
        projected new conflicts return a reason (mandatory aborts on it,
        optional skips with it recorded). Installed metadata is read
        fresh, so optional validation runs against the actual
        post-mandatory state."""
        report = work_dir / "pip-dry-run-report.json"
        if report.exists(): report.unlink()
        dry = _run(base_cmd() + ["--dry-run", "--report", str(report), *items], runner=runner, check=False)
        if dry.returncode != 0:
            return False, "dependency resolution failed"
        bad = audit_pip_report(report, snapshot)  # raises on malformed/missing
        if bad:
            raise RuntimeError("pip plan would install/reinstall protected CUDA runtime: "
                               + "; ".join(bad) + ". Aborting; nothing installed.")
        conflicts = projected_new_conflicts(report, items)
        if conflicts:
            return False, "projected new conflicts: " + "; ".join(conflicts)
        return True, ""

    def install(items) -> bool:
        res = _run(base_cmd() + ["-q", *items], runner=runner, check=False)
        return res.returncode == 0

    if mandatory:
        ok, reason = validate(mandatory)
        if not ok:
            raise RuntimeError(
                f"Mandatory dependency gate failed ({reason}); nothing "
                "installed and no partial retry attempted. Fix the "
                "resolution conflict and re-run.")
        if not install(mandatory):
            raise RuntimeError("Mandatory dependency install failed after validated plan: "
                               + ", ".join(mandatory))
    skip_reasons = {}
    for req in optional_reqs:
        ok, reason = validate([req])  # re-dry-run vs post-mandatory state
        if ok and install([req]):
            continue
        if ok:
            reason = "install failed after validated plan"
        skipped_optional.append(req)
        skip_reasons[req] = reason
        print(f"[WARN] Optional package skipped, recorded: {req} ({reason})", flush=True)
    after_snapshot = protected_snapshot()
    changed = [f"{n} {snapshot.get(n)} -> {after_snapshot.get(n)}" for n in set(snapshot) | set(after_snapshot)
               if snapshot.get(n) != after_snapshot.get(n)]
    if changed:
        raise RuntimeError("Protected CUDA runtime changed during install: " + "; ".join(changed))
    new_conflicts = pip_check(runner) - before_conflicts
    if new_conflicts:
        raise RuntimeError("New pip conflicts introduced: " + "; ".join(sorted(new_conflicts)))
    return {"protected": snapshot, "skipped_optional": skipped_optional,
            "optional_skip_reasons": skip_reasons,
            "preexisting_conflicts": sorted(before_conflicts)}
