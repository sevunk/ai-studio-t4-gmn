# -*- coding: utf-8 -*-
"""
Universal Multi-Connection Downloader (`aria2c` 16-connection + Smart URL Resolver)
Mendukung:
1. Hugging Face (`huggingface.co` / `hf.co`) & ModelScope (`modelscope.cn` / `modelscope.ai`)
   - Auto-rewrite `/blob/`, `/raw/`, `/file/view/` -> `/resolve/`
   - Header `Authorization: Bearer {TOKEN}`
   - Fallback otomatis ke `huggingface_hub.hf_hub_download` (Xet-compatible) jika `aria2c` gagal
   - Git LFS (`git clone --depth 1`) untuk URL repositori penuh
2. Civitai (`civitai.com` & `civitai.red`)
   - Menerima `/api/download/models/xxxx`, `?modelVersionId=xxxx`, atau `/models/xxxx`
   - Pre-flight request (`allow_redirects=False`) dengan `CIVITAI_TOKEN` untuk mendapatkan
     direct pre-signed URL Cloudflare R2/S3 dan nama file dari `Content-Disposition`
3. Custom Rename (`url|nama_kustom.safetensors`) & Anti-HTML Guard (`< 500 KB` HTML check).
"""

import base64
import errno
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urljoin, urlparse

import requests

from config.catalog import (
    BASE_DIR,
    ENGINE_CATALOG,
    MODELS_DIR,
    UPSCALER_CATALOG,
    ModelFileSpec,
    check_file_installed,
    ensure_model_directories,
)

MODEL_EXTENSIONS = (".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".bin")

# Exact official hostnames per provider. Tokens are only ever sent over HTTPS
# to one of these exact hosts (never substring matches, never lookalikes).
PROVIDER_HOSTS: Dict[str, frozenset] = {
    "huggingface": frozenset({"huggingface.co", "hf.co"}),
    "civitai": frozenset({"civitai.com", "civitai.red"}),
    "modelscope": frozenset({"modelscope.cn", "modelscope.ai"}),
}
_REDIRECT_STATUSES = (301, 302, 303, 307, 308)


def provider_for_url(url: str) -> Optional[str]:
    """Return the provider name iff `url` is HTTPS on an exact official host."""
    try:
        parsed = urlparse(url)
        port = parsed.port
    except (ValueError, TypeError):
        return None
    if parsed.scheme != "https" or parsed.username or parsed.password:
        return None
    if port not in (None, 443):
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    for provider, hosts in PROVIDER_HOSTS.items():
        if host in hosts:
            return provider
    return None


def _require_https_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL unduhan harus HTTPS tanpa kredensial tertanam.")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError("URL unduhan mengandung karakter tidak valid.")


class _DiskSpaceError(RuntimeError):
    pass


def _check_space(directory: Path, additional: int, *, failed: bool = False) -> None:
    # free sudah memperhitungkan file lama, .part dan cache yang ada.
    # Jangan mengandalkan penghapusan berkas apa pun untuk mendanai fallback.
    free = shutil.disk_usage(directory).free
    required = additional + max(64 * 1024**2, additional // 50)
    if failed or free < required:
        raise _DiskSpaceError(
            f"Ruang disk tidak cukup di {directory}. "
            f"Perkiraan butuh {required:,} byte termasuk margin, tersedia {free:,} byte."
        )


class UniversalDownloader:
    """Pengunduh model multi-koneksi berbasis aria2c dengan fallback hf_hub_download & Anti-HTML Guard."""

    def __init__(
        self,
        models_root: Path = MODELS_DIR,
        hf_token: str = "",
        civitai_token: str = "",
        modelscope_token: str = "",
    ) -> None:
        self.models_root = models_root
        ensure_model_directories(self.models_root)
        self.hf_token = (hf_token or os.environ.get("HF_TOKEN", "")).strip()
        self.civitai_token = (civitai_token or os.environ.get("CIVITAI_TOKEN", "")).strip()
        self.modelscope_token = (modelscope_token or os.environ.get("MODELSCOPE_TOKEN", "")).strip()

    # -- secret hygiene ---------------------------------------------------
    def _tokens(self) -> Tuple[str, ...]:
        return tuple(t for t in (self.hf_token, self.civitai_token, self.modelscope_token) if t)

    def _redact(self, text: object) -> str:
        out = str(text)
        for tok in self._tokens():
            out = out.replace(tok, "***TOKEN***").replace(quote(tok, safe=""), "***TOKEN***")
        out = re.sub(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)[^\s'\"]+", r"\1***TOKEN***", out)
        out = re.sub(r"(?i)((?:token|api[_-]?key|signature)=)[^&\s'\"]+", r"\1***TOKEN***", out)
        return out

    def _token_for_provider(self, provider: Optional[str]) -> str:
        return {
            "huggingface": self.hf_token,
            "civitai": self.civitai_token,
            "modelscope": self.modelscope_token,
        }.get(provider or "", "")

    def _auth_headers_for(self, url: str) -> Dict[str, str]:
        """Authorization header only for HTTPS on the exact provider host."""
        token = self._token_for_provider(provider_for_url(url))
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _reraise_redacted(self, exc: BaseException) -> BaseException:
        msg = self._redact(exc)
        if msg == str(exc):
            return exc
        try:
            return type(exc)(msg)
        except Exception:
            return RuntimeError(msg)

    # -- path safety --------------------------------------------------------
    def _safe_target_dir(self, target_subdir: str) -> Path:
        rel = Path(str(target_subdir or "").strip())
        if not str(rel) or rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Folder tujuan tidak valid.")
        root = self.models_root.resolve()
        target = (root / rel).resolve()
        if target != root and root not in target.parents:
            raise ValueError("Folder tujuan keluar dari folder model.")
        # Reject pre-existing symlink components that escape the models root.
        cursor = root
        for part in rel.parts:
            cursor = cursor / part
            if cursor.is_symlink() and root not in cursor.resolve().parents and cursor.resolve() != root:
                raise ValueError("Folder tujuan mengandung symlink yang keluar dari folder model.")
        target.mkdir(parents=True, exist_ok=True)
        if target.resolve() != target or (root not in target.resolve().parents and target.resolve() != root):
            raise ValueError("Folder tujuan keluar dari folder model.")
        return target

    @staticmethod
    def _validate_filename(filename: str) -> str:
        name = str(filename or "").strip()
        if (
            not name
            or name in (".", "..")
            or "/" in name
            or "\\" in name
            or "\x00" in name
            or Path(name).name != name
        ):
            raise ValueError("Nama file tujuan tidak valid.")
        return name

    # -- HTTP with credential-safe redirects --------------------------------
    @contextmanager
    def _safe_get(self, url: str, headers: Dict[str, str], timeout: float) -> Iterator:
        """GET following redirects manually.

        The Authorization header is only (re)sent while the target stays
        HTTPS on the exact host set of the provider it belongs to; it is
        stripped on any cross-provider/cross-domain redirect or downgrade.
        """
        _require_https_url(url)
        auth_provider = provider_for_url(url) if "Authorization" in headers else None
        current, current_headers = url, dict(headers)
        for _ in range(9):
            try:
                cm = requests.get(current, headers=current_headers, stream=True,
                                  allow_redirects=False, timeout=timeout)
                resp = cm.__enter__()
            except Exception as exc:
                raise self._reraise_redacted(exc) from None
            status = getattr(resp, "status_code", None)
            location = resp.headers.get("Location") if hasattr(resp, "headers") else None
            if isinstance(status, int) and status in _REDIRECT_STATUSES and isinstance(location, str):
                try:
                    resp.close()
                finally:
                    cm.__exit__(None, None, None)
                current = urljoin(current, location)
                _require_https_url(current)
                if provider_for_url(current) != auth_provider:
                    current_headers = {k: v for k, v in current_headers.items()
                                       if k.lower() != "authorization"}
                continue
            try:
                yield resp
            finally:
                try:
                    resp.close()
                finally:
                    cm.__exit__(None, None, None)
            return
        raise RuntimeError("Terlalu banyak redirect saat mengunduh.")

    def _resolve_redirects_for_aria2(self, url: str, headers: Dict[str, str]) -> Optional[str]:
        """Pre-resolve an authenticated URL so aria2c never receives the token.

        aria2c forwards custom headers across redirects, so the token must
        not be handed to it. Returns the final (signed) URL to fetch without
        credentials, or None to skip aria2c and use the streaming fallback.
        """
        try:
            probe_headers = {**headers, "Range": "bytes=0-0"}
            with self._safe_get(url, probe_headers, timeout=60) as resp:
                status = getattr(resp, "status_code", None)
                if isinstance(status, int) and status >= 400:
                    return None
                final = getattr(resp, "url", None)
                return final if isinstance(final, str) and final else url
        except Exception as exc:
            print(f"[WARN] Resolusi redirect gagal: {self._redact(exc)}", flush=True)
            return None

    def _run_cmd(
        self,
        cmd: List[str],
        *,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        printable = self._redact(" ".join(map(str, cmd)))
        print(f"$ {printable}", flush=True)
        try:
            return subprocess.run(
                list(map(str, cmd)),
                cwd=str(cwd) if cwd else None,
                env=env,
                check=check,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Perintah gagal (exit {exc.returncode}): {printable}"
            ) from None

    @staticmethod
    def parse_entries(raw_str: str) -> List[str]:
        """Memisahkan daftar URL yang dipisahkan koma, titik koma, atau baris baru."""
        if not raw_str or not raw_str.strip():
            return []
        return [item.strip() for item in re.split(r"[,\n;]+", raw_str) if item.strip()]

    @staticmethod
    def validate_anti_html(filepath: Path, source_url: str = "") -> None:
        """
        Validasi Anti-HTML:
        Jika file hasil unduhan berukuran < 500 KB dan 512 byte pertamanya mengandung
        `<!doctype html` atau `<html` (halaman login/error), hapus file tersebut dan
        lemparkan RuntimeError yang jelas bahwa Token diperlukan.
        """
        if not filepath.is_file():
            raise RuntimeError(f"File hasil unduhan tidak ditemukan: {filepath}")

        fsize = filepath.stat().st_size
        if fsize < 500_000:
            head_bytes = filepath.read_bytes()[:512].lower()
            if (
                b"<!doctype html" in head_bytes
                or b"<html" in head_bytes
                or b"unauthorized" in head_bytes
                or b"access denied" in head_bytes
            ):
                filepath.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Unduhan gagal untuk '{source_url or filepath.name}': Server mengembalikan halaman "
                    "HTML/Login (bukan bobot model). Pastikan HF_TOKEN / CIVITAI_TOKEN / MODELSCOPE_TOKEN "
                    "yang valid sudah diisi untuk model gated/early-access."
                )

    def resolve_civitai_direct_url(self, url_part: str) -> Tuple[str, Optional[str]]:
        """Resolve a Civitai page/API URL to a direct pre-signed URL.

        The token travels only in the Authorization header to the exact
        civitai.com / civitai.red host over HTTPS — never in the query
        string, and never across a redirect to another domain.
        """
        if provider_for_url(url_part) != "civitai":
            raise ValueError("URL Civitai harus HTTPS pada host resmi civitai.com/civitai.red.")
        parsed = urlparse(url_part)
        host = (parsed.hostname or "").lower()
        qs = parse_qs(parsed.query)
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AIStudioT4/1.0",
                   **self._auth_headers_for(url_part)}

        if "/models/" in parsed.path and "/api/download/" not in parsed.path:
            if qs.get("modelVersionId"):
                ver_id = qs["modelVersionId"][0]
                if not str(ver_id).isdigit():
                    raise ValueError("modelVersionId Civitai tidak valid.")
                api_url = f"https://{host}/api/download/models/{ver_id}"
            else:
                m = re.search(r"/models/(\d+)", parsed.path)
                if not m:
                    raise ValueError("URL Civitai tidak memiliki ID model yang valid.")
                with self._safe_get(f"https://{host}/api/v1/models/{m.group(1)}",
                                    headers, timeout=20) as info_resp:
                    if info_resp.status_code in (401, 403):
                        raise RuntimeError(
                            f"Civitai menolak akses metadata model ({info_resp.status_code}). "
                            "Isi CIVITAI_TOKEN (API Key) di Cell 2 atau Colab Secrets.")
                    try:
                        info_resp.raise_for_status()
                        versions = info_resp.json().get("modelVersions", [])
                    except Exception as exc:
                        raise self._reraise_redacted(exc) from None
                if not versions:
                    raise ValueError("Tidak ditemukan modelVersions pada URL Civitai.")
                api_url = f"https://{host}/api/download/models/{int(versions[0]['id'])}"
        else:
            # Strip any user-supplied token parameter; auth is header-only.
            api_url = parsed._replace(
                query="&".join(kv for kv in parsed.query.split("&")
                               if kv and not kv.lower().startswith("token="))).geturl()

        # Pre-flight without following the redirect: the Location target is
        # fetched later without credentials.
        try:
            cm = requests.get(api_url, headers=headers, stream=True,
                              allow_redirects=False, timeout=25)
            resp = cm.__enter__()
        except Exception as exc:
            raise self._reraise_redacted(exc) from None
        try:
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Civitai menolak unduhan (HTTP {resp.status_code}). "
                    "Pastikan CIVITAI_TOKEN (API Key dari civitai.com/user/account) valid.")
            if resp.status_code in _REDIRECT_STATUSES and "Location" in resp.headers:
                direct_url = urljoin(api_url, resp.headers["Location"])
                _require_https_url(direct_url)
            else:
                direct_url = api_url

            detected_filename: Optional[str] = None
            cd = resp.headers.get("Content-Disposition", "")
            m_cd = re.search(r"filename\*?=(?:UTF-8'')?[\"']?([^\"';\r\n]+)", cd, flags=re.IGNORECASE)
            if m_cd:
                detected_filename = Path(unquote(m_cd.group(1).strip())).name
            if not detected_filename:
                redir_qs = parse_qs(urlparse(direct_url).query)
                for key in ("response-content-disposition", "filename"):
                    if redir_qs.get(key):
                        m_q = re.search(r"filename=[\"']?([^\"';\r\n]+)",
                                        unquote(redir_qs[key][0]), flags=re.IGNORECASE)
                        if m_q:
                            detected_filename = Path(m_q.group(1).strip()).name
                            break
            if not detected_filename:
                clean_p = Path(unquote(urlparse(direct_url).path)).name
                if any(clean_p.lower().endswith(ext) for ext in MODEL_EXTENSIONS):
                    detected_filename = clean_p
        finally:
            try:
                resp.close()
            finally:
                cm.__exit__(None, None, None)
        return direct_url, detected_filename

    def _try_hf_hub_fallback(self, download_url: str, final_path: Path) -> bool:
        """
        Jika URL berasal dari Hugging Face (`huggingface.co/{org}/{repo}/resolve/{rev}/{path}`)
        dan `aria2c` gagal (mis. karena redirect Xet/CDN), unduh menggunakan `hf_hub_download`.
        """
        if provider_for_url(download_url) != "huggingface":
            return False
        m = re.match(
            r"^https://(?:huggingface\.co|hf\.co)/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$",
            download_url.split("?")[0],
        )
        if not m:
            return False
        repo_id, revision, filename_in_repo = m.group(1), m.group(2), m.group(3)
        directory = final_path.parent
        size = 0
        try:
            from huggingface_hub import constants, get_hf_file_metadata, hf_hub_download, try_to_load_from_cache

            token = self.hf_token or None
            meta = get_hf_file_metadata(download_url, token=token)
            if not meta.size or meta.size <= 0:
                print("[WARN] Ukuran HF belum terverifikasi. Periksa respons HTTP langsung.", flush=True)
                return False
            size = meta.size
            revision = meta.commit_hash or revision
            cached = try_to_load_from_cache(repo_id, filename_in_repo, revision=revision)
            if isinstance(cached, str) and Path(cached).stat().st_size == size:
                dl_cached = cached
            else:
                cache = Path(constants.HF_HUB_CACHE).expanduser()
                while not cache.exists() and cache != cache.parent:
                    cache = cache.parent
                if cache.stat().st_dev == directory.stat().st_dev:
                    _check_space(directory, 2 * size)  # blob Hub dan salinan sementara
                else:
                    _check_space(directory, size)
                    _check_space(cache, size)
                print(f"[FALLBACK] Mengunduh via huggingface_hub ({repo_id} -> {filename_in_repo})...", flush=True)
                directory = cache
                dl_cached = hf_hub_download(repo_id=repo_id, filename=filename_in_repo,
                                            revision=revision, token=token)
                if Path(dl_cached).stat().st_size != size:
                    return False

            directory = final_path.parent
            _check_space(directory, size)
            shutil.copy2(dl_cached, final_path)
            return final_path.is_file()
        except _DiskSpaceError:
            raise
        except Exception as exc:
            if getattr(exc, "errno", None) == errno.ENOSPC:
                _check_space(directory, size, failed=True)
            print(f"[WARN] Fallback hf_hub_download gagal: {self._redact(exc)}", flush=True)
            return False

    def _download_with_aria2c(
        self,
        download_url: str,
        target_dir: Path,
        filename: str,
        extra_headers: Optional[List[str]] = None,
        min_bytes: int = 0,
    ) -> Path:
        """Menjalankan aria2c 16-koneksi dengan fallback otomatis ke hf_hub_download & requests streaming."""
        _require_https_url(download_url)
        filename = self._validate_filename(filename)
        target_dir.mkdir(parents=True, exist_ok=True)
        if target_dir.is_symlink():
            raise ValueError("Folder tujuan adalah symlink.")
        final_path = target_dir / filename
        for guard in (final_path, target_dir / f"{filename}.part",
                      Path(str(target_dir / f"{filename}.part") + ".aria2"),
                      Path(str(final_path) + ".aria2")):
            if guard.is_symlink():
                raise ValueError(f"Menolak menulis melalui symlink: {guard.name}")

        part = target_dir / f"{filename}.part"
        control = Path(f"{part}.aria2")
        legacy_control = Path(f"{final_path}.aria2")
        aria_ok = False
        # Lindungi juga pasangan resume lama saat aria2c tidak tersedia.
        if legacy_control.is_file() and final_path.is_file():
            if part.exists() or control.exists():
                raise RuntimeError(f"Dua unduhan parsial untuk '{filename}'. Periksa file resume sebelum melanjutkan.")
            final_path.rename(part)
            try:
                legacy_control.rename(control)
            except OSError:
                part.rename(final_path)
                raise
        if shutil.which("aria2c"):
            aria_cmd = [
                "aria2c",
                "--console-log-level=warn",
                "--summary-interval=5",
                "-c",
                "-x",
                "16",
                "-s",
                "16",
                "-k",
                "1M",
                "--max-tries=5",
                "--retry-wait=3",
                "--allow-overwrite=true",
                "--auto-file-renaming=false",
                "--content-disposition-default-utf8=true",
                "-d",
                str(target_dir),
                "-o",
                part.name,
            ]
            # Never hand credentials to aria2c (it forwards custom headers
            # across redirects). Pre-resolve to the signed final URL first.
            auth_headers = self._auth_headers_for(download_url)
            aria_url = download_url
            if auth_headers:
                aria_url = self._resolve_redirects_for_aria2(download_url, auth_headers)
            if aria_url:
                aria_cmd.append(aria_url)
                res = self._run_cmd(aria_cmd, check=False)
                aria_ok = res.returncode == 0 and part.is_file() and not control.exists()

        # Pisahkan fallback dari data resume aria2. Publikasikan hanya setelah validasi.
        if not aria_ok:
            # Batas bawah saja. Ukuran sumber diperiksa sebelum transfer masing-masing.
            _check_space(target_dir, min_bytes)
        with tempfile.TemporaryDirectory(dir=target_dir) as tmp:
            candidate = part if aria_ok else Path(tmp) / part.name
            if not aria_ok and not self._try_hf_hub_fallback(download_url, candidate):
                print(f"[FALLBACK] Mengunduh {filename} via requests stream...", flush=True)
                req_headers = {"User-Agent": "Mozilla/5.0 AIStudioT4/1.0",
                               "Accept-Encoding": "identity",
                               **self._auth_headers_for(download_url)}
                with self._safe_get(download_url, req_headers, timeout=120) as r:
                    r.raise_for_status()
                    length = r.headers.get("Content-Length")
                    encoded = r.headers.get("Content-Encoding", "identity").lower() != "identity"
                    expected = int(length) if not encoded and length is not None else None
                    if r.status_code == 206 or (expected is not None and expected < max(1, min_bytes)):
                        raise RuntimeError(f"Respons HTTP tidak lengkap untuk '{filename}'.")
                    if expected is None:
                        print("[WARN] Ukuran sumber belum terverifikasi. Ruang disk diperiksa per blok.", flush=True)
                    _check_space(target_dir, expected or max(min_bytes, 1024**2))
                    try:
                        with open(candidate, "wb") as fh:
                            for chunk in r.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    if expected is None:
                                        _check_space(target_dir, len(chunk))
                                    elif fh.tell() + len(chunk) > expected:
                                        raise RuntimeError(f"Respons HTTP terlalu besar untuk '{filename}'.")
                                    fh.write(chunk)
                    except OSError as exc:
                        if exc.errno == errno.ENOSPC:
                            _check_space(target_dir, expected or min_bytes, failed=True)
                        raise
                    if expected is not None and candidate.stat().st_size != expected:
                        raise RuntimeError(f"Respons HTTP tidak lengkap untuk '{filename}'.")

            self.validate_anti_html(candidate, source_url=download_url)
            actual = candidate.stat().st_size
            if actual < max(1, min_bytes):
                raise RuntimeError(
                    f"File '{filename}' belum lengkap ({actual:,} bytes < minimal {max(1, min_bytes):,} bytes). "
                    "Silakan ulangi unduhan untuk melanjutkan (resume)."
                )
            candidate.replace(final_path)
        legacy_control.unlink(missing_ok=True)
        return final_path

    def download_spec(self, spec: ModelFileSpec) -> Path:
        """
        Mengunduh satu `ModelFileSpec` jika belum ada di disk atau ukurannya < `spec.min_bytes`.
        Mendukung *shared files* lintas folder/engine secara otomatis.
        """
        already_ok, existing_path = check_file_installed(spec, self.models_root)
        if already_ok and existing_path is not None:
            size_gb = existing_path.stat().st_size / (1024**3)
            print(
                f"[CACHE] {spec.filename} sudah tersedia ({size_gb:.2f} GB) di {existing_path}.",
                flush=True,
            )
            return existing_path

        target_dir = self._safe_target_dir(spec.subdir)
        print(f"⬇️ Mengunduh [{spec.description or spec.filename}] -> {spec.rel_path} ...", flush=True)
        extra_headers: List[str] = []

        path = self._download_with_aria2c(
            download_url=spec.url,
            target_dir=target_dir,
            filename=spec.filename,
            extra_headers=extra_headers,
            min_bytes=spec.min_bytes,
        )
        size_mb = path.stat().st_size / (1024**2)
        print(f"✅ Selesai: {path.name} ({size_mb:,.1f} MB)", flush=True)
        return path

    def download_engine(self, engine_id: str, te_vae_only: bool = False) -> List[Path]:
        """
        Mengunduh file untuk `engine_id`.
        Jika `te_vae_only=True`, hanya mengunduh Text Encoder, VAE, dan CLIP Vision (tanpa UNet/Diffusion & LoRA).
        """
        if engine_id not in ENGINE_CATALOG:
            raise KeyError(f"Engine '{engine_id}' tidak ditemukan di katalog.")
        specs: List[ModelFileSpec] = ENGINE_CATALOG[engine_id]["files"]  # type: ignore[assignment]
        if te_vae_only:
            specs = [s for s in specs if s.role in ("text_encoder", "vae", "clip_vision")]
        downloaded_paths: List[Path] = []
        for spec in specs:
            downloaded_paths.append(self.download_spec(spec))
        return downloaded_paths

    def download_upscaler(self, upscaler_name: str) -> Path:
        """Mengunduh model upscaler berdasarkan namanya di UPSCALER_CATALOG."""
        if upscaler_name not in UPSCALER_CATALOG:
            raise KeyError(f"Upscaler '{upscaler_name}' tidak terdaftar di UPSCALER_CATALOG.")
        return self.download_spec(UPSCALER_CATALOG[upscaler_name])

    def _download_git_repo(self, clone_url: str, target_dir: Path,
                           custom_filename: Optional[str]) -> List[Path]:
        """Clone an HTTPS Git LFS repo into unique staging; publish safely.

        Credentials travel only via a host-scoped extraHeader in the child
        environment — never in the clone URL, argv, logs, or .git/config.
        """
        _require_https_url(clone_url)
        provider = provider_for_url(clone_url)
        host = (urlparse(clone_url).hostname or "").lower()
        env = os.environ.copy()
        env["GIT_LFS_SKIP_SMUDGE"] = "0"
        env["GIT_TERMINAL_PROMPT"] = "0"
        token = self._token_for_provider(provider)
        if token:
            if provider == "modelscope":
                basic = base64.b64encode(f"oauth2:{token}".encode()).decode()
                header = f"Authorization: Basic {basic}"
            else:
                header = f"Authorization: Bearer {token}"
            env["GIT_CONFIG_COUNT"] = "1"
            env["GIT_CONFIG_KEY_0"] = f"http.https://{host}/.extraHeader"
            env["GIT_CONFIG_VALUE_0"] = header

        staging_root = self.models_root / ".git-lfs-staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        if staging_root.is_symlink():
            raise ValueError("Folder staging Git adalah symlink.")
        tmp_dir = Path(tempfile.mkdtemp(prefix="clone-", dir=staging_root))
        moved_files: List[Path] = []
        try:
            print(f"🔄 Meng-clone repositori via Git LFS: {self._redact(clone_url)} ...", flush=True)
            self._run_cmd(["git", "-c", "credential.helper=", "clone", "--depth", "1",
                           "--", clone_url, str(tmp_dir)], env=env)
            candidates = sorted(
                (f for ext in MODEL_EXTENSIONS for f in tmp_dir.rglob(f"*{ext}")),
                key=lambda f: str(f.relative_to(tmp_dir)))
            used_names = set()
            for f in candidates:
                if f.is_symlink() or not f.is_file() or f.stat().st_size <= 10_000:
                    continue
                if tmp_dir.resolve() not in f.resolve().parents:
                    continue
                self.validate_anti_html(f, source_url=clone_url)
                dst_name = (custom_filename if custom_filename and not moved_files
                            else self._validate_filename(f.name))
                dst_name = self._validate_filename(dst_name)
                stem, suffix = Path(dst_name).stem, Path(dst_name).suffix
                unique, n = dst_name, 2
                while unique in used_names or (target_dir / unique).exists() \
                        or (target_dir / unique).is_symlink():
                    unique = f"{stem}__{n}{suffix}"
                    n += 1
                used_names.add(unique)
                dst = target_dir / unique
                shutil.move(str(f), str(dst))
                moved_files.append(dst)
                print(f"  ✔️ Dipindahkan: {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
            if not moved_files:
                raise RuntimeError(
                    "Repositori berhasil di-clone, tetapi tidak ditemukan file model di dalamnya.")
            return moved_files
        finally:
            # Only ever remove the unique staging dir created above.
            if tmp_dir.parent == staging_root and tmp_dir.name.startswith("clone-"):
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def download_custom_url(self, entry: str, target_subdir: str = "loras") -> List[Path]:
        """
        Mengunduh URL kustom dari HuggingFace, ModelScope, Civitai (.com/.red), atau Git LFS repo.
        Mendukung sintaks `https://link-model...|nama_kustom.safetensors`.
        """
        target_dir = self._safe_target_dir(target_subdir)

        custom_filename: Optional[str] = None
        if "|" in entry:
            url_part, custom_filename = [x.strip() for x in entry.split("|", 1)]
            if custom_filename:
                custom_filename = self._validate_filename(custom_filename)
        else:
            url_part = entry.strip()

        raw_url = url_part.removeprefix("git+")
        _require_https_url(raw_url)
        parsed = urlparse(raw_url)
        host = (parsed.hostname or "").lower()
        provider = provider_for_url(raw_url)
        path_parts = [p for p in parsed.path.strip("/").split("/") if p]

        # 1. Deteksi apakah URL adalah repositori Git LFS penuh
        is_git_repo = url_part.startswith("git+") or raw_url.endswith(".git")
        clone_url = raw_url
        if not is_git_repo and provider == "huggingface" and len(path_parts) == 2 \
                and not any(raw_url.lower().endswith(ext) for ext in MODEL_EXTENSIONS):
            is_git_repo = True
            clone_url = f"https://{host}/{path_parts[0]}/{path_parts[1]}.git"
        elif not is_git_repo and provider == "modelscope" and len(path_parts) == 3 \
                and path_parts[0] == "models":
            is_git_repo = True
            clone_url = f"https://{host}/{path_parts[1]}/{path_parts[2]}.git"

        if is_git_repo:
            if custom_filename:
                custom_filename = re.sub(r"[^A-Za-z0-9._-]", "_", custom_filename)
                if not any(custom_filename.lower().endswith(ext) for ext in MODEL_EXTENSIONS):
                    custom_filename += ".safetensors"
                custom_filename = self._validate_filename(custom_filename)
            return self._download_git_repo(clone_url, target_dir, custom_filename)

        # 2. Direct file download (Hugging Face / ModelScope / Civitai)
        download_url = raw_url
        if provider == "civitai":
            download_url, detected_name = self.resolve_civitai_direct_url(raw_url)
            if not custom_filename and detected_name:
                custom_filename = detected_name
        elif provider == "huggingface":
            download_url = re.sub(r"/(blob|raw)/", "/resolve/", download_url)
        elif provider == "modelscope":
            download_url = re.sub(r"/(blob|file/view)/", "/resolve/", download_url)

        if not custom_filename:
            candidate = Path(unquote(urlparse(download_url).path)).name
            if any(candidate.lower().endswith(ext) for ext in MODEL_EXTENSIONS):
                custom_filename = candidate
            else:
                custom_filename = f"custom_model_{int(time.time())}.safetensors"

        custom_filename = self._validate_filename(
            re.sub(r"[^A-Za-z0-9._-]", "_", custom_filename))
        if custom_filename.startswith("."):
            custom_filename = "_" + custom_filename
        if not any(custom_filename.lower().endswith(ext) for ext in MODEL_EXTENSIONS):
            custom_filename += ".safetensors"

        out_path = self._download_with_aria2c(
            download_url=download_url,
            target_dir=target_dir,
            filename=custom_filename,
            min_bytes=0,
        )
        return [out_path]
