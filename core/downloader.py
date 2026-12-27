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
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
from urllib.parse import parse_qs, quote, quote_plus, unquote, unquote_plus, urljoin, urlparse

import requests

from config.catalog import (
    BASE_DIR,
    ENGINE_CATALOG,
    MODEL_SUBDIRS,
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


# Query keys that carry a provider credential. Provider tokens travel only in
# the Authorization header to the exact provider host; a credential embedded
# in a user URL or a redirect target is rejected before any request is made.
# Keys are compared after repeated percent-decoding and separator removal, so
# encoded spellings cannot slip past. Legitimate signed-CDN parameters are
# allowlisted first and pass through untouched.
_SIGNED_CDN_KEYS = frozenset({
    "sig", "signature", "expires", "expiry", "policy", "keypairid",
    "xamzalgorithm", "xamzcredential", "xamzdate", "xamzexpires",
    "xamzsecuritytoken", "xamzsignedheaders", "xamzsignature",
    "xgoogalgorithm", "xgoogcredential", "xgoogdate", "xgoogexpires",
    "xgoogsignature", "xgoogsignedheaders",
    "responsecontentdisposition", "responsecontenttype", "filename",
    "verify", "download", "modelversionid",
})
_CREDENTIAL_KEYS = frozenset({
    "token", "accesstoken", "authtoken", "refreshtoken", "idtoken",
    "apikey", "apisecret", "clientsecret", "secret", "password", "passwd",
    "authorization", "auth", "bearer", "credentials", "privatekey",
})


def _decode_repeatedly(value: str, *, plus: bool = True) -> str:
    out = value
    for _ in range(6):
        decoded = unquote_plus(out) if plus else unquote(out)
        if decoded == out:
            break
        out = decoded
    return out


def _normalized_key(raw_key: str) -> str:
    key = _decode_repeatedly(raw_key).strip().lower()
    key = key.split("=", 1)[0].split("&", 1)[0].strip()
    return re.sub(r"[^a-z0-9]", "", key)


def _is_credential_key(normalized: str) -> bool:
    if not normalized or normalized in _SIGNED_CDN_KEYS:
        return False
    if normalized in _CREDENTIAL_KEYS:
        return True
    return normalized.endswith(("token", "apikey", "password", "secret"))


def reject_embedded_credentials(url: str, known_tokens: Tuple[str, ...] = ()) -> None:
    """Reject provider credentials embedded anywhere in `url`.

    Checks userinfo, path, query and fragment. Query keys/values are parsed
    and percent-decoded repeatedly; a value containing a configured token is
    rejected under any key name. Signed-CDN signature parameters are not
    provider credentials and are left untouched.
    """
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        raise ValueError("URL unduhan mengandung kredensial tertanam; "
                         "token hanya dikirim lewat header resmi.")
    tokens = [t for t in known_tokens if t]
    decoded_path = _decode_repeatedly(parsed.path, plus=False)
    for tok in tokens:
        if tok in decoded_path or tok in _decode_repeatedly(url, plus=False):
            # A configured token anywhere in the URL (any encoding) is a leak.
            # Signed CDN URLs never contain the provider token itself.
            raise ValueError("URL unduhan mengandung token tertanam; "
                             "token hanya dikirim lewat header resmi.")
    for component in (parsed.query, parsed.fragment):
        if not component:
            continue
        for pair in re.split(r"[&;]", component):
            if not pair:
                continue
            raw_key, _, raw_value = pair.partition("=")
            if _is_credential_key(_normalized_key(raw_key)):
                raise ValueError("URL unduhan mengandung kredensial tertanam; "
                                 "token hanya dikirim lewat header resmi.")
            # Encoded separator inside the key, e.g. ``token%3Dvalue``.
            decoded_pair = _decode_repeatedly(pair)
            if "=" in decoded_pair and _is_credential_key(
                    _normalized_key(decoded_pair.split("=", 1)[0])):
                raise ValueError("URL unduhan mengandung kredensial tertanam; "
                                 "token hanya dikirim lewat header resmi.")
            value = _decode_repeatedly(raw_value)
            if any(tok in value for tok in tokens):
                raise ValueError("URL unduhan mengandung token tertanam; "
                                 "token hanya dikirim lewat header resmi.")


def _source_identity(url: str) -> str:
    """Stable identity of a download source for partial-file binding.

    Volatile signed-CDN parameters are excluded so a refreshed signed URL for
    the same object still matches its own partial; any other query difference
    is a different source.
    """
    parsed = urlparse(url)
    pairs = []
    for pair in re.split(r"[&;]", parsed.query):
        if not pair:
            continue
        raw_key, _, raw_value = pair.partition("=")
        if _normalized_key(raw_key) in _SIGNED_CDN_KEYS:
            continue
        pairs.append((_decode_repeatedly(raw_key), _decode_repeatedly(raw_value)))
    canonical = "\n".join([
        parsed.scheme.lower(),
        (parsed.hostname or "").lower(),
        str(parsed.port or ""),
        _decode_repeatedly(parsed.path, plus=False),
        "&".join(f"{k}={v}" for k, v in sorted(pairs)),
    ])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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

    def _secret_variants(self) -> List[str]:
        variants = set()
        for tok in self._tokens():
            variants.add(tok)
            variants.add(quote(tok, safe=""))
            variants.add(quote_plus(tok, safe=""))
            variants.add(quote(quote(tok, safe=""), safe=""))
            variants.add(tok.encode().hex())
            for plain in (tok, f"oauth2:{tok}", f"x-access-token:{tok}",
                          f"{tok}:", f":{tok}", f"user:{tok}"):
                encoded = base64.b64encode(plain.encode()).decode()
                variants.add(encoded)
                variants.add(encoded.rstrip("="))
                variants.add(base64.urlsafe_b64encode(plain.encode()).decode())
        return sorted((v for v in variants if len(v) >= 8), key=len, reverse=True)

    def _redact(self, text: object) -> str:
        out = str(text)
        for variant in self._secret_variants():
            out = out.replace(variant, "***TOKEN***")
        out = re.sub(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)[^\s'\"]+", r"\1***TOKEN***", out)
        out = re.sub(r"(?i)\b(basic|bearer)\s+[A-Za-z0-9+/=_.\-]{8,}", r"\1 ***TOKEN***", out)
        out = re.sub(r"(?i)(https?://)[^/@\s'\"]+@", r"\1***@", out)
        out = re.sub(
            r"(?i)((?:[a-z0-9_\-]*(?:token|api[_-]?key|password|secret)|signature|sig)=)"
            r"[^&\s'\"]+", r"\1***TOKEN***", out)
        return out

    def _validate_url(self, url: str) -> None:
        """HTTPS, no userinfo, and no embedded provider credential."""
        _require_https_url(url)
        reject_embedded_credentials(url, self._tokens())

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
        # Only the supported model folders from the catalog are valid
        # targets; anything else (nested, unknown, traversal) is refused.
        name = str(target_subdir or "").strip()
        if name not in MODEL_SUBDIRS:
            raise ValueError(
                "Folder tujuan tidak didukung. Pilihan: " + ", ".join(MODEL_SUBDIRS))
        rel = Path(name)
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
        self._validate_url(url)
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
                # Reject embedded credentials in the redirect target before
                # issuing the next request; signed-CDN params pass through.
                self._validate_url(current)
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
                final = final if isinstance(final, str) and final else url
                self._validate_url(final)
                return final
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
            proc = subprocess.Popen(
                list(map(str, cmd)),
                cwd=str(cwd) if cwd else None,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Perintah tidak dapat dijalankan: {printable} ({self._redact(exc)})"
            ) from None
        # Stream progress live, but redact every segment before it reaches
        # the log. Segments end at CR/LF so a secret split across read
        # chunks is still held back until complete; captured output is
        # capped and already redacted.
        captured: List[str] = []
        captured_len = 0
        buffer = b""
        stream = proc.stdout
        read_chunk = getattr(stream, "read1", None) or stream.read
        try:
            while True:
                chunk = read_chunk(65536)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode()
                buffer += chunk
                while True:
                    match = re.search(rb"[\r\n]", buffer)
                    if not match:
                        break
                    segment, buffer = buffer[:match.end()], buffer[match.end():]
                    text = self._redact(segment.decode("utf-8", "replace"))
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    if captured_len < 200_000:
                        captured.append(text)
                        captured_len += len(text)
                if len(buffer) > 65536:  # no delimiter: flush, hold a tail
                    segment, buffer = buffer[:-4096], buffer[-4096:]
                    text = self._redact(segment.decode("utf-8", "replace"))
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    if captured_len < 200_000:
                        captured.append(text)
                        captured_len += len(text)
            if buffer:
                text = self._redact(buffer.decode("utf-8", "replace"))
                sys.stdout.write(text)
                sys.stdout.flush()
                if captured_len < 200_000:
                    captured.append(text)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            try:
                stream.close()
            except Exception:
                pass
        returncode = proc.wait()
        output = "".join(captured)
        if check and returncode != 0:
            tail = output.strip().splitlines()[-5:]
            detail = ("\n" + "\n".join(tail)) if tail else ""
            raise RuntimeError(
                f"Perintah gagal (exit {returncode}): {printable}{detail}"
            ) from None
        return subprocess.CompletedProcess(list(map(str, cmd)), returncode,
                                           stdout=output, stderr="")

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
                safe_source = urlparse(source_url)._replace(
                    query="", fragment="").geturl() if source_url else filepath.name
                raise RuntimeError(
                    f"Unduhan gagal untuk '{safe_source}': Server mengembalikan halaman "
                    "HTML/Login (bukan bobot model). Pastikan HF_TOKEN / CIVITAI_TOKEN / MODELSCOPE_TOKEN "
                    "yang valid sudah diisi untuk model gated/early-access."
                )

    def resolve_civitai_direct_url(self, url_part: str) -> Tuple[str, Optional[str]]:
        """Resolve a Civitai page/API URL to a direct pre-signed URL.

        The token travels only in the Authorization header to the exact
        civitai.com / civitai.red host over HTTPS — never in the query
        string, and never across a redirect to another domain.
        """
        self._validate_url(url_part)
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
            # Embedded credentials were already rejected above; auth is
            # header-only and the remaining query passes through untouched.
            api_url = url_part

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
                self._validate_url(direct_url)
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
        self._validate_url(download_url)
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

    # -- partial-file binding & safe publish --------------------------------
    @staticmethod
    def _sidecar_path(part: Path) -> Path:
        return Path(f"{part}.source.json")

    def _write_sidecar(self, part: Path, identity: str) -> None:
        sidecar = self._sidecar_path(part)
        if sidecar.is_symlink():
            raise ValueError(f"Menolak menulis melalui symlink: {sidecar.name}")
        payload = json.dumps({"version": 1, "source_sha256": identity})
        fd, tmp_name = tempfile.mkstemp(dir=str(part.parent), prefix=".sidecar-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, sidecar)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def _read_sidecar_identity(self, part: Path) -> Optional[str]:
        sidecar = self._sidecar_path(part)
        if sidecar.is_symlink() or not sidecar.is_file():
            return None
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        identity = data.get("source_sha256") if isinstance(data, dict) else None
        return identity if isinstance(identity, str) and identity else None

    def _quarantine_partial(self, part: Path, control: Path,
                            legacy_control: Optional[Path] = None) -> None:
        """Move an unbound/mismatched partial aside; never resume into it
        and never delete the user's bytes."""
        moved = []
        for src in (part, control, self._sidecar_path(part), legacy_control):
            if src is None or src.is_symlink() or not src.exists():
                continue
            n = 1
            while True:
                suffix = ".orphan" if n == 1 else f".orphan-{n}"
                dst = Path(f"{src}{suffix}")
                if not dst.exists() and not dst.is_symlink():
                    break
                n += 1
            src.rename(dst)
            moved.append(dst.name)
        if moved:
            print("[WARN] File parsial dari sumber lain/tidak dikenal "
                  f"dipindahkan, tidak dilanjutkan: {', '.join(moved)}", flush=True)

    @staticmethod
    def _publish_candidate(candidate: Path, final_path: Path,
                           overwrite: bool) -> Path:
        """Publish without clobbering unless overwrite was explicit.

        Conflict policy (same as the Git path): keep the existing file and
        publish as ``name__2.ext``, ``name__3.ext``, ... The name is claimed
        atomically with a hard link so a file appearing mid-publish is
        never overwritten either.
        """
        if overwrite:
            candidate.replace(final_path)
            return final_path
        stem, suffix = final_path.stem, final_path.suffix
        n = 1
        while True:
            dest = final_path if n == 1 else final_path.with_name(
                f"{stem}__{n}{suffix}")
            try:
                os.link(candidate, dest)
            except FileExistsError:
                n += 1
                continue
            except OSError:
                if dest.exists() or dest.is_symlink():
                    n += 1
                    continue
                candidate.replace(dest)
                return dest
            candidate.unlink(missing_ok=True)
            return dest

    def _download_with_aria2c(
        self,
        download_url: str,
        target_dir: Path,
        filename: str,
        extra_headers: Optional[List[str]] = None,
        min_bytes: int = 0,
        overwrite: bool = False,
        allow_legacy_part: bool = False,
    ) -> Path:
        """Menjalankan aria2c 16-koneksi dengan fallback otomatis ke hf_hub_download & requests streaming.

        Conflict policy: an existing final file is never overwritten unless
        ``overwrite=True`` was explicitly requested; otherwise the new file
        is published as ``name__2.ext`` (same policy as Git downloads).
        Catalog downloads pass ``overwrite=True`` plus
        ``allow_legacy_part=True`` so their own incomplete/legacy partials
        still resume and replace. A ``.part`` is resumed only when its
        sidecar binds it to this exact source identity; a mismatched or
        unbound custom partial is quarantined aside, never resumed into.
        """
        self._validate_url(download_url)
        filename = self._validate_filename(filename)
        target_dir.mkdir(parents=True, exist_ok=True)
        if target_dir.is_symlink():
            raise ValueError("Folder tujuan adalah symlink.")
        final_path = target_dir / filename
        part = target_dir / f"{filename}.part"
        for guard in (final_path, part, Path(f"{part}.aria2"),
                      Path(str(final_path) + ".aria2"), self._sidecar_path(part)):
            if guard.is_symlink():
                raise ValueError(f"Menolak menulis melalui symlink: {guard.name}")

        control = Path(f"{part}.aria2")
        legacy_control = Path(f"{final_path}.aria2")
        identity = _source_identity(download_url)
        aria_ok = False
        # Legacy resume pair (final + .aria2 control). Catalog downloads
        # adopt it as their own partial; a custom download must not rename
        # an existing final file away, so only the stray control file is
        # quarantined and the final file stays untouched.
        if legacy_control.is_file() and final_path.is_file():
            if allow_legacy_part:
                if part.exists() or control.exists():
                    raise RuntimeError(f"Dua unduhan parsial untuk '{filename}'. Periksa file resume sebelum melanjutkan.")
                final_path.rename(part)
                try:
                    legacy_control.rename(control)
                except OSError:
                    part.rename(final_path)
                    raise
            else:
                self._quarantine_partial(
                    target_dir / f"{filename}.missing-part",
                    target_dir / f"{filename}.missing-part.aria2",
                    legacy_control)
        # Bind the partial to this source before any transfer. Resume only
        # a partial whose sidecar matches; catalog partials predating the
        # sidecar are adopted, custom ones are quarantined untouched.
        if part.exists():
            bound = self._read_sidecar_identity(part)
            if bound == identity:
                pass
            elif bound is None and allow_legacy_part:
                self._write_sidecar(part, identity)
            else:
                self._quarantine_partial(part, control)
                self._write_sidecar(part, identity)
        else:
            self._write_sidecar(part, identity)
        if shutil.which("aria2c"):
            aria_cmd = [
                "aria2c",
                "--no-conf=true",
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
                self._validate_url(aria_url)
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
            published = self._publish_candidate(candidate, final_path, overwrite)
            if published != final_path:
                print(f"[INFO] '{filename}' sudah ada dan tidak ditimpa; "
                      f"hasil unduhan disimpan sebagai '{published.name}'.", flush=True)
        if aria_ok or not part.exists():
            self._sidecar_path(part).unlink(missing_ok=True)
            control.unlink(missing_ok=True)
        if allow_legacy_part:
            legacy_control.unlink(missing_ok=True)
        return published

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
            # Catalog files are authoritative: an incomplete catalog file
            # is replaced and its own legacy partial still resumes.
            overwrite=True,
            allow_legacy_part=True,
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

    def _git_invocation(self, clone_url: str) -> Tuple[List[str], Dict[str, str]]:
        """Base git flags + environment with host-scoped credentials.

        Redirect policy: ``http.followRedirects=false`` so git itself never
        forwards the extraHeader to a redirect target on another host (a
        custom Authorization header is not stripped by curl on redirect).
        A clone that would redirect fails safely instead. Git LFS object
        downloads still redirect to the provider CDN inside the git-lfs
        client, which sends the host-scoped header only to the LFS
        endpoint host. User/system git config is isolated so local
        insteadOf rewrites or credential helpers cannot intervene.
        """
        self._validate_url(clone_url)
        provider = provider_for_url(clone_url)
        host = (urlparse(clone_url).hostname or "").lower()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("GIT_CONFIG", "GIT_DIR", "GIT_WORK_TREE",
                                    "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                                    "GIT_ALTERNATE_OBJECT_DIRECTORIES"))}
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = os.devnull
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
        flags = ["git",
                 "-c", "credential.helper=",
                 "-c", "http.followRedirects=false",
                 "-c", "protocol.allow=never",
                 "-c", "protocol.https.allow=always"]
        return flags, env

    def _download_git_repo(self, clone_url: str, target_dir: Path,
                           custom_filename: Optional[str]) -> List[Path]:
        """Clone an HTTPS Git LFS repo into unique staging; publish safely.

        Credentials travel only via a host-scoped extraHeader in the child
        environment — never in the clone URL, argv, logs, or .git/config.
        Existing files are never overwritten (``name__2.ext`` policy).
        """
        self._validate_url(clone_url)
        if (urlparse(clone_url).hostname or "").lower() == "hf.co":
            # Canonical host: redirects are refused, so do not rely on the
            # hf.co -> huggingface.co redirect.
            clone_url = urlparse(clone_url)._replace(
                netloc="huggingface.co").geturl()
        flags, env = self._git_invocation(clone_url)

        staging_root = self.models_root / ".git-lfs-staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        if staging_root.is_symlink():
            raise ValueError("Folder staging Git adalah symlink.")
        tmp_dir = Path(tempfile.mkdtemp(prefix="clone-", dir=staging_root))
        moved_files: List[Path] = []
        try:
            print(f"🔄 Meng-clone repositori via Git LFS: {self._redact(clone_url)} ...", flush=True)
            self._run_cmd(flags + ["clone", "--depth", "1", "--no-recurse-submodules",
                                   "--", clone_url, str(tmp_dir)], env=env)
            # A repo-controlled .lfsconfig could point LFS at another
            # endpoint; drop it so the endpoint derives from the clone URL.
            (tmp_dir / ".lfsconfig").unlink(missing_ok=True)
            pointers = [
                f for f in tmp_dir.rglob("*")
                if f.is_file() and not f.is_symlink()
                and ".git" not in f.relative_to(tmp_dir).parts
                and f.stat().st_size <= 1024
                and f.read_bytes()[:64].startswith(
                    b"version https://git-lfs.github.com/spec/v1")
            ]
            if pointers:
                lfs_env = {**env, "GIT_LFS_SKIP_SMUDGE": "0"}
                self._run_cmd(flags + ["-C", str(tmp_dir), "lfs", "pull"],
                              env=lfs_env)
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

    def download_custom_url(self, entry: str, target_subdir: str = "loras",
                            overwrite: bool = False) -> List[Path]:
        """
        Mengunduh URL kustom dari HuggingFace, ModelScope, Civitai (.com/.red), atau Git LFS repo.
        Mendukung sintaks `https://link-model...|nama_kustom.safetensors`.

        ``target_subdir`` must be a supported model folder. An existing
        file is never overwritten unless ``overwrite=True`` is explicit;
        otherwise the download is published as ``name__2.ext``. URLs with
        embedded provider credentials are rejected before any request.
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
        self._validate_url(raw_url)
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

        self._validate_url(download_url)
        out_path = self._download_with_aria2c(
            download_url=download_url,
            target_dir=target_dir,
            filename=custom_filename,
            min_bytes=0,
            overwrite=overwrite,
        )
        return [out_path]
