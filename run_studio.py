#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI Entrypoint (`run_studio.py`) — Unified Multi-Engine AI Studio (T4 Edition)
Menyalakan Headless ComfyUI Backend dan meluncurkan Fooocus-Style Gradio Studio.
"""

import argparse
import inspect
import ipaddress
import os
import secrets
import socket
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gradio as gr

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.catalog import BASE_DIR, COMFY_DIR, GALLERY_DIR, MODELS_DIR
from core.backend import HeadlessComfyManager
from core.downloader import UniversalDownloader
from core.gallery import GalleryManager
from core.memory_manager import configure_cuda_alloc_env
from ui.fooocus_app import build_fooocus_studio_app, get_gradio_allowed_paths, studio_styles, studio_theme


def find_free_port(start_port: int = 7860, max_tries: int = 20) -> int:
    """Mencari port TCP lokal yang bebas untuk server Gradio."""
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def resolve_launch_auth(share: bool, auth: bool, username: str,
                        password: str) -> Tuple[Optional[Tuple[str, str]], bool]:
    """Public share requires authentication; local-only may run without.

    Returns (auth_tuple, generated_password). When sharing without explicit
    --auth, authentication is enabled with a generated password instead of
    exposing an unauthenticated public link.
    """
    if not share and not auth:
        return None, False
    generated = not password.strip()
    pwd = password.strip() or secrets.token_urlsafe(10)
    return (username, pwd), generated


def is_loopback_host(host: str) -> bool:
    name = (host or "").strip().lower().strip("[]")
    if name in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def resolve_launch_binding(host: Optional[str], share: bool, auth: bool,
                           username: str, password: str
                           ) -> Tuple[str, Optional[Tuple[str, str]], bool]:
    """Resolve (bind_host, auth_tuple, generated_password).

    Local-only without auth truly binds loopback (127.0.0.1) by default.
    A non-loopback bind or a public share link always requires auth:
    authentication is forced on (generated password if none was given)
    rather than exposing an unauthenticated server beyond loopback.
    """
    bind_host = (host or "").strip() or "127.0.0.1"
    needs_auth = share or auth or not is_loopback_host(bind_host)
    if not needs_auth:
        return bind_host, None, False
    generated = not password.strip()
    pwd = password.strip() or secrets.token_urlsafe(10)
    return bind_host, (username, pwd), generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Unified Multi-Engine AI Studio (T4 Edition)")
    parser.add_argument("--host", type=str, default=None,
                        help="Host Gradio (default: 127.0.0.1; non-loopback requires auth)")
    parser.add_argument("--port", type=int, default=7860, help="Starting Gradio port (default: 7860)")
    parser.add_argument("--comfy-port", type=int, default=8188, help="Headless ComfyUI port (default: 8188)")
    parser.add_argument("--share", action="store_true", default=True, help="Enable public link gradio.live")
    parser.add_argument("--no-share", action="store_false", dest="share", help="Disable public link gradio.live")
    parser.add_argument("--auth", action="store_true", default=False, help="Enable Gradio authentication")
    parser.add_argument("--username", type=str, default="studio", help="Username for --auth")
    parser.add_argument("--password", type=str, default="", help="Gradio password (random if blank)")
    parser.add_argument(
        "--skip-backend-start",
        action="store_true",
        default=False,
        help="Start ComfyUI on first generation",
    )
    args = parser.parse_args()

    configure_cuda_alloc_env()

    allowed_paths = get_gradio_allowed_paths(
        base_dir=BASE_DIR,
        comfy_dir=COMFY_DIR,
        gallery_dir=GALLERY_DIR,
    )
    os.environ["GRADIO_ALLOWED_PATHS"] = ",".join(allowed_paths)

    backend = HeadlessComfyManager(comfy_dir=COMFY_DIR, port=args.comfy_port)
    downloader = UniversalDownloader(models_root=MODELS_DIR)
    gallery = GalleryManager(gallery_dir=GALLERY_DIR)

    if not args.skip_backend_start and (COMFY_DIR / "main.py").exists():
        print("Starting ComfyUI...", flush=True)
        backend.start()
    else:
        print("ComfyUI will start on the first render.", flush=True)

    demo = build_fooocus_studio_app(
        backend=backend,
        downloader=downloader,
        gallery=gallery,
    )
    # Gunakan default_concurrency_limit=8 agar Tab Galeri & interaksi UI tetap instan saat GPU sibuk
    queued_demo = demo.queue(default_concurrency_limit=8)

    gradio_port = find_free_port(args.port)
    bind_host, auth_tuple, generated_pwd = resolve_launch_binding(
        args.host, args.share, args.auth, args.username,
        args.password or os.environ.get("STUDIO_PASSWORD", ""))
    if auth_tuple:
        print("=" * 68, flush=True)
        print(f"Gradio authentication enabled for {auth_tuple[0]}", flush=True)
        if generated_pwd:
            print(f"Temporary login password: {auth_tuple[1]}", flush=True)
        print("=" * 68, flush=True)

    launch_kwargs: Dict[str, Any] = {
        "server_name": bind_host,
        "server_port": gradio_port,
        "share": args.share,
        "auth": auth_tuple,
        "show_error": True,
        "inline": False,
    }
    try:
        sig = inspect.signature(queued_demo.launch)
        if "footer_links" in sig.parameters:
            launch_kwargs["footer_links"] = []
        if "allowed_paths" in sig.parameters:
            launch_kwargs["allowed_paths"] = allowed_paths
        launch_kwargs.update(studio_styles(queued_demo.launch))
        if "theme" in sig.parameters:
            launch_kwargs["theme"] = studio_theme()
    except Exception:
        launch_kwargs["allowed_paths"] = allowed_paths

    print(f"Launching AI Studio T4 on port {gradio_port}...", flush=True)
    print(f"Gradio allowed paths: {allowed_paths}", flush=True)
    queued_demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
