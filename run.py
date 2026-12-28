"""Entry point to launch the Kenny AI Agent Environment."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

_CORE_BOOT_PACKAGES: tuple[tuple[str, str], ...] = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("httpx", "httpx"),
    ("pydantic", "pydantic"),
    ("python-multipart", "multipart"),
)


def _win_silent_kwargs() -> dict[str, Any]:
    if sys.platform != "win32":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
    si.wShowWindow = 0  # SW_HIDE
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        "startupinfo": si,
    }


def _configure_safe_stdio() -> None:
    """Redirect None stdout/stderr to a log file when running under pythonw.exe."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = Path(__file__).resolve().parent / ".kenny"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_stream = open(log_dir / "kenny_runtime.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        log_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log_stream
    if sys.stderr is None:
        sys.stderr = log_stream


def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((check_host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _is_installed(dist_name: str, mod_name: str) -> bool:
    for cand in (dist_name, dist_name.replace("-", "_")):
        try:
            importlib.metadata.version(cand)
            return True
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def _ensure_core_dependencies() -> None:
    """Auto-install requirements.txt on first run before importing uvicorn/fastapi."""
    missing = [dist for dist, mod in _CORE_BOOT_PACKAGES if not _is_installed(dist, mod)]
    if not missing:
        return

    req_file = Path(__file__).resolve().parent / "requirements.txt"
    if not req_file.is_file():
        return

    print(
        f"[Kenny] First-run setup: missing core packages ({', '.join(missing)}). "
        "Installing dependencies from requirements.txt..."
    )

    silent_kw = _win_silent_kwargs()
    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        shell=False,
        **silent_kw,
    )
    if pip_check.returncode != 0:
        subprocess.run(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            shell=False,
            **silent_kw,
        )

    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        shell=False,
        **silent_kw,
    )

    # Handle PEP 668 externally-managed-environment on modern Debian/Ubuntu outside a venv
    if (
        proc.returncode != 0
        and sys.platform != "win32"
        and sys.prefix == sys.base_prefix
        and "externally-managed-environment" in (proc.stderr or "").lower()
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--break-system-packages", "-r", str(req_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            shell=False,
        )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        print(f"[Kenny] Automatic pip install failed (exit {proc.returncode}):\n{err_tail}", file=sys.stderr)
        sys.exit(proc.returncode)

    importlib.invalidate_caches()
    print("[Kenny] Core Python dependencies installed successfully.")


def main() -> None:
    _configure_safe_stdio()

    parser = argparse.ArgumentParser(description="Launch Kenny AI Agent Environment")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open the web UI"
    )
    parser.add_argument(
        "--no-auto-shutdown",
        action="store_true",
        help="Keep running after the last browser tab closes",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"

    # Single-instance guard: if Kenny is already running, just open the browser tab
    if _is_port_open(args.host, args.port):
        if not args.no_browser:
            webbrowser.open(url)
        return

    if not args.no_auto_shutdown:
        os.environ["KENNY_AUTO_SHUTDOWN"] = "1"
    else:
        os.environ["KENNY_AUTO_SHUTDOWN"] = "0"

    _ensure_core_dependencies()

    import uvicorn
    from kenny.server import app as kenny_app, register_shutdown_callback

    print(f"\n  Kenny AI Agent Environment running at {url}\n")

    config = uvicorn.Config(
        kenny_app,
        host=args.host,
        port=args.port,
        reload=False,
        use_colors=False,
        log_level="warning" if sys.stdout is None else "info",
    )
    server = uvicorn.Server(config)

    def _request_shutdown() -> None:
        server.should_exit = True

    register_shutdown_callback(_request_shutdown)

    if not args.no_browser:
        def _open() -> None:
            for _ in range(50):
                if server.started or _is_port_open(args.host, args.port, timeout=0.2):
                    break
                time.sleep(0.1)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    server.run()


if __name__ == "__main__":
    main()
