"""Cross-platform first-run & startup dependency bootstrapper for Kenny Workstation.

Checks and (when online and missing) silently auto-installs:
  1. Python packages from `requirements.txt`
  2. Playwright headless Chromium browser binary
  3. Official `llama-server` binary (Windows CUDA/CPU or Linux/Debian build)

Never overwrites already-installed components, never flashes console windows on Windows,
and gracefully degrades when offline without crashing Kenny.
"""

from __future__ import annotations

import asyncio
import ctypes.util
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BASE_DIR
from .debug import record_debug
from .providers.local import LlamaServerManager

logger = logging.getLogger("kenny.bootstrap")

# Fallback module-name mappings when PyPI distribution name differs from import name
_DIST_TO_MODULE: dict[str, str] = {
    "pillow": "PIL",
    "python-multipart": "multipart",
    "google-genai": "google.genai",
    "rapidocr-onnxruntime": "rapidocr_onnxruntime",
    "python-docx": "docx",
    "python-pptx": "pptx",
}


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


def parse_requirements_file(req_path: Path) -> list[str]:
    """Extract normalized PyPI distribution names from requirements.txt."""
    if not req_path.is_file():
        return []
    packages: list[str] = []
    for raw_line in req_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "--")):
            continue
        # Strip environment markers & extras & version specifiers
        line = line.split(";", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._\-]*)", line)
        if m:
            pkg = m.group(1).strip()
            if pkg and pkg not in packages:
                packages.append(pkg)
    return packages


def is_python_package_installed(dist_name: str) -> bool:
    """Check whether a Python distribution is installed via importlib.metadata or find_spec."""
    candidates = [dist_name, dist_name.replace("-", "_"), dist_name.replace("_", "-")]
    for cand in candidates:
        try:
            importlib.metadata.version(cand)
            return True
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue

    mod_name = _DIST_TO_MODULE.get(dist_name.lower(), dist_name.replace("-", "_"))
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def find_missing_requirements(req_path: Path) -> tuple[list[str], list[str]]:
    """Return (installed_packages, missing_packages) from requirements.txt."""
    required = parse_requirements_file(req_path)
    installed: list[str] = []
    missing: list[str] = []
    for pkg in required:
        if is_python_package_installed(pkg):
            installed.append(pkg)
        else:
            missing.append(pkg)
    return installed, missing


def _playwright_browser_cache_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if env_dir and env_dir != "0":
        dirs.append(Path(env_dir))
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            dirs.append(Path(local_app) / "ms-playwright")
    elif sys.platform == "darwin":
        dirs.append(Path.home() / "Library" / "Caches" / "ms-playwright")
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg_cache:
            dirs.append(Path(xdg_cache) / "ms-playwright")
        dirs.append(Path.home() / ".cache" / "ms-playwright")
    return dirs


def find_playwright_chromium_binary() -> Path | None:
    """Locate an installed Playwright Chromium / headless-shell executable on disk without launching it."""
    if sys.platform == "win32":
        exe_names = ("chrome.exe", "chrome-headless-shell.exe", "headless_shell.exe")
    else:
        exe_names = ("chrome", "chrome-headless-shell", "headless_shell")

    for cache_root in _playwright_browser_cache_dirs():
        if not cache_root.is_dir():
            continue
        try:
            for folder in sorted(cache_root.iterdir(), reverse=True):
                if not folder.is_dir():
                    continue
                low = folder.name.lower()
                if not (low.startswith("chromium-") or low.startswith("chromium_headless_shell-")):
                    continue
                for exe_name in exe_names:
                    for match in folder.rglob(exe_name):
                        if match.is_file():
                            return match
        except OSError:
            continue
    return None


def check_internet_connectivity(timeout: float = 3.0) -> bool:
    """Fast TCP connectivity probe to PyPI / GitHub / DNS before attempting downloads."""
    targets = (("pypi.org", 443), ("api.github.com", 443), ("1.1.1.1", 443))
    for host, port in targets:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _run_silent_cmd(cmd: list[str], *, timeout: float = 600.0) -> tuple[int, str, str]:
    kwargs: dict[str, Any] = {
        "shell": False,
        "capture_output": True,
        "timeout": timeout,
        "stdin": subprocess.DEVNULL,
    }
    kwargs.update(_win_silent_kwargs())
    proc = subprocess.run(cmd, **kwargs)
    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    return proc.returncode, stdout, stderr


class DependencyBootstrapper:
    """Non-blocking startup & on-demand dependency checker/installer for Kenny Workstation."""

    def __init__(
        self,
        *,
        llama_server_manager: LlamaServerManager,
        requirements_path: Path | None = None,
        extra_runtime_dirs: list[Path] | None = None,
    ) -> None:
        self.llama_server_manager = llama_server_manager
        self.requirements_path = (requirements_path or (BASE_DIR / "requirements.txt")).resolve()
        self.extra_runtime_dirs = [p.resolve() for p in (extra_runtime_dirs or [BASE_DIR / "runtime" / "llama"])]
        self._lock: asyncio.Lock | None = None
        self._state: dict[str, Any] = {
            "running": False,
            "state": "idle",  # idle | checking | installing | ready | degraded | error
            "online": None,
            "last_checked": None,
            "warnings": [],
            "components": {
                "python_packages": {"status": "pending", "missing": [], "installed_count": 0},
                "playwright_chromium": {"status": "pending", "path": None},
                "llama_server": {"status": "pending", "path": None},
            },
        }

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def get_status(self) -> dict[str, Any]:
        return {
            "running": self._state["running"],
            "state": self._state["state"],
            "online": self._state["online"],
            "last_checked": self._state["last_checked"],
            "warnings": list(self._state["warnings"]),
            "components": {
                k: dict(v) for k, v in self._state["components"].items()
            },
        }

    def _find_llama_server_binary(self) -> Path | None:
        if self.llama_server_manager.is_binary_installed():
            return self.llama_server_manager.exe_path
        exe_name = self.llama_server_manager.exe_name
        for rdir in self.extra_runtime_dirs:
            cand = rdir / exe_name
            if cand.is_file():
                return cand
        in_path = shutil.which(exe_name) or shutil.which("llama-server")
        if in_path:
            return Path(in_path)
        return None

    async def run_check(self, *, auto_install: bool = True) -> dict[str, Any]:
        """Inspect all required components and auto-install missing ones when online."""
        async with self._get_lock():
            self._state["running"] = True
            self._state["state"] = "checking"
            self._state["warnings"] = []
            warnings: list[str] = []

            record_debug(
                "bootstrap",
                f"Starting dependency check (auto_install={auto_install})",
                level="INFO",
            )

            try:
                # 1. Inspect Python packages
                installed_pkgs, missing_pkgs = await asyncio.to_thread(
                    find_missing_requirements, self.requirements_path
                )
                pkg_comp: dict[str, Any] = {
                    "status": "ok" if not missing_pkgs else "missing",
                    "installed_count": len(installed_pkgs),
                    "missing": list(missing_pkgs),
                }
                self._state["components"]["python_packages"] = pkg_comp

                # 2. Inspect Playwright + Chromium
                pw_pkg_ok = is_python_package_installed("playwright")
                chromium_bin = await asyncio.to_thread(find_playwright_chromium_binary)
                pw_comp: dict[str, Any] = {
                    "status": "ok" if (pw_pkg_ok and chromium_bin is not None) else "missing",
                    "playwright_installed": pw_pkg_ok,
                    "path": str(chromium_bin) if chromium_bin else None,
                }
                self._state["components"]["playwright_chromium"] = pw_comp

                # 3. Inspect llama-server binary
                llama_bin = self._find_llama_server_binary()
                llama_comp: dict[str, Any] = {
                    "status": "ok" if llama_bin is not None else "missing",
                    "path": str(llama_bin) if llama_bin else None,
                }
                self._state["components"]["llama_server"] = llama_comp

                needs_install = bool(
                    missing_pkgs or pw_comp["status"] != "ok" or llama_comp["status"] != "ok"
                )

                if not needs_install:
                    self._state["online"] = True
                    self._state["state"] = "ready"
                    self._state["last_checked"] = datetime.now(timezone.utc).isoformat()
                    record_debug(
                        "bootstrap",
                        "All Kenny components are already installed (skipped downloads).",
                        level="INFO",
                        details=self._state["components"],
                    )
                    return self.get_status()

                if not auto_install:
                    self._state["state"] = "degraded"
                    self._state["last_checked"] = datetime.now(timezone.utc).isoformat()
                    return self.get_status()

                # Verify internet connectivity before attempting any download/install
                online = await asyncio.to_thread(check_internet_connectivity, 3.0)
                self._state["online"] = online
                if not online:
                    msg = (
                        "Offline mode detected: skipping automatic installation of missing components. "
                        "Kenny will continue running in degraded mode."
                    )
                    warnings.append(msg)
                    logger.warning("[Bootstrap] %s", msg)
                    record_debug("bootstrap", msg, level="WARNING", details=self._state["components"])
                    self._state["warnings"] = warnings
                    self._state["state"] = "degraded"
                    self._state["last_checked"] = datetime.now(timezone.utc).isoformat()
                    return self.get_status()

                self._state["state"] = "installing"

                # Step A: Auto-install missing Python packages from requirements.txt
                if missing_pkgs and self.requirements_path.is_file():
                    pkg_comp["status"] = "installing"
                    logger.info("[Bootstrap] Installing missing Python packages: %s", ", ".join(missing_pkgs))
                    record_debug(
                        "bootstrap",
                        f"Installing missing Python packages: {', '.join(missing_pkgs)}",
                        level="INFO",
                    )
                    rc, stdout, stderr = await asyncio.to_thread(
                        _run_silent_cmd,
                        [sys.executable, "-m", "pip", "install", "-r", str(self.requirements_path)],
                        timeout=600.0,
                    )
                    if (
                        rc != 0
                        and sys.platform != "win32"
                        and sys.prefix == sys.base_prefix
                        and "externally-managed-environment" in stderr.lower()
                    ):
                        rc, stdout, stderr = await asyncio.to_thread(
                            _run_silent_cmd,
                            [
                                sys.executable,
                                "-m",
                                "pip",
                                "install",
                                "--break-system-packages",
                                "-r",
                                str(self.requirements_path),
                            ],
                            timeout=600.0,
                        )
                    if rc == 0:
                        importlib.invalidate_caches()
                        inst2, miss2 = await asyncio.to_thread(find_missing_requirements, self.requirements_path)
                        pkg_comp.update(
                            {
                                "status": "ok" if not miss2 else "degraded",
                                "installed_count": len(inst2),
                                "missing": list(miss2),
                            }
                        )
                        if miss2:
                            warnings.append(f"Some Python packages remain missing: {', '.join(miss2)}")
                    else:
                        err_tail = (stderr or stdout)[-400:]
                        pkg_comp["status"] = "error"
                        pkg_comp["error"] = err_tail
                        warnings.append(f"pip install failed (exit {rc}): {err_tail}")
                        logger.warning("[Bootstrap] pip install failed: %s", err_tail)

                # Step B: Auto-install Playwright Chromium if missing
                pw_pkg_ok = is_python_package_installed("playwright")
                chromium_bin = await asyncio.to_thread(find_playwright_chromium_binary)
                if pw_pkg_ok and chromium_bin is None:
                    pw_comp["status"] = "installing"
                    logger.info("[Bootstrap] Installing Playwright Chromium browser...")
                    record_debug("bootstrap", "Installing Playwright Chromium browser...", level="INFO")
                    rc, stdout, stderr = await asyncio.to_thread(
                        _run_silent_cmd,
                        [sys.executable, "-m", "playwright", "install", "chromium"],
                        timeout=600.0,
                    )
                    chromium_bin = await asyncio.to_thread(find_playwright_chromium_binary)
                    if rc == 0 and chromium_bin is not None:
                        pw_comp.update(
                            {
                                "status": "ok",
                                "playwright_installed": True,
                                "path": str(chromium_bin),
                            }
                        )
                    else:
                        err_tail = (stderr or stdout)[-400:]
                        pw_comp["status"] = "error"
                        pw_comp["error"] = err_tail
                        hint = (
                            " On Linux/Debian you may also need: `python3 -m playwright install-deps chromium`."
                            if sys.platform != "win32"
                            else ""
                        )
                        warn_msg = f"Playwright Chromium install incomplete (exit {rc}).{hint}"
                        warnings.append(warn_msg)
                        logger.warning("[Bootstrap] %s %s", warn_msg, err_tail)
                        record_debug("bootstrap", warn_msg, level="WARNING", details={"stderr": err_tail})
                elif pw_pkg_ok and chromium_bin is not None:
                    pw_comp.update(
                        {
                            "status": "ok",
                            "playwright_installed": True,
                            "path": str(chromium_bin),
                        }
                    )

                # Step C: Auto-download llama-server binary if missing
                if llama_comp["status"] != "ok":
                    llama_comp["status"] = "installing"
                    logger.info("[Bootstrap] Downloading prebuilt llama-server binary...")
                    record_debug("bootstrap", "Downloading official llama-server binary...", level="INFO")
                    try:
                        await self.llama_server_manager.ensure_binary()
                        llama_bin = self._find_llama_server_binary()
                        if (
                            llama_bin is not None
                            and sys.platform.startswith("linux")
                            and ctypes.util.find_library("gomp") is None
                        ):
                            gomp_warn = (
                                "llama-server downloaded, but system library libgomp.so.1 is missing. "
                                "Install it with: sudo apt install libgomp1"
                            )
                            warnings.append(gomp_warn)
                            logger.warning("[Bootstrap] %s", gomp_warn)
                            record_debug("bootstrap", gomp_warn, level="WARNING")
                        llama_comp.update(
                            {
                                "status": "ok" if llama_bin else "error",
                                "path": str(llama_bin) if llama_bin else None,
                            }
                        )
                    except Exception as exc:
                        llama_comp["status"] = "error"
                        llama_comp["error"] = str(exc)
                        warn_msg = f"llama-server download failed: {exc}"
                        warnings.append(warn_msg)
                        logger.warning("[Bootstrap] %s", warn_msg)
                        record_debug("bootstrap", warn_msg, level="WARNING")

                all_ok = all(
                    c.get("status") == "ok" for c in self._state["components"].values()
                )
                self._state["warnings"] = warnings
                self._state["state"] = "ready" if all_ok else "degraded"
                self._state["last_checked"] = datetime.now(timezone.utc).isoformat()
                record_debug(
                    "bootstrap",
                    f"Bootstrap finished with state={self._state['state']}",
                    level="INFO" if all_ok else "WARNING",
                    details=self.get_status(),
                )
                return self.get_status()
            except Exception as exc:
                logger.warning("[Bootstrap] Unexpected bootstrap error: %s", exc)
                warnings.append(str(exc))
                self._state["warnings"] = warnings
                self._state["state"] = "error"
                self._state["last_checked"] = datetime.now(timezone.utc).isoformat()
                record_debug("bootstrap", f"Bootstrap error: {exc}", level="ERROR")
                return self.get_status()
            finally:
                self._state["running"] = False
