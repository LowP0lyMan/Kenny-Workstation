"""Self-contained local GGUF inference provider managed via official llama.cpp llama-server.exe.

Automatically downloads and manages the official Windows CUDA 12.x `llama-server.exe`
binary (plus matching CUDA runtime DLLs) inside `bin/llama-server/`:
  - Never uses in-process `llama-cpp-python` (avoids AVX-512 `0xc000001d` crashes on AVX2 CPUs)
  - Never uses port 8080 (defaults to 8081 or the next free local port)
  - Launches with `-m "<model_path>" --host 127.0.0.1 --port <port> -ngl 99 -c 4096 --jinja`
    using `CREATE_NO_WINDOW` on Windows
  - Polls `http://127.0.0.1:<port>/health` until HTTP 200 before routing chat requests
  - Routes all `local/*` chat requests over OpenAI-compatible HTTP SSE (`/v1/chat/completions`)
  - Cleanly terminates the subprocess via FastAPI lifespan shutdown AND `atexit`
"""

from __future__ import annotations

import asyncio
import atexit
import codecs
import json
import logging
import os
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import time
import traceback
import weakref
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from ..config import BASE_DIR
from ..debug import is_debug_enabled, record_debug
from ..local_models import (
    ALLOWED_LOCAL_MODELS,
    DEFAULT_QUANTIZATION,
    LocalModelManager,
    make_local_model_id,
    parse_local_model_id,
    validate_allowed_model_id,
)
from ..model_downloader import ChecksumMismatchError, verify_model_file_checksum
from ..models import ChatMessage, ModelInfo
from .base import BaseProvider, ProviderError

logger = logging.getLogger("kenny.local")

DEFAULT_N_CTX = 8192
DEFAULT_LOCAL_MAX_TOKENS = 2048
AGENT_DEFAULT_TEMPERATURE = 0.15
DEFAULT_N_GPU_LAYERS = 99
DEFAULT_SERVER_PORT = 8081
FORBIDDEN_PORT = 8080
DEFAULT_BIN_DIR = BASE_DIR / "bin" / "llama-server"


def _estimate_message_tokens(text: str) -> int:
    """Conservative token estimate (~3 chars/token + message framing) safe for Cyrillic & code."""
    return max(8, len(text or "") // 3 + 12)


def trim_openai_messages_to_token_budget(
    openai_messages: list[dict[str, str]],
    *,
    n_ctx: int,
    max_tokens: int,
) -> tuple[list[dict[str, str]], int, int]:
    """Trim oldest intermediate messages so prompt tokens stay inside n_ctx without exceed_context_size_error.

    Always preserves leading system prompt(s) and the latest user message.
    Returns (trimmed_messages, est_prompt_tokens, trimmed_count).
    """
    if not openai_messages:
        return [], 0, 0

    reserve_gen = max(512, min(int(max_tokens), max(512, n_ctx // 2)))
    safety_margin = 160
    prompt_budget = max(512, n_ctx - reserve_gen - safety_margin)

    sys_msgs = [m for m in openai_messages if m.get("role") == "system"]
    convo_msgs = [m for m in openai_messages if m.get("role") != "system"]

    def _total(items: list[dict[str, str]]) -> int:
        return sum(_estimate_message_tokens(str(m.get("content") or "")) for m in items)

    # Preserve the current active agent run (from the last real user message onward)
    last_real_user_idx = 0
    for idx in range(len(convo_msgs) - 1, -1, -1):
        m = convo_msgs[idx]
        if m.get("role") == "user" and not str(m.get("content") or "").lstrip().startswith("<kenny_tool_result"):
            last_real_user_idx = idx
            break

    trimmed_count = 0
    while (
        last_real_user_idx > 0
        and len(convo_msgs) > 1
        and _total(sys_msgs) + _total(convo_msgs) > prompt_budget
    ):
        convo_msgs.pop(0)
        last_real_user_idx -= 1
        trimmed_count += 1

    result = [*sys_msgs, *convo_msgs]
    return result, _total(result), trimmed_count

LLAMA_CPP_RELEASES_URLS: tuple[str, ...] = (
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
    "https://api.github.com/repos/ggerganov/llama.cpp/releases?per_page=10",
)

GITHUB_HEADERS = {
    "User-Agent": "Kenny-AI-Agent/1.0",
    "Accept": "application/vnd.github+json",
}

# Weak references to all live managers so atexit terminates every managed llama-server.exe
_ACTIVE_MANAGERS: weakref.WeakSet[LlamaServerManager] = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def _shutdown_all_managers() -> None:
    for mgr in list(_ACTIVE_MANAGERS):
        try:
            mgr.stop()
        except Exception as exc:
            logger.warning("[Local] Error during atexit llama-server shutdown: %s", exc)


def _register_manager(mgr: LlamaServerManager) -> None:
    global _ATEXIT_REGISTERED
    _ACTIVE_MANAGERS.add(mgr)
    if not _ATEXIT_REGISTERED:
        atexit.register(_shutdown_all_managers)
        _ATEXIT_REGISTERED = True


def get_preferred_llama_server_port() -> int:
    """Return preferred local port from LLAMA_SERVER_PORT (defaults to 8081, never 8080)."""
    raw = os.environ.get("LLAMA_SERVER_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1024 <= port <= 65535 and port != FORBIDDEN_PORT:
                return port
            logger.warning(
                "[Local] Ignoring LLAMA_SERVER_PORT=%r (must be 1024..65535 and != %d); using %d",
                raw,
                FORBIDDEN_PORT,
                DEFAULT_SERVER_PORT,
            )
        except ValueError:
            logger.warning("[Local] Invalid LLAMA_SERVER_PORT=%r; using %d", raw, DEFAULT_SERVER_PORT)
    return DEFAULT_SERVER_PORT


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    """Check whether TCP port on host is free to bind."""
    if port == FORBIDDEN_PORT:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(preferred: int | None = None, host: str = "127.0.0.1") -> int:
    """Return an unused local TCP port starting at preferred (default 8081), never 8080."""
    start = preferred if preferred and preferred != FORBIDDEN_PORT else get_preferred_llama_server_port()
    if is_port_free(start, host):
        return start

    for candidate in range(max(DEFAULT_SERVER_PORT, start + 1), max(DEFAULT_SERVER_PORT, start + 1) + 120):
        if candidate == FORBIDDEN_PORT:
            continue
        if is_port_free(candidate, host):
            return candidate

    # Fallback to OS-assigned ephemeral port
    for _ in range(10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            port = int(sock.getsockname()[1])
            if port != FORBIDDEN_PORT:
                return port
    raise ProviderError("Unable to find a free local TCP port for llama-server.exe.")


def detect_platform_target(
    platform_sys: str | None = None,
    machine: str | None = None,
) -> tuple[str, str]:
    """Return normalized (os_name, arch) tuple: ('windows'|'linux', 'x64'|'arm64')."""
    raw_os = (platform_sys or sys.platform).lower()
    os_name = "windows" if raw_os.startswith("win") else "linux"
    raw_arch = (machine or platform.machine()).lower()
    if raw_arch in ("aarch64", "arm64"):
        arch = "arm64"
    else:
        arch = "x64"
    return os_name, arch


def detect_nvidia_cuda_gpu() -> bool:
    """Return True if an NVIDIA GPU is detected via nvidia-smi on Windows or Linux."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    run_kwargs: dict[str, Any] = {
        "capture_output": True,
        "timeout": 5.0,
    }
    if sys.platform == "win32":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            **run_kwargs,
        )
        return proc.returncode == 0 and bool(proc.stdout.decode("utf-8", errors="replace").strip())
    except Exception as exc:
        logger.debug("[Local] nvidia-smi GPU detection failed: %s", exc)
        return False


def select_release_assets(
    releases: list[dict[str, Any]],
    *,
    os_name: str | None = None,
    arch: str | None = None,
    use_cuda: bool | None = None,
) -> tuple[str, str, dict[str, Any], dict[str, Any] | None]:
    """Select the newest llama.cpp release archive matching OS, arch, and CUDA/CPU capability.

    - Windows + CUDA: `llama-*-bin-win-cuda-12.4-x64.zip` (or 12.2 / 12.x) + matching `cudart-*.zip`
    - Windows + CPU:  `llama-*-bin-win-cpu-<arch>.zip`
    - Linux + CUDA:   `llama-*-bin-ubuntu-cuda-12.*-<arch>.tar.gz` + matching `cudart-*.tar.gz`
                      (falls back to CPU `.tar.gz` if no CUDA asset exists for the arch)
    - Linux + CPU:    `llama-*-bin-ubuntu-<arch>.tar.gz`

    Returns: (tag_name, backend_label, main_asset_dict, cudart_asset_dict_or_None)
    """
    det_os, det_arch = detect_platform_target()
    target_os = (os_name or det_os).lower()
    target_arch = (arch or det_arch).lower()
    want_cuda = detect_nvidia_cuda_gpu() if use_cuda is None else bool(use_cuda)

    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        tag = str(rel.get("tag_name") or "").strip() or "latest"
        assets = [a for a in (rel.get("assets") or []) if isinstance(a, dict)]
        if not assets:
            continue

        if target_os == "windows":
            if want_cuda and target_arch == "x64":
                cuda_bins: list[tuple[str, dict[str, Any]]] = []
                for asset in assets:
                    name = str(asset.get("name") or "")
                    m = re.match(
                        r"^llama-.+-bin-win-cuda-(?:cu)?(12\.\d+)-x64\.zip$",
                        name,
                        flags=re.IGNORECASE,
                    )
                    if m:
                        cuda_bins.append((m.group(1), asset))
                if cuda_bins:
                    chosen_ver: str | None = None
                    chosen_bin: dict[str, Any] | None = None
                    for pref in ("12.4", "12.2"):
                        for ver, asset in cuda_bins:
                            if ver == pref:
                                chosen_ver, chosen_bin = ver, asset
                                break
                        if chosen_bin is not None:
                            break
                    if chosen_bin is None:
                        cuda_bins.sort(
                            key=lambda item: tuple(int(p) for p in item[0].split(".")),
                            reverse=True,
                        )
                        chosen_ver, chosen_bin = cuda_bins[0]
                    assert chosen_ver is not None
                    cudart_pat = re.compile(
                        rf"^cudart-llama(?:-[^-]+)?-bin-win-(?:cuda-)?(?:cu)?{re.escape(chosen_ver)}-x64\.zip$",
                        flags=re.IGNORECASE,
                    )
                    chosen_cudart = next(
                        (a for a in assets if cudart_pat.match(str(a.get("name") or ""))),
                        None,
                    )
                    return tag, f"CUDA {chosen_ver}", chosen_bin, chosen_cudart

            # Windows CPU fallback
            cpu_pat = re.compile(
                rf"^llama-.+-bin-win-cpu-{re.escape(target_arch)}\.zip$",
                flags=re.IGNORECASE,
            )
            cpu_asset = next((a for a in assets if cpu_pat.match(str(a.get("name") or ""))), None)
            if cpu_asset is not None:
                return tag, "CPU", cpu_asset, None

        else:
            # Linux / Debian (.tar.gz)
            if want_cuda:
                cuda_bins_lin: list[tuple[str, dict[str, Any]]] = []
                for asset in assets:
                    name = str(asset.get("name") or "")
                    m = re.match(
                        rf"^llama-.+-bin-(?:ubuntu|linux)-cuda-(?:cu)?(12\.\d+)-{re.escape(target_arch)}\.tar\.gz$",
                        name,
                        flags=re.IGNORECASE,
                    )
                    if m:
                        cuda_bins_lin.append((m.group(1), asset))
                if cuda_bins_lin:
                    cuda_bins_lin.sort(
                        key=lambda item: tuple(int(p) for p in item[0].split(".")),
                        reverse=True,
                    )
                    chosen_ver, chosen_bin = cuda_bins_lin[0]
                    cudart_pat = re.compile(
                        rf"^cudart-llama(?:-[^-]+)?-bin-(?:ubuntu|linux)-(?:cuda-)?(?:cu)?{re.escape(chosen_ver)}-{re.escape(target_arch)}\.tar\.gz$",
                        flags=re.IGNORECASE,
                    )
                    chosen_cudart = next(
                        (a for a in assets if cudart_pat.match(str(a.get("name") or ""))),
                        None,
                    )
                    return tag, f"CUDA {chosen_ver}", chosen_bin, chosen_cudart

            # Linux CPU fallback (works cleanly on Debian x64 and arm64 without NVIDIA GPU)
            cpu_lin_pat = re.compile(
                rf"^llama-.+-bin-(?:ubuntu|linux)-{re.escape(target_arch)}\.tar\.gz$",
                flags=re.IGNORECASE,
            )
            cpu_lin = next(
                (a for a in assets if cpu_lin_pat.match(str(a.get("name") or ""))),
                None,
            )
            if cpu_lin is not None:
                return tag, "CPU", cpu_lin, None

    raise ProviderError(
        f"No matching llama.cpp release archive was found for {target_os}/{target_arch} "
        f"(cuda={want_cuda}) in the latest ggml-org/llama.cpp GitHub releases."
    )


def select_windows_cuda_release_assets(
    releases: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any], dict[str, Any] | None]:
    """Select the newest release containing a Windows x64 CUDA 12.x llama.cpp archive (+ matching cudart)."""
    tag, backend, main_asset, cudart_asset = select_release_assets(
        releases, os_name="windows", arch="x64", use_cuda=True
    )
    cuda_ver = backend.removeprefix("CUDA ").strip()
    return tag, cuda_ver, main_asset, cudart_asset


def _extract_binaries_from_zip(zip_path: Path, dest_dir: Path) -> list[str]:
    """Extract all .exe and .dll files from zip_path flattened directly into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = info.filename.replace("\\", "/")
            base = Path(member_name).name
            if not base or base in (".", ".."):
                continue
            ext = Path(base).suffix.lower()
            if ext not in (".exe", ".dll"):
                continue
            target = (dest_dir / base).resolve()
            if dest_dir.resolve() not in target.parents:
                continue
            tmp_target = dest_dir / f".{base}.extracting"
            with zf.open(info, "r") as src, tmp_target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            os.replace(tmp_target, target)
            extracted.append(base)
    return extracted


def _is_linux_binary_or_lib(member: tarfile.TarInfo, base: str) -> bool:
    """Return True if a tar member is a shared library (.so*) or executable binary (e.g. llama-server)."""
    low = base.lower()
    if ".so" in low and (low.endswith(".so") or ".so." in low):
        return True
    if low == "llama-server" or low.startswith("llama-"):
        return "." not in base or low.endswith(".bin")
    return bool(member.mode & 0o111) and "." not in base


def _extract_binaries_from_tar_gz(tar_path: Path, dest_dir: Path) -> list[str]:
    """Extract Linux executables and .so shared libraries from a .tar.gz archive into dest_dir with chmod +x."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[str] = []
    deferred_symlinks: list[tuple[str, str]] = []

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            member_name = member.name.replace("\\", "/")
            base = Path(member_name).name
            if not base or base in (".", ".."):
                continue
            if not _is_linux_binary_or_lib(member, base):
                continue

            target = (dest_dir / base).resolve()
            if dest_resolved not in target.parents:
                continue

            if member.issym() or member.islnk():
                link_target_base = Path(member.linkname.replace("\\", "/")).name
                if link_target_base and link_target_base not in (".", ".."):
                    deferred_symlinks.append((base, link_target_base))
                continue

            if not member.isfile():
                continue

            src = tf.extractfile(member)
            if src is None:
                continue
            tmp_target = dest_dir / f".{base}.extracting"
            with src, tmp_target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            os.replace(tmp_target, target)

            # Ensure executable permissions on llama-server and binaries on POSIX
            if base == "llama-server" or base.startswith("llama-") or (member.mode & 0o111):
                try:
                    current_mode = target.stat().st_mode
                    target.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                except OSError as chmod_exc:
                    logger.debug("[Local] chmod +x failed for %s: %s", target, chmod_exc)
            extracted.append(base)

    # Create intra-directory symlinks for versioned .so files (e.g. libllama.so -> libllama.so.0)
    for link_name, target_name in deferred_symlinks:
        link_path = dest_dir / link_name
        target_path = dest_dir / target_name
        if not target_path.exists():
            continue
        try:
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            os.symlink(target_name, link_path)
            extracted.append(link_name)
        except OSError:
            # Fallback to copy if filesystem/OS forbids symlinks
            shutil.copy2(target_path, link_path)
            extracted.append(link_name)

    return extracted


def _extract_binaries_from_archive(archive_path: Path, dest_dir: Path) -> list[str]:
    low = archive_path.name.lower()
    if low.endswith(".tar.gz") or low.endswith(".tgz"):
        return _extract_binaries_from_tar_gz(archive_path, dest_dir)
    return _extract_binaries_from_zip(archive_path, dest_dir)


class LlamaServerManager:
    """Downloads, launches, health-checks, and cleanly shuts down llama-server on Windows & Linux."""

    def __init__(
        self,
        bin_dir: Path | None = None,
        preferred_port: int | None = None,
        os_name: str | None = None,
        arch: str | None = None,
    ) -> None:
        self.bin_dir = (bin_dir or DEFAULT_BIN_DIR).resolve()
        self.preferred_port = preferred_port
        det_os, det_arch = detect_platform_target()
        self.os_name = (os_name or det_os).lower()
        self.arch = (arch or det_arch).lower()
        self._proc: subprocess.Popen[Any] | None = None
        self._port: int | None = None
        self._loaded_model_path: Path | None = None
        self._n_ctx: int = DEFAULT_N_CTX
        self._n_gpu_layers: int = DEFAULT_N_GPU_LAYERS
        self._log_fh: Any = None
        self._lock: asyncio.Lock | None = None
        self._state: str = "stopped"  # stopped | downloading | starting | ready | error
        self._last_error: str | None = None
        self._download_state: dict[str, Any] = {
            "status": "idle",
            "file": None,
            "percent": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "tag": None,
            "cuda": None,
            "error": None,
        }
        _register_manager(self)

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @property
    def exe_name(self) -> str:
        return "llama-server.exe" if self.os_name == "windows" else "llama-server"

    @property
    def exe_path(self) -> Path:
        return self.bin_dir / self.exe_name

    @property
    def log_path(self) -> Path:
        return self.bin_dir / "llama-server.log"

    @property
    def meta_path(self) -> Path:
        return self.bin_dir / "release_meta.json"

    @property
    def port(self) -> int | None:
        return self._port

    @property
    def base_url(self) -> str | None:
        return f"http://127.0.0.1:{self._port}" if self._port else None

    def read_release_meta(self) -> dict[str, Any]:
        if not self.meta_path.is_file():
            return {}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("[Local] Could not parse release_meta.json: %s", exc)
            return {}

    def has_cuda_backend_lib(self) -> bool:
        if not self.bin_dir.is_dir():
            return False
        if self.os_name == "windows":
            return (self.bin_dir / "ggml-cuda.dll").is_file()
        return any(self.bin_dir.glob("libggml-cuda.so*"))

    def has_cuda_runtime_dlls(self) -> bool:
        if not self.bin_dir.is_dir():
            return False
        if self.os_name == "windows":
            has_cudart = any(self.bin_dir.glob("cudart64_*.dll"))
            has_cublas = any(self.bin_dir.glob("cublas64_*.dll"))
            return has_cudart and has_cublas
        has_cudart = any(self.bin_dir.glob("libcudart.so*"))
        has_cublas = any(self.bin_dir.glob("libcublas.so*"))
        return has_cudart and has_cublas

    def is_binary_installed(self) -> bool:
        if not self.exe_path.is_file():
            return False
        # If CUDA backend library is present, verify matching CUDA runtime libraries are also extracted
        if self.has_cuda_backend_lib() and not self.has_cuda_runtime_dlls():
            return False
        return True

    def is_process_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _read_log_tail(self, max_chars: int = 2000) -> str:
        if not self.log_path.is_file():
            return ""
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            return text[-max_chars:].strip()
        except Exception as exc:
            logger.debug("[Local] Failed reading llama-server.log: %s", exc)
            return ""

    async def _fetch_latest_release(
        self, client: httpx.AsyncClient
    ) -> tuple[str, str, dict[str, Any], dict[str, Any] | None]:
        last_err: str | None = None
        for url in LLAMA_CPP_RELEASES_URLS:
            try:
                logger.info("[Local] Querying GitHub releases: %s", url)
                resp = await client.get(url, headers=GITHUB_HEADERS, timeout=30.0)
                if resp.status_code == 403 and "rate limit" in resp.text.lower():
                    raise ProviderError(
                        f"GitHub API rate limit exceeded (HTTP 403) while fetching llama.cpp releases: {resp.text[:300]}"
                    )
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code} from {url}: {resp.text[:300]}"
                    logger.warning("[Local] %s", last_err)
                    continue
                releases = resp.json()
                if isinstance(releases, list):
                    return select_release_assets(
                        releases,
                        os_name=self.os_name,
                        arch=self.arch,
                    )
                last_err = f"Unexpected GitHub releases payload type from {url}"
            except ProviderError:
                raise
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                logger.warning("[Local] Failed querying %s: %s", url, last_err)
        raise ProviderError(
            f"Failed to query official llama.cpp GitHub releases ({last_err or 'unknown error'})."
        )

    async def _download_archive(
        self,
        client: httpx.AsyncClient,
        asset: dict[str, Any],
        tmp_dir: Path,
        *,
        step_label: str,
    ) -> Path:
        name = str(asset.get("name") or "archive.zip")
        url = str(asset.get("browser_download_url") or "")
        expected_size = int(asset.get("size") or 0)
        if not url:
            raise ProviderError(f"Release asset '{name}' has no download URL.")

        tmp_dir.mkdir(parents=True, exist_ok=True)
        part_path = tmp_dir / f"{name}.part"
        final_path = tmp_dir / name

        self._download_state.update(
            {
                "status": "downloading",
                "file": name,
                "percent": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": expected_size,
                "error": None,
            }
        )
        logger.info(
            "[Local] Downloading %s (%s, %.1f MB)...",
            step_label,
            name,
            expected_size / (1024 * 1024) if expected_size else 0.0,
        )
        record_debug(
            "local",
            f"Downloading {name} ({expected_size // (1024 * 1024)} MB)",
            level="INFO",
            details={"asset": name, "url": url, "size": expected_size},
        )

        last_log_pct = -10.0
        try:
            async with client.stream("GET", url, headers={"User-Agent": "Kenny-AI-Agent/1.0"}, timeout=httpx.Timeout(30.0, read=120.0)) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                    raise ProviderError(
                        f"GitHub download failed for '{name}' (HTTP {resp.status_code}): {body}"
                    )
                total = int(resp.headers.get("content-length") or expected_size or 0)
                self._download_state["total_bytes"] = total
                downloaded = 0
                with part_path.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 512):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        pct = (downloaded / total * 100.0) if total > 0 else 0.0
                        self._download_state["downloaded_bytes"] = downloaded
                        self._download_state["percent"] = round(pct, 1)
                        if total > 0 and pct - last_log_pct >= 15.0:
                            last_log_pct = pct
                            logger.info(
                                "[Local] Download progress %s: %.1f%% (%.1f / %.1f MB)",
                                name,
                                pct,
                                downloaded / (1024 * 1024),
                                total / (1024 * 1024),
                            )
            os.replace(part_path, final_path)
            return final_path
        except Exception as exc:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError as rm_exc:
                    logger.debug("[Local] Could not remove partial download %s: %s", part_path, rm_exc)
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(f"Download failed for '{name}' ({type(exc).__name__}: {exc})") from exc

    async def ensure_binary(self) -> Path:
        """Ensure official llama-server binary (and CUDA libs when GPU is present) exist in bin/llama-server/."""
        if self.is_binary_installed():
            if self.os_name != "windows":
                try:
                    mode = self.exe_path.stat().st_mode
                    if not (mode & stat.S_IXUSR):
                        self.exe_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                except OSError as chmod_exc:
                    logger.debug("[Local] chmod +x failed for %s: %s", self.exe_path, chmod_exc)
            return self.exe_path

        self.bin_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = self.bin_dir / ".tmp"
        self._state = "downloading"
        self._last_error = None
        self._download_state["status"] = "downloading"
        self._download_state["error"] = None

        try:
            async with httpx.AsyncClient(follow_redirects=True) as client:
                tag, backend_label, main_asset, cudart_asset = await self._fetch_latest_release(client)
                self._download_state["tag"] = tag
                self._download_state["cuda"] = backend_label

                extracted_all: list[str] = []

                if not self.exe_path.is_file():
                    main_arc = await self._download_archive(
                        client, main_asset, tmp_dir, step_label=f"llama-server ({backend_label}) binaries"
                    )
                    self._download_state["status"] = "extracting"
                    self._download_state["file"] = str(main_asset.get("name"))
                    logger.info("[Local] Extracting %s into %s...", main_arc.name, self.bin_dir)
                    extracted_main = await asyncio.to_thread(_extract_binaries_from_archive, main_arc, self.bin_dir)
                    extracted_all.extend(extracted_main)
                    try:
                        main_arc.unlink()
                    except OSError as rm_exc:
                        logger.debug("[Local] Failed removing temp archive %s: %s", main_arc, rm_exc)

                if cudart_asset is not None and not self.has_cuda_runtime_dlls():
                    cudart_arc = await self._download_archive(
                        client, cudart_asset, tmp_dir, step_label=f"{backend_label} runtime libraries"
                    )
                    self._download_state["status"] = "extracting"
                    self._download_state["file"] = str(cudart_asset.get("name"))
                    logger.info("[Local] Extracting %s into %s...", cudart_arc.name, self.bin_dir)
                    extracted_rt = await asyncio.to_thread(_extract_binaries_from_archive, cudart_arc, self.bin_dir)
                    extracted_all.extend(extracted_rt)
                    try:
                        cudart_arc.unlink()
                    except OSError as rm_exc:
                        logger.debug("[Local] Failed removing temp archive %s: %s", cudart_arc, rm_exc)

            if not self.exe_path.is_file():
                raise ProviderError(
                    f"Extracted archive did not contain '{self.exe_name}' in {self.bin_dir}."
                )

            if self.os_name != "windows":
                mode = self.exe_path.stat().st_mode
                self.exe_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            meta = {
                "tag": tag,
                "os": self.os_name,
                "arch": self.arch,
                "cuda": backend_label,
                "backend": backend_label,
                "binary_asset": main_asset.get("name"),
                "cudart_asset": cudart_asset.get("name") if cudart_asset else None,
                "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files_count": len(list(self.bin_dir.iterdir())),
            }
            self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            shutil.rmtree(tmp_dir, ignore_errors=True)

            self._download_state.update({"status": "ready", "percent": 100.0, "error": None})
            logger.info(
                "[Local] Installed llama.cpp %s (%s, %s/%s) into %s (%d files extracted)",
                tag,
                backend_label,
                self.os_name,
                self.arch,
                self.bin_dir,
                len(extracted_all),
            )
            record_debug(
                "local",
                f"Installed {self.exe_name} ({tag}, {backend_label})",
                level="INFO",
                details=meta,
            )
            return self.exe_path
        except Exception as exc:
            self._state = "error"
            self._last_error = str(exc)
            self._download_state["status"] = "error"
            self._download_state["error"] = str(exc)
            logger.error("[Local] Failed to install %s: %s", self.exe_name, exc)
            record_debug(
                "local",
                f"{self.exe_name} setup failed: {exc}",
                level="ERROR",
                details={"bin_dir": str(self.bin_dir), "error": str(exc)},
            )
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(f"Failed to set up {self.exe_name}: {exc}") from exc

    def build_launch_command(
        self,
        model_path: Path,
        port: int,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
    ) -> list[str]:
        # KV-cache quantization (-ctk q8_0) cuts K-cache VRAM nearly in half and works cleanly
        # with -fa off on GTX 1660 Ti (sm_75). Setting LLAMA_FLASH_ATTN=on enables -fa on + -ctv q8_0.
        fa_env = os.environ.get("LLAMA_FLASH_ATTN", "off").strip().lower()
        use_fa = fa_env in ("on", "1", "true", "yes")
        cmd = [
            str(self.exe_path),
            "-m",
            str(model_path.resolve()),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            str(n_gpu_layers),
            "-c",
            str(n_ctx),
            "-ctk",
            "q8_0",
            "--jinja",
            "-fa",
            "on" if use_fa else "off",
            "--no-warmup",
            "-lv",
            "4",
        ]
        if use_fa:
            # Quantized V cache requires Flash Attention in llama.cpp
            ctk_idx = cmd.index("-ctk")
            cmd[ctk_idx + 2 : ctk_idx + 2] = ["-ctv", "q8_0"]
        return cmd

    async def check_health(
        self, port: int | None = None, timeout_s: float = 2.0
    ) -> tuple[bool, int | None, str]:
        p = port or self._port
        if not p:
            return False, None, "No port assigned"
        url = f"http://127.0.0.1:{p}/health"
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(url)
                return resp.status_code == 200, resp.status_code, resp.text[:300]
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    async def ensure_running(
        self,
        model_path: Path,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
        startup_timeout_s: float = 120.0,
        expected_sha256: str | None = None,
        expected_sha256_prefix: str | None = None,
        model_display_name: str | None = None,
    ) -> int:
        """Ensure llama-server.exe is installed, verified via SHA-256 on open, running, and healthy."""
        resolved_model = model_path.resolve()
        if not resolved_model.is_file():
            raise ProviderError(f"Local GGUF model file not found: {resolved_model}")

        async with self._get_lock():
            try:
                await asyncio.to_thread(
                    verify_model_file_checksum,
                    resolved_model,
                    expected_sha256=expected_sha256,
                    expected_sha256_prefix=expected_sha256_prefix,
                    display_name=model_display_name or resolved_model.name,
                    context="model open",
                )
            except ChecksumMismatchError as exc:
                if self._loaded_model_path == resolved_model:
                    self.stop()
                self._state = "error"
                self._last_error = str(exc)
                raise ProviderError(str(exc)) from exc

            await self.ensure_binary()

            # Reuse running server if it already has this exact model loaded and passes /health
            if (
                self.is_process_running()
                and self._loaded_model_path == resolved_model
                and self._n_ctx == n_ctx
                and self._n_gpu_layers == n_gpu_layers
                and self._port is not None
            ):
                healthy, code, _ = await self.check_health(self._port, timeout_s=2.0)
                if healthy:
                    self._state = "ready"
                    self._last_error = None
                    return self._port
                logger.warning(
                    "[Local] Existing llama-server on port %d unhealthy (HTTP %s); restarting...",
                    self._port,
                    code,
                )

            # Stop any previously running model server first to release VRAM cleanly
            self.stop()

            # Automatically use CPU (-ngl 0) if the installed llama-server build has no CUDA backend
            meta = self.read_release_meta()
            effective_ngl = n_gpu_layers
            if meta.get("backend") == "CPU" or (self.exe_path.is_file() and not self.has_cuda_backend_lib() and not detect_nvidia_cuda_gpu()):
                effective_ngl = 0

            port = find_free_port(preferred=self.preferred_port)
            cmd = self.build_launch_command(
                resolved_model,
                port,
                n_ctx=n_ctx,
                n_gpu_layers=effective_ngl,
            )

            self._state = "starting"
            self._last_error = None
            self.bin_dir.mkdir(parents=True, exist_ok=True)
            log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
            self._log_fh = log_fh

            popen_kwargs: dict[str, Any] = {
                "cwd": str(self.bin_dir),
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            else:
                env = os.environ.copy()
                existing_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{self.bin_dir}:{existing_ld}" if existing_ld else str(self.bin_dir)
                popen_kwargs["env"] = env

            logger.info("[Local] Launching %s on 127.0.0.1:%d: %s", self.exe_name, port, " ".join(cmd))
            record_debug(
                "local",
                f"Starting {self.exe_name} on port {port} ({resolved_model.name}, -ngl {effective_ngl}, -c {n_ctx})",
                level="INFO",
                details={"port": port, "cmd": cmd, "log_file": str(self.log_path)},
            )

            try:
                proc = subprocess.Popen(cmd, **popen_kwargs)
            except Exception as exc:
                self._state = "error"
                self._last_error = f"Failed to spawn llama-server.exe: {exc}"
                self.stop()
                raise ProviderError(self._last_error) from exc

            self._proc = proc
            self._port = port
            self._loaded_model_path = resolved_model
            self._n_ctx = n_ctx
            self._n_gpu_layers = n_gpu_layers

            started_at = time.monotonic()
            last_health_code: int | None = None
            last_health_body = ""
            while (time.monotonic() - started_at) < startup_timeout_s:
                rc = proc.poll()
                if rc is not None:
                    log_fh.flush()
                    tail = self._read_log_tail()
                    self.stop()
                    self._state = "error"
                    err_msg = (
                        f"llama-server.exe exited prematurely (exit code {rc}) while loading "
                        f"'{resolved_model.name}'. Log tail:\n{tail or '(no output)'}"
                    )
                    self._last_error = err_msg
                    logger.error("[Local] %s", err_msg)
                    record_debug("local", err_msg, level="ERROR", details={"exit_code": rc, "log_tail": tail})
                    raise ProviderError(err_msg)

                healthy, code, body = await self.check_health(port, timeout_s=2.0)
                last_health_code, last_health_body = code, body
                if healthy:
                    elapsed = time.monotonic() - started_at
                    self._state = "ready"
                    self._last_error = None
                    logger.info(
                        "[Local] llama-server.exe healthy (HTTP 200) on http://127.0.0.1:%d in %.2fs (%s)",
                        port,
                        elapsed,
                        resolved_model.name,
                    )
                    record_debug(
                        "local",
                        f"llama-server.exe ready on port {port} in {elapsed:.2f}s ({resolved_model.name})",
                        level="INFO",
                        details={"port": port, "model": resolved_model.name, "elapsed_s": round(elapsed, 2)},
                    )
                    return port

                await asyncio.sleep(0.4)

            # Startup timed out
            tail = self._read_log_tail()
            self.stop()
            self._state = "error"
            err_msg = (
                f"llama-server.exe did not become healthy on port {port} within {int(startup_timeout_s)}s "
                f"(last /health status={last_health_code}: {last_health_body}). Log tail:\n{tail}"
            )
            self._last_error = err_msg
            logger.error("[Local] %s", err_msg)
            raise ProviderError(err_msg)

    async def warmup_default_model(
        self,
        model_manager: LocalModelManager,
        *,
        preferred_quantization: str = DEFAULT_QUANTIZATION,
    ) -> int | None:
        """If any allowlisted GGUF model is already downloaded, ensure binary + start llama-server.exe."""
        target_path: Path | None = None
        target_variant: Any = None
        for mid in ALLOWED_LOCAL_MODELS:
            resolved = model_manager.resolve_downloaded_path(mid, preferred_quantization)
            if resolved is not None:
                target_path, target_variant = resolved
                break
        if target_path is None:
            logger.info("[Local] Startup warmup skipped (no downloaded local .gguf models yet).")
            return None
        try:
            return await self.ensure_running(
                target_path,
                expected_sha256=(getattr(target_variant, "sha256", "") or None),
                expected_sha256_prefix=(getattr(target_variant, "sha256_prefix", "") or None),
            )
        except Exception as exc:
            logger.warning("[Local] Startup warmup failed for %s: %s", target_path.name, exc)
            return None

    def stop(self) -> None:
        """Cleanly terminate the managed llama-server.exe subprocess to release GPU VRAM."""
        proc = self._proc
        port = self._port
        self._proc = None
        self._port = None
        self._loaded_model_path = None

        if proc is not None and proc.poll() is None:
            logger.info("[Local] Terminating llama-server.exe (pid=%s, port=%s)...", proc.pid, port)
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                logger.warning("[Local] llama-server.exe did not exit in 5s; force-killing pid=%s", proc.pid)
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception as kill_exc:
                    logger.warning("[Local] Force-kill failed for pid=%s: %s", proc.pid, kill_exc)
            except Exception as term_exc:
                logger.warning("[Local] Error terminating llama-server.exe: %s", term_exc)

        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception as close_exc:
                logger.debug("[Local] Error closing llama-server log handle: %s", close_exc)
            self._log_fh = None

        if self._state not in ("error",):
            self._state = "stopped"

    def get_status(self, model_manager: LocalModelManager | None = None) -> dict[str, Any]:
        downloaded_count = 0
        if model_manager is not None:
            for mid in ALLOWED_LOCAL_MODELS:
                if model_manager.is_downloaded(mid):
                    downloaded_count += 1

        installed = self.is_binary_installed()
        running = self.is_process_running()
        meta = self.read_release_meta()
        version = meta.get("tag") or self._download_state.get("tag")
        cuda = meta.get("cuda") or self._download_state.get("cuda") or "CUDA 12.x"

        return {
            "ready": installed,
            "running": running,
            "binary_installed": installed,
            "engine": self.exe_name,
            "version": version,
            "cuda": cuda,
            "device": f"{cuda} (-ngl {self._n_gpu_layers})" if installed else f"Auto-setup ({self.os_name}/{self.arch})",
            "n_gpu_layers": self._n_gpu_layers,
            "n_ctx": self._n_ctx,
            "port": self._port if running else None,
            "base_url": self.base_url if running else None,
            "loaded_model": self._loaded_model_path.name if (running and self._loaded_model_path) else None,
            "bin_dir": str(self.bin_dir),
            "downloaded_count": downloaded_count,
            "state": "running" if running else self._state,
            "download": dict(self._download_state),
            "error": self._last_error,
        }


# Default process-wide manager used when LocalProvider is instantiated standalone
_DEFAULT_SERVER_MANAGER: LlamaServerManager | None = None


def get_default_server_manager() -> LlamaServerManager:
    global _DEFAULT_SERVER_MANAGER
    if _DEFAULT_SERVER_MANAGER is None:
        _DEFAULT_SERVER_MANAGER = LlamaServerManager()
    return _DEFAULT_SERVER_MANAGER


def _local_model_supports_reasoning(base_id: str) -> bool:
    low = str(base_id or "").lower()
    return any(tok in low for tok in ("qwen3", "deepseek-r1", "gemma-4", "thinking", "reason"))


class LocalProvider(BaseProvider):
    """Local GGUF inference routed through Kenny's managed llama-server OpenAI SSE endpoint."""

    name = "local"
    supports_native_tools = False
    prefer_xml_file_write = True

    def __init__(
        self,
        model_manager: LocalModelManager,
        server_manager: LlamaServerManager | None = None,
        quantization: str = DEFAULT_QUANTIZATION,
        temperature: float = 0.25,
        top_p: float = 0.9,
        min_p: float = 0.05,
        top_k: int = 40,
        n_ctx: int = DEFAULT_N_CTX,
        n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
        disable_thinking: bool = True,
        auto_continue: bool = True,
        max_tokens: int = DEFAULT_LOCAL_MAX_TOKENS,
    ) -> None:
        self.model_manager = model_manager
        self.server_manager = server_manager or get_default_server_manager()
        self.quantization = (quantization or DEFAULT_QUANTIZATION).strip().upper()
        self.temperature = float(temperature)
        raw_top_p = float(top_p)
        self.top_p = 0.9 if raw_top_p <= 0.04 else raw_top_p
        self.min_p = float(min_p)
        self.top_k = int(top_k)
        self.n_ctx = int(n_ctx)
        self.n_gpu_layers = int(n_gpu_layers)
        self.disable_thinking = bool(disable_thinking)
        self.auto_continue = bool(auto_continue)
        self.max_tokens = int(max_tokens)

    async def list_models(self) -> list[ModelInfo]:
        items: list[ModelInfo] = []
        scanned = self.model_manager.scan_downloaded_gguf_files()
        bases_with_downloads: set[str] = set()

        # Emit a SEPARATE ModelInfo for EVERY downloaded quantization variant on disk
        for entry in scanned:
            base_id = entry["base_model_id"]
            quant = entry["quantization"]
            bases_with_downloads.add(base_id)
            items.append(
                ModelInfo(
                    id=entry["id"],
                    name=entry["name"],
                    provider="local",
                    description=entry["description"],
                    available=True,
                    supports_vision=False,
                    metadata={
                        "base_model_id": base_id,
                        "quantization": quant,
                        "selected_quantization": quant,
                        "filename": entry["filename"],
                        "local_path": entry["local_path"],
                        "file_size": entry["file_size"],
                        "downloaded": True,
                        "is_allowlisted": entry["is_allowlisted"],
                        "supports_reasoning": _local_model_supports_reasoning(base_id),
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "min_p": self.min_p,
                        "top_k": self.top_k,
                        "n_ctx": self.n_ctx,
                        "n_gpu_layers": self.n_gpu_layers,
                    },
                )
            )

        # Include allowlisted models that have no downloaded quantizations yet
        for mid, spec in ALLOWED_LOCAL_MODELS.items():
            if mid in bases_with_downloads:
                continue
            display_quant = (
                self.quantization if self.quantization in spec.variants else spec.quantization
            )
            items.append(
                ModelInfo(
                    id=make_local_model_id(spec.id, display_quant),
                    name=f"{spec.display_name} ({display_quant} · Not Downloaded)",
                    provider="local",
                    description=spec.description,
                    available=False,
                    supports_vision=False,
                    metadata={
                        "base_model_id": spec.id,
                        "quantization": display_quant,
                        "downloaded": False,
                        "downloaded_quantizations": [],
                        "selected_quantization": display_quant,
                        "supports_reasoning": _local_model_supports_reasoning(spec.id),
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "min_p": self.min_p,
                        "top_k": self.top_k,
                        "n_ctx": self.n_ctx,
                        "n_gpu_layers": self.n_gpu_layers,
                    },
                )
            )
        return items

    async def stream_chat(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        previous_interaction_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        temperature_override: float | None = None,
        disable_thinking: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        base_id, requested_quant, _ = parse_local_model_id(model, self.quantization)
        resolved = self.model_manager.resolve_downloaded_path(model, requested_quant or self.quantization)
        if resolved is None:
            display_label = (
                ALLOWED_LOCAL_MODELS[base_id].display_name
                if base_id in ALLOWED_LOCAL_MODELS
                else base_id
            )
            raise ProviderError(
                f"Local model '{display_label}' ({requested_quant or self.quantization}) is not downloaded yet. "
                f"Download it in one click on the 'Local Models' tab first."
            )
        local_path, resolved_variant = resolved
        model_log_id = make_local_model_id(base_id, resolved_variant.quantization)

        debug_on = is_debug_enabled()
        started_at = time.monotonic()

        # Ensure llama-server.exe is downloaded, model passes SHA-256 on open, launched, and passes /health (HTTP 200)
        display_label = (
            ALLOWED_LOCAL_MODELS[base_id].display_name
            if base_id in ALLOWED_LOCAL_MODELS
            else base_id
        )
        start_task = asyncio.create_task(
            self.server_manager.ensure_running(
                local_path,
                n_ctx=self.n_ctx,
                n_gpu_layers=self.n_gpu_layers,
                expected_sha256=(getattr(resolved_variant, "sha256", "") or None),
                expected_sha256_prefix=(getattr(resolved_variant, "sha256_prefix", "") or None),
                model_display_name=f"{display_label} ({resolved_variant.quantization})",
            )
        )
        while not start_task.done():
            done, _ = await asyncio.wait({start_task}, timeout=1.5)
            if done:
                break
            phase = (
                "downloading_engine"
                if self.server_manager._state == "downloading"
                else "loading_model"
            )
            dl = self.server_manager._download_state
            yield {
                "type": "status",
                "phase": phase,
                "elapsed_s": int(time.monotonic() - started_at),
                "download_percent": dl.get("percent") if phase == "downloading_engine" else None,
                "download_file": dl.get("file") if phase == "downloading_engine" else None,
            }

        port = start_task.result()
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

        raw_openai_messages: list[dict[str, str]] = []
        if system_prompt:
            raw_openai_messages.append({"role": "system", "content": system_prompt})
        for m in messages:
            if m.role in ("system", "user", "assistant"):
                raw_openai_messages.append({"role": m.role, "content": m.content})

        requested_max_tokens = int(max_tokens) if max_tokens is not None else self.max_tokens
        requested_max_tokens = max(128, requested_max_tokens)
        openai_messages, est_prompt_tokens, ctx_trimmed_count = trim_openai_messages_to_token_budget(
            raw_openai_messages,
            n_ctx=self.n_ctx,
            max_tokens=requested_max_tokens,
        )
        available_ctx_room = max(128, self.n_ctx - est_prompt_tokens - 64)
        effective_max_tokens = min(requested_max_tokens, self.n_ctx)
        max_tokens_warning: str | None = None
        if effective_max_tokens > available_ctx_room:
            max_tokens_warning = (
                f"Clamped max_tokens from {requested_max_tokens} to {available_ctx_room} "
                f"(estimated n_prompt_tokens ~{est_prompt_tokens} inside n_ctx={self.n_ctx})."
            )
            effective_max_tokens = available_ctx_room
        elif requested_max_tokens > self.n_ctx - 512:
            max_tokens_warning = (
                f"High max_tokens={requested_max_tokens} leaves ~{max(0, self.n_ctx - requested_max_tokens)} "
                f"prompt tokens inside n_ctx={self.n_ctx}."
            )
        if ctx_trimmed_count > 0:
            trim_msg = (
                f"Context token budget trimmed {ctx_trimmed_count} oldest message(s) "
                f"to prevent exceed_context_size_error (n_prompt_tokens ~{est_prompt_tokens} / n_ctx={self.n_ctx})."
            )
            logger.info("[Local] %s", trim_msg)
            record_debug("local", trim_msg, level="INFO")

        effective_temp = (
            float(temperature_override) if temperature_override is not None else self.temperature
        )
        effective_disable_thinking = (
            bool(disable_thinking) if disable_thinking is not None else self.disable_thinking
        )
        reasoning_budget = 0 if effective_disable_thinking else -1
        payload: dict[str, Any] = {
            "model": local_path.name,
            "messages": openai_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": effective_temp,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "top_k": self.top_k,
            "max_tokens": effective_max_tokens,
            "stop": ["<kenny_tool_result", "</kenny_tool_result>"],
            "reasoning_budget": reasoning_budget,
            "chat_template_kwargs": {"enable_thinking": not effective_disable_thinking},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        req_meta = {
            "stage": "request_start",
            "engine": self.server_manager.exe_name,
            "endpoint": endpoint,
            "port": port,
            "model_id": model_log_id,
            "model_path": str(local_path),
            "quantization": resolved_variant.quantization,
            "n_ctx": self.n_ctx,
            "requested_max_tokens": requested_max_tokens,
            "max_tokens": effective_max_tokens,
            "n_prompt_tokens": est_prompt_tokens,
            "est_prompt_tokens": est_prompt_tokens,
            "context_trimmed_messages": ctx_trimmed_count,
            "messages_count": len(openai_messages),
            "first_message_role": openai_messages[0]["role"] if openai_messages else None,
            "system_prompt_length": len(system_prompt or ""),
            "has_write_workspace_file_instruction": "<write_workspace_file" in (system_prompt or ""),
            "has_edit_workspace_file_instruction": "<edit_workspace_file" in (system_prompt or ""),
            "system_prompt": system_prompt or "",
            "n_gpu_layers": self.n_gpu_layers,
            "temperature": effective_temp,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "top_k": self.top_k,
            "tools_count": len(tools) if tools else 0,
            "disable_thinking": effective_disable_thinking,
            "enable_thinking": not effective_disable_thinking,
            "reasoning_budget": reasoning_budget,
        }
        if max_tokens_warning:
            req_meta["max_tokens_warning"] = max_tokens_warning
            logger.warning("[Local] %s", max_tokens_warning)
            record_debug("local", max_tokens_warning, level="WARNING", details=req_meta)
        record_debug(
            "local",
            f"POST {endpoint} model={local_path.name} (msgs={len(openai_messages)}, sys_len={len(system_prompt or '')}, has_xml_write={'<write_workspace_file' in (system_prompt or '')}, max_tokens={effective_max_tokens}, disable_thinking={effective_disable_thinking}, reasoning_budget={reasoning_budget}, temp={effective_temp}, min_p={self.min_p})",
            level="INFO",
            details=req_meta,
        )
        if debug_on:
            yield {"type": "debug", **req_meta}

        emitted_text = False
        in_reasoning = False
        in_think_tag = False
        think_buf = ""
        pending_high_surrogate = ""
        finish_reason: str | None = None
        usage_info: dict[str, Any] | None = None
        reasoning_chars = 0
        content_chars = 0
        # Accumulate OpenAI-format streamed delta.tool_calls by index
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}

        def _clean_utf8_delta(piece: str, *, final: bool = False) -> str:
            """Recombine split UTF-16 surrogate pairs across SSE chunks and replace any invalid surrogates."""
            nonlocal pending_high_surrogate
            s = pending_high_surrogate + piece
            pending_high_surrogate = ""
            if not s:
                return ""
            if not final and 0xD800 <= ord(s[-1]) <= 0xDBFF:
                pending_high_surrogate = s[-1]
                s = s[:-1]
            if not s:
                return ""
            # Combine any valid surrogate pair (e.g. \ud83c + \udf38 -> 🌸) cleanly
            try:
                s = s.encode("utf-16", "surrogatepass").decode("utf-16", errors="replace")
            except UnicodeError:
                pass
            return s.encode("utf-8", errors="replace").decode("utf-8")

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)
            ) as client:
                async with client.stream("POST", endpoint, json=payload) as resp:
                    if debug_on:
                        yield {
                            "type": "debug",
                            "stage": "http_response",
                            "endpoint": endpoint,
                            "http_status": resp.status_code,
                            "headers": dict(resp.headers),
                            "elapsed_ms": int((time.monotonic() - started_at) * 1000),
                        }

                    if resp.status_code >= 400:
                        raw_body = (await resp.aread()).decode("utf-8", errors="replace")
                        err_msg = f"llama-server.exe HTTP {resp.status_code}: {raw_body[:1000]}"
                        logger.error("[Local] %s", err_msg)
                        record_debug(
                            "local",
                            err_msg,
                            level="ERROR",
                            details={"endpoint": endpoint, "http_status": resp.status_code, "raw_body": raw_body[:1000]},
                        )
                        if debug_on:
                            yield {
                                "type": "debug",
                                "stage": "http_error",
                                "endpoint": endpoint,
                                "http_status": resp.status_code,
                                "raw_body": raw_body[:1000],
                            }
                        raise ProviderError(err_msg)

                    # Explicit incremental UTF-8 byte decoding + buffered SSE line splitting
                    # so multi-byte characters (e.g. 4-byte emojis split across BPE tokens/chunks)
                    # never raise UnicodeDecodeError or truncate the SSE stream.
                    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    sse_line_buf = ""

                    async def _iter_utf8_sse_lines() -> AsyncIterator[str]:
                        nonlocal sse_line_buf
                        async for raw_bytes in resp.aiter_bytes():
                            if not raw_bytes:
                                continue
                            sse_line_buf += utf8_decoder.decode(raw_bytes, final=False)
                            while "\n" in sse_line_buf:
                                raw_line, sse_line_buf = sse_line_buf.split("\n", 1)
                                yield raw_line.rstrip("\r")
                        tail = utf8_decoder.decode(b"", final=True)
                        if tail:
                            sse_line_buf += tail
                        if sse_line_buf:
                            for rem_line in sse_line_buf.split("\n"):
                                yield rem_line.rstrip("\r")
                            sse_line_buf = ""

                    async for line in _iter_utf8_sse_lines():
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError as parse_exc:
                            logger.warning("[Local] SSE JSON parse error: %s | raw=%r", parse_exc, data_str[:200])
                            if debug_on:
                                yield {
                                    "type": "debug",
                                    "stage": "sse_parse_error",
                                    "error": str(parse_exc),
                                    "raw": data_str[:300],
                                }
                            continue

                        if "error" in chunk:
                            raise ProviderError(f"llama-server.exe stream error: {chunk['error']}")

                        if isinstance(chunk.get("usage"), dict):
                            usage_info = chunk["usage"]
                        elif isinstance(chunk.get("timings"), dict) and usage_info is None:
                            t_info = chunk["timings"]
                            usage_info = {
                                "prompt_tokens": t_info.get("prompt_n"),
                                "completion_tokens": t_info.get("predicted_n"),
                            }

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice0 = choices[0]
                        if choice0.get("finish_reason") is not None:
                            finish_reason = str(choice0["finish_reason"])
                        delta = choice0.get("delta") or {}

                        # Handle structured reasoning_content emitted by llama.cpp --jinja (e.g. Qwen3.5)
                        reasoning = delta.get("reasoning_content")
                        if reasoning:
                            r_str = str(reasoning).encode("utf-8", errors="replace").decode("utf-8")
                            reasoning_chars += len(r_str)
                            if not effective_disable_thinking:
                                if not in_reasoning:
                                    in_reasoning = True
                                    yield {"type": "thinking_start"}
                                yield {"type": "thinking", "text": r_str}

                        # Handle structured OpenAI tool_calls deltas returned by llama-server --jinja
                        tc_deltas = delta.get("tool_calls")
                        if isinstance(tc_deltas, list):
                            if in_reasoning:
                                in_reasoning = False
                                yield {"type": "thinking_end"}
                            for tc in tc_deltas:
                                if not isinstance(tc, dict):
                                    continue
                                idx = int(tc.get("index", 0))
                                entry = accumulated_tool_calls.setdefault(
                                    idx, {"id": "", "name": "", "arguments": ""}
                                )
                                if tc.get("id"):
                                    entry["id"] = str(tc["id"])
                                fn = tc.get("function")
                                if isinstance(fn, dict):
                                    if fn.get("name"):
                                        entry["name"] += str(fn["name"])
                                    if fn.get("arguments"):
                                        entry["arguments"] += str(fn["arguments"])

                        content = delta.get("content")
                        if content:
                            clean_content = _clean_utf8_delta(str(content), final=False)
                            if not clean_content:
                                continue
                            if in_reasoning:
                                in_reasoning = False
                                yield {"type": "thinking_end"}

                            # Also cleanly split inline <think>...</think> blocks if present
                            think_buf += clean_content
                            while think_buf:
                                if not in_think_tag:
                                    open_idx = think_buf.find("<think>")
                                    if open_idx != -1:
                                        before = think_buf[:open_idx]
                                        if before:
                                            emitted_text = True
                                            content_chars += len(before)
                                            yield {"type": "delta", "text": before}
                                        think_buf = think_buf[open_idx + 7 :]
                                        in_think_tag = True
                                        if not effective_disable_thinking:
                                            yield {"type": "thinking_start"}
                                    else:
                                        # Hold back partial "<think>" prefix at end of chunk
                                        keep = 0
                                        for k in range(min(len(think_buf), 6), 0, -1):
                                            if "<think>".startswith(think_buf[-k:]):
                                                keep = k
                                                break
                                        emit = think_buf[: len(think_buf) - keep]
                                        if emit:
                                            emitted_text = True
                                            content_chars += len(emit)
                                            yield {"type": "delta", "text": emit}
                                        think_buf = think_buf[len(think_buf) - keep :]
                                        break
                                else:
                                    close_idx = think_buf.find("</think>")
                                    if close_idx != -1:
                                        thought_part = think_buf[:close_idx]
                                        if thought_part:
                                            reasoning_chars += len(thought_part)
                                            if not effective_disable_thinking:
                                                yield {"type": "thinking", "text": thought_part}
                                        think_buf = think_buf[close_idx + 8 :]
                                        in_think_tag = False
                                        if not effective_disable_thinking:
                                            yield {"type": "thinking_end"}
                                    else:
                                        keep = 0
                                        for k in range(min(len(think_buf), 7), 0, -1):
                                            if "</think>".startswith(think_buf[-k:]):
                                                keep = k
                                                break
                                        emit = think_buf[: len(think_buf) - keep]
                                        if emit:
                                            reasoning_chars += len(emit)
                                            if not effective_disable_thinking:
                                                yield {"type": "thinking", "text": emit}
                                        think_buf = think_buf[len(think_buf) - keep :]
                                        break

            # Flush any remaining buffered characters (including any unpaired trailing surrogate)
            trailing_surrogate = _clean_utf8_delta("", final=True)
            if trailing_surrogate:
                think_buf += trailing_surrogate
            if think_buf:
                if in_think_tag:
                    reasoning_chars += len(think_buf)
                    if not effective_disable_thinking:
                        yield {"type": "thinking", "text": think_buf}
                        yield {"type": "thinking_end"}
                else:
                    emitted_text = True
                    content_chars += len(think_buf)
                    yield {"type": "delta", "text": think_buf}
            if in_reasoning:
                yield {"type": "thinking_end"}

            # Emit any structured OpenAI tool_calls accumulated during this stream
            from ..agent import normalize_tool_args, parse_tool_arguments_json

            for idx in sorted(accumulated_tool_calls):
                entry = accumulated_tool_calls[idx]
                fn_name = str(entry.get("name") or "").strip()
                raw_args = str(entry.get("arguments") or "").strip()
                if not fn_name:
                    continue
                parsed_args, parse_err = parse_tool_arguments_json(raw_args, tool_name=fn_name)
                parsed_args = normalize_tool_args(fn_name, parsed_args)
                if parse_err:
                    parsed_args["_parse_error"] = parse_err
                    logger.warning(
                        "[Local] Malformed tool_call JSON for %s (%s) | keys=%s | raw=%r",
                        fn_name,
                        parse_err,
                        list(parsed_args.keys()),
                        raw_args[:500],
                    )
                tc_debug = {
                    "stage": "tool_call_parsed",
                    "tool": fn_name,
                    "keys": list(parsed_args.keys()),
                    "raw_len": len(raw_args),
                    "raw_preview": raw_args[:500],
                    "parse_error": parse_err,
                }
                record_debug(
                    "local",
                    f"Tool call {fn_name} keys={list(parsed_args.keys())} ({len(raw_args)} chars)"
                    + (f" ERROR: {parse_err}" if parse_err else ""),
                    level="WARNING" if parse_err else "DEBUG",
                    details=tc_debug,
                )
                if debug_on:
                    yield {"type": "debug", **tc_debug}
                yield {
                    "type": "tool_call",
                    "call_id": entry.get("id") or f"call_{idx}",
                    "tool": fn_name,
                    "args": parsed_args,
                }

            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            actual_prompt_tokens = (
                usage_info.get("prompt_tokens")
                if isinstance(usage_info, dict) and usage_info.get("prompt_tokens") is not None
                else est_prompt_tokens
            )
            completion_diag = {
                "engine": self.server_manager.exe_name,
                "port": port,
                "model": local_path.name,
                "elapsed_ms": elapsed_ms,
                "emitted_text": emitted_text,
                "content_length": content_chars,
                "reasoning_content_length": reasoning_chars,
                "finish_reason": finish_reason,
                "usage": usage_info,
                "n_prompt_tokens": actual_prompt_tokens,
                "max_tokens": effective_max_tokens,
                "disable_thinking": effective_disable_thinking,
                "messages_count": len(openai_messages),
                "context_trimmed_messages": ctx_trimmed_count,
                "tool_calls_count": len(accumulated_tool_calls),
            }
            if not emitted_text and not accumulated_tool_calls:
                empty_msg = (
                    f"Empty visible text from {local_path.name}: "
                    f"finish_reason={finish_reason!r}, "
                    f"n_prompt_tokens={actual_prompt_tokens}, "
                    f"reasoning_content_length={reasoning_chars}, "
                    f"usage={usage_info}, max_tokens={effective_max_tokens}, "
                    f"disable_thinking={effective_disable_thinking}"
                )
                logger.warning("[Local] %s", empty_msg)
                record_debug("local", empty_msg, level="WARNING", details=completion_diag)
                if debug_on:
                    yield {"type": "debug", "stage": "empty_output_diagnostics", "error": empty_msg, **completion_diag}
            elif debug_on:
                yield {"type": "debug", "stage": "stream_complete", **completion_diag}
            yield {
                "type": "stream_meta",
                "finish_reason": finish_reason,
                "usage": usage_info,
                "n_prompt_tokens": actual_prompt_tokens,
                "max_tokens": effective_max_tokens,
                "reasoning_content_length": reasoning_chars,
                "content_length": content_chars,
            }
            yield {"type": "done"}
        except ProviderError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("[Local] HTTP SSE error talking to %s: %s\n%s", endpoint, exc, tb)
            record_debug(
                "local",
                f"llama-server.exe request error: {type(exc).__name__}: {exc}",
                level="ERROR",
                details={"endpoint": endpoint, "traceback": tb},
            )
            raise ProviderError(
                f"Local llama-server.exe request failed on {endpoint} ({type(exc).__name__}: {exc})"
            ) from exc
