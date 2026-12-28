"""Cross-platform, silent, single-folder-sandboxed MEGAcmd wrapper for Kenny Workstation.

Security & reliability invariants:
  - Always executes subprocesses with `shell=False` and strict argument lists.
  - On Windows, passes `CREATE_NO_WINDOW` and hidden `STARTUPINFO` so zero console windows flash.
  - Auto-discovers MEGAcmd binaries on both Windows (`%LOCALAPPDATA%\\MEGAcmd` + `PATH`)
    and Linux/Debian (`PATH` + `/usr/bin`, `/usr/local/bin`).
  - Hard-sandboxes ALL remote MEGA operations strictly inside `/KennyWorkstation/`.
  - Never allows autonomous deletion: `request_delete_confirmation()` issues a one-time
    confirmation token; `mega-rm` only runs via explicit user-confirmed `confirm_delete()`.
  - Never stores or logs emails, passwords, 2FA codes, or `mega-login` arguments anywhere.
"""

from __future__ import annotations

import asyncio
import logging
import os
import posixpath
import re
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .debug import record_debug

logger = logging.getLogger("kenny.mega")

SANDBOX_ROOT = "/KennyWorkstation"
DELETE_CONFIRM_TTL_SECONDS = 900  # 15 minutes
DEFAULT_SYNC_EXCLUDES: tuple[str, ...] = (
    "venv",
    ".venv",
    "node_modules",
    "__pycache__",
    "*.gguf",
    "llama-server*",
)

_UNIT_MULTIPLIERS: dict[str, int] = {
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}


class MegaError(RuntimeError):
    """Base error for MEGAcmd operations."""


class MegaNotInstalledError(MegaError):
    """Raised when MEGAcmd binaries are not found on the host."""


class MegaSandboxError(MegaError):
    """Raised when a requested MEGA path attempts to leave /KennyWorkstation/."""


def sanitize_mega_path(remote_path: str | None, *, allow_root: bool = True) -> str:
    """Validate and normalize a remote MEGA path strictly inside /KennyWorkstation/.

    Accepts either relative paths (e.g. 'notes/doc.md' -> '/KennyWorkstation/notes/doc.md')
    or explicit sandbox paths ('/KennyWorkstation/notes/doc.md').
    Rejects any traversal ('..'), null bytes, control chars, or paths outside /KennyWorkstation/.
    """
    raw = "" if remote_path is None else str(remote_path).strip()
    if any(ord(ch) < 32 for ch in raw):
        raise MegaSandboxError("Invalid MEGA path: control characters are not allowed.")

    cleaned = raw.replace("\\", "/")
    if not cleaned or cleaned in (".", "./", "/"):
        if not allow_root:
            raise MegaSandboxError("Target path cannot be the /KennyWorkstation root directory itself.")
        return SANDBOX_ROOT

    # Reject any explicit '..' traversal segment before normalization
    raw_segments = [seg for seg in cleaned.split("/") if seg not in ("", ".")]
    if any(seg == ".." for seg in raw_segments):
        raise MegaSandboxError(
            f"Access denied: path traversal ('..') is forbidden in MEGA path {raw!r}."
        )

    if cleaned.startswith("/"):
        norm = posixpath.normpath(cleaned)
        if norm != SANDBOX_ROOT and not norm.startswith(f"{SANDBOX_ROOT}/"):
            raise MegaSandboxError(
                f"Access denied: MEGA path {raw!r} is outside the Kenny sandbox ({SANDBOX_ROOT}/)."
            )
    else:
        rel = "/".join(raw_segments)
        norm = posixpath.normpath(f"{SANDBOX_ROOT}/{rel}") if rel else SANDBOX_ROOT

    if norm != SANDBOX_ROOT and not norm.startswith(f"{SANDBOX_ROOT}/"):
        raise MegaSandboxError(
            f"Access denied: resolved MEGA path {norm!r} is outside {SANDBOX_ROOT}/."
        )
    if not allow_root and norm == SANDBOX_ROOT:
        raise MegaSandboxError(
            f"Refusing operation on sandbox root '{SANDBOX_ROOT}'. Specify a file or subfolder inside {SANDBOX_ROOT}/."
        )
    return norm


def sanitize_project_folder_name(project_name: str) -> str:
    """Turn a Kenny project name into a safe single folder segment under /KennyWorkstation/."""
    safe = re.sub(r"[^A-Za-z0-9._\- ]+", "_", (project_name or "").strip()).strip(" .")
    if not safe or safe in (".", ".."):
        safe = "Workspace"
    return safe[:80]


def _parse_size_token(value_str: str, unit_str: str | None = None) -> int:
    num = float(value_str.replace(",", "").strip())
    if not unit_str:
        return max(0, int(round(num)))
    mult = _UNIT_MULTIPLIERS.get(unit_str.strip().upper(), 1)
    return max(0, int(round(num * mult)))


def parse_mega_df_output(output: str) -> dict[str, Any]:
    """Parse raw `mega-df` (bytes or human-readable) stdout into structured quota metrics."""
    text = (output or "").strip()
    used_bytes = 0
    total_bytes = 0
    used_percent = 0.0
    cloud_drive_bytes = 0
    rubbish_bin_bytes = 0

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue

        # USED STORAGE: 123502467 0.57% of 21474836480
        # or: USED STORAGE: 2.40 GB 12.00% of 20.00 GB
        m_used = re.search(
            r"USED\s+STORAGE\s*:\s*([0-9][0-9.,]*)\s*([A-Za-z]{1,3})?\s+"
            r"([0-9]+(?:\.[0-9]+)?)%\s+of\s+([0-9][0-9.,]*)\s*([A-Za-z]{1,3})?",
            s,
            flags=re.IGNORECASE,
        )
        if m_used:
            used_bytes = _parse_size_token(m_used.group(1), m_used.group(2))
            used_percent = float(m_used.group(3))
            total_bytes = _parse_size_token(m_used.group(4), m_used.group(5))
            continue

        m_cloud = re.search(
            r"Cloud\s+drive\s*:\s*([0-9][0-9.,]*)\s*([A-Za-z]{1,3})?",
            s,
            flags=re.IGNORECASE,
        )
        if m_cloud:
            cloud_drive_bytes = _parse_size_token(m_cloud.group(1), m_cloud.group(2))
            continue

        m_bin = re.search(
            r"Rubbish\s+bin\s*:\s*([0-9][0-9.,]*)\s*([A-Za-z]{1,3})?",
            s,
            flags=re.IGNORECASE,
        )
        if m_bin:
            rubbish_bin_bytes = _parse_size_token(m_bin.group(1), m_bin.group(2))
            continue

    if total_bytes > 0 and used_percent == 0.0 and used_bytes > 0:
        used_percent = round((used_bytes / total_bytes) * 100.0, 2)
    free_bytes = max(0, total_bytes - used_bytes) if total_bytes > 0 else 0

    return {
        "used_bytes": used_bytes,
        "total_bytes": total_bytes,
        "free_bytes": free_bytes,
        "used_percent": round(used_percent, 2),
        "cloud_drive_bytes": cloud_drive_bytes,
        "rubbish_bin_bytes": rubbish_bin_bytes,
        "high_usage": used_percent >= 85.0,
    }


def parse_mega_sync_output(output: str) -> list[dict[str, Any]]:
    """Parse `mega-sync` tabular output into structured active sync entries."""
    entries: list[dict[str, Any]] = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line or line.upper().startswith("ID ") or set(line) <= {"-", "="}:
            continue
        # Typical columns: ID LOCALPATH REMOTEPATH RUN_STATE STATUS ERROR SIZE FILES DIRS
        parts = re.split(r"\s{2,}", line)
        if len(parts) < 3:
            parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit():
            entries.append(
                {
                    "id": parts[0],
                    "local_path": parts[1],
                    "remote_path": parts[2],
                    "run_state": parts[3] if len(parts) > 3 else "",
                    "status": parts[4] if len(parts) > 4 else "",
                    "error": parts[5] if len(parts) > 5 else "",
                }
            )
    return entries


def parse_mega_ls_output(output: str, base_remote_path: str) -> list[dict[str, Any]]:
    """Parse `mega-ls -l` (or plain `mega-ls`) output into structured entries."""
    items: list[dict[str, Any]] = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("FLAGS ") or line.endswith(":"):
            continue
        # Long listing: "d---    -          - 01Jan2026 12:00:00 folder_name"
        #               "----    -      12345 01Jan2026 12:00:00 file.txt"
        m = re.match(
            r"^([d\-][A-Za-z\-]{3})\s+\S+\s+(\S+)\s+(\S+\s+\S+)\s+(.+)$",
            line,
        )
        if m:
            flags, size_tok, modified, name = m.group(1), m.group(2), m.group(3), m.group(4).strip()
            is_dir = flags.lower().startswith("d")
            size_val: int | None = None
            if not is_dir and size_tok.isdigit():
                size_val = int(size_tok)
            items.append(
                {
                    "name": name,
                    "type": "dir" if is_dir else "file",
                    "size": size_val,
                    "modified": modified,
                    "remote_path": posixpath.join(base_remote_path, name),
                }
            )
        else:
            items.append(
                {
                    "name": line,
                    "type": "unknown",
                    "size": None,
                    "modified": "",
                    "remote_path": posixpath.join(base_remote_path, line),
                }
            )
    return items


@dataclass
class PendingMegaDelete:
    confirmation_id: str
    remote_path: str
    requested_by: str
    created_at: float


def _win_silent_subprocess_kwargs() -> dict[str, Any]:
    """Return Windows-only subprocess flags preventing any console window flash."""
    if sys.platform != "win32":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
    si.wShowWindow = 0  # SW_HIDE
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        "startupinfo": si,
    }


def _scrub_secrets(text: str, secrets_to_hide: tuple[str, ...] = ()) -> str:
    out = text or ""
    for secret in secrets_to_hide:
        if secret and len(secret) >= 2:
            out = out.replace(secret, "[REDACTED]")
    return out


class MegaClient:
    """Cross-platform, silent, single-folder-sandboxed wrapper around MEGAcmd."""

    def __init__(self, *, os_platform: str | None = None) -> None:
        self.os_platform = (os_platform or sys.platform).lower()
        self._server_booted = False
        self._pending_deletes: dict[str, PendingMegaDelete] = {}

    @property
    def is_windows(self) -> bool:
        return self.os_platform.startswith("win")

    def get_install_hint(self) -> dict[str, str]:
        if self.is_windows:
            return {
                "os": "windows",
                "url": "https://mega.io/cmd",
                "command": "Download & install MEGAcmd for Windows from https://mega.io/cmd (installs to %LOCALAPPDATA%\\MEGAcmd)",
            }
        return {
            "os": "linux",
            "url": "https://mega.io/cmd",
            "command": "Install MEGAcmd for Debian/Ubuntu from https://mega.io/cmd (e.g. sudo apt install ./megacmd-*.deb)",
        }

    def _candidate_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        if self.is_windows:
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            if local_app:
                dirs.append(Path(local_app) / "MEGAcmd")
            for env_var in ("ProgramFiles", "ProgramFiles(x86)"):
                base = os.environ.get(env_var, "").strip()
                if base:
                    dirs.append(Path(base) / "MEGAcmd")
        else:
            dirs.extend([Path("/usr/bin"), Path("/usr/local/bin")])
        return dirs

    def resolve_binary(self, command_name: str) -> Path | None:
        """Resolve a MEGAcmd binary (e.g. 'mega-whoami') cross-platform without manual PATH edits."""
        names: list[str]
        if self.is_windows:
            names = [f"{command_name}.bat", f"{command_name}.exe", command_name]
        else:
            names = [command_name]

        for name in names:
            found = shutil.which(name)
            if found:
                return Path(found)

        for folder in self._candidate_dirs():
            if not folder.is_dir():
                continue
            for name in names:
                cand = folder / name
                if cand.is_file():
                    return cand
        return None

    def resolve_server_binary(self) -> Path | None:
        """Resolve MEGAcmdServer.exe (Windows) or mega-cmd-server (Linux)."""
        server_names = ["MEGAcmdServer.exe"] if self.is_windows else ["mega-cmd-server"]
        for name in server_names:
            found = shutil.which(name)
            if found:
                return Path(found)
        for folder in self._candidate_dirs():
            if not folder.is_dir():
                continue
            for name in server_names:
                cand = folder / name
                if cand.is_file():
                    return cand
        return None

    def is_installed(self) -> bool:
        return self.resolve_binary("mega-whoami") is not None

    def ensure_server_started_silently(self) -> bool:
        """Best-effort silent detached launch of MEGAcmd background daemon without flashing consoles."""
        if self._server_booted:
            return True
        srv_bin = self.resolve_server_binary()
        if srv_bin is None:
            return False

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
            "shell": False,
        }
        if self.is_windows:
            popen_kwargs.update(_win_silent_subprocess_kwargs())
            detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            popen_kwargs["creationflags"] = detached | new_group | no_win
        else:
            popen_kwargs["start_new_session"] = True

        try:
            subprocess.Popen([str(srv_bin)], **popen_kwargs)
            self._server_booted = True
            return True
        except Exception as exc:
            logger.debug("[MEGA] Detached server launch skipped: %s", exc)
            return False

    def _run_sync(
        self,
        command_name: str,
        args: list[str] | None = None,
        *,
        timeout: float = 30.0,
        redact_args: bool = False,
        secrets_to_scrub: tuple[str, ...] = (),
    ) -> tuple[int, str, str]:
        """Run a MEGAcmd binary strictly with shell=False and hidden window on Windows."""
        binary = self.resolve_binary(command_name)
        if binary is None:
            raise MegaNotInstalledError(
                f"MEGAcmd ({command_name}) is not installed. {self.get_install_hint()['command']}"
            )

        self.ensure_server_started_silently()
        cmd = [str(binary), *(args or [])]
        run_kwargs: dict[str, Any] = {
            "shell": False,
            "capture_output": True,
            "timeout": timeout,
            "stdin": subprocess.DEVNULL,
        }
        run_kwargs.update(_win_silent_subprocess_kwargs())

        started = time.monotonic()
        try:
            proc = subprocess.run(cmd, **run_kwargs)
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            record_debug(
                "mega",
                f"{command_name} timed out after {elapsed_ms}ms",
                level="WARNING",
                details={"command": command_name, "timeout_s": timeout},
            )
            raise MegaError(f"MEGAcmd command '{command_name}' timed out after {int(timeout)}s.") from exc
        except OSError as exc:
            safe_err = _scrub_secrets(str(exc), secrets_to_scrub)
            raise MegaError(f"Failed executing {command_name}: {safe_err}") from exc

        elapsed_ms = int((time.monotonic() - started) * 1000)
        stdout = _scrub_secrets(
            proc.stdout.decode("utf-8", errors="replace").strip(), secrets_to_scrub
        )
        stderr = _scrub_secrets(
            proc.stderr.decode("utf-8", errors="replace").strip(), secrets_to_scrub
        )

        # Never log sensitive credentials/arguments in Live Debug
        debug_details: dict[str, Any] = {
            "command": command_name,
            "exit_code": proc.returncode,
            "elapsed_ms": elapsed_ms,
        }
        if not redact_args and args:
            debug_details["args"] = list(args)
        elif redact_args:
            debug_details["args"] = ["[REDACTED]"]

        # MEGAcmd returns exit code 54 (MEGA_EXIST) when mega-mkdir targets an existing folder.
        is_benign = proc.returncode == 0 or (command_name == "mega-mkdir" and proc.returncode == 54)
        record_debug(
            "mega",
            f"{command_name} -> exit={proc.returncode} ({elapsed_ms}ms)",
            level="DEBUG" if is_benign else "WARNING",
            details=debug_details,
        )
        return proc.returncode, stdout, stderr

    async def _run(
        self,
        command_name: str,
        args: list[str] | None = None,
        *,
        timeout: float = 30.0,
        redact_args: bool = False,
        secrets_to_scrub: tuple[str, ...] = (),
    ) -> tuple[int, str, str]:
        return await asyncio.to_thread(
            self._run_sync,
            command_name,
            args,
            timeout=timeout,
            redact_args=redact_args,
            secrets_to_scrub=secrets_to_scrub,
        )

    async def ensure_sandbox_root(self) -> bool:
        """Ensure /KennyWorkstation exists on MEGA (idempotent; exit 54 = already exists)."""
        rc, stdout, stderr = await self._run(
            "mega-mkdir",
            ["-p", SANDBOX_ROOT],
            timeout=20.0,
        )
        combined = f"{stdout} {stderr}".lower()
        if rc == 54:
            record_debug(
                "mega",
                f"Sandbox folder {SANDBOX_ROOT} already exists (exit=54)",
                level="DEBUG",
                details={"command": "mega-mkdir", "path": SANDBOX_ROOT, "exit_code": 54},
            )
            return True
        return rc == 0 or "already exists" in combined

    async def get_status(self) -> dict[str, Any]:
        """Return structured MEGA installation, session, email, and sandbox readiness status."""
        if not self.is_installed():
            return {
                "installed": False,
                "running": False,
                "logged_in": False,
                "email": None,
                "sandbox_root": f"{SANDBOX_ROOT}/",
                "sandbox_ready": False,
                "install_hint": self.get_install_hint(),
            }

        try:
            rc, stdout, stderr = await self._run("mega-whoami", timeout=15.0)
        except MegaError as exc:
            return {
                "installed": True,
                "running": False,
                "logged_in": False,
                "email": None,
                "sandbox_root": f"{SANDBOX_ROOT}/",
                "sandbox_ready": False,
                "error": str(exc),
                "install_hint": self.get_install_hint(),
            }

        combined = f"{stdout}\n{stderr}".strip()
        email: str | None = None
        m = re.search(r"Account\s+e-?mail\s*:\s*(\S+)", combined, flags=re.IGNORECASE)
        if m:
            email = m.group(1).strip()
        elif rc == 0 and "@" in stdout:
            m2 = re.search(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})", stdout)
            if m2:
                email = m2.group(1).strip()

        logged_in = rc == 0 and bool(email)
        sandbox_ready = False
        if logged_in:
            try:
                sandbox_ready = await self.ensure_sandbox_root()
            except MegaError:
                sandbox_ready = False

        return {
            "installed": True,
            "running": True,
            "logged_in": logged_in,
            "email": email,
            "sandbox_root": f"{SANDBOX_ROOT}/",
            "sandbox_ready": sandbox_ready,
            "install_hint": self.get_install_hint(),
        }

    async def login(
        self,
        email: str,
        password: str,
        *,
        mfa_code: str | None = None,
    ) -> dict[str, Any]:
        """Authenticate with MEGAcmd once so MEGAcmd stores its own encrypted session cache.

        Credentials are NEVER persisted by Kenny and NEVER written to logs or Live Debug.
        """
        clean_email = (email or "").strip()
        clean_pass = password or ""
        clean_mfa = (mfa_code or "").strip()
        if not clean_email or not clean_pass:
            return {"ok": False, "error": "Email and password are required."}

        args: list[str] = []
        if clean_mfa:
            args.append(f"--auth-code={clean_mfa}")
        args.extend([clean_email, clean_pass])

        secrets_tuple = tuple(s for s in (clean_pass, clean_mfa) if s)
        try:
            rc, stdout, stderr = await self._run(
                "mega-login",
                args,
                timeout=45.0,
                redact_args=True,
                secrets_to_scrub=secrets_tuple,
            )
        except MegaError as exc:
            return {"ok": False, "error": _scrub_secrets(str(exc), secrets_tuple)}
        finally:
            # Discard references immediately
            clean_pass = ""
            clean_mfa = ""
            args.clear()

        combined = f"{stdout}\n{stderr}".strip()
        low = combined.lower()
        if rc != 0:
            if any(tok in low for tok in ("2fa", "two-factor", "auth-code", "multi-factor", "mfa")):
                return {
                    "ok": False,
                    "requires_2fa": True,
                    "error": "Two-factor authentication code required. Enter your 6-digit 2FA code and try again.",
                }
            if "already logged in" in low:
                status = await self.get_status()
                return {"ok": True, "status": status, "message": "Already logged in to MEGA."}
            return {
                "ok": False,
                "error": combined or f"MEGA login failed (exit code {rc}).",
            }

        sandbox_ready = await self.ensure_sandbox_root()
        status = await self.get_status()
        status["sandbox_ready"] = sandbox_ready
        return {"ok": True, "status": status}

    async def logout(self) -> dict[str, Any]:
        """Log out of the active MEGAcmd session."""
        try:
            rc, stdout, stderr = await self._run("mega-logout", timeout=20.0)
        except MegaError as exc:
            return {"ok": False, "error": str(exc)}
        if rc != 0:
            return {"ok": False, "error": stderr or stdout or f"mega-logout failed (exit {rc})."}
        return {"ok": True, "status": await self.get_status()}

    async def get_quota(self) -> dict[str, Any]:
        """Query `mega-df` and return structured storage quota metrics."""
        try:
            rc, stdout, stderr = await self._run("mega-df", timeout=20.0)
        except MegaError as exc:
            return {"ok": False, "error": str(exc)}
        if rc != 0:
            return {"ok": False, "error": stderr or stdout or f"mega-df failed (exit {rc})."}
        parsed = parse_mega_df_output(stdout)
        return {"ok": True, **parsed}

    async def list_files(self, remote_path: str | None = None) -> dict[str, Any]:
        """List files strictly inside /KennyWorkstation/..."""
        safe_remote = sanitize_mega_path(remote_path, allow_root=True)
        await self.ensure_sandbox_root()
        rc, stdout, stderr = await self._run("mega-ls", ["-l", safe_remote], timeout=25.0)
        if rc != 0:
            return {
                "ok": False,
                "remote_path": safe_remote,
                "error": stderr or stdout or f"Failed listing {safe_remote}",
            }
        entries = parse_mega_ls_output(stdout, safe_remote)
        return {"ok": True, "remote_path": safe_remote, "entries": entries}

    async def put_file(self, local_path: Path, remote_path: str | None = None) -> dict[str, Any]:
        """Upload a local workspace file into /KennyWorkstation/..."""
        if not local_path.exists() or not local_path.is_file():
            return {"ok": False, "error": f"Local file not found: {local_path}"}
        target_rel = remote_path if (remote_path and remote_path.strip()) else local_path.name
        safe_remote = sanitize_mega_path(target_rel, allow_root=True)
        await self.ensure_sandbox_root()
        parent_remote = posixpath.dirname(safe_remote)
        if parent_remote and parent_remote != SANDBOX_ROOT and parent_remote.startswith(f"{SANDBOX_ROOT}/"):
            await self._run("mega-mkdir", ["-p", parent_remote], timeout=20.0)
        rc, stdout, stderr = await self._run(
            "mega-put", ["-c", str(local_path), safe_remote], timeout=120.0
        )
        if rc != 0:
            return {
                "ok": False,
                "remote_path": safe_remote,
                "error": stderr or stdout or f"Upload failed (exit {rc}).",
            }
        return {
            "ok": True,
            "local_path": str(local_path),
            "remote_path": safe_remote,
            "bytes": local_path.stat().st_size,
        }

    async def get_file(self, remote_path: str, local_dest: Path) -> dict[str, Any]:
        """Download a file from /KennyWorkstation/... into the local workspace."""
        safe_remote = sanitize_mega_path(remote_path, allow_root=False)
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        rc, stdout, stderr = await self._run(
            "mega-get", [safe_remote, str(local_dest)], timeout=120.0
        )
        if rc != 0:
            return {
                "ok": False,
                "remote_path": safe_remote,
                "error": stderr or stdout or f"Download failed (exit {rc}).",
            }
        written_size = local_dest.stat().st_size if local_dest.is_file() else 0
        return {
            "ok": True,
            "remote_path": safe_remote,
            "local_path": str(local_dest),
            "bytes": written_size,
        }

    async def list_syncs(self) -> dict[str, Any]:
        """Return active MEGAcmd sync pairs (filtered to /KennyWorkstation/ + raw count)."""
        try:
            rc, stdout, stderr = await self._run("mega-sync", timeout=20.0)
        except MegaError as exc:
            return {"ok": False, "error": str(exc), "syncs": []}
        if rc != 0:
            return {"ok": False, "error": stderr or stdout or f"mega-sync failed (exit {rc}).", "syncs": []}
        all_syncs = parse_mega_sync_output(stdout)
        sandbox_syncs = [
            s
            for s in all_syncs
            if s.get("remote_path", "") == SANDBOX_ROOT
            or str(s.get("remote_path", "")).startswith(f"{SANDBOX_ROOT}/")
        ]
        return {"ok": True, "syncs": sandbox_syncs}

    async def sync_workspace(self, local_dir: Path, project_name: str) -> dict[str, Any]:
        """Sync an active Kenny workspace folder strictly with /KennyWorkstation/<project_name>."""
        resolved_local = local_dir.resolve()
        if not resolved_local.is_dir():
            return {"ok": False, "error": f"Workspace folder does not exist: {resolved_local}"}

        folder_seg = sanitize_project_folder_name(project_name or resolved_local.name)
        remote_dir = sanitize_mega_path(folder_seg, allow_root=False)
        await self.ensure_sandbox_root()
        await self._run("mega-mkdir", ["-p", remote_dir], timeout=20.0)

        # Configure standard excludes so venvs, node_modules, GGUF weights, and llama-server binaries stay local
        exclude_bin = self.resolve_binary("mega-exclude")
        if exclude_bin is not None:
            for pattern in DEFAULT_SYNC_EXCLUDES:
                await self._run("mega-exclude", ["-a", pattern], timeout=15.0)

        # Avoid duplicate sync registration if already active for this pair
        existing = await self.list_syncs()
        if existing.get("ok"):
            for entry in existing.get("syncs", []):
                try:
                    if (
                        Path(entry["local_path"]).resolve() == resolved_local
                        and entry["remote_path"] == remote_dir
                    ):
                        return {
                            "ok": True,
                            "already_synced": True,
                            "local_path": str(resolved_local),
                            "remote_path": remote_dir,
                            "excludes": list(DEFAULT_SYNC_EXCLUDES),
                            "syncs": existing["syncs"],
                        }
                except OSError:
                    continue

        rc, stdout, stderr = await self._run(
            "mega-sync", [str(resolved_local), remote_dir], timeout=30.0
        )
        if rc != 0:
            return {
                "ok": False,
                "local_path": str(resolved_local),
                "remote_path": remote_dir,
                "error": stderr or stdout or f"mega-sync failed (exit {rc}).",
            }
        refreshed = await self.list_syncs()
        return {
            "ok": True,
            "already_synced": False,
            "local_path": str(resolved_local),
            "remote_path": remote_dir,
            "excludes": list(DEFAULT_SYNC_EXCLUDES),
            "syncs": refreshed.get("syncs", []),
        }

    def _prune_expired_deletes(self) -> None:
        now = time.monotonic()
        expired = [
            cid
            for cid, item in self._pending_deletes.items()
            if (now - item.created_at) > DELETE_CONFIRM_TTL_SECONDS
        ]
        for cid in expired:
            self._pending_deletes.pop(cid, None)

    def request_delete_confirmation(
        self,
        remote_path: str,
        *,
        requested_by: str = "agent",
    ) -> dict[str, Any]:
        """Stage a delete proposal requiring explicit manual UI confirmation — NEVER deletes directly."""
        safe_remote = sanitize_mega_path(remote_path, allow_root=False)
        self._prune_expired_deletes()
        if len(self._pending_deletes) >= 50:
            oldest_key = min(self._pending_deletes, key=lambda k: self._pending_deletes[k].created_at)
            self._pending_deletes.pop(oldest_key, None)

        cid = secrets.token_urlsafe(16)
        self._pending_deletes[cid] = PendingMegaDelete(
            confirmation_id=cid,
            remote_path=safe_remote,
            requested_by=requested_by,
            created_at=time.monotonic(),
        )
        record_debug(
            "mega",
            f"Staged manual delete confirmation for {safe_remote} (by {requested_by})",
            level="INFO",
            details={"confirmation_id": cid, "remote_path": safe_remote, "requested_by": requested_by},
        )
        return {
            "ok": True,
            "requires_confirmation": True,
            "deleted": False,
            "confirmation_id": cid,
            "remote_path": safe_remote,
            "sandbox_root": f"{SANDBOX_ROOT}/",
            "message": (
                f"Manual confirmation required before deleting '{safe_remote}' from MEGA. "
                f"No files were deleted."
            ),
        }

    async def confirm_delete(
        self,
        confirmation_id: str,
        *,
        expected_remote_path: str | None = None,
    ) -> dict[str, Any]:
        """Execute `mega-rm` ONLY when a valid, unexpired manual confirmation token is presented."""
        self._prune_expired_deletes()
        cid = (confirmation_id or "").strip()
        if not cid or cid not in self._pending_deletes:
            return {
                "ok": False,
                "error": "Invalid or expired delete confirmation token. Request deletion again.",
            }
        pending = self._pending_deletes[cid]
        if expected_remote_path is not None:
            expected_safe = sanitize_mega_path(expected_remote_path, allow_root=False)
            if expected_safe != pending.remote_path:
                return {
                    "ok": False,
                    "error": f"Confirmation path mismatch ({expected_safe!r} != {pending.remote_path!r}).",
                }

        safe_remote = sanitize_mega_path(pending.remote_path, allow_root=False)
        self._pending_deletes.pop(cid, None)
        try:
            rc, stdout, stderr = await self._run("mega-rm", ["-r", "-f", safe_remote], timeout=30.0)
        except MegaError as exc:
            return {"ok": False, "remote_path": safe_remote, "error": str(exc)}
        if rc != 0:
            return {
                "ok": False,
                "remote_path": safe_remote,
                "error": stderr or stdout or f"mega-rm failed (exit {rc}).",
            }
        return {
            "ok": True,
            "deleted": True,
            "remote_path": safe_remote,
        }

    def cancel_delete(self, confirmation_id: str) -> dict[str, Any]:
        removed = self._pending_deletes.pop((confirmation_id or "").strip(), None)
        return {"ok": True, "cancelled": removed is not None}
