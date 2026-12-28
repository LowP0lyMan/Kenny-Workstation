"""Cross-platform terminal execution manager for Kenny (PowerShell/cmd on Windows, bash/sh on Linux/POSIX)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

ShellType = Literal["powershell", "cmd", "bash", "sh"]


@dataclass
class TerminalResult:
    command: str
    shell: ShellType
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "shell": self.shell,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "timestamp": self.timestamp,
        }


class WindowsTerminal:
    """Executes shell commands on Windows (PowerShell/cmd.exe) or Linux/POSIX (bash/sh) with persistent cwd."""

    def __init__(self, initial_cwd: Path | str | None = None, max_history: int = 100) -> None:
        self.cwd = Path(initial_cwd or os.getcwd()).resolve()
        if not self.cwd.exists():
            self.cwd = Path(os.getcwd()).resolve()
        self.max_history = max_history
        self.history: list[TerminalResult] = []
        self._is_windows = sys.platform == "win32"

        self._powershell_exe = (
            shutil.which("pwsh")
            or shutil.which("powershell.exe")
            or ("powershell.exe" if self._is_windows else None)
        )
        self._cmd_exe = (
            shutil.which("cmd.exe")
            or (os.environ.get("COMSPEC", "cmd.exe") if self._is_windows else None)
        )
        self._bash_exe = shutil.which("bash") or ("/bin/bash" if Path("/bin/bash").exists() else None)
        self._sh_exe = shutil.which("sh") or ("/bin/sh" if Path("/bin/sh").exists() else None)

    @property
    def default_shell(self) -> ShellType:
        if self._is_windows:
            return "powershell"
        return "bash" if self._bash_exe else "sh"

    @property
    def available_shells(self) -> list[ShellType]:
        if self._is_windows:
            shells: list[ShellType] = ["powershell", "cmd"]
            if self._bash_exe:
                shells.append("bash")
            return shells
        shells_posix: list[ShellType] = []
        if self._bash_exe:
            shells_posix.append("bash")
        if self._sh_exe or not shells_posix:
            shells_posix.append("sh")
        if self._powershell_exe:
            shells_posix.append("powershell")
        return shells_posix

    def get_info(self) -> dict[str, Any]:
        return {
            "os": os.name,
            "platform": sys.platform,
            "cwd": str(self.cwd),
            "default_shell": self.default_shell,
            "available_shells": self.available_shells,
            "powershell": self._powershell_exe,
            "cmd": self._cmd_exe,
            "bash": self._bash_exe,
            "sh": self._sh_exe,
            "history_count": len(self.history),
        }

    def change_directory(self, target: str) -> Path:
        raw = target.strip().strip('"').strip("'")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        resolved = candidate.resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {resolved}")
        self.cwd = resolved
        return self.cwd

    def _resolve_shell(self, shell: ShellType | None) -> ShellType:
        if shell is None:
            return self.default_shell
        if not self._is_windows:
            if shell == "cmd":
                return self.default_shell
            if shell == "powershell" and not self._powershell_exe:
                return self.default_shell
            if shell == "bash" and not self._bash_exe:
                return "sh"
            return shell
        if shell in ("bash", "sh") and not (self._bash_exe or self._sh_exe):
            return "powershell"
        return shell

    def _build_args(self, command: str, shell: ShellType) -> list[str]:
        if shell == "cmd" and self._cmd_exe:
            return [self._cmd_exe, "/d", "/s", "/c", command]
        if shell == "bash" and self._bash_exe:
            return [self._bash_exe, "-lc", command]
        if shell == "sh":
            return [self._sh_exe or "/bin/sh", "-c", command]
        if shell == "powershell" and self._powershell_exe:
            # Force UTF-8 output encoding in PowerShell so Unicode renders cleanly in Kenny UI
            wrapped = (
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                f"{command}"
            )
            return [
                self._powershell_exe,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                wrapped,
            ]
        return [self._sh_exe or "/bin/sh", "-c", command]

    async def execute(
        self,
        command: str,
        *,
        shell: ShellType | None = None,
        cwd: str | None = None,
        timeout_seconds: float = 30.0,
        max_output_chars: int = 32_000,
    ) -> TerminalResult:
        eff_shell = self._resolve_shell(shell)
        cmd_clean = command.strip()
        if not cmd_clean:
            return TerminalResult(
                command="",
                shell=eff_shell,
                cwd=str(self.cwd),
                exit_code=0,
                stdout="",
                stderr="",
                duration_ms=0,
            )

        # Support stateful `cd <path>` commands directly so the terminal feels persistent
        lowered = cmd_clean.lower()
        if lowered.startswith("cd ") or lowered.startswith("set-location "):
            parts = cmd_clean.split(None, 1)
            if len(parts) == 2 and "&&" not in parts[1] and ";" not in parts[1]:
                t0 = time.monotonic()
                try:
                    new_dir = self.change_directory(parts[1])
                    res = TerminalResult(
                        command=cmd_clean,
                        shell=eff_shell,
                        cwd=str(new_dir),
                        exit_code=0,
                        stdout=f"Changed directory to {new_dir}\n",
                        stderr="",
                        duration_ms=int((time.monotonic() - t0) * 1000),
                    )
                except Exception as exc:
                    res = TerminalResult(
                        command=cmd_clean,
                        shell=eff_shell,
                        cwd=str(self.cwd),
                        exit_code=1,
                        stdout="",
                        stderr=f"{exc}\n",
                        duration_ms=int((time.monotonic() - t0) * 1000),
                    )
                self._record(res)
                return res

        run_cwd = Path(cwd).expanduser().resolve() if cwd else self.cwd
        if not run_cwd.exists() or not run_cwd.is_dir():
            run_cwd = self.cwd

        args = self._build_args(cmd_clean, eff_shell)
        timeout = max(1.0, min(float(timeout_seconds), 120.0))
        started = time.monotonic()

        def _run_sync() -> tuple[int, str, str, bool]:
            run_kwargs: dict[str, Any] = {
                "cwd": str(run_cwd),
                "capture_output": True,
                "timeout": timeout,
            }
            if sys.platform == "win32":
                run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            try:
                proc = subprocess.run(args, **run_kwargs)
                out = proc.stdout.decode("utf-8", errors="replace")
                err = proc.stderr.decode("utf-8", errors="replace")
                return proc.returncode, out, err, False
            except subprocess.TimeoutExpired as exc:
                out = (
                    (exc.stdout or b"").decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                err = (
                    (exc.stderr or b"").decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                err += f"\n[Kenny Terminal] Command timed out after {timeout:.1f}s."
                return -1, out, err, True
            except Exception as exc:
                return -1, "", f"[Kenny Terminal] Execution error: {exc}", False

        exit_code, stdout, stderr, timed_out = await asyncio.to_thread(_run_sync)
        duration_ms = int((time.monotonic() - started) * 1000)

        if len(stdout) > max_output_chars:
            stdout = stdout[:max_output_chars] + "\n... [stdout truncated]"
        if len(stderr) > max_output_chars:
            stderr = stderr[:max_output_chars] + "\n... [stderr truncated]"

        result = TerminalResult(
            command=cmd_clean,
            shell=eff_shell,
            cwd=str(run_cwd),
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            timed_out=timed_out,
        )
        self._record(result)
        return result

    def _record(self, res: TerminalResult) -> None:
        self.history.append(res)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]


# Cross-platform alias
SystemTerminal = WindowsTerminal
