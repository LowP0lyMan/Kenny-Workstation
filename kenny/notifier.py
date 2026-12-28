"""Cross-platform silent OS desktop notifications for Kenny Workstation.

- Windows: native PowerShell Toast notification via Windows.UI.Notifications
  invoked with shell=False and CREATE_NO_WINDOW + hidden STARTUPINFO (zero
  console window flashes, zero external packages required).
- Linux / Debian: notify-send -a "Kenny" <title> <body> invoked with shell=False.
- Headless / unsupported / erroring environments: fail silently at DEBUG level
  and never interrupt or crash Kenny's response stream.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import sys
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from .debug import record_debug

logger = logging.getLogger("kenny.notifier")

# Built-in Windows PowerShell shortcut AppUserModelID (reliable on Windows 10/11
# without requiring custom Start Menu shortcut registration).
WINDOWS_TOAST_APP_ID = (
    r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
)

_BLOCK_TAG_RE = re.compile(
    r"<(?:write_workspace_file|edit_workspace_file|render_html|create_office|kenny_tool|kenny_tool_result)\b[^>]*>.*?</(?:write_workspace_file|edit_workspace_file|render_html|create_office|kenny_tool|kenny_tool_result)>",
    re.DOTALL | re.IGNORECASE,
)
_ANY_XML_TAG_RE = re.compile(r"<[^>]+>")
_CODE_FENCE_RE = re.compile(r"```[^\n]*\n?")
_MD_SYNTAX_RE = re.compile(r"[`*_~#>]+")


def sanitize_notification_text(text: str, *, max_len: int = 100) -> str:
    """Convert markdown/XML assistant text into a crisp plain-text notification body."""
    cleaned = str(text or "")
    cleaned = _BLOCK_TAG_RE.sub(" ", cleaned)
    cleaned = _ANY_XML_TAG_RE.sub(" ", cleaned)
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _MD_SYNTAX_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    if len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 1)].rstrip() + "…"
    return cleaned


def _win_silent_subprocess_kwargs() -> dict[str, Any]:
    """Return Windows subprocess flags that guarantee zero flashing console windows."""
    if sys.platform != "win32":
        return {}
    kwargs: dict[str, Any] = {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }
    si_cls = getattr(subprocess, "STARTUPINFO", None)
    if si_cls is not None:
        si = si_cls()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


def _ps_single_quoted(value: str) -> str:
    """Safely embed an arbitrary string inside a PowerShell single-quoted literal."""
    return "'" + value.replace("'", "''") + "'"


def build_windows_toast_script(title: str, body: str) -> str:
    """Build a self-contained PowerShell script that displays a Windows Toast notification."""
    xml_title = xml_escape(title)
    xml_body = xml_escape(body)
    toast_xml = (
        '<toast duration="short">'
        "<visual><binding template=\"ToastGeneric\">"
        f"<text>{xml_title}</text>"
        f"<text>{xml_body}</text>"
        "</binding></visual>"
        "</toast>"
    )
    return (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null; "
        f"$xml = New-Object Windows.Data.Xml.Dom.XmlDocument; "
        f"$xml.LoadXml({_ps_single_quoted(toast_xml)}); "
        f"$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); "
        f"$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier({_ps_single_quoted(WINDOWS_TOAST_APP_ID)}); "
        "$notifier.Show($toast)"
    )


def build_notification_command(title: str, body: str, *, platform: str | None = None) -> list[str] | None:
    """Return the argv list for sending a native OS notification, or None if unavailable."""
    plat = platform or sys.platform
    if plat == "win32":
        ps_bin = shutil.which("powershell.exe") or shutil.which("powershell")
        if not ps_bin:
            return None
        script = build_windows_toast_script(title, body)
        return [
            ps_bin,
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ]
    notify_send = shutil.which("notify-send")
    if not notify_send:
        return None
    return [notify_send, "-a", "Kenny", title, body]


def send_desktop_notification(
    title: str,
    body: str,
    *,
    enabled: bool = True,
    timeout: float = 5.0,
) -> bool:
    """Send a silent OS desktop notification synchronously. Never raises."""
    if not enabled:
        return False

    clean_title = sanitize_notification_text(title, max_len=80) or "Kenny"
    clean_body = sanitize_notification_text(body, max_len=100) or clean_title

    cmd = build_notification_command(clean_title, clean_body)
    if not cmd:
        logger.debug("[Notifier] No native notification binary found on %s", sys.platform)
        record_debug(
            "notifier",
            f"Desktop notification skipped (no binary on {sys.platform})",
            level="DEBUG",
            details={"title": clean_title, "platform": sys.platform},
        )
        return False

    run_kwargs: dict[str, Any] = {
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "timeout": timeout,
    }
    run_kwargs.update(_win_silent_subprocess_kwargs())

    try:
        proc = subprocess.run(cmd, **run_kwargs)
        ok = proc.returncode == 0
        if not ok:
            err_preview = (
                proc.stderr.decode("utf-8", errors="replace").strip()[:200]
                if proc.stderr
                else ""
            )
            logger.debug(
                "[Notifier] Notification exited %s: %s",
                proc.returncode,
                err_preview,
            )
            record_debug(
                "notifier",
                f"Desktop notification exited {proc.returncode}",
                level="DEBUG",
                details={"title": clean_title, "exit_code": proc.returncode, "stderr": err_preview},
            )
        else:
            record_debug(
                "notifier",
                f"Desktop notification sent: {clean_title}",
                level="DEBUG",
                details={"title": clean_title, "body": clean_body, "platform": sys.platform},
            )
        return ok
    except Exception as exc:
        logger.debug("[Notifier] Desktop notification failed silently: %s", exc)
        record_debug(
            "notifier",
            f"Desktop notification failed silently: {exc}",
            level="DEBUG",
            details={"title": clean_title, "platform": sys.platform},
        )
        return False


def notify_desktop_background(
    title: str,
    body: str,
    *,
    enabled: bool = True,
) -> asyncio.Task[bool] | None:
    """Fire-and-forget non-blocking desktop notification inside an asyncio event loop."""
    if not enabled:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    return loop.create_task(asyncio.to_thread(send_desktop_notification, title, body, enabled=True))
