"""Kenny AI Agent loop with Windows terminal & workspace tools.

Uses a provider-agnostic structured tool-call protocol so Agent Mode works
seamlessly across Google Gemini, OpenRouter, Groq, Mistral, Cerebras,
Cloudflare Workers AI, Z.ai, and local GGUF models.
Raw <kenny_tool>...</kenny_tool> blocks are stripped from the user-facing text
stream so chat replies remain clean and human-readable.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import logging
import operator
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .browser_tool import BrowserTool
from .config import load_settings
from .debug import is_debug_enabled, record_debug
from .html_renderer import HtmlRenderError, normalize_render_format, render_html_to_file
from .mega_client import MegaClient, MegaError, MegaSandboxError
from .models import ChatMessage
from .office_tools import (
    OfficeSandboxError,
    OfficeToolError,
    create_office_document,
    format_office_correction_prompt,
    normalize_office_format,
    read_office_document,
    resolve_sandboxed_office_path,
)
from .providers.base import BaseProvider
from .run_tracker import RunSession, start_run
from .terminal import ShellType, WindowsTerminal
from .terminal_policy import (
    TerminalApprovalManager,
    TerminalPermissionDecision,
    evaluate_terminal_permission,
)

logger = logging.getLogger("kenny.agent")

AGENT_TOOL_INSTRUCTIONS = """
You are running inside Kenny AI Agent Mode.
You have access to local tools. Whenever you need to inspect files, run a
terminal command, compute exact math, or check the current date/time, emit
EXACTLY ONE tool call block in this JSON format and wait for the result:

<kenny_tool>
{"tool": "<tool_name>", "args": { ... }}
</kenny_tool>

Available tools:
1. run_windows_terminal
   Execute a command in the system terminal (PowerShell/cmd on Windows, bash/sh on Linux).
   args: {"command": "string", "shell": "powershell" | "cmd" | "bash" | "sh" (optional, defaults to OS shell), "timeout": 30}
1b. ssh_run
   Execute a raw bash command or multi-line script on a remote Linux host via `ssh_bridge.py run --stdin` (bypasses Windows cmd/PowerShell escaping completely). Prefer `ssh_run` for remote Linux commands instead of calling `python ssh_bridge.py` inside PowerShell/CMD.
   args: {"cmd": "string", "host": "user@host" (optional if KENNY_SSH_HOST is set), "cwd": "/path/to/dir" (optional), "timeout": 60 (optional), "full": false (optional)}
2. list_workspace_files
   List files in a directory relative to the workspace.
   args: {"path": "."}
3. read_workspace_file
   Read UTF-8 text from a file in the workspace.
   args: {"path": "relative/path/file.txt", "max_chars": 12000}
4. write_workspace_file
   Write UTF-8 text to a specific FILE inside the workspace. You MUST provide a file path including the filename (e.g. "<filename>" or "src/<filename>"), NEVER a directory path or ".".
   args: {"path": "<filename>", "content": "..."}
5. render_html
   Render 100% self-contained HTML/CSS (with inline SVG, CSS gradients, Flexbox/Grid, system fonts — NEVER external image URLs or CDN fonts) offline into a PNG, JPG/JPEG, or PDF file inside the workspace.
   args: {"path": "post.png", "format": "png" | "jpg" | "jpeg" | "pdf", "html": "<!DOCTYPE html>...", "width": 1080, "height": 1080, "full_page": false}
   Presets: Square post/card 1080x1080 (png/jpg), Portrait post 1080x1350 (png/jpg), Story/vertical infographic 1080x1920 (png/jpg), Article/note/report A4 (pdf, omit width/height).
   STRICT INTENT RULE: Use `render_html` ONLY when the user explicitly asks for a visual artifact (image, PNG, JPG, PDF, Instagram post, card, banner, infographic, poster, report). Do NOT use `render_html` when the user asks to write, explain, or edit HTML/CSS code (e.g., "напиши HTML код", "дай код кнопки", "сверстай шаблон и покажи код") — reply normally with a standard Markdown code block.
6. calculate
   Evaluate a mathematical expression safely.
   args: {"expression": "2 * (3 + 4)"}
7. get_datetime
   Return current local and UTC date/time.
   args: {}

Important output rules:
- Always reply in the SAME language the user used (for example, Ukrainian if the user wrote in Ukrainian).
- Only output a <kenny_tool> block when you actually want a tool executed; do NOT explain the raw JSON syntax to the user.
- After receiving <kenny_tool_result>, write a clear, concise, easy-to-understand summary for the user in plain language (using clean bullet points or a short table when helpful). Never dump raw JSON tool envelopes into your final answer.
""".strip()

AGENT_NATIVE_TOOL_INSTRUCTIONS = """
You are Kenny, an AI coding agent working inside the active project workspace.
Available tools: `run_windows_terminal`, `ssh_run`, `list_workspace_files`, `read_workspace_file`, `edit_workspace_file`, `write_workspace_file`, `render_html`, `read_office`, `create_office`, `mega_list`, `mega_get`, `mega_put`, `mega_delete`, `calculate`, `get_datetime`.

Core rules:
- Reply in the SAME language the user used.
- Call tools via the native tool-calling interface; NEVER print raw XML tool tags, raw JSON specs, or pseudo-calls (`Called tool(s): ...`) in chat.
- Remote Linux / SSH commands: ALWAYS prefer `ssh_run` (passes raw bash via `--stdin` with zero Windows shell escaping) instead of wrapping `python ssh_bridge.py run "..."` inside `run_windows_terminal`.
- Read-before-edit: inspect existing files with `read_workspace_file` before editing; prefer `edit_workspace_file` for edits and pass a full filename (never `.` or a directory) to `write_workspace_file`.
- Binary Office files (`.docx`, `.xlsx`, `.pptx`, `.vsdx`): ALWAYS use `create_office` / `read_office`, never `write_workspace_file`.
- Visual artifacts ONLY (PNG/JPG/PDF posts, cards, posters, infographics, reports): use `render_html` with 100% self-contained offline HTML/CSS + inline `<svg>` (presets: `1080x1080`, `1080x1350`, `1080x1920`, or A4 PDF). For raw HTML/CSS code requests, reply with a standard Markdown code block instead. After `render_html` or `create_office`, write only a 1-2 sentence confirmation without pasting raw HTML/JSON.
- NEVER use emojis inside source code, file paths, or UI titles.
""".strip()

AGENT_CLOUD_XML_INSTRUCTIONS = """
You are Kenny, an AI coding agent in the active workspace. Invoke tools ONLY with these XML tags (never `Called tool(s): ...` or raw JSON in prose):
- Terminal: `<run_terminal command="python --version" />` (optional `timeout="30"`, `shell="powershell|cmd|bash"`)
- Remote Linux SSH (NO Windows escaping — ALWAYS prefer this over calling `python ssh_bridge.py` in PowerShell/CMD): `<ssh_run host="user@host" cwd="/path/to/dir">raw bash command or multi-line script</ssh_run>` (optional `timeout="60"`, `full="false"`)
- Workspace files: `<list_workspace_files path="." />`, `<read_workspace_file path="file.py" />`
- Edit existing file: `<edit_workspace_file path="file.py"><search>exact lines</search><replace>new lines</replace></edit_workspace_file>`
- Create/rewrite text file: `<write_workspace_file path="file.py">...raw code...</write_workspace_file>`
- Visual PNG/JPG/PDF (ONLY for visual artifacts like posts/cards/reports — NOT raw HTML code requests): `<render_html format="png|jpg|pdf" path="out.png" width="1080" height="1080">...self-contained offline HTML/CSS/SVG...</render_html>` (omit width/height for A4 PDF)
- Native Office (`.docx`, `.xlsx`, `.pptx`, `.vsdx`): `<read_office path="f.docx" />`, `<create_office format="docx|xlsx|pptx|vsdx" path="out.docx">{...JSON spec...}</create_office>`
- MEGA (`/KennyWorkstation/` only): `<mega_list path="" />`, `<mega_get remote="f" local="f" />`, `<mega_put local="f" remote="f" />`, `<mega_delete remote="f" />`
- Utility: `<calculate expression="2*(3+4)" />`, `<get_datetime />`

Core rules:
- Read-before-edit: ALWAYS call `<read_workspace_file>` before `<edit_workspace_file>`, copying `<search>` lines verbatim.
- NEVER use `<write_workspace_file>` for `.docx`, `.xlsx`, `.pptx`, or `.vsdx` — use `<create_office>`.
- After `<render_html>` or `<create_office>`, write ONLY a brief 1-2 sentence confirmation (no raw HTML/CSS or JSON dumps).
- NEVER use emojis in source code, file paths, or UI titles. Reply in the user's language.
""".strip()

AGENT_LOCAL_XML_FILE_WRITE_INSTRUCTIONS = """
You are Kenny, an AI agent running inside the active workspace with FULL DIRECT ACCESS to the workspace filesystem AND the system terminal.
IMPORTANT: You DO have direct access to execute terminal commands using `<run_terminal command="..." />`. NEVER say "I cannot execute commands" or "I don't have access to the terminal".

1. TO RUN A TERMINAL COMMAND (PowerShell/cmd on Windows, bash on Linux):
<run_terminal command="python --version" />
- Optional attributes: `timeout="30"`, `shell="powershell"` (or `cmd` / `bash`).
- RULE: When the user asks to run a terminal command (such as `<command>`), emit `<run_terminal command="<command>" />` IMMEDIATELY as your FIRST step. Do NOT call `<list_workspace_files>` or `<read_workspace_file>` first!
- If the terminal returns a Blacklist/Whitelist block or user denial, report that exact reason clearly and stop.

1b. TO RUN A REMOTE LINUX COMMAND VIA SSH (ALWAYS prefer this over `python ssh_bridge.py run "..."` in PowerShell/CMD):
<ssh_run host="user@host" cwd="/path/to/dir">raw bash command or multi-line script</ssh_run>
- Passes `cmd` directly over `--stdin` with `shell=False` — single/double quotes, `$var`, `;`, `||`, pipes, and newlines work verbatim with zero Windows escaping errors. Optional: `timeout="60"`, `full="true"`.

2. TO INSPECT OR MODIFY AN EXISTING TEXT/CODE FILE:
- Step A — ALWAYS read the file FIRST:
<read_workspace_file path="file.py" />
- Step B — Apply a surgical patch with exact verbatim lines copied from Step A:
<edit_workspace_file path="file.py">
<search>
exact existing lines from the file
</search>
<replace>
new replacement lines
</replace>
</edit_workspace_file>
- To list files in a folder: `<list_workspace_files path="." />`

3. TO CREATE A NEW TEXT/CODE FILE (`.py`, `.js`, `.html`, `.txt`, `.md`, `.json`, etc.):
<write_workspace_file path="<filename>">
# raw file content here — no JSON escaping needed
</write_workspace_file>
- NEVER use `<write_workspace_file>` for `.docx`, `.xlsx`, `.pptx`, or `.vsdx` files — those are binary Office formats and MUST use `<create_office>` (Section 4).

4. TO CREATE OR READ NATIVE OFFICE DOCUMENTS (`.docx`, `.xlsx`, `.pptx`, `.vsdx`):
- Read: `<read_office path="report.docx" />`
- Excel `.xlsx` example (copy this exact structure):
<create_office format="xlsx" path="budget.xlsx">{"sheets":[{"name":"Data","headers":["Year","Value"],"rows":[[2024,100],[2025,120],["Total","=SUM(B2:B3)"]]}]}</create_office>
- Word `.docx` example:
<create_office format="docx" path="request.docx">{"title":"Title","blocks":[{"type":"heading","level":1,"text":"Section"},{"type":"paragraph","text":"Body text"},{"type":"bullets","items":["Item 1","Item 2"]}]}</create_office>
- PowerPoint `.pptx` example:
<create_office format="pptx" path="deck.pptx">{"slides":[{"title":"Deck","subtitle":"Overview"},{"title":"Points","bullets":["A","B"]}]}</create_office>
- After `<create_office>`, do NOT paste the raw JSON back into chat — write ONLY a 1-2 sentence confirmation.

5. TO DESIGN & RENDER AN IMAGE (PNG/JPG) OR PDF OFFLINE:
<render_html format="png" path="post.png" width="1080" height="1080">
<!DOCTYPE html>
<html>...100% self-contained HTML + CSS + inline SVG (no external URLs/CDNs)...</html>
</render_html>
- Presets: square `1080x1080`, portrait `1080x1350`, story `1080x1920`, article/report `format="pdf"` (omit width/height for A4).
- STRICT INTENT RULE: Use `<render_html>` ONLY when the user asks for a visual artifact (PNG/JPG/PDF, Instagram post, card, banner, infographic, poster). For raw HTML/CSS code requests, reply with a normal Markdown code block.
- After `<render_html>`, do NOT paste the raw HTML/CSS into chat — write ONLY a 1-2 sentence confirmation.

6. FOR MEGA CLOUD STORAGE (`/KennyWorkstation/` ONLY) & UTILITIES:
- `<mega_list path="" />`, `<mega_get remote="file.ext" local="file.ext" />`, `<mega_put local="file.ext" remote="file.ext" />`, `<mega_delete remote="file.ext" />`
- `<calculate expression="2 * (3 + 4)" />`, `<get_datetime />`

Strict rules:
- Emit ONLY valid XML tool tags above; NEVER emit `Called tool(s): ...` or `<kenny_tool_result .../>`.
- Always pass a full filename in `path="..."` (never `.` or a directory) and always close XML tags.
- NEVER paste updated file code into markdown blocks when asked to create/edit a file — use `<edit_workspace_file>` or `<write_workspace_file>`.
- NEVER use emojis inside source code, file paths, or window/UI titles.
- Reply in the SAME language the user used.
""".strip()

AGENT_LITE_LOCAL_INSTRUCTIONS = """
You are Kenny, a coding agent in the active project workspace.

To act, emit raw XML blocks (NO JSON escaping needed):
1. Create or overwrite a file:
<write_file path="<filename>">
raw file content
</write_file>
2. Read an existing file:
<read_file path="<filename>" />
3. Run a terminal command:
<run_cmd><command></run_cmd>

Rules:
- Emit real <write_file path="..."> blocks to save files. Never dump code only in chat.
- You may emit multiple <write_file> blocks in one reply.
- Do NOT call <run_cmd> for pure HTML/CSS/JS websites or for files that do not exist yet.
- Do NOT emit fake <kenny_tool_result> tags; wait for Kenny to return real results.
- Replace <filename> and <command> with the user's real file names and commands.
- Reply briefly in the user's language.
""".strip()

CHAT_RENDER_HTML_INSTRUCTIONS = """
You are running in Kenny Chat Mode. Workspace file-editing and system terminal tools are NOT available in Chat Mode.
However, whenever the user asks you to design or generate a visual post, card, infographic, poster, banner, article, or PDF document, you CAN invoke `<render_html>` directly:

<render_html format="png" path="post.png" width="1080" height="1080">
<!DOCTYPE html>
<html>...100% self-contained HTML + CSS + inline SVG...</html>
</render_html>

Rules for `<render_html>`:
- STRICT INTENT DISTINCTION:
  * Use `<render_html>` ONLY when the user explicitly asks for a visual artifact (image, PNG, JPG, PDF, Instagram post, card, banner, infographic, poster, report).
  * Do NOT use `<render_html>` when the user asks to write, explain, or edit HTML/CSS code (e.g., "напиши HTML код", "дай код кнопки", "сверстай шаблон и покажи код") — in those cases, reply normally with a standard Markdown code block and emit ZERO `<render_html>` tags.
- Supported formats: `png`, `jpg`, `jpeg`, `pdf` (`width` and `height` are optional; omit them for A4 PDF).
- Standard presets: Square post / card `1080x1080` (`png`/`jpg`), Portrait post `1080x1350` (`png`/`jpg`), Story / vertical infographic `1080x1920` (`png`/`jpg`), Article / note / report `A4` (`pdf`).
- HTML MUST be 100% self-contained offline: use system fonts (`system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif`), CSS gradients, Flexbox/Grid, and inline `<svg>` icons — NEVER external image URLs or CDN fonts.
- CRITICAL: After calling `<render_html>`, do NOT paste or repeat the raw HTML/CSS source code in your chat reply, and do NOT claim you saved an `.html` file (such as `post.html`). Simply write a brief 1-2 sentence confirmation describing what was rendered (format, dimensions, and filename).
- For normal conversation or code requests, reply directly in the same language the user used without emitting any XML tags.

You can also create native Microsoft Office documents (`.docx`, `.xlsx`, `.pptx`) in Chat Mode using `<create_office>`:
<create_office format="docx|xlsx|pptx" path="report.docx">
{"title": "Report", "blocks": [{"type": "paragraph", "text": "..."}]}
</create_office>
- Excel example: `{"sheets": [{"name": "Data", "headers": ["Item", "Value"], "rows": [["A", 10], ["Total", "=SUM(B2:B2)"]]}]}`
- PowerPoint example: `{"slides": [{"title": "Intro", "subtitle": "Summary"}, {"title": "Details", "bullets": ["Point 1", "Point 2"]}]}`
- After calling `<create_office>`, do NOT paste the raw JSON back into chat — write ONLY a brief 1–2 sentence confirmation (filename and format).
""".strip()

BROWSER_TOOL_NAMES: tuple[str, ...] = (
    "browser_open",
    "browser_snapshot",
    "browser_click",
    "browser_type",
    "browser_scroll",
    "browser_back",
)

AGENT_BROWSER_TOOL_INSTRUCTIONS = """
Browser automation tools (Playwright Accessibility Tree, compact refs `e1`, `e2`, ...):
1. `<browser_open url="https://example.com" />` — open URL and return title + compact interactive snapshot.
2. `<browser_snapshot />` — return current URL, title, and refreshed element refs.
3. `<browser_click ref="e3" />` — click element by short ref ID and return updated snapshot.
4. `<browser_type ref="e2" text="hello" enter="false" />` — fill input by ref and optionally press Enter (`enter="true"`).
5. `<browser_scroll direction="down" />` (`up`/`down`/`back`) or `<browser_back />` — scroll page or go back in history.
Use `browser_snapshot` if a ref becomes stale after navigation. Always prefer these compact browser tools over curl/HTML dumps when interacting with web pages.
""".strip()

AGENT_BROWSER_NATIVE_TOOL_INSTRUCTIONS = """
Browser automation tools are enabled via the native tool-calling interface:
`browser_open(url)`, `browser_snapshot()`, `browser_click(ref)`, `browser_type(ref, text, enter=False)`, `browser_scroll(direction)`, `browser_back()`.
Use `browser_snapshot` if a ref becomes stale after navigation. Always prefer these compact browser tools over curl/HTML dumps when interacting with web pages.
""".strip()

KNOWN_TOOL_NAMES: tuple[str, ...] = (
    "run_terminal",
    "run_cmd",
    "run_windows_terminal",
    "ssh_run",
    "list_workspace_files",
    "read_workspace_file",
    "read_file",
    "edit_workspace_file",
    "write_workspace_file",
    "write_file",
    "delete_workspace_file",
    "render_html",
    "read_office",
    "create_office",
    "mega_list",
    "mega_get",
    "mega_put",
    "mega_delete",
    "calculate",
    "get_datetime",
    *BROWSER_TOOL_NAMES,
)

BINARY_OFFICE_EXTENSIONS: frozenset[str] = frozenset({".docx", ".xlsx", ".pptx", ".vsdx"})
KENNY_RULES_FILENAME = "KENNY.md"
KENNY_RULES_MAX_CHARS = 12_000


def load_project_kenny_rules(
    workspace_dir: Path,
    *,
    max_chars: int = KENNY_RULES_MAX_CHARS,
) -> tuple[str, Path] | None:
    """Load mandatory project rules from KENNY.md in the active workspace root, if present.

    Returns (rules_text, resolved_path) or None when no non-empty KENNY.md exists.
    """
    try:
        root = workspace_dir.resolve()
        if not root.is_dir():
            return None
        candidate = root / KENNY_RULES_FILENAME
        if not candidate.is_file():
            # Case-insensitive fallback on case-sensitive filesystems (Linux/Debian)
            found: Path | None = None
            for entry in root.iterdir():
                if entry.is_file() and entry.name.lower() == KENNY_RULES_FILENAME.lower():
                    found = entry
                    break
            if found is None:
                return None
            candidate = found

        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            logger.warning("[Agent] Skipping %s because symlink escapes workspace root", candidate)
            return None

        raw = resolved.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return None
        if len(raw) > max_chars:
            raw = raw[:max_chars].rstrip() + "\n... [truncated]"
        return raw, resolved
    except OSError as exc:
        logger.debug("[Agent] Could not read %s in %s: %s", KENNY_RULES_FILENAME, workspace_dir, exc)
        return None


def format_kenny_rules_prefix(workspace_dir: Path) -> str:
    """Return a highest-priority system prompt prefix for KENNY.md if present, else empty string."""
    loaded = load_project_kenny_rules(workspace_dir)
    if loaded is None:
        return ""
    rules_text, rules_path = loaded
    record_debug(
        "agent",
        f"Loaded project rules from {rules_path.name} ({len(rules_text)} chars)",
        level="INFO",
        details={"path": str(rules_path), "chars": len(rules_text)},
    )
    return (
        "=== PROJECT RULES FROM KENNY.md (HIGHEST PRIORITY — READ FIRST AND ALWAYS FOLLOW) ===\n"
        "The active project defines mandatory rules in `KENNY.md` below. You MUST read and follow "
        "every rule strictly in all responses and tool calls (taking precedence over general defaults "
        "unless conflicting with hard security/sandbox boundaries):\n\n"
        f"{rules_text}\n"
        "=== END OF KENNY.md ===\n\n"
    )


def canonicalize_tool_name(name: str) -> str:
    """Map user/model-friendly XML aliases to canonical tool names."""
    low = str(name or "").strip().lower()
    if low in ("run_terminal", "run_cmd"):
        return "run_windows_terminal"
    if low == "write_file":
        return "write_workspace_file"
    if low == "read_file":
        return "read_workspace_file"
    for known in KNOWN_TOOL_NAMES:
        if known.lower() == low:
            return known
    return str(name or "").strip()


def format_workspace_file_listing(workspace_dir: Path, *, max_entries: int = 50) -> str:
    """Return a concise live listing of top-level workspace files, excluding .kenny/ and caches."""
    skip_names = {".kenny", ".git", "__pycache__", "node_modules", ".pytest_cache", ".venv", "venv"}
    try:
        entries = [
            f"{p.name}/" if p.is_dir() else p.name
            for p in sorted(
                workspace_dir.iterdir(),
                key=lambda x: (not x.is_dir(), x.name.lower()),
            )
            if p.name not in skip_names and not p.name.startswith(".kenny")
        ][:max_entries]
    except OSError as exc:
        logger.debug("[Agent] Could not snapshot workspace files: %s", exc)
        return "Workspace files: (unavailable)"
    if not entries:
        return "Workspace files: (empty)"
    return f"Workspace files: {', '.join(entries)}"


def select_agent_tool_instructions(
    provider: BaseProvider,
    model: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Select Lite Local prompt (for small/local models) vs Cloud prompt for Agent Mode."""
    prov_name = str(getattr(provider, "name", "") or "").strip().lower()
    use_native_tools = bool(getattr(provider, "supports_native_tools", False))
    prefer_xml_file_write = bool(getattr(provider, "prefer_xml_file_write", False))

    if prov_name == "local":
        active_tools = LOCAL_OPENAI_TOOL_DEFINITIONS if use_native_tools else []
        if model:
            return AGENT_LITE_LOCAL_INSTRUCTIONS, active_tools
        return AGENT_LOCAL_XML_FILE_WRITE_INSTRUCTIONS, active_tools

    # Cloud providers (Gemini, OpenRouter, Groq, Mistral, etc.): lean & direct prompt
    if prefer_xml_file_write:
        active_tools = LOCAL_OPENAI_TOOL_DEFINITIONS if use_native_tools else []
        return AGENT_CLOUD_XML_INSTRUCTIONS, active_tools
    if use_native_tools:
        return AGENT_NATIVE_TOOL_INSTRUCTIONS, OPENAI_TOOL_DEFINITIONS
    return AGENT_CLOUD_XML_INSTRUCTIONS, []

OPENAI_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_windows_terminal",
            "description": "Execute a command in the system terminal (PowerShell/cmd on Windows, bash/sh on Linux) inside the active project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "shell": {
                        "type": "string",
                        "enum": ["powershell", "cmd", "bash", "sh"],
                        "description": "Optional shell name (defaults to OS shell: powershell on Windows, bash on Linux)",
                    },
                    "timeout": {"type": "number", "description": "Timeout in seconds (default: 30)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_run",
            "description": (
                "Execute a raw bash command or multi-line script on a remote Linux host "
                "via ssh_bridge.py run --stdin (shell=False), bypassing Windows cmd/PowerShell escaping completely. "
                "ALWAYS prefer ssh_run over wrapping `python ssh_bridge.py` inside run_windows_terminal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Raw bash command or multi-line script to run remotely"},
                    "cwd": {"type": "string", "description": "Remote working directory (optional; defaults to KENNY_SSH_CWD env var)"},
                    "host": {"type": "string", "description": "SSH host or alias (e.g. user@host; defaults to KENNY_SSH_HOST env var)"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default: 60)"},
                    "full": {"type": "boolean", "description": "Pass --full to disable output truncation (default: false)"},
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "List files and folders inside a directory relative to the active project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Read UTF-8 text content from a file in the active project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file"},
                    "max_chars": {"type": "integer", "description": "Maximum characters to read (default 12000)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_workspace_file",
            "description": "Create or overwrite a UTF-8 text FILE inside the active project workspace. 'path' MUST include a filename (e.g. '<filename>' or 'src/<filename>') and must NOT be a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or workspace-scoped FILE path including filename (e.g. '<filename>', NOT '.' or a folder path)",
                    },
                    "content": {"type": "string", "description": "Full text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_workspace_file",
            "description": "Apply one or more surgical search-and-replace patches to an existing UTF-8 text FILE inside the active project workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or workspace-scoped FILE path including filename (e.g. '<filename>')",
                    },
                    "search": {"type": "string", "description": "Exact existing snippet to locate"},
                    "replace": {"type": "string", "description": "Replacement snippet"},
                    "patches": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "search": {"type": "string"},
                                "replace": {"type": "string"},
                            },
                            "required": ["search", "replace"],
                        },
                        "description": "Optional list of {search, replace} patches",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_workspace_file",
            "description": "Delete an existing FILE inside the active project workspace (never a directory). Pre-delete backup snapshots are saved automatically under .kenny/runs/ in Agent Mode so deletions can be reverted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or workspace-scoped FILE path including filename (e.g. 'old_draft.txt')",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_html",
            "description": (
                "Render 100% self-contained HTML/CSS (with Flexbox/Grid, CSS gradients, system fonts, and inline SVG — "
                "no external URLs or CDN fonts) offline into a PNG, JPG/JPEG, or PDF file inside the active workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative workspace output file path (e.g. 'post.png', 'card.jpg', 'report.pdf')",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["png", "jpg", "jpeg", "pdf"],
                        "description": "Output format: png, jpg, jpeg, or pdf (inferred from path extension if omitted)",
                    },
                    "html": {
                        "type": "string",
                        "description": "Complete, self-contained HTML/CSS markup to render offline",
                    },
                    "width": {
                        "type": "integer",
                        "description": "Optional viewport width in pixels (default 1080 for images; omit for A4 PDF)",
                    },
                    "height": {
                        "type": "integer",
                        "description": "Optional viewport height in pixels (default 1080 for images; omit for A4 PDF)",
                    },
                    "full_page": {
                        "type": "boolean",
                        "description": "Optional full-page scrolling screenshot for PNG/JPG (default false)",
                    },
                },
                "required": ["path", "html"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_office",
            "description": "Read a native Microsoft Office or Visio file (.docx, .xlsx, .pptx, .vsdx) inside the workspace and extract structured Markdown.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the .docx, .xlsx, .pptx, or .vsdx file"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_office",
            "description": "Create a native Microsoft Office or Visio file (.docx, .xlsx, .pptx, .vsdx) from a structured JSON specification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "format": {"type": "string", "enum": ["docx", "xlsx", "pptx", "vsdx"]},
                    "path": {"type": "string", "description": "Output filename inside workspace (e.g. 'report.docx', 'budget.xlsx', 'deck.pptx')"},
                    "spec": {"type": "object", "description": "Structured JSON specification for the document"},
                },
                "required": ["path", "spec"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mega_list",
            "description": "List files and folders inside MEGA cloud strictly within /KennyWorkstation/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative subfolder path inside /KennyWorkstation/ (empty or '/' for sandbox root)",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mega_get",
            "description": "Download a file from MEGA (/KennyWorkstation/...) into the active local workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "remote": {"type": "string", "description": "Remote file path inside /KennyWorkstation/"},
                    "local": {"type": "string", "description": "Destination relative file path inside active workspace"},
                },
                "required": ["remote"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mega_put",
            "description": "Upload a file from the active local workspace into MEGA (/KennyWorkstation/...).",
            "parameters": {
                "type": "object",
                "properties": {
                    "local": {"type": "string", "description": "Source relative file path inside active workspace"},
                    "remote": {"type": "string", "description": "Target path inside /KennyWorkstation/"},
                },
                "required": ["local"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mega_delete",
            "description": (
                "Propose deleting a file inside /KennyWorkstation/ on MEGA. NEVER deletes autonomously — "
                "shows a manual confirmation card requiring explicit user approval."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "remote": {"type": "string", "description": "Remote file path inside /KennyWorkstation/ to propose deleting"},
                },
                "required": ["remote"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression, e.g. '2 * (3 + 4)'"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Return current local and UTC date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": "Navigate the built-in browser to a URL and return the page title and compact Accessibility Tree snapshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP/HTTPS URL to open"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_snapshot",
            "description": "Return current page URL, title, and compact Accessibility Tree snapshot with short element refs (e1, e2, ...).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Click an interactive element on the current page by its short ref ID (e.g. 'e3') and return updated snapshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Short element ref ID such as 'e3'"},
                },
                "required": ["ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_type",
            "description": "Type/fill text into an input element by its short ref ID and optionally press Enter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Short element ref ID such as 'e2'"},
                    "text": {"type": "string", "description": "Text to enter"},
                    "enter": {"type": "boolean", "description": "Press Enter after typing (default false)"},
                },
                "required": ["ref", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_scroll",
            "description": "Scroll the current browser page 'up' or 'down', or navigate 'back' in history.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down", "back"]},
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_back",
            "description": "Navigate back in browser history and return updated snapshot.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

LOCAL_OPENAI_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    tool_def
    for tool_def in OPENAI_TOOL_DEFINITIONS
    if tool_def.get("function", {}).get("name")
    not in ("write_workspace_file", "edit_workspace_file", "render_html", "create_office")
]

_SUPPRESSED_TAG_NAMES: tuple[str, ...] = (
    "kenny_tool",
    "tool_call",
    "function_call",
    *KNOWN_TOOL_NAMES,
)
_OPEN_PREFIX_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (f"<{name}", f"</{name}>") for name in _SUPPRESSED_TAG_NAMES
)
_MAX_OPEN_PREFIX_LEN = max(len(open_p) for open_p, _ in _OPEN_PREFIX_PAIRS)

# Fallback XML <invoke name="..."><parameter name="...">...</parameter></invoke> patterns
_MARKDOWN_FENCE_RE = re.compile(r"(`{3,})[\s\S]*?\1")
_INVOKE_XML_RE = re.compile(
    r"""<(?:[a-zA-Z0-9_-]+:)?invoke\s+[^>]*?\bname\s*=\s*(["'])(.*?)\1[^>]*>(.*?)</(?:[a-zA-Z0-9_-]+:)?invoke>""",
    re.DOTALL | re.IGNORECASE,
)
_INVOKE_PARAM_XML_RE = re.compile(
    r"""<(?:[a-zA-Z0-9_-]+:)?parameter\s+[^>]*?\bname\s*=\s*(["'])(.*?)\1[^>]*>(.*?)</(?:[a-zA-Z0-9_-]+:)?parameter>""",
    re.DOTALL | re.IGNORECASE,
)
_INVOKE_NAME_ATTR_RE = re.compile(r"""\bname\s*=\s*(["'])(.*?)\1""", re.DOTALL | re.IGNORECASE)
_EMPTY_FUNCTION_CALLS_WRAP_RE = re.compile(
    r"""<(?:[a-zA-Z0-9_-]+:)?function_calls(?:\s+[^>]*)?>\s*</(?:[a-zA-Z0-9_-]+:)?function_calls>""",
    re.DOTALL | re.IGNORECASE,
)
_FUNCTION_CALLS_TAG_RE = re.compile(
    r"""</?(?:[a-zA-Z0-9_-]+:)?function_calls(?:\s+[^>]*)?>""",
    re.IGNORECASE,
)

# Data-driven parameter type map derived from OPENAI_TOOL_DEFINITIONS + browser tools
def _build_tool_param_types() -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {
        "browser_open": {"url": "string"},
        "browser_snapshot": {},
        "browser_click": {"ref": "string"},
        "browser_type": {"ref": "string", "text": "string", "enter": "boolean"},
        "browser_scroll": {"direction": "string"},
        "browser_back": {},
        "run_terminal": {"command": "string", "shell": "string", "timeout": "number"},
    }
    for td in OPENAI_TOOL_DEFINITIONS:
        fn = td.get("function") or {}
        name = str(fn.get("name") or "").strip()
        props = (fn.get("parameters") or {}).get("properties") or {}
        if name and isinstance(props, dict):
            mapping[name] = {
                str(pk): str(pv.get("type") or "")
                for pk, pv in props.items()
                if isinstance(pv, dict) and pv.get("type")
            }
    return mapping


_TOOL_PARAM_TYPES: dict[str, dict[str, str]] = _build_tool_param_types()


def _mask_markdown_code_fences(text: str) -> str:
    """Replace markdown fenced code blocks with equal-length spaces to preserve char offsets."""
    if "```" not in text:
        return text
    return _MARKDOWN_FENCE_RE.sub(lambda m: " " * len(m.group(0)), text)


def _coerce_invoke_param_value(raw_val: str, expected_type: str | None) -> Any:
    """Coerce an XML <parameter> value using tool schema type or safe JSON literal parsing."""
    val = _extract_xml_body_verbatim(raw_val)
    stripped = val.strip()
    if expected_type == "string":
        return val
    if expected_type == "boolean":
        low = stripped.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        return val
    if expected_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    if expected_type in ("integer", "number"):
        try:
            if "." not in stripped and "e" not in stripped.lower():
                return int(stripped)
            return float(stripped)
        except ValueError:
            return val
    if expected_type in ("array", "object"):
        try:
            parsed = json.loads(stripped)
            if (expected_type == "array" and isinstance(parsed, list)) or (
                expected_type == "object" and isinstance(parsed, dict)
            ):
                return parsed
        except json.JSONDecodeError:
            return val
        return val

    # Unknown/flexible parameter: only parse clear JSON literals, preserve plain/multiline strings verbatim
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return val
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return val
    return val


def parse_invoke_xml_tool_calls(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Parse fallback XML `<invoke name="..."><parameter name="...">...</parameter></invoke>` calls.

    - Ignores `<invoke>` tags inside markdown fenced code blocks (```...```).
    - Validates tool names against `allowed_tools` (defaults to `KNOWN_TOOL_NAMES`).
    - Coerces parameter types safely using schema types or JSON literals.
    - Returns `(normalized_calls, cleaned_text)` where each call matches OpenAI `tool_calls` shape
      with a unique `call_<hex>` id, and only successfully parsed XML blocks (+ empty wrappers)
      are removed from `cleaned_text`.
    """
    if not text or "invoke" not in text.lower():
        return [], text

    valid_tools = (
        {canonicalize_tool_name(t) for t in allowed_tools}
        if allowed_tools is not None
        else {canonicalize_tool_name(t) for t in KNOWN_TOOL_NAMES}
    )
    masked = _mask_markdown_code_fences(text)
    parsed_calls: list[dict[str, Any]] = []
    remove_spans: list[tuple[int, int]] = []

    for match in _INVOKE_XML_RE.finditer(masked):
        raw_name = match.group(2).strip()
        canonical_name = canonicalize_tool_name(raw_name)
        if canonical_name not in valid_tools:
            continue

        start, end = match.span()
        inner_raw = text[match.start(3) : match.end(3)]
        param_types = _TOOL_PARAM_TYPES.get(canonical_name, {})
        args: dict[str, Any] = {}
        for pm in _INVOKE_PARAM_XML_RE.finditer(inner_raw):
            p_name = pm.group(2).strip()
            p_raw_val = pm.group(3)
            args[p_name] = _coerce_invoke_param_value(p_raw_val, param_types.get(p_name))

        norm_args = normalize_tool_args(canonical_name, args)
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        parsed_calls.append(
            {
                "id": call_id,
                "type": "function",
                "tool": canonical_name,
                "args": norm_args,
                "function": {
                    "name": canonical_name,
                    "arguments": json.dumps(norm_args, ensure_ascii=False),
                },
            }
        )
        remove_spans.append((start, end))

    if not parsed_calls:
        return [], text

    # Remove only matched valid <invoke> spans (preserving code blocks & unmatched tags)
    pieces: list[str] = []
    cursor = 0
    for start, end in remove_spans:
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    cleaned = "".join(pieces)
    # Remove now-empty <function_calls>...</function_calls> wrappers outside code fences
    cleaned_masked = _mask_markdown_code_fences(cleaned)
    wrap_spans = [m.span() for m in _EMPTY_FUNCTION_CALLS_WRAP_RE.finditer(cleaned_masked)]
    if wrap_spans:
        w_pieces: list[str] = []
        w_cursor = 0
        for ws, we in wrap_spans:
            w_pieces.append(cleaned[w_cursor:ws])
            w_cursor = we
        w_pieces.append(cleaned[w_cursor:])
        cleaned = "".join(w_pieces)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return parsed_calls, cleaned

_EDIT_FILE_XML_ATTR_RE = re.compile(
    r"""<edit_workspace_file\s+[^>]*(?:path|file_path|filepath|filePath|filename|file_name|fileName)\s*=\s*(["'])(.*?)\1[^>]*>(.*?)</edit_workspace_file>""",
    re.DOTALL | re.IGNORECASE,
)
_SEARCH_REPLACE_PAIR_RE = re.compile(
    r"""<search>(.*?)</search>\s*<replace>(.*?)</replace>""",
    re.DOTALL | re.IGNORECASE,
)
_WRITE_FILE_XML_ATTR_RE = re.compile(
    r"""<(write_workspace_file|write_file)\s+[^>]*(?:path|file_path|filepath|filePath|filename|file_name|fileName)\s*=\s*(["'])(.*?)\2[^>]*>(.*?)</\1>""",
    re.DOTALL | re.IGNORECASE,
)
_RENDER_HTML_XML_ATTR_RE = re.compile(
    r"""<render_html(?:\s+([^>]*?))?\s*>(.*?)</render_html>""",
    re.DOTALL | re.IGNORECASE,
)
_CREATE_OFFICE_XML_ATTR_RE = re.compile(
    r"""<create_office(?:\s+([^>]*?))?\s*>(.*?)</create_office>""",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_BLOCK_RE = re.compile(r"<kenny_tool>\s*(\{.*\})\s*</kenny_tool>", re.DOTALL)
_WRAPPER_TOOL_RE = re.compile(r"<(?:tool_call|function_call)>\s*(.*?)\s*</(?:tool_call|function_call)>", re.DOTALL)
_DIRECT_TOOL_RE = re.compile(
    rf"<({'|'.join(re.escape(n) for n in KNOWN_TOOL_NAMES)})(?:\s+([^>]*?))?\s*(?:/>|>\s*(.*?)\s*</\1>)",
    re.DOTALL | re.IGNORECASE,
)
_VOID_TOOL_NAMES: tuple[str, ...] = (
    "run_terminal",
    "run_cmd",
    "read_workspace_file",
    "read_file",
    "list_workspace_files",
    "read_office",
    "run_windows_terminal",
    "ssh_run",
    "mega_list",
    "mega_get",
    "mega_put",
    "mega_delete",
    "calculate",
    "get_datetime",
    *BROWSER_TOOL_NAMES,
)
_SSH_RUN_XML_RE = re.compile(
    r"""<ssh_run(?:\s+([^>]*?))?\s*(?:/>|>(.*?)</ssh_run>)""",
    re.DOTALL | re.IGNORECASE,
)
_RUN_TERMINAL_XML_RE = re.compile(
    r"""<(run_terminal|run_cmd)(?:\s+([^>]*?))?\s*(?:/>|>(.*?)</\1>)""",
    re.DOTALL | re.IGNORECASE,
)
_VOID_DIRECT_TOOL_RE = re.compile(
    rf"<({'|'.join(re.escape(n) for n in _VOID_TOOL_NAMES)})(?:\s+([^>]*?))?\s*/?>",
    re.DOTALL | re.IGNORECASE,
)
_XML_ATTR_PAIR_RE = re.compile(r"""([a-zA-Z0-9_]+)\s*=\s*(["'])(.*?)\2""", re.DOTALL)
_QWEN_FUNC_RE = re.compile(r"<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>", re.DOTALL)
_QWEN_PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_ALL_TOOL_STRIP_RE = re.compile(
    rf"<({'|'.join(re.escape(n) for n in _SUPPRESSED_TAG_NAMES)})(?:\s+[^>]*)?(?:/>|>.*?</\1>)",
    re.DOTALL | re.IGNORECASE,
)


def _extract_xml_body_verbatim(raw_body: str) -> str:
    """Strip only a single newline immediately adjacent to XML tags; preserve all code indentation."""
    body = raw_body
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    if body.endswith("\r\n"):
        body = body[:-2]
    elif body.endswith("\n"):
        body = body[:-1]
    return body

_PATH_ALIASES: tuple[str, ...] = (
    "path",
    "file_path",
    "filepath",
    "filePath",
    "filename",
    "file_name",
    "fileName",
    "file",
    "target_path",
    "target",
)
_CONTENT_ALIASES: tuple[str, ...] = (
    "content",
    "code",
    "text",
    "data",
    "body",
    "file_content",
    "contents",
)


def normalize_tool_args(tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
    """Normalize common hallucinated parameter aliases (e.g. file_path/filename -> path)."""
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    if tool_name in (
        "write_workspace_file",
        "edit_workspace_file",
        "delete_workspace_file",
        "read_workspace_file",
        "list_workspace_files",
        "render_html",
        "read_office",
        "create_office",
    ):
        if not str(args.get("path") or "").strip():
            for alias in _PATH_ALIASES:
                val = args.get(alias)
                if isinstance(val, str) and val.strip():
                    args["path"] = val.strip()
                    break
    if tool_name == "write_workspace_file":
        if "content" not in args or args["content"] is None:
            for alias in _CONTENT_ALIASES:
                if alias in args and args[alias] is not None:
                    args["content"] = str(args[alias])
                    break
    elif tool_name == "render_html":
        if "html" not in args or args["html"] is None:
            for alias in ("content", "markup", "code", "body", "source", "document"):
                if alias in args and args[alias] is not None:
                    args["html"] = str(args[alias])
                    break
        if not str(args.get("format") or "").strip():
            for alias in ("fmt", "type", "output_format"):
                val = args.get(alias)
                if isinstance(val, str) and val.strip():
                    args["format"] = val.strip()
                    break
    elif tool_name == "create_office":
        if "spec" not in args or args["spec"] is None:
            for alias in ("json", "content", "data", "body", "document"):
                if alias in args and args[alias] is not None:
                    args["spec"] = args[alias]
                    break
        if not str(args.get("format") or "").strip():
            for alias in ("fmt", "type", "output_format"):
                val = args.get(alias)
                if isinstance(val, str) and val.strip():
                    args["format"] = val.strip()
                    break
    elif tool_name == "run_windows_terminal":
        if not str(args.get("command") or "").strip():
            for alias in ("cmd", "script", "shell_command"):
                val = args.get(alias)
                if isinstance(val, str) and val.strip():
                    args["command"] = val.strip()
                    break
    elif tool_name == "ssh_run":
        if not str(args.get("cmd") or "").strip():
            for alias in ("command", "script", "shell_command"):
                val = args.get(alias)
                if isinstance(val, str) and val.strip():
                    args["cmd"] = val.strip()
                    break
    elif tool_name == "calculate":
        if not str(args.get("expression") or "").strip():
            for alias in ("expr", "formula", "math"):
                val = args.get(alias)
                if isinstance(val, str) and val.strip():
                    args["expression"] = val.strip()
                    break
    return args


def parse_tool_arguments_json(raw: str, *, tool_name: str = "") -> tuple[dict[str, Any], str | None]:
    """Parse tool-call JSON arguments resiliently (handles literal newlines & alias keys).

    Returns (parsed_dict, error_message_or_None).
    """
    s = (raw or "").strip()
    if not s:
        return {}, None

    last_err: str | None = None
    candidates = [s]
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start and (start > 0 or end < len(s) - 1):
        candidates.append(s[start : end + 1])

    for cand in candidates:
        for strict in (True, False):
            try:
                loaded = json.loads(cand, strict=strict)
                if isinstance(loaded, dict):
                    return normalize_tool_args(tool_name, loaded), None
            except json.JSONDecodeError as exc:
                last_err = str(exc)

    # Last-resort recovery for malformed JSON (e.g. unescaped quotes in large code blocks):
    # extract key=value strings for known path keys so we at least see what the model intended.
    recovered: dict[str, Any] = {}
    path_match = re.search(
        r'"(?:path|file_path|filepath|filePath|filename|file_name|fileName|file|target_path)"\s*:\s*"([^"\r\n]+)"',
        s,
    )
    if path_match:
        recovered["path"] = path_match.group(1).strip()

    return normalize_tool_args(tool_name, recovered), (
        f"Malformed or truncated tool JSON arguments ({last_err or 'invalid JSON'}; raw_len={len(s)})."
    )

_SAFE_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def strip_tool_blocks(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
) -> str:
    """Remove <kenny_tool>, <tool_call>, direct <tool_name>, and valid fallback <invoke> XML blocks."""
    cleaned = _ALL_TOOL_STRIP_RE.sub("", text)
    cleaned = _VOID_DIRECT_TOOL_RE.sub("", cleaned)
    if "invoke" in cleaned.lower():
        _, cleaned = parse_invoke_xml_tool_calls(cleaned, allowed_tools=allowed_tools)
    return cleaned.strip()


class _ToolTagStreamFilter:
    """Incrementally filters out raw XML tool-call blocks (including attribute tags & valid <invoke>) during streaming.

    Respects markdown fenced code blocks (```...```) so example XML inside code blocks is never corrupted.
    """

    def __init__(self, *, allowed_tools: set[str] | frozenset[str] | None = None) -> None:
        self._buf: str = ""
        self._active_close_tag: str | None = None
        self._in_open_header: bool = False
        self._checking_invoke_header: bool = False
        self._invoke_header_buf: str = ""
        self._in_code_fence: bool = False
        self._allowed_tools: set[str] = (
            {canonicalize_tool_name(t) for t in allowed_tools}
            if allowed_tools is not None
            else {canonicalize_tool_name(t) for t in KNOWN_TOOL_NAMES}
        )
        self._stream_prefixes: tuple[tuple[str, str], ...] = (
            *_OPEN_PREFIX_PAIRS,
            ("<invoke", "</invoke>"),
            ("<antml:invoke", "</antml:invoke>"),
            ("<function_calls", "</function_calls>"),
            ("<antml:function_calls", "</antml:function_calls>"),
        )
        self._max_prefix_len: int = max(len(p) for p, _ in self._stream_prefixes)

    def _emit_visible_chunk(self, chunk: str) -> str:
        """Track markdown triple-backtick code fences while passing visible text through."""
        if not chunk:
            return ""
        idx = 0
        while True:
            fence_pos = chunk.find("```", idx)
            if fence_pos == -1:
                break
            self._in_code_fence = not self._in_code_fence
            idx = fence_pos + 3
        return chunk

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []

        while self._buf:
            if self._active_close_tag is not None:
                if self._in_open_header:
                    gt_idx = self._buf.find(">")
                    if gt_idx == -1:
                        if self._checking_invoke_header:
                            self._invoke_header_buf += self._buf
                            self._buf = ""
                            if len(self._invoke_header_buf) > 512:
                                # Malformed overly long header: release verbatim
                                out.append(self._emit_visible_chunk(self._invoke_header_buf))
                                self._invoke_header_buf = ""
                                self._checking_invoke_header = False
                                self._in_open_header = False
                                self._active_close_tag = None
                            break
                        if len(self._buf) > 512:
                            self._buf = self._buf[-512:]
                        break
                    header = self._buf[:gt_idx]
                    self._buf = self._buf[gt_idx + 1 :]
                    self._in_open_header = False

                    if self._checking_invoke_header:
                        full_header = self._invoke_header_buf + header + ">"
                        self._invoke_header_buf = ""
                        self._checking_invoke_header = False
                        name_m = _INVOKE_NAME_ATTR_RE.search(full_header)
                        tool_ok = bool(
                            name_m and canonicalize_tool_name(name_m.group(2).strip()) in self._allowed_tools
                        )
                        if not tool_ok:
                            # Unknown/disallowed <invoke>: keep verbatim in visible output
                            out.append(self._emit_visible_chunk(full_header))
                            self._active_close_tag = None
                            continue
                        if header.rstrip().endswith("/"):
                            self._active_close_tag = None
                        continue

                    if self._active_close_tag in ("</function_calls>", "</antml:function_calls>"):
                        # Strip wrapper opening tag only; keep inspecting inner content
                        self._active_close_tag = None
                        continue
                    if header.rstrip().endswith("/"):
                        # Self-closing XML tool tag e.g. <read_workspace_file path="calculator.py" />
                        self._active_close_tag = None
                    continue
                close_tag = self._active_close_tag
                close_idx = self._buf.lower().find(close_tag.lower())
                if close_idx == -1:
                    if len(self._buf) > len(close_tag):
                        self._buf = self._buf[-(len(close_tag) - 1) :]
                    break
                self._buf = self._buf[close_idx + len(close_tag) :]
                self._active_close_tag = None
            elif self._in_code_fence:
                fence_pos = self._buf.find("```")
                if fence_pos == -1:
                    # Hold back up to 2 trailing backticks in case fence splits across chunks
                    hold = 2 if self._buf.endswith("``") else (1 if self._buf.endswith("`") else 0)
                    if hold:
                        out.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    break
                out.append(self._buf[: fence_pos + 3])
                self._buf = self._buf[fence_pos + 3 :]
                self._in_code_fence = False
            else:
                buf_low = self._buf.lower()
                # Never match XML tool tags past an opening markdown code fence
                fence_pos = self._buf.find("```")
                scan_limit = fence_pos if fence_pos != -1 else len(self._buf)

                earliest_idx = -1
                matched_prefix_len = 0
                matched_close = ""
                need_more_at = -1

                for open_p, close_t in self._stream_prefixes:
                    search_from = 0
                    while search_from < scan_limit:
                        idx = buf_low.find(open_p, search_from, scan_limit)
                        if idx == -1:
                            break
                        after_pos = idx + len(open_p)
                        if after_pos >= len(self._buf):
                            if need_more_at == -1 or idx < need_more_at:
                                need_more_at = idx
                            break
                        next_ch = self._buf[after_pos]
                        if next_ch in (">", "/", " ", "\t", "\r", "\n"):
                            if earliest_idx == -1 or idx < earliest_idx:
                                earliest_idx = idx
                                matched_prefix_len = len(open_p)
                                matched_close = close_t
                            break
                        search_from = idx + 1

                # Also strip stray closing </function_calls> / </antml:function_calls> wrappers outside fences
                for fc_close in ("</function_calls>", "</antml:function_calls>"):
                    fc_idx = buf_low.find(fc_close, 0, scan_limit)
                    if fc_idx != -1 and (earliest_idx == -1 or fc_idx < earliest_idx):
                        earliest_idx = fc_idx
                        matched_prefix_len = len(fc_close)
                        matched_close = ""

                if earliest_idx != -1 and (need_more_at == -1 or earliest_idx < need_more_at):
                    if earliest_idx > 0:
                        out.append(self._emit_visible_chunk(self._buf[:earliest_idx]))
                    raw_open = self._buf[earliest_idx : earliest_idx + matched_prefix_len]
                    self._buf = self._buf[earliest_idx + matched_prefix_len :]
                    if matched_close == "":
                        # Closing </function_calls> tag: already consumed
                        continue
                    self._active_close_tag = matched_close
                    self._in_open_header = True
                    if matched_close in ("</invoke>", "</antml:invoke>"):
                        self._checking_invoke_header = True
                        self._invoke_header_buf = raw_open
                    continue

                if fence_pos != -1 and (need_more_at == -1 or fence_pos < need_more_at):
                    out.append(self._buf[: fence_pos + 3])
                    self._buf = self._buf[fence_pos + 3 :]
                    self._in_code_fence = True
                    continue

                if need_more_at != -1:
                    if need_more_at > 0:
                        out.append(self._emit_visible_chunk(self._buf[:need_more_at]))
                        self._buf = self._buf[need_more_at:]
                    break

                # Hold back partial prefix of any suppressed tag or ``` code fence
                hold = 0
                max_check = min(len(self._buf), self._max_prefix_len - 1)
                for k in range(max_check, 0, -1):
                    suffix = buf_low[-k:]
                    if any(open_p.startswith(suffix) for open_p, _ in self._stream_prefixes) or (
                        "</function_calls>".startswith(suffix) or "</antml:function_calls>".startswith(suffix)
                    ):
                        hold = k
                        break
                if hold < 2 and self._buf.endswith("``"):
                    hold = 2
                elif hold < 1 and self._buf.endswith("`"):
                    hold = 1

                if hold:
                    out.append(self._emit_visible_chunk(self._buf[:-hold]))
                    self._buf = self._buf[-hold:]
                else:
                    out.append(self._emit_visible_chunk(self._buf))
                    self._buf = ""
                break

        return "".join(out)

    def flush(self) -> str:
        if self._active_close_tag is not None:
            self._buf = ""
            self._active_close_tag = None
            self._in_open_header = False
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def safe_calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions via AST (no eval)."""

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _SAFE_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    tree = ast.parse(expression, mode="eval")
    return str(_eval(tree))


def apply_search_replace_patches(
    original_text: str,
    patches: list[dict[str, str]],
) -> tuple[str | None, str | None, int]:
    """Apply surgical search/replace patches leniently without corrupting the file on mismatch.

    Matching order per patch:
      1. Exact substring match
      2. Normalized LF line endings (preserving original file CRLF/LF on output)
      3. Line-by-line match tolerating trailing whitespace differences

    Returns (updated_text_or_None, error_message_or_None, applied_count).
    """
    if not patches:
        return None, "No <search>/<replace> patches were provided.", 0

    use_crlf = "\r\n" in original_text
    current = original_text.replace("\r\n", "\n")
    applied = 0

    for idx, patch in enumerate(patches, start=1):
        raw_search = str(patch.get("search", ""))
        raw_replace = str(patch.get("replace", ""))
        if not raw_search:
            return None, f"Patch #{idx} has an empty <search> block.", applied

        search_lf = raw_search.replace("\r\n", "\n")
        replace_lf = raw_replace.replace("\r\n", "\n")

        # Pass 1 & 2: Exact match (with LF normalization)
        if search_lf in current:
            current = current.replace(search_lf, replace_lf, 1)
            applied += 1
            continue

        # Pass 3: Line-by-line match tolerating trailing whitespace on each line
        cur_lines = current.split("\n")
        srch_lines = search_lf.split("\n")
        # Strip a single leading/trailing blank line if present in search block
        while len(srch_lines) > 1 and srch_lines[0] == "" and srch_lines[1].strip():
            srch_lines = srch_lines[1:]
        while len(srch_lines) > 1 and srch_lines[-1] == "" and srch_lines[-2].strip():
            srch_lines = srch_lines[:-1]

        matched_start = -1
        srch_norm = [ln.rstrip() for ln in srch_lines]
        n_srch = len(srch_norm)
        if n_srch > 0 and n_srch <= len(cur_lines):
            for start_i in range(0, len(cur_lines) - n_srch + 1):
                if all(cur_lines[start_i + k].rstrip() == srch_norm[k] for k in range(n_srch)):
                    matched_start = start_i
                    break

        if matched_start != -1:
            rep_lines = replace_lf.split("\n")
            cur_lines[matched_start : matched_start + n_srch] = rep_lines
            current = "\n".join(cur_lines)
            applied += 1
            continue

        # Pass 4: Exact relative-indentation match (tolerates uniform leading-indent shift
        # when a small model miscounts outer spaces, while re-indenting <replace> to match
        # the target block's exact base indentation).
        def _common_leading_ws(lines: list[str]) -> str:
            indents = [ln[: len(ln) - len(ln.lstrip(" \t"))] for ln in lines if ln.strip()]
            if not indents:
                return ""
            prefix = indents[0]
            for ind in indents[1:]:
                while prefix and not ind.startswith(prefix):
                    prefix = prefix[:-1]
            return prefix

        srch_base = _common_leading_ws(srch_norm)
        srch_rel = [ln[len(srch_base) :] if ln.strip() else "" for ln in srch_norm]
        if n_srch > 0 and any(srch_rel) and n_srch <= len(cur_lines):
            matched_rel_start = -1
            matched_win_base = ""
            for start_i in range(0, len(cur_lines) - n_srch + 1):
                win_norm = [cur_lines[start_i + k].rstrip() for k in range(n_srch)]
                win_base = _common_leading_ws(win_norm)
                win_rel = [ln[len(win_base) :] if ln.strip() else "" for ln in win_norm]
                if win_rel == srch_rel:
                    matched_rel_start = start_i
                    matched_win_base = win_base
                    break
            if matched_rel_start != -1:
                reindented_rep: list[str] = []
                for rln in replace_lf.split("\n"):
                    if not rln.strip():
                        reindented_rep.append("")
                    elif srch_base and rln.startswith(srch_base):
                        reindented_rep.append(matched_win_base + rln[len(srch_base) :])
                    else:
                        reindented_rep.append(matched_win_base + rln)
                cur_lines[matched_rel_start : matched_rel_start + n_srch] = reindented_rep
                current = "\n".join(cur_lines)
                applied += 1
                continue

        preview = search_lf.strip().splitlines()[0][:120] if search_lf.strip() else "(blank)"
        return (
            None,
            (
                f"Patch #{idx} <search> block did not match existing file content "
                f"(first line: {preview!r}). File was left untouched; call read_workspace_file "
                f"and copy exact existing lines into <search>."
            ),
            applied,
        )

    final_text = current.replace("\n", "\r\n") if use_crlf else current
    return final_text, None, applied


class KennyToolkit:
    """Executes Kenny agent tools safely within the workspace, extracted archives, and system terminal."""

    def __init__(
        self,
        workspace_dir: Path,
        terminal: WindowsTerminal,
        extra_read_roots: list[Path] | None = None,
        mega_client: MegaClient | None = None,
        render_output_dir: Path | None = None,
        terminal_approval_manager: TerminalApprovalManager | None = None,
        terminal_policy_getter: Any = None,
        browser_tool: BrowserTool | None = None,
        run_session: RunSession | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.terminal = terminal
        self.extra_read_roots: list[Path] = [p.resolve() for p in (extra_read_roots or [])]
        self.mega_client = mega_client or MegaClient()
        self.render_output_dir: Path | None = render_output_dir.resolve() if render_output_dir else None
        self.terminal_approval_manager = terminal_approval_manager or TerminalApprovalManager()
        self._terminal_policy_getter = terminal_policy_getter
        self.browser_tool = browser_tool or BrowserTool()
        self.run_session: RunSession | None = run_session

    def get_terminal_policy(self) -> dict[str, Any]:
        if callable(self._terminal_policy_getter):
            pol = self._terminal_policy_getter()
            if isinstance(pol, dict):
                return pol
        s = load_settings()
        return {
            "turbo_mode": bool(s.terminal_turbo_mode),
            "blacklist": list(s.terminal_blacklist or []),
            "whitelist_enabled": bool(s.terminal_whitelist_enabled),
            "whitelist": list(s.terminal_whitelist or []),
        }

    def evaluate_terminal_command(self, command: str) -> TerminalPermissionDecision:
        pol = self.get_terminal_policy()
        return evaluate_terminal_permission(
            command,
            turbo_mode=bool(pol.get("turbo_mode", False)),
            blacklist=list(pol.get("blacklist") or []),
            whitelist_enabled=bool(pol.get("whitelist_enabled", False)),
            whitelist=list(pol.get("whitelist") or []),
        )

    def register_read_root(self, root: Path) -> None:
        resolved = root.resolve()
        if resolved not in self.extra_read_roots:
            self.extra_read_roots.append(resolved)

    def _resolve_workspace_path(self, raw_path: str, *, allow_extra_read_roots: bool = False) -> Path:
        candidate = Path(raw_path or ".")
        if not candidate.is_absolute():
            candidate = self.workspace_dir / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.workspace_dir)
            return resolved
        except ValueError:
            pass
        if allow_extra_read_roots:
            for extra in self.extra_read_roots:
                try:
                    resolved.relative_to(extra)
                    return resolved
                except ValueError:
                    continue
        raise PermissionError(
            f"Path '{raw_path}' is outside the Kenny workspace ({self.workspace_dir})."
        )

    async def execute_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        terminal_pre_approved: bool = False,
        run_session: RunSession | None = None,
    ) -> dict[str, Any]:
        tool_name = canonicalize_tool_name(tool_name)
        args = normalize_tool_args(tool_name, args)
        active_run = run_session if run_session is not None else self.run_session
        if args.get("_parse_error"):
            return {
                "ok": False,
                "tool": tool_name,
                "error": (
                    f"Tool call arguments could not be parsed as valid JSON: {args['_parse_error']} "
                    f"Please emit valid JSON with properly escaped quotes/newlines and required keys."
                ),
            }
        try:
            if tool_name == "run_windows_terminal":
                command = str(args.get("command", "")).strip()
                raw_shell = str(args.get("shell") or "").strip().lower()
                shell: ShellType = (
                    raw_shell  # type: ignore[assignment]
                    if raw_shell in ("powershell", "cmd", "bash", "sh")
                    else self.terminal.default_shell
                )
                timeout = float(args.get("timeout", 30.0))

                # Strictly enforce Blacklist -> Whitelist -> Turbo/Confirm on EVERY terminal execution
                decision = self.evaluate_terminal_command(command)
                if decision.action == "block":
                    record_debug(
                        "terminal_security",
                        f"Blocked terminal command ({decision.policy_source}): {command[:120]}",
                        level="WARNING",
                        details={
                            "command": command,
                            "policy_source": decision.policy_source,
                            "matched_rule": decision.matched_rule,
                            "reason": decision.reason,
                        },
                    )
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "blocked": True,
                        "policy_source": decision.policy_source,
                        "command": command,
                        "error": decision.reason,
                    }
                if decision.action == "confirm" and not terminal_pre_approved:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "requires_confirmation": True,
                        "command": command,
                        "shell": shell,
                        "cwd": str(self.terminal.cwd),
                        "error": decision.reason,
                    }

                res = await self.terminal.execute(command, shell=shell, timeout_seconds=timeout)
                return {
                    "ok": res.exit_code == 0 and not res.timed_out,
                    "tool": tool_name,
                    "result": res.to_dict(),
                }

            if tool_name == "ssh_run":
                cmd = str(args.get("cmd") or "")
                if not cmd.strip():
                    return {"ok": False, "tool": tool_name, "error": "Missing required 'cmd' bash command."}
                host = str(args.get("host") or os.environ.get("KENNY_SSH_HOST", "")).strip()
                cwd = str(args.get("cwd") or os.environ.get("KENNY_SSH_CWD", "")).strip()
                if not host:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": "Missing required 'host' (pass host='user@server' or set KENNY_SSH_HOST).",
                    }
                try:
                    timeout_s = max(1, int(args.get("timeout", 60)))
                except (TypeError, ValueError):
                    timeout_s = 60
                raw_full = args.get("full", False)
                full_flag = (
                    raw_full.strip().lower() in ("1", "true", "yes")
                    if isinstance(raw_full, str)
                    else bool(raw_full)
                )

                # Enforce Kenny's command security policy on the raw remote bash command
                decision = self.evaluate_terminal_command(cmd)
                if decision.action == "block":
                    record_debug(
                        "terminal_security",
                        f"Blocked ssh_run command ({decision.policy_source}): {cmd[:120]}",
                        level="WARNING",
                        details={
                            "host": host,
                            "cwd": cwd,
                            "command": cmd,
                            "policy_source": decision.policy_source,
                            "matched_rule": decision.matched_rule,
                            "reason": decision.reason,
                        },
                    )
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "blocked": True,
                        "policy_source": decision.policy_source,
                        "command": cmd,
                        "host": host,
                        "cwd": cwd,
                        "error": decision.reason,
                    }
                if decision.action == "confirm" and not terminal_pre_approved:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "requires_confirmation": True,
                        "command": cmd,
                        "shell": "ssh",
                        "host": host,
                        "cwd": cwd,
                        "error": decision.reason,
                    }

                # Resolve ssh_bridge.py from active workspace (or extra roots); never modify ssh_bridge.py
                bridge_path: Path | None = None
                for root in (self.workspace_dir, *self.extra_read_roots):
                    candidate = (Path(root) / "ssh_bridge.py").resolve()
                    if candidate.is_file():
                        bridge_path = candidate
                        break
                if bridge_path is None:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"ssh_bridge.py not found in workspace directory: {self.workspace_dir}",
                    }

                bridge_args = [sys.executable, str(bridge_path), "run", "--stdin"]
                if host:
                    bridge_args.extend(["--host", host])
                if cwd:
                    bridge_args.extend(["--cwd", cwd])
                bridge_args.extend(["--timeout", str(timeout_s)])
                if full_flag:
                    bridge_args.append("--full")

                started_at = time.monotonic()
                try:
                    proc = await asyncio.to_thread(
                        subprocess.run,
                        bridge_args,
                        input=cmd,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        capture_output=True,
                        shell=False,
                        timeout=timeout_s + 20,
                    )
                except subprocess.TimeoutExpired as exc:
                    elapsed_ms = int((time.monotonic() - started_at) * 1000)
                    partial_out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", errors="replace") if exc.stdout else "")
                    partial_err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", errors="replace") if exc.stderr else "")
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"ssh_run timed out after {timeout_s + 20}s",
                        "result": {
                            "command": cmd,
                            "host": host,
                            "cwd": cwd,
                            "shell": "ssh",
                            "exit_code": -1,
                            "stdout": partial_out,
                            "stderr": (partial_err + f"\n[ssh_run] Timed out after {timeout_s + 20}s").strip(),
                            "duration_ms": elapsed_ms,
                            "timed_out": True,
                        },
                    }
                elapsed_ms = int((time.monotonic() - started_at) * 1000)
                return {
                    "ok": proc.returncode == 0,
                    "tool": tool_name,
                    "result": {
                        "command": cmd,
                        "host": host,
                        "cwd": cwd,
                        "shell": "ssh",
                        "exit_code": int(proc.returncode),
                        "stdout": proc.stdout or "",
                        "stderr": proc.stderr or "",
                        "duration_ms": elapsed_ms,
                        "timed_out": False,
                    },
                }

            if tool_name == "list_workspace_files":
                target = self._resolve_workspace_path(
                    str(args.get("path", ".")), allow_extra_read_roots=True
                )
                if not target.exists() or not target.is_dir():
                    return {"ok": False, "tool": tool_name, "error": f"Not a directory: {target}"}
                entries = []
                for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:200]:
                    entries.append(
                        {
                            "name": item.name,
                            "type": "dir" if item.is_dir() else "file",
                            "size": item.stat().st_size if item.is_file() else None,
                        }
                    )
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {"path": str(target), "entries": entries},
                }

            if tool_name == "read_workspace_file":
                target = self._resolve_workspace_path(
                    str(args.get("path", "")), allow_extra_read_roots=True
                )
                if not target.exists() or not target.is_file():
                    return {"ok": False, "tool": tool_name, "error": f"File not found: {target}"}
                max_chars = int(args.get("max_chars", 12000))
                text = target.read_text(encoding="utf-8", errors="replace")
                truncated = len(text) > max_chars
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {
                        "path": str(target),
                        "content": text[:max_chars],
                        "truncated": truncated,
                    },
                }

            if tool_name == "write_workspace_file":
                raw_path = str(args.get("path", "")).strip()
                if not raw_path or raw_path in (".", "./", ".\\", "/", "\\") or raw_path.endswith(("/", "\\")):
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Invalid file path {raw_path!r}: 'path' must be a full file path "
                            f"including a filename (for example, 'calculator.py' or 'src/app.py'), "
                            f"not empty or a directory."
                        ),
                    }
                target = self._resolve_workspace_path(raw_path)
                if target.exists() and target.is_dir():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Cannot write to '{target}' because it is an existing directory, not a file. "
                            f"Pass a full file path including a filename (for example, 'calculator.py' or "
                            f"'{target.name}/calculator.py')."
                        ),
                    }
                office_ext = target.suffix.lower()
                if office_ext in BINARY_OFFICE_EXTENSIONS:
                    fmt = office_ext.lstrip(".")
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Blocked write_workspace_file for binary Office format '{raw_path}' "
                            f"(writing plain text to '{office_ext}' produces a corrupted file). "
                            f'Use <create_office format="{fmt}" path="{raw_path}">{{...JSON spec...}}</create_office> instead.'
                        ),
                    }
                content = str(args.get("content", ""))
                pending_change = active_run.prepare_change(target, tool_name) if active_run is not None else None
                target.parent.mkdir(parents=True, exist_ok=True)
                content_bytes = content.encode("utf-8")
                try:
                    target.write_bytes(content_bytes)
                except Exception:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    raise
                if active_run is not None:
                    active_run.commit_change(
                        pending_change,
                        action="modify" if (pending_change and pending_change.existed_before) else "create",
                    )
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {"path": str(target), "bytes_written": len(content_bytes)},
                }

            if tool_name == "delete_workspace_file":
                raw_path = str(args.get("path", "")).strip()
                if not raw_path or raw_path in (".", "./", ".\\", "/", "\\") or raw_path.endswith(("/", "\\")):
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Invalid file path {raw_path!r}: 'path' must be an existing file path "
                            f"including a filename (for example, 'old_notes.txt')."
                        ),
                    }
                target = self._resolve_workspace_path(raw_path)
                if target.exists() and target.is_dir():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"Cannot delete '{target}' because it is a directory, not a file.",
                    }
                if not target.is_file():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"File not found: '{target}'.",
                    }
                runs_dir = (self.workspace_dir / ".kenny" / "runs").resolve()
                try:
                    target.relative_to(runs_dir)
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": "Cannot delete internal .kenny/runs snapshot/manifest files.",
                    }
                except ValueError:
                    pass
                pending_change = active_run.prepare_change(target, tool_name) if active_run is not None else None
                try:
                    target.unlink()
                except Exception:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    raise
                if active_run is not None:
                    active_run.commit_change(pending_change, action="delete")
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {"path": str(target), "deleted": True},
                }

            if tool_name == "edit_workspace_file":
                raw_path = str(args.get("path", "")).strip()
                if not raw_path or raw_path in (".", "./", ".\\", "/", "\\") or raw_path.endswith(("/", "\\")):
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Invalid file path {raw_path!r}: 'path' must be an existing file path "
                            f"including a filename (for example, 'calculator.py')."
                        ),
                    }
                target = self._resolve_workspace_path(raw_path)
                if target.exists() and target.is_dir():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"Cannot edit '{target}' because it is a directory, not a file.",
                    }
                if not target.is_file():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"File not found: '{target}'. Use write_workspace_file to create a new file, "
                            f"or check the filename with list_workspace_files."
                        ),
                    }
                patches: list[dict[str, str]] = []
                raw_patches = args.get("patches")
                if isinstance(raw_patches, list):
                    for p in raw_patches:
                        if isinstance(p, dict) and "search" in p:
                            patches.append(
                                {
                                    "search": str(p.get("search", "")),
                                    "replace": str(p.get("replace", "")),
                                }
                            )
                elif "search" in args:
                    patches.append(
                        {
                            "search": str(args.get("search", "")),
                            "replace": str(args.get("replace", "")),
                        }
                    )

                original_text = target.read_text(encoding="utf-8", errors="replace")
                updated_text, patch_err, applied_count = apply_search_replace_patches(
                    original_text, patches
                )
                if patch_err or updated_text is None:
                    record_debug(
                        "agent",
                        f"edit_workspace_file patch failed on '{raw_path}': {patch_err}",
                        level="WARNING",
                        details={
                            "path": str(target),
                            "patches_count": len(patches),
                            "error": patch_err,
                        },
                    )
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": patch_err or "Patch failed; file left untouched.",
                    }

                updated_bytes = updated_text.encode("utf-8")
                pending_change = active_run.prepare_change(target, tool_name) if active_run is not None else None
                try:
                    target.write_bytes(updated_bytes)
                except Exception:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    raise
                if active_run is not None:
                    active_run.commit_change(pending_change, action="modify")
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {
                        "path": str(target),
                        "patches_applied": applied_count,
                        "bytes_written": len(updated_bytes),
                    },
                }

            if tool_name == "render_html":
                raw_path = str(args.get("path", "")).strip()
                raw_fmt = str(args.get("format", "")).strip().lower().lstrip(".")
                if not raw_path or raw_path in (".", "./", ".\\", "/", "\\") or raw_path.endswith(("/", "\\")):
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Invalid output path {raw_path!r}: 'path' must be a filename inside the "
                            f"workspace (for example, 'post.png', 'card.jpg', or 'report.pdf')."
                        ),
                    }
                # Append extension cleanly if model omitted it while specifying format
                if not Path(raw_path).suffix and raw_fmt:
                    raw_path = f"{raw_path}.{raw_fmt}"

                use_outputs_scope = self.render_output_dir is not None
                render_root = self.render_output_dir if use_outputs_scope else self.workspace_dir
                assert render_root is not None
                render_root.mkdir(parents=True, exist_ok=True)
                cand_render = Path(raw_path)
                if not cand_render.is_absolute():
                    cand_render = render_root / cand_render
                target = cand_render.resolve()
                try:
                    rel_posix = target.relative_to(render_root.resolve()).as_posix()
                except ValueError as exc:
                    raise PermissionError(
                        f"Path '{raw_path}' is outside the Kenny output directory ({render_root})."
                    ) from exc

                if target.exists() and target.is_dir():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"Cannot render to '{target}' because it is an existing directory, not a file.",
                    }
                html_source = str(args.get("html") or "")
                pending_change = active_run.prepare_change(target, tool_name) if active_run is not None else None
                try:
                    resolved_fmt = normalize_render_format(raw_fmt or None, target)
                    render_res = await render_html_to_file(
                        html=html_source,
                        output_path=target,
                        fmt=resolved_fmt,
                        width=args.get("width"),
                        height=args.get("height"),
                        full_page=args.get("full_page", False),
                    )
                except HtmlRenderError as exc:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                except Exception:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    raise
                if active_run is not None:
                    active_run.commit_change(
                        pending_change,
                        action="modify" if (pending_change and pending_change.existed_before) else "create",
                    )

                encoded_rel = quote(rel_posix, safe="/")
                scope_q = "&scope=outputs" if use_outputs_scope else ""
                render_res["relative_path"] = rel_posix
                render_res["output_scope"] = "outputs" if use_outputs_scope else "workspace"
                render_res["preview_url"] = f"/api/workspace/media?path={encoded_rel}{scope_q}"
                render_res["download_url"] = f"/api/workspace/media?path={encoded_rel}{scope_q}&download=1"
                return {"ok": True, "tool": tool_name, "result": render_res}

            if tool_name == "read_office":
                raw_path = str(args.get("path", "")).strip()
                extra = list(self.extra_read_roots)
                if self.render_output_dir is not None:
                    extra.append(self.render_output_dir)
                try:
                    target, _ = resolve_sandboxed_office_path(raw_path, self.workspace_dir, extra_roots=extra)
                    office_res = await read_office_document(target)
                except (OfficeSandboxError, OfficeToolError) as exc:
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                return {"ok": True, "tool": tool_name, "result": office_res}

            if tool_name == "create_office":
                raw_path = str(args.get("path", "")).strip()
                raw_fmt = str(args.get("format", "")).strip().lower().lstrip(".")
                if not raw_path or raw_path in (".", "./", ".\\", "/", "\\") or raw_path.endswith(("/", "\\")):
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": (
                            f"Invalid output path {raw_path!r}: pass a filename inside the workspace "
                            f"(for example, 'report.docx', 'budget.xlsx', or 'deck.pptx')."
                        ),
                    }
                if not Path(raw_path).suffix and raw_fmt:
                    raw_path = f"{raw_path}.{raw_fmt}"

                use_outputs_scope = self.render_output_dir is not None
                out_root = self.render_output_dir if use_outputs_scope else self.workspace_dir
                assert out_root is not None
                out_root.mkdir(parents=True, exist_ok=True)
                try:
                    target, matched_root = resolve_sandboxed_office_path(raw_path, out_root)
                    if target.exists() and target.is_dir():
                        return {
                            "ok": False,
                            "tool": tool_name,
                            "error": f"Cannot write Office file to '{target}' because it is a directory.",
                        }
                    resolved_fmt = normalize_office_format(raw_fmt or None, target)
                    img_roots = [self.workspace_dir]
                    if self.render_output_dir is not None:
                        img_roots.append(self.render_output_dir)
                    else:
                        default_out = self.workspace_dir / "outputs"
                        if default_out.is_dir():
                            img_roots.append(default_out)
                    pending_change = active_run.prepare_change(target, tool_name) if active_run is not None else None
                    try:
                        office_res = await create_office_document(
                            fmt=resolved_fmt,
                            output_path=target,
                            spec=args.get("spec") if "spec" in args else {},
                            image_roots=img_roots,
                        )
                    except Exception:
                        if active_run is not None:
                            active_run.abort_change(pending_change)
                        raise
                    if active_run is not None:
                        active_run.commit_change(
                            pending_change,
                            action="modify" if (pending_change and pending_change.existed_before) else "create",
                        )
                except (OfficeSandboxError, OfficeToolError) as exc:
                    return {"ok": False, "tool": tool_name, "error": str(exc)}

                rel_posix = target.relative_to(matched_root).as_posix()
                encoded_rel = quote(rel_posix, safe="/")
                scope_q = "&scope=outputs" if use_outputs_scope else ""
                office_res["relative_path"] = rel_posix
                office_res["output_scope"] = "outputs" if use_outputs_scope else "workspace"
                office_res["preview_url"] = f"/api/workspace/media?path={encoded_rel}{scope_q}"
                office_res["download_url"] = f"/api/workspace/media?path={encoded_rel}{scope_q}&download=1"
                return {"ok": True, "tool": tool_name, "result": office_res}

            if tool_name == "mega_list":
                try:
                    res = await self.mega_client.list_files(str(args.get("path") or ""))
                except (MegaSandboxError, MegaError) as exc:
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                if not res.get("ok"):
                    return {"ok": False, "tool": tool_name, "error": res.get("error", "MEGA list failed")}
                return {"ok": True, "tool": tool_name, "result": res}

            if tool_name == "mega_get":
                remote = str(args.get("remote") or args.get("path") or "").strip()
                if not remote:
                    return {"ok": False, "tool": tool_name, "error": "Missing required 'remote' path inside /KennyWorkstation/."}
                local_rel = str(args.get("local") or "").strip() or Path(remote.replace("\\", "/")).name
                local_dest = self._resolve_workspace_path(local_rel)
                if local_dest.exists() and local_dest.is_dir():
                    return {"ok": False, "tool": tool_name, "error": f"Destination '{local_dest}' is a directory; pass a file path."}
                pending_change = active_run.prepare_change(local_dest, tool_name) if active_run is not None else None
                try:
                    res = await self.mega_client.get_file(remote, local_dest)
                except (MegaSandboxError, MegaError) as exc:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                except Exception:
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    raise
                if not res.get("ok"):
                    if active_run is not None:
                        active_run.abort_change(pending_change)
                    return {"ok": False, "tool": tool_name, "error": res.get("error", "MEGA download failed")}
                if active_run is not None:
                    active_run.commit_change(
                        pending_change,
                        action="modify" if (pending_change and pending_change.existed_before) else "create",
                    )
                return {"ok": True, "tool": tool_name, "result": res}

            if tool_name == "mega_put":
                local_rel = str(args.get("local") or args.get("path") or "").strip()
                if not local_rel:
                    return {"ok": False, "tool": tool_name, "error": "Missing required 'local' workspace file path."}
                local_src = self._resolve_workspace_path(local_rel)
                remote = str(args.get("remote") or "").strip() or local_src.name
                try:
                    res = await self.mega_client.put_file(local_src, remote)
                except (MegaSandboxError, MegaError) as exc:
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                if not res.get("ok"):
                    return {"ok": False, "tool": tool_name, "error": res.get("error", "MEGA upload failed")}
                return {"ok": True, "tool": tool_name, "result": res}

            if tool_name == "mega_delete":
                remote = str(args.get("remote") or args.get("path") or "").strip()
                if not remote:
                    return {"ok": False, "tool": tool_name, "error": "Missing required 'remote' path inside /KennyWorkstation/."}
                try:
                    # NEVER execute mega-rm autonomously; stage a manual confirmation card instead.
                    res = self.mega_client.request_delete_confirmation(remote, requested_by="agent")
                except (MegaSandboxError, MegaError) as exc:
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                return {"ok": True, "tool": tool_name, "result": res}

            if tool_name == "calculate":
                expr = str(args.get("expression", ""))
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {"expression": expr, "value": safe_calculate(expr)},
                }

            if tool_name == "get_datetime":
                now_local = datetime.now().astimezone()
                now_utc = datetime.now(timezone.utc)
                return {
                    "ok": True,
                    "tool": tool_name,
                    "result": {
                        "local": now_local.isoformat(),
                        "utc": now_utc.isoformat(),
                    },
                }

            if tool_name in BROWSER_TOOL_NAMES:
                s = load_settings()
                if not s.browser_tool_enabled:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": "Browser Tool is disabled. Enable it in Settings ('Enable Browser Tool').",
                    }
                self.browser_tool.configure(headless=bool(s.browser_headless))
                if tool_name == "browser_open":
                    res = await self.browser_tool.browser_open(str(args.get("url") or ""))
                elif tool_name == "browser_snapshot":
                    res = await self.browser_tool.browser_snapshot()
                elif tool_name == "browser_click":
                    res = await self.browser_tool.browser_click(str(args.get("ref") or ""))
                elif tool_name == "browser_type":
                    raw_enter = args.get("enter", False)
                    press_enter = (
                        raw_enter.strip().lower() in ("1", "true", "yes")
                        if isinstance(raw_enter, str)
                        else bool(raw_enter)
                    )
                    res = await self.browser_tool.browser_type(
                        str(args.get("ref") or ""),
                        str(args.get("text") or ""),
                        enter=press_enter,
                    )
                elif tool_name == "browser_scroll":
                    res = await self.browser_tool.browser_scroll(str(args.get("direction") or "down"))
                elif tool_name == "browser_back":
                    res = await self.browser_tool.browser_back()
                else:
                    return {"ok": False, "tool": tool_name, "error": f"Unknown browser tool: {tool_name}"}
                if not res.get("ok"):
                    return {"ok": False, "tool": tool_name, "error": res.get("error", "Browser action failed")}
                return {"ok": True, "tool": tool_name, "result": res}

            return {"ok": False, "tool": tool_name, "error": f"Unknown tool: {tool_name}"}
        except Exception as exc:
            return {"ok": False, "tool": tool_name, "error": str(exc)}


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    parsed, err = parse_tool_arguments_json(raw)
    if err is None:
        return parsed
    return None


def parse_all_tool_calls(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Parse one or more XML/JSON tool calls from assistant text.

    Multiple <edit_workspace_file> blocks targeting the same file path are merged
    in order into a single atomic edit_workspace_file call with all patches.
    Also falls back to `<invoke name="..."><parameter name="...">...</parameter></invoke>` blocks.
    """
    # 0a. All raw XML surgical patch blocks:
    #     <edit_workspace_file path="..."><search>...</search><replace>...</replace></edit_workspace_file>
    edit_matches = list(_EDIT_FILE_XML_ATTR_RE.finditer(text))
    if edit_matches:
        grouped_order: list[str] = []
        grouped_patches: dict[str, list[dict[str, str]]] = {}
        for em in edit_matches:
            file_path = em.group(2).strip()
            inner_xml = em.group(3)
            if file_path not in grouped_patches:
                grouped_order.append(file_path)
                grouped_patches[file_path] = []
            for pm in _SEARCH_REPLACE_PAIR_RE.finditer(inner_xml):
                grouped_patches[file_path].append(
                    {
                        "search": _extract_xml_body_verbatim(pm.group(1)),
                        "replace": _extract_xml_body_verbatim(pm.group(2)),
                    }
                )
        calls: list[tuple[str, dict[str, Any]]] = []
        for fp in grouped_order:
            patches = grouped_patches[fp]
            record_debug(
                "agent",
                f"Parsed raw XML <edit_workspace_file path={fp!r}> ({len(patches)} patch(es))",
                level="DEBUG",
                details={"tool": "edit_workspace_file", "path": fp, "patches_count": len(patches)},
            )
            calls.append(("edit_workspace_file", {"path": fp, "patches": patches}))
        return calls

    # 0b. All raw XML file-write blocks (no JSON escaping required):
    #     <write_workspace_file path="...">...</write_workspace_file> or <write_file path="...">...</write_file>
    write_matches = list(_WRITE_FILE_XML_ATTR_RE.finditer(text))
    if write_matches:
        w_calls: list[tuple[str, dict[str, Any]]] = []
        for wm in write_matches:
            tag_name = wm.group(1)
            file_path = wm.group(3).strip()
            raw_content = _extract_xml_body_verbatim(wm.group(4))
            args = {"path": file_path, "content": raw_content}
            record_debug(
                "agent",
                f"Parsed raw XML <{tag_name} path={file_path!r}> ({len(raw_content)} chars)",
                level="DEBUG",
                details={"tool": "write_workspace_file", "path": file_path, "content_len": len(raw_content)},
            )
            w_calls.append(("write_workspace_file", args))
        return w_calls

    # 0c. All raw XML offline HTML render blocks:
    #     <render_html format="png" path="post.png" width="1080" height="1080">...</render_html>
    render_matches = list(_RENDER_HTML_XML_ATTR_RE.finditer(text))
    if render_matches:
        r_calls: list[tuple[str, dict[str, Any]]] = []
        for rm in render_matches:
            attr_str = (rm.group(1) or "").strip()
            attr_args: dict[str, Any] = {}
            if attr_str:
                for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                    attr_args[am.group(1).strip().lower()] = am.group(3).strip()
            attr_args["html"] = _extract_xml_body_verbatim(rm.group(2))
            norm = normalize_tool_args("render_html", attr_args)
            record_debug(
                "agent",
                f"Parsed raw XML <render_html path={norm.get('path')!r} format={norm.get('format')!r}> ({len(str(norm.get('html') or ''))} chars)",
                level="DEBUG",
                details={
                    "tool": "render_html",
                    "path": norm.get("path"),
                    "format": norm.get("format"),
                    "width": norm.get("width"),
                    "height": norm.get("height"),
                    "html_len": len(str(norm.get("html") or "")),
                },
            )
            r_calls.append(("render_html", norm))
        return r_calls

    # 0d. All raw XML native Office creation blocks:
    #     <create_office format="docx|xlsx|pptx|vsdx" path="report.docx">{...JSON...}</create_office>
    office_matches = list(_CREATE_OFFICE_XML_ATTR_RE.finditer(text))
    if office_matches:
        o_calls: list[tuple[str, dict[str, Any]]] = []
        for om in office_matches:
            attr_str = (om.group(1) or "").strip()
            attr_args: dict[str, Any] = {}
            if attr_str:
                for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                    attr_args[am.group(1).strip().lower()] = am.group(3).strip()
            attr_args["spec"] = _extract_xml_body_verbatim(om.group(2))
            norm = normalize_tool_args("create_office", attr_args)
            record_debug(
                "agent",
                f"Parsed raw XML <create_office path={norm.get('path')!r} format={norm.get('format')!r}>",
                level="DEBUG",
                details={"tool": "create_office", "path": norm.get("path"), "format": norm.get("format")},
            )
            o_calls.append(("create_office", norm))
        return o_calls

    single = parse_tool_call(text)
    if single is not None:
        return [single]

    # Universal fallback: XML <invoke name="..."><parameter name="...">...</parameter></invoke>
    invoke_calls, _cleaned = parse_invoke_xml_tool_calls(text, allowed_tools=allowed_tools)
    if invoke_calls:
        return [(c["tool"], c["args"]) for c in invoke_calls]
    return []


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse tool calls from raw <edit_workspace_file>, <write_workspace_file>, <kenny_tool>, <tool_call>, or <tool_name> tags."""
    # 0a. Raw XML surgical patch block(s):
    #     <edit_workspace_file path="calculator.py"><search>...</search><replace>...</replace></edit_workspace_file>
    edit_matches = list(_EDIT_FILE_XML_ATTR_RE.finditer(text))
    if edit_matches:
        file_path = edit_matches[0].group(2).strip()
        patches: list[dict[str, str]] = []
        for em in edit_matches:
            if em.group(2).strip() != file_path:
                continue
            inner_xml = em.group(3)
            for pm in _SEARCH_REPLACE_PAIR_RE.finditer(inner_xml):
                patches.append(
                    {
                        "search": _extract_xml_body_verbatim(pm.group(1)),
                        "replace": _extract_xml_body_verbatim(pm.group(2)),
                    }
                )
        record_debug(
            "agent",
            f"Parsed raw XML <edit_workspace_file path={file_path!r}> ({len(patches)} patch(es))",
            level="DEBUG",
            details={"tool": "edit_workspace_file", "path": file_path, "patches_count": len(patches)},
        )
        return "edit_workspace_file", {"path": file_path, "patches": patches}

    # 0b. Raw XML file-write block (no JSON escaping required):
    xml_write = _WRITE_FILE_XML_ATTR_RE.search(text)
    if xml_write:
        tag_name = xml_write.group(1)
        file_path = xml_write.group(3).strip()
        raw_content = _extract_xml_body_verbatim(xml_write.group(4))
        args = {"path": file_path, "content": raw_content}
        record_debug(
            "agent",
            f"Parsed raw XML <{tag_name} path={file_path!r}> ({len(raw_content)} chars)",
            level="DEBUG",
            details={"tool": "write_workspace_file", "path": file_path, "content_len": len(raw_content)},
        )
        return "write_workspace_file", args

    # 0c. Raw XML offline HTML render block:
    #     <render_html format="png" path="post.png" width="1080" height="1080">...</render_html>
    xml_render = _RENDER_HTML_XML_ATTR_RE.search(text)
    if xml_render:
        attr_str = (xml_render.group(1) or "").strip()
        attr_args = {}
        if attr_str:
            for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                attr_args[am.group(1).strip().lower()] = am.group(3).strip()
        attr_args["html"] = _extract_xml_body_verbatim(xml_render.group(2))
        norm = normalize_tool_args("render_html", attr_args)
        record_debug(
            "agent",
            f"Parsed raw XML <render_html path={norm.get('path')!r} format={norm.get('format')!r}> ({len(str(norm.get('html') or ''))} chars)",
            level="DEBUG",
            details={
                "tool": "render_html",
                "path": norm.get("path"),
                "format": norm.get("format"),
                "width": norm.get("width"),
                "height": norm.get("height"),
                "html_len": len(str(norm.get("html") or "")),
            },
        )
        return "render_html", norm

    # 0d. Raw XML native Office creation block:
    #     <create_office format="docx|xlsx|pptx|vsdx" path="report.docx">{...JSON...}</create_office>
    xml_office = _CREATE_OFFICE_XML_ATTR_RE.search(text)
    if xml_office:
        attr_str = (xml_office.group(1) or "").strip()
        attr_args = {}
        if attr_str:
            for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                attr_args[am.group(1).strip().lower()] = am.group(3).strip()
        attr_args["spec"] = _extract_xml_body_verbatim(xml_office.group(2))
        norm = normalize_tool_args("create_office", attr_args)
        record_debug(
            "agent",
            f"Parsed raw XML <create_office path={norm.get('path')!r} format={norm.get('format')!r}>",
            level="DEBUG",
            details={"tool": "create_office", "path": norm.get("path"), "format": norm.get("format")},
        )
        return "create_office", norm

    # 0d-ssh. First-class <ssh_run host="..." cwd="..." timeout="60">raw bash</ssh_run>
    ssh_match = _SSH_RUN_XML_RE.search(text)
    if ssh_match:
        attr_str = (ssh_match.group(1) or "").strip()
        body = (ssh_match.group(2) or "").strip()
        attr_args: dict[str, Any] = {}
        if attr_str:
            for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                attr_args[am.group(1).strip().lower()] = am.group(3).strip()
        if body and not attr_args.get("cmd"):
            attr_args["cmd"] = body
        norm = normalize_tool_args("ssh_run", attr_args)
        record_debug(
            "agent",
            f"Parsed <ssh_run> host={norm.get('host')!r} cmd={str(norm.get('cmd') or '')[:120]!r}",
            level="DEBUG",
            details={"tool": "ssh_run", "args": norm},
        )
        return "ssh_run", norm

    # 0e. Simple first-class <run_terminal command="..." /> or <run_cmd>...</run_cmd>
    run_term_match = _RUN_TERMINAL_XML_RE.search(text)
    if run_term_match:
        tag_name = run_term_match.group(1)
        attr_str = (run_term_match.group(2) or "").strip()
        body = (run_term_match.group(3) or "").strip()
        attr_args = {}
        if attr_str:
            for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                attr_args[am.group(1).strip().lower()] = am.group(3).strip()
        if body and not attr_args.get("command"):
            parsed_body, err_body = parse_tool_arguments_json(body, tool_name="run_windows_terminal")
            if err_body is None and parsed_body:
                attr_args = {**parsed_body, **attr_args}
            else:
                attr_args["command"] = body
        norm = normalize_tool_args("run_windows_terminal", attr_args)
        record_debug(
            "agent",
            f"Parsed <{tag_name}> command={str(norm.get('command') or '')[:120]!r}",
            level="DEBUG",
            details={"tool": "run_windows_terminal", "args": norm},
        )
        return "run_windows_terminal", norm

    # 1. Kenny native <kenny_tool>{"tool": "...", "args": {...}}</kenny_tool>
    match = _TOOL_BLOCK_RE.search(text)
    if match:
        raw_inner = match.group(1)
        payload, err = parse_tool_arguments_json(raw_inner)
        if err is None and payload:
            tool = payload.get("tool") or payload.get("name")
            args = payload.get("args") if "args" in payload else payload.get("arguments", {})
            if isinstance(args, str):
                args, _ = parse_tool_arguments_json(args, tool_name=str(tool or ""))
            if isinstance(tool, str) and isinstance(args, dict):
                tool = canonicalize_tool_name(tool)
                norm = normalize_tool_args(tool, args)
                record_debug(
                    "agent",
                    f"Parsed <kenny_tool> {tool} keys={list(norm.keys())}",
                    level="DEBUG",
                    details={"tool": tool, "keys": list(norm.keys()), "raw_preview": raw_inner[:400]},
                )
                return tool, norm

    # 2. Wrapper tags: <tool_call>...</tool_call> or <function_call>...</function_call>
    wrap = _WRAPPER_TOOL_RE.search(text)
    if wrap:
        inner = wrap.group(1).strip()
        # Qwen3.5 XML parameter format: <function=tool_name><parameter=key>val</parameter></function>
        qfunc = _QWEN_FUNC_RE.search(inner)
        if qfunc:
            fn_name = qfunc.group(1).strip()
            params: dict[str, Any] = {}
            for pm in _QWEN_PARAM_RE.finditer(qfunc.group(2)):
                params[pm.group(1).strip()] = pm.group(2).strip()
            norm = normalize_tool_args(fn_name, params)
            record_debug(
                "agent",
                f"Parsed <tool_call><function={fn_name}> keys={list(norm.keys())}",
                level="DEBUG",
                details={"tool": fn_name, "keys": list(norm.keys()), "raw_preview": inner[:400]},
            )
            return fn_name, norm

        payload, err = parse_tool_arguments_json(inner)
        if err is None and payload:
            tool = payload.get("name") or payload.get("tool")
            args = payload.get("arguments") if "arguments" in payload else payload.get("args", {})
            if isinstance(args, str):
                args, _ = parse_tool_arguments_json(args, tool_name=str(tool or ""))
            if isinstance(tool, str) and isinstance(args, dict):
                norm = normalize_tool_args(tool, args)
                record_debug(
                    "agent",
                    f"Parsed <tool_call> {tool} keys={list(norm.keys())}",
                    level="DEBUG",
                    details={"tool": tool, "keys": list(norm.keys()), "raw_preview": inner[:400]},
                )
                return tool, norm

    # 3. Direct tool-name XML tags (supports attributes, self-closing, <parameter=...>, or JSON body):
    #    e.g. <read_workspace_file path="calculator.py" />, <read_workspace_file path="calculator.py"></read_workspace_file>,
    #    or <list_workspace_files>{"path": "."}</list_workspace_files>
    direct = _DIRECT_TOOL_RE.search(text)
    if direct:
        tool_name = canonicalize_tool_name(direct.group(1))
        attr_str = (direct.group(2) or "").strip()
        body = (direct.group(3) or "").strip()

        attr_args: dict[str, Any] = {}
        if attr_str:
            for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                attr_args[am.group(1).strip()] = am.group(3)

        params = {pm.group(1).strip(): pm.group(2).strip() for pm in _QWEN_PARAM_RE.finditer(body)}
        if params or (attr_args and not body):
            merged = {**attr_args, **params}
            norm = normalize_tool_args(tool_name, merged)
            record_debug(
                "agent",
                f"Parsed <{tool_name}> XML attrs/params keys={list(norm.keys())}",
                level="DEBUG",
                details={"tool": tool_name, "keys": list(norm.keys()), "attrs": attr_args},
            )
            return tool_name, norm

        if body:
            parsed_args, err = parse_tool_arguments_json(body, tool_name=tool_name)
            if attr_args:
                if err is not None:
                    # Body wasn't JSON (e.g., raw content), keep parsed attrs + body
                    merged_attr = dict(attr_args)
                    if tool_name == "write_workspace_file":
                        merged_attr["content"] = _extract_xml_body_verbatim(direct.group(3) or "")
                    norm = normalize_tool_args(tool_name, merged_attr)
                    return tool_name, norm
                parsed_args = normalize_tool_args(tool_name, {**attr_args, **parsed_args})
            if err is not None:
                parsed_args["_parse_error"] = err
            record_debug(
                "agent",
                f"Parsed <{tool_name}> keys={list(parsed_args.keys())} err={err}",
                level="DEBUG" if err is None else "WARNING",
                details={"tool": tool_name, "keys": list(parsed_args.keys()), "error": err, "raw_preview": body[:400]},
            )
            return tool_name, parsed_args

        norm_empty = normalize_tool_args(tool_name, attr_args)
        return tool_name, norm_empty

    # 3b. Void/unclosed attribute-style tags for non-body tools (never for write/edit file tools):
    #     e.g. <read_workspace_file path="snake_game.py" max_chars="12000">
    void_match = _VOID_DIRECT_TOOL_RE.search(text)
    if void_match:
        tool_name = canonicalize_tool_name(void_match.group(1))
        attr_str = (void_match.group(2) or "").strip()
        attr_args = {}
        if attr_str:
            for am in _XML_ATTR_PAIR_RE.finditer(attr_str):
                attr_args[am.group(1).strip()] = am.group(3)
        if attr_args or tool_name in ("list_workspace_files", "get_datetime", "mega_list"):
            norm = normalize_tool_args(tool_name, attr_args)
            record_debug(
                "agent",
                f"Parsed void <{tool_name}> XML tag keys={list(norm.keys())}",
                level="DEBUG",
                details={"tool": tool_name, "keys": list(norm.keys()), "attrs": attr_args},
            )
            return tool_name, norm

    return None


_FENCED_CODE_BLOCK_RE = re.compile(r"```(?:[A-Za-z0-9_.+-]+)?\s*\r?\n(.*?)```", re.DOTALL)


def trim_chat_history(
    messages: list[ChatMessage],
    max_messages: int | None,
) -> tuple[list[ChatMessage], int]:
    """Trim oldest non-system messages to at most max_messages while preserving system prompts and the latest user message.

    Returns (trimmed_messages, num_dropped).
    """
    if max_messages is None or max_messages <= 0:
        return list(messages), 0
    limit = max(1, int(max_messages))
    system_msgs = [m for m in messages if m.role == "system"]
    convo_msgs = [m for m in messages if m.role != "system"]
    if len(convo_msgs) <= limit:
        return list(messages), 0

    start_idx = len(convo_msgs) - limit
    # Avoid orphaning tool responses from their preceding assistant message when slicing history
    while start_idx > 0 and (
        convo_msgs[start_idx].role == "tool"
        or (
            convo_msgs[start_idx].role == "user"
            and convo_msgs[start_idx].content.lstrip().startswith("<kenny_tool_result")
        )
    ):
        start_idx -= 1
    # Start with index of latest real user message so active agent run turns are never dropped
    last_real_user_idx = 0
    for idx in range(len(convo_msgs) - 1, -1, -1):
        m = convo_msgs[idx]
        if m.role == "user" and not m.content.lstrip().startswith("<kenny_tool_result"):
            last_real_user_idx = idx
            break
    if start_idx > last_real_user_idx:
        start_idx = last_real_user_idx
    dropped = start_idx
    kept = convo_msgs[start_idx:]
    # Always preserve the latest user message even if edge-case trailing messages exist
    latest_user = next((m for m in reversed(convo_msgs) if m.role == "user"), None)
    if latest_user is not None and latest_user not in kept:
        kept = [latest_user, *kept[1:]]
    return [*system_msgs, *kept], dropped


_MD_FENCE_WITH_HEADER_RE = re.compile(
    r"(?:^|\r?\n)(?P<lead>[^\r\n`]*)\r?\n?```(?P<info>[^\r\n]*)\r?\n(?P<body>.*?)```",
    re.DOTALL,
)
_MD_SAFE_REL_FILENAME_RE = re.compile(
    r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\.[A-Za-z0-9]{1,12}$"
)
_MD_INFO_COLON_FILE_RE = re.compile(
    r"^[A-Za-z0-9_+-]+:([A-Za-z0-9._/-]+\.[A-Za-z0-9]{1,12})$"
)
_MD_INFO_ATTR_FILE_RE = re.compile(
    r"""(?:title|file|filename|path)\s*=\s*["']?([A-Za-z0-9._/-]+\.[A-Za-z0-9]{1,12})["']?""",
    re.IGNORECASE,
)
_MD_LABEL_FILE_RE = re.compile(
    r"""^(?:\s*#{1,6}\s+|\s*(?:file|файл)\s*[:\-]\s*|\s*)(?:\*\*|__|`)?([A-Za-z0-9._/-]+\.[A-Za-z0-9]{1,12})(?:\*\*|__|`)?\s*:?\s*$""",
    re.IGNORECASE,
)


def _clean_extracted_rel_path(candidate: str) -> str | None:
    raw = str(candidate or "").strip().replace("\\", "/").lstrip("./")
    if not raw or raw.startswith("/") or ".." in raw.split("/"):
        return None
    if not _MD_SAFE_REL_FILENAME_RE.match(raw):
        return None
    if Path(raw).suffix.lower() in BINARY_OFFICE_EXTENSIONS:
        return None
    return raw


def extract_markdown_labeled_files(text: str) -> list[tuple[str, str]]:
    """Extract explicit file-labeled fenced code blocks (e.g. `index.html:` + ```html ...```).

    Returns list of `(relative_path, raw_content)` pairs preserving order (latest wins on duplicates).
    """
    src = text or ""
    if "```" not in src:
        return []
    lines = src.splitlines()
    found: dict[str, str] = {}
    order: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped.startswith("```"):
            i += 1
            continue
        info = stripped[3:].strip()
        # Scan body until matching closing fence
        j = i + 1
        body_lines: list[str] = []
        while j < len(lines) and not lines[j].strip().startswith("```"):
            body_lines.append(lines[j])
            j += 1
        if j >= len(lines):
            break
        body = "\n".join(body_lines)
        target_path: str | None = None

        # 1. Check fence info string (e.g. ```html:index.html or ```js title="app.js")
        m_colon = _MD_INFO_COLON_FILE_RE.match(info)
        if m_colon:
            target_path = _clean_extracted_rel_path(m_colon.group(1))
        if target_path is None:
            m_attr = _MD_INFO_ATTR_FILE_RE.search(info)
            if m_attr:
                target_path = _clean_extracted_rel_path(m_attr.group(1))

        # 2. Check the closest non-empty preceding line (within 2 lines above the fence)
        if target_path is None:
            for back in range(i - 1, max(-1, i - 3), -1):
                prev = lines[back].strip()
                if not prev:
                    continue
                m_lbl = _MD_LABEL_FILE_RE.match(prev)
                if m_lbl:
                    target_path = _clean_extracted_rel_path(m_lbl.group(1))
                break

        if target_path is not None and body.strip():
            key = target_path.lower()
            if key not in found:
                order.append(key)
            found[key] = body
            # Preserve exact casing of latest match
            found[f"__name__:{key}"] = target_path

        i = j + 1

    return [(found[f"__name__:{k}"], found[k]) for k in order]


def extract_fenced_code_block(text: str) -> str | None:
    """Extract the largest non-empty fenced code block from assistant text."""
    blocks = [m.group(1) for m in _FENCED_CODE_BLOCK_RE.finditer(text or "") if m.group(1).strip()]
    if not blocks:
        return None
    best = max(blocks, key=len)
    if best.endswith("\r\n"):
        best = best[:-2]
    elif best.endswith("\n"):
        best = best[:-1]
    return best


MAX_AUTO_CONTINUATIONS = 3
CONTINUATION_TAIL_CHARS = 550
CONTINUATION_TAIL_LINES = 25


def has_unclosed_write_tag(text: str) -> str | None:
    """Return the unclosed XML file/render/office tool name if truncated, else None."""
    low = (text or "").lower()
    for tag in ("write_workspace_file", "write_file", "edit_workspace_file", "render_html", "create_office"):
        open_idx = low.find(f"<{tag}")
        if open_idx != -1 and low.find(f"</{tag}>", open_idx) == -1:
            return tag
    return None


def extract_continuation_tail(
    text: str,
    *,
    max_chars: int = CONTINUATION_TAIL_CHARS,
    max_lines: int = CONTINUATION_TAIL_LINES,
) -> str:
    """Extract only the trailing ~25 lines / ~550 chars of generated text for compact continuation context."""
    s = text or ""
    if not s:
        return ""
    lines = s.splitlines(keepends=True)
    tail = "".join(lines[-max_lines:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def deduplicate_continuation_overlap(accumulated: str, next_chunk: str) -> tuple[str, int]:
    """Strip any accidental 1-3 line or suffix-prefix overlap at the start of a continuation chunk.

    Returns (cleaned_chunk, chars_removed).
    """
    if not accumulated or not next_chunk:
        return next_chunk, 0

    # 1. Check line-aligned overlap for the last 1..3 non-empty lines of accumulated text
    acc_lines = accumulated.splitlines(keepends=True)
    chk_lines = next_chunk.splitlines(keepends=True)
    max_overlap_lines = min(4, len(acc_lines), len(chk_lines))
    for k in range(max_overlap_lines, 0, -1):
        acc_tail_norm = [ln.strip() for ln in acc_lines[-k:]]
        chk_head_norm = [ln.strip() for ln in chk_lines[:k]]
        if any(acc_tail_norm) and acc_tail_norm == chk_head_norm:
            removed = sum(len(ln) for ln in chk_lines[:k])
            return next_chunk[removed:], removed

    # 2. Check character-level exact suffix/prefix overlap (12..240 chars)
    max_check = min(240, len(accumulated), len(next_chunk))
    for length in range(max_check, 11, -1):
        if accumulated.endswith(next_chunk[:length]):
            return next_chunk[length:], length

    return next_chunk, 0


def build_continuation_messages(original_user_text: str, tail_snippet: str) -> list[ChatMessage]:
    """Build a compact continuation message sequence that never re-sends the full previous output."""
    concise_req = (original_user_text or "").strip()
    if len(concise_req) > 1200:
        concise_req = concise_req[:1200] + "\n...[truncated]"
    return [
        ChatMessage(role="user", content=concise_req or "Continue the previous response."),
        ChatMessage(role="assistant", content=tail_snippet),
        ChatMessage(
            role="user",
            content=(
                "Your previous response stopped early due to the token limit. "
                "Continue strictly from the EXACT next character right after the snippet above. "
                "Do NOT repeat any already-written lines, headers, or opening tags. "
                "If you were inside a code block or XML file tag, finish it and close the tag cleanly."
            ),
        ),
    ]


DEFAULT_AGENT_MAX_STEPS = 80

_EMPTY_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*```", re.DOTALL)


def _extract_error_signature(tool_name: str, tool_result: dict[str, Any]) -> str | None:
    """Build a normalized error signature for non-zero exit codes / failed tool results."""
    if tool_result.get("ok"):
        return None
    res_obj = tool_result.get("result") if isinstance(tool_result.get("result"), dict) else {}
    exit_code = res_obj.get("exit_code")
    err_raw = str(
        tool_result.get("error")
        or res_obj.get("stderr")
        or res_obj.get("stdout")
        or "unknown error"
    ).strip()
    first_line = next((ln.strip() for ln in err_raw.splitlines() if ln.strip()), "unknown error")
    norm_line = re.sub(r"\s+", " ", first_line.lower())[:180]
    if exit_code is not None and exit_code != 0:
        return f"{tool_name}|exit={exit_code}|{norm_line}"
    return f"{tool_name}|err|{norm_line}"


def _is_empty_code_block_stagnation(text: str) -> bool:
    """Return True if a no-tool reply consists only of empty fenced code block(s) (e.g. ```bash```)."""
    stripped = (text or "").strip()
    if not stripped or "```" not in stripped:
        return False
    without_empty_fences = _EMPTY_CODE_FENCE_RE.sub("", stripped).strip()
    return not without_empty_fences


class _SmartLoopDetector:
    """Detects real agent stagnation (repeated calls, repeated errors, repeated empty/plain text).

    Injects exactly ONE self-correction nudge when a loop starts; if the loop repeats immediately
    after that nudge, signals a clean stop with a clear human-readable reason.
    """

    def __init__(self) -> None:
        self.last_call_sig: tuple[str, str] | None = None
        self.call_repeat_count = 0
        self.last_error_sig: str | None = None
        self.error_repeat_count = 0
        self.last_plain_sig: str | None = None
        self.plain_repeat_count = 0
        self.nudge_active = False
        self.nudge_reason: str = ""

    def reset_on_progress(self) -> None:
        self.last_error_sig = None
        self.error_repeat_count = 0
        self.last_plain_sig = None
        self.plain_repeat_count = 0
        self.nudge_active = False
        self.nudge_reason = ""

    def record_no_tool_turn(self, text: str) -> tuple[str, str] | None:
        """Check no-tool replies for repeated empty code blocks or identical repeated output."""
        stripped = (text or "").strip()
        if _is_empty_code_block_stagnation(stripped):
            reason = "repeated empty code block output with no valid tool call"
            self.plain_repeat_count += 1
            if self.nudge_active:
                return ("stop", reason)
            self.nudge_active = True
            self.nudge_reason = reason
            return ("nudge", reason)

        norm = re.sub(r"\s+", " ", stripped.lower())[:300]
        if norm and norm == self.last_plain_sig:
            self.plain_repeat_count += 1
            if self.plain_repeat_count >= 2:
                reason = "repeated identical plain-text output with no valid tool call"
                if self.nudge_active:
                    return ("stop", reason)
                self.nudge_active = True
                self.nudge_reason = reason
                return ("nudge", reason)
        else:
            self.last_plain_sig = norm or None
            self.plain_repeat_count = 1
        return None

    def check_tool_call_repeat(self, call_sig: tuple[str, str]) -> tuple[str, str] | None:
        """Track consecutive identical tool calls."""
        if call_sig == self.last_call_sig:
            self.call_repeat_count += 1
        else:
            self.last_call_sig = call_sig
            self.call_repeat_count = 1
            return None

        if self.call_repeat_count >= 2:
            reason = f"identical tool call '{call_sig[0]}' repeated {self.call_repeat_count} times in a row"
            if self.nudge_active:
                return ("stop", reason)
            self.nudge_active = True
            self.nudge_reason = reason
            return ("nudge", reason)
        return None

    def record_tool_result(self, tool_name: str, tool_result: dict[str, Any]) -> tuple[str, str] | None:
        """Track consecutive matching error signatures across tool executions."""
        err_sig = _extract_error_signature(tool_name, tool_result)
        if err_sig is None:
            self.reset_on_progress()
            return None
        if err_sig == self.last_error_sig:
            self.error_repeat_count += 1
        else:
            self.last_error_sig = err_sig
            self.error_repeat_count = 1
            return None

        if self.error_repeat_count >= 2:
            short_sig = err_sig.replace("|", " · ")
            reason = f"same error repeated {self.error_repeat_count} times consecutively ({short_sig})"
            if self.nudge_active:
                return ("stop", reason)
            self.nudge_active = True
            self.nudge_reason = reason
            return ("nudge", reason)
        return None


async def run_agent_stream(
    *,
    provider: BaseProvider,
    model: str,
    messages: list[ChatMessage],
    system_prompt: str,
    toolkit: KennyToolkit,
    agent_mode: bool = True,
    max_tokens: int | None = None,
    previous_interaction_id: str | None = None,
    images: list[dict[str, Any]] | None = None,
    auto_continue: bool | None = None,
    max_auto_continuations: int = MAX_AUTO_CONTINUATIONS,
    max_steps: int = DEFAULT_AGENT_MAX_STEPS,
    thinking_enabled: bool | None = None,
    run_session: RunSession | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run either direct streaming chat or multi-step Kenny Agent Mode with chunked auto-continuation."""
    effective_auto_continue = (
        bool(auto_continue)
        if auto_continue is not None
        else bool(getattr(provider, "auto_continue", False))
    )
    provider_accepts_thinking = False
    try:
        sig_params = inspect.signature(provider.stream_chat).parameters
        provider_accepts_thinking = "thinking_enabled" in sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )
    except (ValueError, TypeError):
        provider_accepts_thinking = False
    latest_user_prompt = next((m.content for m in reversed(messages) if m.role == "user"), "")

    async def _stream_with_chunked_continuation(
        *,
        base_kwargs: dict[str, Any],
        stream_filter: _ToolTagStreamFilter | None,
        initial_accumulated: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream a single logical LLM turn, automatically continuing up to max_auto_continuations on finish_reason=='length'."""
        accumulated = initial_accumulated
        cont_step = 0
        current_kwargs = dict(base_kwargs)
        last_finish_reason: str | None = None
        last_meta_ev: dict[str, Any] | None = None

        while True:
            chunk_text_parts: list[str] = []
            finish_reason: str | None = None
            is_cont = cont_step > 0
            dedup_buf = ""
            dedup_done = not is_cont
            dedup_removed = 0
            got_tool_calls = False

            async for ev in provider.stream_chat(**current_kwargs):
                ev_type = ev.get("type")
                if thinking_enabled is False and ev_type in ("thinking", "thinking_start", "thinking_end"):
                    continue
                if ev_type == "delta":
                    raw_piece = str(ev.get("text", ""))
                    if not raw_piece:
                        continue
                    if not dedup_done:
                        dedup_buf += raw_piece
                        if len(dedup_buf) < 220:
                            continue
                        cleaned_piece, dedup_removed = deduplicate_continuation_overlap(accumulated, dedup_buf)
                        dedup_done = True
                        dedup_buf = ""
                        raw_piece = cleaned_piece
                        if not raw_piece:
                            continue
                    chunk_text_parts.append(raw_piece)
                    accumulated += raw_piece
                    if stream_filter is not None:
                        visible = stream_filter.feed(raw_piece)
                        if visible:
                            yield {"type": "delta", "text": visible}
                    else:
                        yield {"type": "delta", "text": raw_piece}
                elif ev_type == "tool_call":
                    got_tool_calls = True
                    yield ev
                elif ev_type == "stream_meta":
                    if ev.get("finish_reason") is not None:
                        finish_reason = str(ev["finish_reason"])
                elif ev_type == "meta":
                    last_meta_ev = ev
                    yield ev
                elif ev_type in ("thinking", "thinking_start", "thinking_end", "status", "debug"):
                    yield ev

            # Flush any buffered continuation head that was shorter than 220 chars
            if not dedup_done and dedup_buf:
                cleaned_piece, dedup_removed = deduplicate_continuation_overlap(accumulated, dedup_buf)
                dedup_done = True
                dedup_buf = ""
                if cleaned_piece:
                    chunk_text_parts.append(cleaned_piece)
                    accumulated += cleaned_piece
                    if stream_filter is not None:
                        visible = stream_filter.feed(cleaned_piece)
                        if visible:
                            yield {"type": "delta", "text": visible}
                    else:
                        yield {"type": "delta", "text": cleaned_piece}

            last_finish_reason = finish_reason
            chunk_produced = "".join(chunk_text_parts)

            if (
                finish_reason == "length"
                and effective_auto_continue
                and not got_tool_calls
                and cont_step < max_auto_continuations
                and chunk_produced.strip()
            ):
                cont_step += 1
                tail_snippet = extract_continuation_tail(accumulated)
                cont_diag = {
                    "stage": "auto_continue",
                    "continuation_step": cont_step,
                    "max_auto_continuations": max_auto_continuations,
                    "tail_chars": len(tail_snippet),
                    "accumulated_chars": len(accumulated),
                    "dedup_chars_removed": dedup_removed,
                    "finish_reason": finish_reason,
                }
                record_debug(
                    "agent",
                    f"Auto-continuing truncated local response (chunk {cont_step}/{max_auto_continuations}, tail={len(tail_snippet)} chars)",
                    level="INFO",
                    details=cont_diag,
                )
                if is_debug_enabled():
                    yield {"type": "debug", **cont_diag}

                current_kwargs = {
                    **base_kwargs,
                    "messages": build_continuation_messages(latest_user_prompt, tail_snippet),
                    "previous_interaction_id": None,
                }
                current_kwargs.pop("images", None)
                continue

            break

        yield {
            "type": "_turn_complete",
            "text": accumulated,
            "finish_reason": last_finish_reason,
            "auto_continuations_used": cont_step,
            "last_meta": last_meta_ev,
        }

    kenny_rules_prefix = format_kenny_rules_prefix(toolkit.workspace_dir)

    if not agent_mode:
        chat_system = f"{kenny_rules_prefix}{system_prompt.strip()}\n\n{CHAT_RENDER_HTML_INSTRUCTIONS}"
        chat_messages = list(messages)
        chat_emitted_text = False
        chat_rendered_files: list[str] = []
        final_finish: str | None = None
        cont_used = 0
        chat_last_meta: dict[str, Any] | None = None

        # Up to 4 passes in Chat Mode: allows up to 2 targeted <create_office> self-correction retries
        # plus 1 crisp confirmation pass without HTML/JSON dumps.
        office_retries_used_chat = 0
        max_office_retries_chat = 2
        for chat_step in range(4):
            chat_filter = _ToolTagStreamFilter()
            chat_structured: list[tuple[str, dict[str, Any]]] = []
            direct_kwargs: dict[str, Any] = {
                "model": model,
                "messages": chat_messages,
                "system_prompt": chat_system,
                "max_tokens": max_tokens,
                "previous_interaction_id": previous_interaction_id if chat_step == 0 else None,
            }
            if images and chat_step == 0:
                direct_kwargs["images"] = images
            if thinking_enabled is not None and provider_accepts_thinking:
                direct_kwargs["thinking_enabled"] = thinking_enabled

            turn_text = ""
            async for ev in _stream_with_chunked_continuation(
                base_kwargs=direct_kwargs,
                stream_filter=chat_filter,
            ):
                ev_type = ev.get("type")
                if ev_type == "_turn_complete":
                    turn_text = str(ev.get("text") or "")
                    final_finish = ev.get("finish_reason")
                    cont_used = int(ev.get("auto_continuations_used") or 0)
                    if ev.get("last_meta"):
                        chat_last_meta = ev["last_meta"]
                elif ev_type == "delta":
                    chat_emitted_text = True
                    yield ev
                elif ev_type == "tool_call":
                    t_name = str(ev.get("tool") or "").strip()
                    t_args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                    if t_name in ("render_html", "create_office"):
                        chat_structured.append((t_name, t_args))
                else:
                    yield ev

            rem = chat_filter.flush()
            if rem:
                chat_emitted_text = True
                yield {"type": "delta", "text": rem}

            # Strictly allow ONLY render_html & create_office in Chat Mode (file-editing & terminal stay Agent-only)
            render_calls = [
                (tn, ta)
                for tn, ta in (chat_structured or parse_all_tool_calls(turn_text))
                if tn in ("render_html", "create_office")
            ]

            if not render_calls:
                unclosed_chat_tag = has_unclosed_write_tag(turn_text)
                if chat_step == 0 and unclosed_chat_tag in ("render_html", "create_office"):
                    warn_msg = (
                        f"⚠️ Warning: `{unclosed_chat_tag}` output was truncated before the closing tag, "
                        f"so the output file could not be created. Increase `max_tokens` or try a smaller layout."
                    )
                    record_debug("agent", warn_msg, level="WARNING", details={"mode": "chat", "turn_len": len(turn_text)})
                    yield {"type": "delta", "text": ("\n\n" if chat_emitted_text else "") + warn_msg}
                break

            result_blocks_chat: list[str] = []
            failed_office_chat: list[tuple[dict[str, Any], str]] = []
            for r_name, r_args in render_calls:
                yield {"type": "tool_start", "step": chat_step + 1, "tool": r_name, "args": r_args}
                tool_res = await toolkit.execute_tool(r_name, r_args)
                yield {"type": "tool_result", "step": chat_step + 1, "tool": r_name, "output": tool_res}
                if tool_res.get("ok") and isinstance(tool_res.get("result"), dict):
                    fn = str(tool_res["result"].get("filename") or tool_res["result"].get("relative_path") or "")
                    if fn:
                        chat_rendered_files.append(fn)
                elif r_name == "create_office" and not tool_res.get("ok"):
                    failed_office_chat.append((r_args, str(tool_res.get("error") or "Unknown error")))
                serialized_res = json.dumps(tool_res, ensure_ascii=False, indent=2)
                result_blocks_chat.append(
                    f'<kenny_tool_result tool="{r_name}">\n{serialized_res}\n</kenny_tool_result>'
                )

            if failed_office_chat:
                if office_retries_used_chat < max_office_retries_chat:
                    office_retries_used_chat += 1
                    correction_parts = [
                        format_office_correction_prompt(
                            err_msg,
                            fmt=str(f_args.get("format") or ""),
                            path=str(f_args.get("path") or ""),
                        )
                        for f_args, err_msg in failed_office_chat
                    ]
                    assistant_hist = strip_tool_blocks(turn_text) or "Attempted <create_office> call."
                    chat_messages.append(ChatMessage(role="assistant", content=assistant_hist))
                    chat_messages.append(ChatMessage(role="user", content="\n\n".join(correction_parts)))
                    record_debug(
                        "agent",
                        f"Retrying <create_office> in Chat Mode (attempt {office_retries_used_chat}/{max_office_retries_chat})",
                        level="WARNING",
                        details={"errors": [e for _, e in failed_office_chat]},
                    )
                    if chat_emitted_text:
                        yield {"type": "delta", "text": "\n\n"}
                    continue

                err_summary = "; ".join(
                    f"{str(f_args.get('path') or 'document')}: {err_msg}"
                    for f_args, err_msg in failed_office_chat
                )
                fail_notice = (
                    f"⚠️ File was NOT created after {max_office_retries_chat} retries: {err_summary}"
                )
                record_debug("agent", fail_notice, level="ERROR", details={"mode": "chat", "retries": office_retries_used_chat})
                yield {"type": "delta", "text": ("\n\n" if chat_emitted_text else "") + fail_notice}
                chat_emitted_text = True
                break

            if chat_step < 3:
                assistant_hist = strip_tool_blocks(turn_text) or "Generated requested artifact."
                chat_messages.append(ChatMessage(role="assistant", content=assistant_hist))
                chat_messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "\n".join(result_blocks_chat)
                            + "\nThe artifact has been created and is now shown above as an inline card. "
                            "Write ONLY a brief 1–2 sentence confirmation in the user's language (filename, format, details). "
                            "Do NOT paste raw HTML/CSS or JSON specifications in chat and do NOT claim you saved an `.html` file."
                        ),
                    )
                )
                if chat_emitted_text:
                    yield {"type": "delta", "text": "\n\n"}
                continue
            break

        if not chat_emitted_text and chat_rendered_files:
            yield {"type": "delta", "text": f"Rendered {', '.join(f'`{f}`' for f in chat_rendered_files)}."}
        if final_finish == "length":
            yield {
                "type": "truncated",
                "finish_reason": "length",
                "auto_continuations_used": cont_used,
            }
        if chat_last_meta:
            yield chat_last_meta
        yield {"type": "done"}
        return

    use_native_tools = bool(getattr(provider, "supports_native_tools", False))
    prefer_xml_file_write = bool(getattr(provider, "prefer_xml_file_write", False))
    tool_guide, active_openai_tools = select_agent_tool_instructions(provider, model=model)
    browser_enabled = bool(load_settings().browser_tool_enabled)
    if browser_enabled:
        browser_guide = (
            AGENT_BROWSER_NATIVE_TOOL_INSTRUCTIONS
            if use_native_tools
            else AGENT_BROWSER_TOOL_INSTRUCTIONS
        )
        tool_guide = f"{tool_guide}\n\n{browser_guide}"
    elif active_openai_tools:
        active_openai_tools = [
            td
            for td in active_openai_tools
            if td.get("function", {}).get("name") not in BROWSER_TOOL_NAMES
        ]
    def _build_full_system() -> str:
        ws_listing = format_workspace_file_listing(toolkit.workspace_dir)
        return f"{kenny_rules_prefix}{system_prompt.strip()}\n{ws_listing}\n\n{tool_guide}"

    full_system = _build_full_system()
    working_messages = list(messages)
    emitted_any_visible_text = False
    # Guard against models retrying the exact same failing or identical consecutive tool call
    failed_call_counts: dict[tuple[str, str], int] = {}
    loop_detector = _SmartLoopDetector()

    last_read_file: str | None = None
    read_files_in_turn: set[str] = set()
    failed_edit_files: set[str] = set()
    pending_retry_edit_file: str | None = None
    edit_retry_nudges_used = 0
    max_edit_retry_nudges = 2
    office_retries_by_path: dict[str, int] = {}
    max_office_retries = 2
    has_written_file = False
    written_files: list[str] = []
    applied_patches_by_file: dict[str, int] = {}

    def _norm_rel_key(p: str) -> str:
        return str(p or "").strip().replace("\\", "/").lstrip("./").lower()

    # Determine active session's allowed tools for strict <invoke> fallback validation
    allowed_tool_names: frozenset[str] = frozenset(
        t for t in KNOWN_TOOL_NAMES if browser_enabled or t not in BROWSER_TOOL_NAMES
    )
    active_run_session = run_session if run_session is not None else toolkit.run_session
    owns_run_session = False
    if active_run_session is None:
        active_run_session = start_run(
            toolkit.workspace_dir,
            label=latest_user_prompt[:160],
        )
        owns_run_session = True
    try:
        for step in range(max_steps):
            full_system = _build_full_system()
            structured_tool_calls: list[tuple[str, dict[str, Any]]] = []
            last_meta: dict[str, Any] | None = None
            turn_text = ""
            turn_finish_reason: str | None = None
            turn_cont_used = 0
            stream_filter = _ToolTagStreamFilter(allowed_tools=allowed_tool_names)

            stream_kwargs: dict[str, Any] = {
                "model": model,
                "messages": working_messages,
                "system_prompt": full_system,
                "max_tokens": max_tokens,
                "previous_interaction_id": None,
            }
            if use_native_tools and active_openai_tools:
                stream_kwargs["tools"] = active_openai_tools
                try:
                    if "tool_choice" in inspect.signature(provider.stream_chat).parameters:
                        stream_kwargs["tool_choice"] = "auto"
                except (TypeError, ValueError) as exc:
                    logger.debug("[Agent] Could not inspect stream_chat signature for tool_choice: %s", exc)
            if images and step == 0:
                stream_kwargs["images"] = images
            if thinking_enabled is not None and provider_accepts_thinking:
                stream_kwargs["thinking_enabled"] = thinking_enabled
            if prefer_xml_file_write and getattr(provider, "name", "") == "local":
                # Agent Mode on local models defaults to low temperature (0.15) for deterministic tool calls
                from .providers.local import AGENT_DEFAULT_TEMPERATURE

                prov_temp = getattr(provider, "temperature", None)
                if prov_temp is None or float(prov_temp) > 0.2:
                    stream_kwargs["temperature_override"] = AGENT_DEFAULT_TEMPERATURE

            async for ev in _stream_with_chunked_continuation(
                base_kwargs=stream_kwargs,
                stream_filter=stream_filter,
            ):
                ev_type = ev.get("type")
                if ev_type == "_turn_complete":
                    turn_text = str(ev.get("text") or "")
                    turn_finish_reason = ev.get("finish_reason")
                    turn_cont_used = int(ev.get("auto_continuations_used") or 0)
                    if ev.get("last_meta"):
                        last_meta = ev["last_meta"]
                elif ev_type == "delta":
                    emitted_any_visible_text = True
                    yield ev
                elif ev_type == "tool_call":
                    t_name = str(ev.get("tool") or "").strip()
                    t_args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                    if t_name:
                        structured_tool_calls.append((t_name, t_args))
                elif ev_type in ("thinking", "thinking_start", "thinking_end", "status", "debug", "meta"):
                    yield ev

            rem = stream_filter.flush()
            if rem:
                emitted_any_visible_text = True
                yield {"type": "delta", "text": rem}

            calls_to_run: list[tuple[str, dict[str, Any]]] = list(structured_tool_calls)
            invoke_fallback_records: list[dict[str, Any]] = []
            cleaned_turn_text = turn_text
            if not calls_to_run:
                # First try Kenny's primary XML/JSON formats, excluding <invoke> fallback so we can log it explicitly
                primary_single = parse_all_tool_calls(turn_text, allowed_tools=set())
                if primary_single:
                    calls_to_run.extend(primary_single)
                else:
                    invoke_fallback_records, cleaned_turn_text = parse_invoke_xml_tool_calls(
                        turn_text, allowed_tools=allowed_tool_names
                    )
                    if invoke_fallback_records:
                        calls_to_run = [(c["tool"], c["args"]) for c in invoke_fallback_records]
                        logger.info(
                            "[Agent] XML <invoke> fallback parsed %d call(s): %s",
                            len(invoke_fallback_records),
                            [(c["id"], c["tool"]) for c in invoke_fallback_records],
                        )
                        dbg_payload = {
                            "stage": "xml_invoke_fallback",
                            "step": step + 1,
                            "count": len(invoke_fallback_records),
                            "calls": [
                                {"id": c["id"], "tool": c["tool"], "args_keys": list(c["args"].keys())}
                                for c in invoke_fallback_records
                            ],
                        }
                        record_debug(
                            "agent",
                            f"XML <invoke> fallback triggered ({len(invoke_fallback_records)} call(s)): "
                            + ", ".join(f"{c['tool']}[{c['id']}]" for c in invoke_fallback_records),
                            level="INFO",
                            details=dbg_payload,
                        )
                        if is_debug_enabled():
                            yield {"type": "debug", **dbg_payload}

            # Safety net: handle truncated XML file tag or fenced code block after read_workspace_file
            if not calls_to_run and not has_written_file:
                unclosed_tag = has_unclosed_write_tag(turn_text) if prefer_xml_file_write else None
                if unclosed_tag:
                    warn_msg = (
                        f"⚠️ Warning: `{unclosed_tag}` output was truncated before the closing tag, "
                        f"so the file was not overwritten. Increase `max_tokens`, enable Auto-continue, "
                        f"or use a smaller surgical patch edit."
                    )
                    record_debug(
                        "agent",
                        warn_msg,
                        level="WARNING",
                        details={
                            "unclosed_tag": unclosed_tag,
                            "turn_len": len(turn_text),
                            "finish_reason": turn_finish_reason,
                            "auto_continuations_used": turn_cont_used,
                        },
                    )
                    yield {"type": "delta", "text": ("\n\n" if emitted_any_visible_text else "") + warn_msg}
                    if turn_finish_reason == "length":
                        yield {
                            "type": "truncated",
                            "finish_reason": "length",
                            "auto_continuations_used": turn_cont_used,
                        }
                    if last_meta:
                        yield last_meta
                    yield {"type": "done"}
                    return

                if last_read_file is not None and extract_fenced_code_block(turn_text):
                    record_debug(
                        "agent",
                        f"Suggesting one-click Apply to '{last_read_file}' for fenced code block in response",
                        level="INFO",
                        details={"target_path": last_read_file},
                    )
                    yield {"type": "apply_suggestion", "path": last_read_file}

                # Smart Markdown file-block fallback for local models that print labeled files in chat
                if prefer_xml_file_write and getattr(provider, "name", "") == "local":
                    md_files = extract_markdown_labeled_files(turn_text)
                    if md_files:
                        calls_to_run = [
                            ("write_workspace_file", {"path": fp, "content": content})
                            for fp, content in md_files
                        ]
                        record_debug(
                            "agent",
                            f"Smart Markdown fallback extracted {len(md_files)} file(s): "
                            + ", ".join(fp for fp, _ in md_files),
                            level="INFO",
                            details={"stage": "markdown_file_fallback", "files": [fp for fp, _ in md_files]},
                        )
                    elif (
                        not has_written_file
                        and edit_retry_nudges_used < 1
                        and (step + 1) < max_steps
                        and extract_fenced_code_block(turn_text)
                    ):
                        edit_retry_nudges_used += 1
                        nudge_text = (
                            "You printed code in chat without saving files. "
                            'Output <write_file path="filename">...</write_file> blocks now. '
                            "Do not run terminal commands until files exist."
                        )
                        record_debug(
                            "agent",
                            "Unlabeled code block in local Agent Mode; sending corrective write_file nudge.",
                            level="INFO",
                            details={"stage": "unlabeled_code_nudge", "step": step + 1},
                        )
                        working_messages.append(
                            ChatMessage(role="assistant", content=turn_text.strip()[:2000])
                        )
                        working_messages.append(ChatMessage(role="user", content=nudge_text))
                        if emitted_any_visible_text:
                            yield {"type": "delta", "text": "\n\n"}
                        continue

            if not calls_to_run:
                # Detect accidental pseudo-tool text (e.g. "Called tool(s): write_workspace_file(...)")
                pseudo_match = re.search(
                    r"\bCalled\s+tool\(s\)\s*:\s*([a-zA-Z0-9_]+)\s*\(",
                    turn_text,
                    flags=re.IGNORECASE,
                )
                if pseudo_match:
                    pseudo_tool = pseudo_match.group(1)
                    pseudo_diag = {
                        "stage": "pseudo_tool_leak",
                        "detected_tool": pseudo_tool,
                        "provider": getattr(provider, "name", "unknown"),
                        "model": model,
                        "step": step + 1,
                        "turn_len": len(turn_text),
                        "preview": turn_text[:300],
                    }
                    logger.warning(
                        "[Agent] Model emitted pseudo-tool prose 'Called tool(s): %s(...)' instead of XML tag",
                        pseudo_tool,
                    )
                    record_debug(
                        "agent",
                        f"Model emitted pseudo-tool text 'Called tool(s): {pseudo_tool}(...)' instead of valid XML tool tag.",
                        level="WARNING",
                        details=pseudo_diag,
                    )
                    if is_debug_enabled():
                        yield {"type": "debug", **pseudo_diag}
                    if (
                        prefer_xml_file_write
                        and not has_written_file
                        and edit_retry_nudges_used < max_edit_retry_nudges
                        and (step + 1) < max_steps
                    ):
                        edit_retry_nudges_used += 1
                        working_messages.append(
                            ChatMessage(
                                role="assistant",
                                content="I tried to describe a tool call in plain text instead of invoking it.",
                            )
                        )
                        working_messages.append(
                            ChatMessage(
                                role="user",
                                content=(
                                    f"STOP: Do NOT write `Called tool(s): {pseudo_tool}(...)` or JSON in prose. "
                                    f"To actually create or update a file, output ONLY the valid XML tag:\n"
                                    '<write_workspace_file path="index.html">\n...full file content...\n</write_workspace_file>'
                                ),
                            )
                        )
                        if emitted_any_visible_text:
                            yield {"type": "delta", "text": "\n\n"}
                        continue

                # Automatic capped follow-up retry turn if a prior <edit_workspace_file> failed
                # and the file has now been read, yet the model stopped at a prose explanation.
                retry_target = pending_retry_edit_file
                if (
                    retry_target is None
                    and last_read_file is not None
                    and _norm_rel_key(last_read_file) in failed_edit_files
                ):
                    retry_target = last_read_file

                if (
                    retry_target is not None
                    and not has_written_file
                    and edit_retry_nudges_used < max_edit_retry_nudges
                    and (step + 1) < max_steps
                ):
                    edit_retry_nudges_used += 1
                    nudge_msg = (
                        f"You have now read `{retry_target}`. Apply the fix immediately using "
                        f'<edit_workspace_file path="{retry_target}"> with exact lines copied verbatim '
                        f"from the file output above — do not just describe it."
                    )
                    nudge_diag = {
                        "stage": "edit_retry_nudge",
                        "target_file": retry_target,
                        "retry_attempt": edit_retry_nudges_used,
                        "max_retries": max_edit_retry_nudges,
                        "step": step + 1,
                    }
                    record_debug(
                        "agent",
                        f"Auto-retry nudge {edit_retry_nudges_used}/{max_edit_retry_nudges} for '{retry_target}' after failed patch + read",
                        level="INFO",
                        details=nudge_diag,
                    )
                    if is_debug_enabled():
                        yield {"type": "debug", **nudge_diag}
                    assistant_history = strip_tool_blocks(turn_text) or "Described the planned fix."
                    working_messages.append(ChatMessage(role="assistant", content=assistant_history))
                    working_messages.append(ChatMessage(role="user", content=nudge_msg))
                    if emitted_any_visible_text:
                        yield {"type": "delta", "text": "\n\n"}
                    continue

                # Detect stagnation in plain-text / empty code-block replies (no tool call)
                plain_loop = loop_detector.record_no_tool_turn(turn_text)
                if plain_loop and (step + 1) < max_steps:
                    action, reason = plain_loop
                    if action == "nudge":
                        nudge_msg = (
                            f"Loop detected ({reason}). Do NOT repeat the same plain-text or empty code block. "
                            "Either emit a valid Kenny tool call to make progress, or write a clear final answer "
                            "explaining why you are blocked."
                        )
                        record_debug("agent", f"Smart loop nudge: {reason}", level="WARNING", details={"stage": "loop_nudge", "step": step + 1, "reason": reason})
                        if is_debug_enabled():
                            yield {"type": "debug", "stage": "loop_nudge", "step": step + 1, "reason": reason}
                        working_messages.append(ChatMessage(role="assistant", content=turn_text.strip() or "(empty code block)"))
                        working_messages.append(ChatMessage(role="user", content=nudge_msg))
                        if emitted_any_visible_text:
                            yield {"type": "delta", "text": "\n\n"}
                        continue
                    stop_msg = f"⚠️ Stopped to prevent an infinite loop: {reason}."
                    record_debug("agent", stop_msg, level="WARNING", details={"stage": "loop_stop", "step": step + 1, "reason": reason})
                    yield {"type": "delta", "text": ("\n\n" if emitted_any_visible_text else "") + stop_msg}
                    if last_meta:
                        yield last_meta
                    yield {"type": "done"}
                    return

                if not emitted_any_visible_text and written_files:
                    parts_summary = []
                    for p in written_files:
                        pc = applied_patches_by_file.get(p)
                        if pc:
                            parts_summary.append(f"`{p}` ({pc} patch{'es' if pc != 1 else ''} applied)")
                        else:
                            parts_summary.append(f"`{p}`")
                    yield {"type": "delta", "text": f"Updated {', '.join(parts_summary)}."}
                if turn_finish_reason == "length":
                    yield {
                        "type": "delta",
                        "text": "\n\n⚠️ Output stopped because the model reached its token/context limit.",
                    }
                    yield {
                        "type": "truncated",
                        "finish_reason": "length",
                        "auto_continuations_used": turn_cont_used,
                    }
                if last_meta:
                    yield last_meta
                yield {"type": "done"}
                return

            result_blocks: list[str] = []
            executed_summaries: list[str] = []
            step_read_after_failed_edit: str | None = None
            step_succeeded_file_edit = False
            step_succeeded_render_html = False
            step_succeeded_create_office = False
            step_office_correction_needed = False
            step_office_exhausted_errors: list[str] = []
            step_loop_nudge_reason: str | None = None
            step_loop_stop_reason: str | None = None
            for tool_name, tool_args in calls_to_run:
                norm_call_args = normalize_tool_args(tool_name, tool_args)
                call_sig = (tool_name, json.dumps(norm_call_args, sort_keys=True, ensure_ascii=False))
                prev_failures = failed_call_counts.get(call_sig, 0)
                yield {"type": "tool_start", "step": step + 1, "tool": tool_name, "args": tool_args}
                call_loop = loop_detector.check_tool_call_repeat(call_sig)
                if call_loop is not None:
                    action, reason = call_loop
                    if action == "stop":
                        step_loop_stop_reason = reason
                        stop_err = f"Stopped to prevent an infinite loop: {reason}."
                        record_debug(
                            "agent",
                            stop_err,
                            level="WARNING",
                            details={"stage": "loop_stop", "step": step + 1, "tool": tool_name, "reason": reason},
                        )
                        tool_result = {"ok": False, "tool": tool_name, "loop_blocked": True, "error": stop_err}
                    else:
                        step_loop_nudge_reason = reason
                        repeat_nudge = (
                            f"Loop detected ({reason}). Do NOT repeat the exact same tool call. "
                            "Change your approach/arguments or report clearly to the user why you are blocked."
                        )
                        record_debug(
                            "agent",
                            f"Smart loop nudge: {reason}",
                            level="WARNING",
                            details={"stage": "loop_nudge", "step": step + 1, "tool": tool_name, "reason": reason},
                        )
                        if is_debug_enabled():
                            yield {"type": "debug", "stage": "loop_nudge", "step": step + 1, "tool": tool_name, "reason": reason}
                        tool_result = {
                            "ok": False,
                            "tool": tool_name,
                            "loop_blocked": True,
                            "error": repeat_nudge,
                        }
                else:
                    terminal_pre_approved = False
                    if tool_name == "ssh_run":
                        norm_ssh = normalize_tool_args(tool_name, tool_args)
                        ssh_cmd = str(norm_ssh.get("cmd") or "")
                        ssh_host = str(norm_ssh.get("host") or os.environ.get("KENNY_SSH_HOST", "")).strip()
                        ssh_cwd = str(norm_ssh.get("cwd") or os.environ.get("KENNY_SSH_CWD", "")).strip()
                        try:
                            ssh_timeout = float(norm_ssh.get("timeout", 60.0))
                        except (TypeError, ValueError):
                            ssh_timeout = 60.0
                        decision = toolkit.evaluate_terminal_command(ssh_cmd)
                        if decision.action == "confirm":
                            pending = toolkit.terminal_approval_manager.create(
                                command=ssh_cmd,
                                shell="ssh",
                                cwd=f"{ssh_host}:{ssh_cwd}",
                                timeout=ssh_timeout,
                            )
                            yield {
                                "type": "terminal_confirm_request",
                                "step": step + 1,
                                "approval_id": pending.approval_id,
                                "command": ssh_cmd,
                                "shell": "ssh",
                                "host": ssh_host,
                                "remote_cwd": ssh_cwd,
                                "cwd": f"{ssh_host}:{ssh_cwd}",
                            }
                            try:
                                approved = await toolkit.terminal_approval_manager.wait_for_decision(pending.approval_id)
                            except asyncio.CancelledError:
                                toolkit.terminal_approval_manager.cancel(pending.approval_id)
                                raise
                            if approved is True:
                                terminal_pre_approved = True
                            else:
                                deny_reason = (
                                    "Користувач відхилив виконання SSH-команди."
                                    if approved is False
                                    else "Час очікування підтвердження SSH-команди вичерпано."
                                )
                                tool_result = {
                                    "ok": False,
                                    "tool": tool_name,
                                    "denied": True,
                                    "command": ssh_cmd,
                                    "host": ssh_host,
                                    "cwd": ssh_cwd,
                                    "error": deny_reason,
                                }
                                yield {"type": "tool_result", "step": step + 1, "tool": tool_name, "output": tool_result}
                                executed_summaries.append(f"{tool_name}({ssh_host}:{ssh_cmd[:120]}) [denied]")
                                result_blocks.append(
                                    f'<kenny_tool_result tool="{tool_name}">\n'
                                    f"{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n"
                                    "</kenny_tool_result>"
                                )
                                continue

                    if tool_name == "run_windows_terminal":
                        norm_term = normalize_tool_args(tool_name, tool_args)
                        term_cmd = str(norm_term.get("command") or "").strip()
                        term_shell = str(norm_term.get("shell") or toolkit.terminal.default_shell).strip().lower()
                        term_timeout = float(norm_term.get("timeout", 30.0))
                        decision = toolkit.evaluate_terminal_command(term_cmd)
                        if decision.action == "confirm":
                            pending = toolkit.terminal_approval_manager.create(
                                command=term_cmd,
                                shell=term_shell,
                                cwd=str(toolkit.terminal.cwd),
                                timeout=term_timeout,
                            )
                            yield {
                                "type": "terminal_confirm_request",
                                "step": step + 1,
                                "approval_id": pending.approval_id,
                                "command": term_cmd,
                                "shell": term_shell,
                                "cwd": str(toolkit.terminal.cwd),
                            }
                            try:
                                approved = await toolkit.terminal_approval_manager.wait_for_decision(pending.approval_id)
                            except asyncio.CancelledError:
                                toolkit.terminal_approval_manager.cancel(pending.approval_id)
                                raise
                            if approved is True:
                                terminal_pre_approved = True
                            else:
                                deny_reason = (
                                    "Користувач відхилив виконання команди в терміналі."
                                    if approved is False
                                    else "Час очікування підтвердження команди вичерпано."
                                )
                                tool_result = {
                                    "ok": False,
                                    "tool": tool_name,
                                    "denied": True,
                                    "command": term_cmd,
                                    "error": deny_reason,
                                }
                                yield {"type": "tool_result", "step": step + 1, "tool": tool_name, "output": tool_result}
                                executed_summaries.append(f"{tool_name}({term_cmd[:120]}) [denied]")
                                result_blocks.append(
                                    f'<kenny_tool_result tool="{tool_name}">\n'
                                    f"{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n"
                                    "</kenny_tool_result>"
                                )
                                continue

                    if tool_name in ("browser_click", "browser_type"):
                        pol = toolkit.get_terminal_policy()
                        if not bool(pol.get("turbo_mode", False)):
                            raw_enter = tool_args.get("enter", False)
                            press_enter = (
                                raw_enter.strip().lower() in ("1", "true", "yes")
                                if isinstance(raw_enter, str)
                                else bool(raw_enter)
                            )
                            needs_confirm, reason = toolkit.browser_tool.is_potentially_destructive(
                                tool_name,
                                ref=str(tool_args.get("ref") or ""),
                                enter=press_enter,
                            )
                            if needs_confirm:
                                action_desc = f"{tool_name}: {reason}"
                                pending = toolkit.terminal_approval_manager.create(
                                    command=action_desc,
                                    shell="browser",
                                    cwd=str(toolkit.terminal.cwd),
                                    timeout=30.0,
                                )
                                yield {
                                    "type": "terminal_confirm_request",
                                    "step": step + 1,
                                    "approval_id": pending.approval_id,
                                    "command": action_desc,
                                    "shell": "browser",
                                    "cwd": str(toolkit.terminal.cwd),
                                }
                                try:
                                    approved = await toolkit.terminal_approval_manager.wait_for_decision(pending.approval_id)
                                except asyncio.CancelledError:
                                    toolkit.terminal_approval_manager.cancel(pending.approval_id)
                                    raise
                                if approved is not True:
                                    deny_reason = (
                                        "Користувач відхилив дію в браузері."
                                        if approved is False
                                        else "Час очікування підтвердження дії в браузері вичерпано."
                                    )
                                    tool_result = {
                                        "ok": False,
                                        "tool": tool_name,
                                        "denied": True,
                                        "error": deny_reason,
                                    }
                                    yield {"type": "tool_result", "step": step + 1, "tool": tool_name, "output": tool_result}
                                    executed_summaries.append(f"{tool_name} [denied]")
                                    result_blocks.append(
                                        f'<kenny_tool_result tool="{tool_name}">\n'
                                        f"{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n"
                                        "</kenny_tool_result>"
                                    )
                                    continue

                    tool_result = await toolkit.execute_tool(
                        tool_name,
                        tool_args,
                        terminal_pre_approved=terminal_pre_approved,
                        run_session=active_run_session,
                    )
                    err_loop = loop_detector.record_tool_result(tool_name, tool_result)
                    if err_loop is not None:
                        e_action, e_reason = err_loop
                        if e_action == "stop":
                            step_loop_stop_reason = e_reason
                            record_debug(
                                "agent",
                                f"Smart loop stop on repeated error: {e_reason}",
                                level="WARNING",
                                details={"stage": "loop_stop", "step": step + 1, "tool": tool_name, "reason": e_reason},
                            )
                        else:
                            step_loop_nudge_reason = e_reason
                            record_debug(
                                "agent",
                                f"Smart loop nudge on repeated error: {e_reason}",
                                level="WARNING",
                                details={"stage": "loop_nudge", "step": step + 1, "tool": tool_name, "reason": e_reason},
                            )
                            if is_debug_enabled():
                                yield {"type": "debug", "stage": "loop_nudge", "step": step + 1, "tool": tool_name, "reason": e_reason}
                    if not tool_result.get("ok"):
                        failed_call_counts[call_sig] = prev_failures + 1
                        if tool_name == "edit_workspace_file":
                            norm_fail = normalize_tool_args(tool_name, tool_args)
                            f_path = str(norm_fail.get("path") or "").strip()
                            if f_path:
                                failed_edit_files.add(_norm_rel_key(f_path))
                                if _norm_rel_key(f_path) in read_files_in_turn:
                                    pending_retry_edit_file = f_path
                        elif tool_name == "create_office":
                            norm_o = normalize_tool_args(tool_name, tool_args)
                            o_path = str(norm_o.get("path") or "").strip()
                            o_key = _norm_rel_key(o_path) or "__default__"
                            retries_now = office_retries_by_path.get(o_key, 0) + 1
                            office_retries_by_path[o_key] = retries_now
                            o_err = str(tool_result.get("error") or "Unknown error")
                            if retries_now <= max_office_retries:
                                step_office_correction_needed = True
                                record_debug(
                                    "agent",
                                    f"Retrying <create_office> in Agent Mode for {o_path or 'document'} ({retries_now}/{max_office_retries})",
                                    level="WARNING",
                                    details={"path": o_path, "error": o_err},
                                )
                            else:
                                step_office_exhausted_errors.append(f"{o_path or 'document'}: {o_err}")
                    else:
                        failed_call_counts.pop(call_sig, None)
                        if tool_name == "create_office":
                            norm_ok_o = normalize_tool_args(tool_name, tool_args)
                            o_key_ok = _norm_rel_key(str(norm_ok_o.get("path") or "")) or "__default__"
                            office_retries_by_path.pop(o_key_ok, None)
                        if tool_name == "read_workspace_file":
                            norm_args = normalize_tool_args(tool_name, tool_args)
                            read_path = str(norm_args.get("path") or "").strip()
                            if read_path:
                                last_read_file = read_path
                                r_key = _norm_rel_key(read_path)
                                read_files_in_turn.add(r_key)
                                if r_key in failed_edit_files and not has_written_file:
                                    pending_retry_edit_file = read_path
                                    step_read_after_failed_edit = read_path
                        elif tool_name in ("write_workspace_file", "edit_workspace_file", "delete_workspace_file", "render_html", "create_office"):
                            has_written_file = True
                            step_succeeded_file_edit = True
                            if tool_name == "render_html":
                                step_succeeded_render_html = True
                            elif tool_name == "create_office":
                                step_succeeded_create_office = True
                            pending_retry_edit_file = None
                            norm_w = normalize_tool_args(tool_name, tool_args)
                            w_path = str(norm_w.get("path") or "").strip()
                            if w_path:
                                failed_edit_files.discard(_norm_rel_key(w_path))
                                if w_path not in written_files:
                                    written_files.append(w_path)
                                res_obj = tool_result.get("result") or {}
                                if tool_name == "edit_workspace_file" and isinstance(res_obj, dict):
                                    applied_patches_by_file[w_path] = int(res_obj.get("patches_applied") or 1)

                yield {"type": "tool_result", "step": step + 1, "tool": tool_name, "output": tool_result}
                summary_args = json.dumps(tool_args, ensure_ascii=False)
                if len(summary_args) > 480:
                    summary_args = summary_args[:480] + "...}"
                executed_summaries.append(f"{tool_name}({summary_args})")
                if (
                    tool_name == "read_workspace_file"
                    and tool_result.get("ok")
                    and isinstance(tool_result.get("result"), dict)
                ):
                    res_obj = tool_result["result"]
                    file_content = str(res_obj.get("content") or "")
                    file_path_str = str(res_obj.get("path") or "")
                    truncated_note = "\n... [truncated]" if res_obj.get("truncated") else ""
                    if len(file_content) > 10000:
                        file_content = file_content[:10000] + "\n... [truncated]"
                    result_blocks.append(
                        f'<kenny_tool_result tool="read_workspace_file" path="{file_path_str}" ok="true">\n'
                        f"{file_content}{truncated_note}\n"
                        "</kenny_tool_result>"
                    )
                elif (
                    tool_name == "read_office"
                    and tool_result.get("ok")
                    and isinstance(tool_result.get("result"), dict)
                ):
                    res_obj = tool_result["result"]
                    md_text = str(res_obj.get("markdown") or "")
                    file_path_str = str(res_obj.get("path") or "")
                    result_blocks.append(
                        f'<kenny_tool_result tool="read_office" path="{file_path_str}" ok="true">\n'
                        f"{md_text}\n"
                        "</kenny_tool_result>"
                    )
                elif tool_name == "create_office" and not tool_result.get("ok"):
                    norm_o_msg = normalize_tool_args(tool_name, tool_args)
                    correction_prompt = format_office_correction_prompt(
                        str(tool_result.get("error") or "Unknown error"),
                        fmt=str(norm_o_msg.get("format") or ""),
                        path=str(norm_o_msg.get("path") or ""),
                    )
                    result_blocks.append(
                        f'<kenny_tool_result tool="create_office" ok="false">\n'
                        f"{correction_prompt}\n"
                        "</kenny_tool_result>"
                    )
                elif tool_result.get("loop_blocked"):
                    result_blocks.append(
                        f'<kenny_tool_result tool="{tool_name}">\n'
                        f"{tool_result.get('error', '')}\n"
                        "</kenny_tool_result>"
                    )
                else:
                    serialized_res = json.dumps(tool_result, ensure_ascii=False, indent=2)
                    if len(serialized_res) > 6000:
                        serialized_res = serialized_res[:6000] + "\n... [truncated]"
                    result_blocks.append(
                        f"<kenny_tool_result tool=\"{tool_name}\">\n"
                        f"{serialized_res}\n"
                        "</kenny_tool_result>"
                    )

            if step_office_exhausted_errors:
                fail_notice = (
                    f"⚠️ File was NOT created after {max_office_retries} retries: "
                    + "; ".join(step_office_exhausted_errors)
                )
                record_debug(
                    "agent",
                    fail_notice,
                    level="ERROR",
                    details={"mode": "agent", "errors": step_office_exhausted_errors},
                )
                yield {"type": "delta", "text": ("\n\n" if emitted_any_visible_text else "") + fail_notice}
                if last_meta:
                    yield last_meta
                yield {"type": "done"}
                return

            if step_loop_stop_reason:
                stop_notice = f"⚠️ Stopped to prevent an infinite loop: {step_loop_stop_reason}."
                yield {"type": "delta", "text": ("\n\n" if emitted_any_visible_text else "") + stop_notice}
                if last_meta:
                    yield last_meta
                yield {"type": "done"}
                return

            # Never inject "Called tool(s): name({...})" pseudo-syntax into assistant history,
            # because models imitate that format in prose instead of emitting valid XML tool tags.
            tool_names_ran = ", ".join(dict.fromkeys(tn for tn, _ in calls_to_run))
            assistant_history = (
                strip_tool_blocks(cleaned_turn_text, allowed_tools=allowed_tool_names)
                or f"Executed workspace action ({tool_names_ran})."
            )
            working_messages.append(ChatMessage(role="assistant", content=assistant_history))
            if step_loop_nudge_reason:
                next_hint = (
                    f"\nLoop detected ({step_loop_nudge_reason}). Change your approach immediately "
                    "(try a different command, fix the root cause, or explain clearly to the user why you are blocked). "
                    "Repeating the same failing action again will stop execution."
                )
            elif step_office_correction_needed:
                next_hint = (
                    "\nFix the <create_office> JSON error above. Reply ONLY with the corrected "
                    "<create_office ...>{...}</create_office> block — no prose, no markdown fences, "
                    "and no text after '}'."
                )
            elif step_read_after_failed_edit and prefer_xml_file_write:
                next_hint = (
                    f"\nYou have now read `{step_read_after_failed_edit}`. Apply the fix immediately using "
                    f'<edit_workspace_file path="{step_read_after_failed_edit}"><search>...</search><replace>...</replace></edit_workspace_file> '
                    f"with exact lines copied verbatim from the file output above — do not just describe it."
                )
            elif step_succeeded_create_office and prefer_xml_file_write:
                next_hint = (
                    "\nThe native Office document was created and is now shown to the user as an inline card. "
                    "Write ONLY a brief 1–2 sentence confirmation in the user's language (filename, format, contents). "
                    "Do NOT paste the raw JSON specification back into chat."
                )
            elif step_succeeded_render_html and prefer_xml_file_write:
                next_hint = (
                    "\nThe image/PDF render succeeded and is now shown to the user as an inline preview card. "
                    "Write ONLY a brief 1–2 sentence confirmation in the user's language (filename, format, dimensions). "
                    "Do NOT paste the raw HTML/CSS source code in chat and do NOT claim you saved an `.html` file "
                    "unless you called write_workspace_file."
                )
            elif step_succeeded_file_edit and prefer_xml_file_write:
                next_hint = (
                    "\nThe file edit succeeded. If all requested changes are now applied, write a clear, concise "
                    "summary for the user in the same language they wrote in — do NOT re-apply an already-applied patch. "
                    "Only emit another <edit_workspace_file> if another part of the file still needs to be updated."
                )
            elif prefer_xml_file_write:
                next_hint = (
                    "\nNow continue solving the user's request: to modify an existing file, prefer "
                    '<edit_workspace_file path="..."><search>...</search><replace>...</replace></edit_workspace_file> '
                    "using exact lines copied verbatim from read_workspace_file; "
                    'to create a new file, use <write_workspace_file path="...">...</write_workspace_file>; '
                    "otherwise invoke the next tool needed or write a clear, concise answer in the same language the user wrote in."
                )
            else:
                next_hint = (
                    "\nNow continue solving the user's request: either invoke the next tool needed "
                    "(e.g. edit_workspace_file / write_workspace_file) or provide a clear, concise, human-readable "
                    "answer in the same language the user wrote in (without raw JSON or XML tool tags)."
                )
            working_messages.append(
                ChatMessage(
                    role="user",
                    content="\n".join(result_blocks) + next_hint,
                )
            )
            if emitted_any_visible_text:
                yield {"type": "delta", "text": "\n\n"}

        yield {
            "type": "delta",
            "text": f"\n\n⚠️ Reached the high safety ceiling ({max_steps} steps) before finishing. Review the progress above or ask Kenny to continue.",
        }
        yield {"type": "done"}
    finally:
        if owns_run_session:
            active_run_session.finalize()
