"""Terminal command permission policy (Blacklist, Whitelist, Turbo Mode, and Live Confirmation).

Strict evaluation order on every AI terminal tool call:
  1. Blacklist (ALWAYS highest priority — blocks even when Turbo Mode is ON)
  2. Whitelist (when enabled — blocks any command not matching at least one allowed pattern)
  3. Confirmation vs. Turbo Mode:
     - Turbo OFF (default): requires explicit manual user approval via UI confirmation card
     - Turbo ON: executes automatically if Blacklist (and Whitelist when enabled) passed
"""

from __future__ import annotations

import asyncio
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from .debug import record_debug

DEFAULT_TERMINAL_BLACKLIST: tuple[str, ...] = ()

DEFAULT_TERMINAL_WHITELIST: tuple[str, ...] = ()

APPROVAL_TIMEOUT_SECONDS = 300.0


@dataclass(frozen=True)
class TerminalPermissionDecision:
    action: Literal["allow", "confirm", "block"]
    reason: str
    matched_rule: str | None = None
    policy_source: Literal["blacklist", "whitelist", "turbo", "default_confirm"] = "default_confirm"


def normalize_rule_list(items: list[str] | str | None) -> list[str]:
    """Normalize a list or newline-separated string of terminal rules."""
    if items is None:
        return []
    raw_lines = items.splitlines() if isinstance(items, str) else list(items)
    cleaned: list[str] = []
    seen: set[str] = set()
    for entry in raw_lines:
        # Preserve meaningful trailing spaces like "format " while stripping CR/LF
        val = str(entry).replace("\r", "").replace("\n", "")
        if not val.strip():
            continue
        key = val.strip().lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned


def _matches_blacklist_rule(command: str, rule: str) -> bool:
    if not rule or not rule.strip():
        return False
    if rule.startswith("re:"):
        pattern = rule[3:].strip()
        if not pattern:
            return False
        try:
            return re.search(pattern, command, flags=re.IGNORECASE) is not None
        except re.error:
            return False
    return rule.lower() in command.lower()


def _matches_whitelist_rule(command: str, rule: str) -> bool:
    if not rule or not rule.strip():
        return False
    cmd_stripped = command.strip()
    if not cmd_stripped:
        return False
    if rule.startswith("re:"):
        pattern = rule[3:].strip()
        if not pattern:
            return False
        try:
            return re.search(pattern, cmd_stripped, flags=re.IGNORECASE) is not None
        except re.error:
            return False

    cmd_low = cmd_stripped.lower()
    rule_low = rule.strip().lower()
    if not rule_low:
        return False

    # Multi-word or punctuated prefix (e.g. "git status", "py -3.13")
    if " " in rule_low or rule.endswith(" "):
        return cmd_low == rule_low or cmd_low.startswith(rule_low + " ") or cmd_low.startswith(rule.lower())

    # Single command token (e.g. "python", "dir", "pytest"): match exact token, token + space, or Windows .exe
    if cmd_low == rule_low:
        return True
    if cmd_low.startswith(rule_low + " ") or cmd_low.startswith(rule_low + "\t"):
        return True
    if cmd_low.startswith(rule_low + ".exe") and (
        len(cmd_low) == len(rule_low) + 4 or cmd_low[len(rule_low) + 4] in (" ", "\t")
    ):
        return True
    if rule_low == "python" and re.match(r"^python3(?:\.\d+)?(?:\.exe)?(?:\s|$)", cmd_low):
        return True
    return False


def evaluate_terminal_permission(
    command: str,
    *,
    turbo_mode: bool = False,
    blacklist: list[str] | None = None,
    whitelist_enabled: bool = False,
    whitelist: list[str] | None = None,
) -> TerminalPermissionDecision:
    """Evaluate an AI terminal command strictly in order: Blacklist -> Whitelist -> Turbo/Confirm."""
    cmd = (command or "").strip()
    if not cmd:
        return TerminalPermissionDecision(
            action="block",
            reason="Порожня команда терміналу.",
            policy_source="blacklist",
        )

    # 1. Blacklist ALWAYS takes highest priority (even in Turbo Mode)
    for rule in blacklist or []:
        if _matches_blacklist_rule(cmd, rule):
            return TerminalPermissionDecision(
                action="block",
                reason=f"Команду заблоковано чорним списком (Blacklist): правило «{rule.strip()}».",
                matched_rule=rule,
                policy_source="blacklist",
            )

    # 2. Whitelist check (when enabled)
    if whitelist_enabled:
        allowed_rules = [r for r in (whitelist or []) if r and r.strip()]
        matched_white = next((r for r in allowed_rules if _matches_whitelist_rule(cmd, r)), None)
        if matched_white is None:
            return TerminalPermissionDecision(
                action="block",
                reason="Команда не входить до білого списку (Whitelist).",
                matched_rule=None,
                policy_source="whitelist",
            )

    # 3. Turbo Mode vs. default manual confirmation
    if turbo_mode:
        return TerminalPermissionDecision(
            action="allow",
            reason="Turbo Mode enabled (command passed security policy).",
            policy_source="turbo",
        )

    return TerminalPermissionDecision(
        action="confirm",
        reason="Потрібне підтвердження користувача перед виконанням команди в терміналі.",
        policy_source="default_confirm",
    )


@dataclass
class PendingTerminalApproval:
    approval_id: str
    command: str
    shell: str
    cwd: str
    timeout: float
    created_at: float = field(default_factory=time.monotonic)
    event: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool | None = None


class TerminalApprovalManager:
    """Coordinates live manual Run/Deny confirmation between SSE agent streams and REST API."""

    def __init__(self) -> None:
        self._pending: dict[str, PendingTerminalApproval] = {}

    def _prune(self) -> None:
        now = time.monotonic()
        stale = [
            aid
            for aid, item in self._pending.items()
            if (now - item.created_at) > (APPROVAL_TIMEOUT_SECONDS + 60.0)
        ]
        for aid in stale:
            self._pending.pop(aid, None)

    def create(self, *, command: str, shell: str, cwd: str, timeout: float = 30.0) -> PendingTerminalApproval:
        self._prune()
        aid = secrets.token_urlsafe(16)
        item = PendingTerminalApproval(
            approval_id=aid,
            command=command,
            shell=shell,
            cwd=cwd,
            timeout=timeout,
        )
        self._pending[aid] = item
        record_debug(
            "terminal_security",
            f"Awaiting manual confirmation for terminal command: {command[:120]}",
            level="INFO",
            details={"approval_id": aid, "command": command, "shell": shell, "cwd": cwd},
        )
        return item

    def resolve(self, approval_id: str, *, approved: bool) -> dict[str, Any]:
        aid = (approval_id or "").strip()
        item = self._pending.get(aid)
        if item is None:
            return {
                "ok": False,
                "error": "Approval request not found or already resolved.",
            }
        item.approved = bool(approved)
        item.event.set()
        record_debug(
            "terminal_security",
            f"Terminal command {'APPROVED' if approved else 'DENIED'} by user: {item.command[:120]}",
            level="INFO" if approved else "WARNING",
            details={"approval_id": aid, "approved": bool(approved), "command": item.command},
        )
        return {
            "ok": True,
            "approval_id": aid,
            "approved": bool(approved),
            "command": item.command,
        }

    async def wait_for_decision(
        self,
        approval_id: str,
        *,
        timeout: float = APPROVAL_TIMEOUT_SECONDS,
    ) -> bool | None:
        item = self._pending.get(approval_id)
        if item is None:
            return None
        try:
            await asyncio.wait_for(item.event.wait(), timeout=timeout)
            return item.approved
        except asyncio.TimeoutError:
            return None
        finally:
            self._pending.pop(approval_id, None)

    def cancel(self, approval_id: str) -> None:
        item = self._pending.pop(approval_id, None)
        if item is not None and not item.event.is_set():
            item.approved = False
            item.event.set()
