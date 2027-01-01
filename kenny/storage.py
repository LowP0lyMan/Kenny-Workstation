"""Local JSON session persistence for Kenny conversations (project-aware, atomic writes)."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import SESSIONS_DIR, ensure_dirs
from .models import ChatMessage, SessionData

logger = logging.getLogger("kenny.storage")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    def __init__(self, sessions_dir: Path | None = None) -> None:
        ensure_dirs()
        self.sessions_dir = (sessions_dir or SESSIONS_DIR).resolve()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        if not safe_id:
            raise ValueError("Invalid session_id")
        return self.sessions_dir / f"{safe_id}.json"

    def list_sessions(self, project_id: str | None = None) -> list[dict[str, str | int | None]]:
        items: list[dict[str, str | int | None]] = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                data = SessionData.model_validate_json(path.read_text(encoding="utf-8"))
                if project_id and data.project_id and data.project_id != project_id:
                    continue
                items.append(
                    {
                        "id": data.id,
                        "title": data.title,
                        "provider": data.provider,
                        "model": data.model,
                        "project_id": data.project_id,
                        "updated_at": data.updated_at,
                        "message_count": len(data.messages),
                    }
                )
            except Exception as exc:
                logger.warning("[Storage] Skipping unreadable session file %s: %s", path.name, exc)
                continue
        items.sort(key=lambda x: str(x["updated_at"]), reverse=True)
        return items

    def get(self, session_id: str) -> SessionData | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        return SessionData.model_validate_json(path.read_text(encoding="utf-8"))

    def create(
        self,
        provider: str,
        model: str,
        title: str = "New Task",
        project_id: str | None = None,
    ) -> SessionData:
        now = _now_iso()
        session = SessionData(
            id=uuid.uuid4().hex[:12],
            title=title,
            provider=provider,
            model=model,
            project_id=project_id,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self.save(session)
        return session

    def save(self, session: SessionData) -> SessionData:
        session.updated_at = _now_iso()
        path = self._path(session.id)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(session.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(path)
        return session

    def _get_or_create(
        self,
        session_id: str,
        provider: str,
        model: str,
        project_id: str | None = None,
    ) -> SessionData:
        session = self.get(session_id)
        if session is None:
            now = _now_iso()
            session = SessionData(
                id=session_id,
                title="New Task",
                provider=provider,
                model=model,
                project_id=project_id,
                created_at=now,
                updated_at=now,
                messages=[],
            )
        session.provider = provider
        session.model = model
        if project_id:
            session.project_id = project_id
        return session

    def _maybe_update_title(self, session: SessionData) -> None:
        if session.title in ("New Chat", "New Task", "Нове завдання", ""):
            for msg in session.messages:
                if msg.role == "user" and msg.content.strip():
                    session.title = msg.content.strip().splitlines()[0][:48]
                    break

    def append_message(
        self,
        session_id: str,
        provider: str,
        model: str,
        message: ChatMessage,
        *,
        project_id: str | None = None,
        previous_interaction_id: str | None = None,
    ) -> tuple[SessionData, int]:
        """Immediately persist a single message to disk and return (session, index)."""
        session = self._get_or_create(session_id, provider, model, project_id=project_id)
        if previous_interaction_id:
            session.previous_interaction_id = previous_interaction_id
        if not message.timestamp:
            message.timestamp = _now_iso()
        session.messages.append(message)
        self._maybe_update_title(session)
        saved = self.save(session)
        return saved, len(saved.messages) - 1

    def update_message(
        self,
        session_id: str,
        index: int,
        content: str,
        *,
        role: str | None = None,
        tool_events: list[dict[str, Any]] | None = None,
        blocks: list[dict[str, Any]] | None = None,
        thinking: str | None = None,
        attachments: list[Any] | None = None,
        apply_target_path: str | None = None,
        run_summary: dict[str, Any] | None = None,
        previous_interaction_id: str | None = None,
    ) -> SessionData | None:
        """Update an existing persisted message in-place (used for streaming/final/error writes)."""
        session = self.get(session_id)
        if session is None or index < 0 or index >= len(session.messages):
            return None
        msg = session.messages[index]
        msg.content = content
        msg.timestamp = _now_iso()
        if role in ("system", "user", "assistant", "tool", "error"):
            msg.role = role  # type: ignore[assignment]
        if tool_events is not None:
            msg.tool_events = tool_events
        if blocks is not None:
            msg.blocks = blocks
        if thinking is not None:
            msg.thinking = thinking
        if attachments is not None:
            msg.attachments = attachments
        if apply_target_path is not None:
            msg.apply_target_path = apply_target_path
        if run_summary is not None:
            msg.run_summary = run_summary
        if previous_interaction_id:
            session.previous_interaction_id = previous_interaction_id
        return self.save(session)

    def append_messages(
        self,
        session_id: str,
        provider: str,
        model: str,
        new_messages: list[ChatMessage],
        previous_interaction_id: str | None = None,
        project_id: str | None = None,
    ) -> SessionData:
        session = self._get_or_create(session_id, provider, model, project_id=project_id)
        if previous_interaction_id:
            session.previous_interaction_id = previous_interaction_id
        for msg in new_messages:
            if not msg.timestamp:
                msg.timestamp = _now_iso()
            session.messages.append(msg)
        self._maybe_update_title(session)
        return self.save(session)

    def delete(self, session_id: str) -> bool:
        path = self._path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False
