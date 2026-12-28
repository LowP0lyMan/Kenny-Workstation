"""Antigravity-style Project / Workspace manager for Kenny.

Allows creating or opening local folders as Kenny projects, switching the active
project directory (used by Kenny's AI agent tools and Windows terminal), and
exploring/editing project files safely inside the project root.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BASE_DIR, PROJECTS_FILE, ensure_dirs
from .models import ProjectInfo

logger = logging.getLogger("kenny.projects")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectManager:
    """Manages saved Kenny projects and sandboxed file operations within each project."""

    def __init__(
        self,
        projects_file: Path | None = None,
        default_workspace: Path | None = None,
    ) -> None:
        ensure_dirs()
        self.projects_file = (projects_file or PROJECTS_FILE).resolve()
        self.projects_file.parent.mkdir(parents=True, exist_ok=True)
        self.default_workspace = (default_workspace or BASE_DIR).resolve()
        self._projects: dict[str, ProjectInfo] = {}
        self.active_project_id: str | None = None
        self._load()

    def _load(self) -> None:
        loaded_from_disk = False
        if self.projects_file.exists():
            try:
                raw = json.loads(self.projects_file.read_text(encoding="utf-8"))
                self.active_project_id = raw.get("active_project_id")
                for item in raw.get("projects", []):
                    p = ProjectInfo.model_validate(item)
                    self._projects[p.id] = p
                loaded_from_disk = True
            except Exception as exc:
                logger.error("[Projects] Failed to load %s: %s", self.projects_file, exc, exc_info=True)
                self._projects = {}
                self.active_project_id = None

        if not self._projects and not loaded_from_disk:
            # Bootstrap default project pointing to Kenny's workspace on first run
            now = _now_iso()
            default_proj = ProjectInfo(
                id="default",
                name=self.default_workspace.name or "Kenny Workspace",
                path=str(self.default_workspace),
                created_at=now,
                last_opened_at=now,
            )
            self._projects[default_proj.id] = default_proj
            self.active_project_id = default_proj.id
            self._save()
        elif not self._projects:
            if self.active_project_id is not None:
                self.active_project_id = None
                self._save()
        elif not self.active_project_id or self.active_project_id not in self._projects:
            self.active_project_id = self.list_projects()[0].id
            self._save()

    def _save(self) -> None:
        payload = {
            "active_project_id": self.active_project_id,
            "projects": [p.model_dump() for p in self._projects.values()],
        }
        self.projects_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_projects(self) -> list[ProjectInfo]:
        items = list(self._projects.values())
        items.sort(key=lambda p: p.last_opened_at, reverse=True)
        return items

    def get(self, project_id: str) -> ProjectInfo | None:
        return self._projects.get(project_id)

    def get_active(self) -> ProjectInfo | None:
        if not self._projects:
            return None
        if self.active_project_id and self.active_project_id in self._projects:
            return self._projects[self.active_project_id]
        first = self.list_projects()[0]
        self.active_project_id = first.id
        self._save()
        return first

    def create_or_open(
        self,
        *,
        name: str,
        folder_path: str,
        create_if_missing: bool = True,
    ) -> ProjectInfo:
        raw_path = folder_path.strip().strip('"').strip("'")
        if not raw_path:
            raise ValueError("Project folder path cannot be empty.")

        target = Path(raw_path).expanduser()
        if not target.is_absolute():
            target = (self.default_workspace / target).resolve()
        else:
            target = target.resolve()

        if target.exists() and not target.is_dir():
            raise ValueError(f"Path exists and is not a folder: {target}")
        if not target.exists():
            if not create_if_missing:
                raise FileNotFoundError(f"Folder does not exist: {target}")
            target.mkdir(parents=True, exist_ok=True)

        # Reuse existing project entry if exact same path is already registered
        for existing in self._projects.values():
            if Path(existing.path).resolve() == target:
                if name.strip():
                    existing.name = name.strip()
                existing.last_opened_at = _now_iso()
                self.active_project_id = existing.id
                self._save()
                return existing

        now = _now_iso()
        proj = ProjectInfo(
            id=uuid.uuid4().hex[:10],
            name=name.strip() or target.name or str(target),
            path=str(target),
            created_at=now,
            last_opened_at=now,
        )
        self._projects[proj.id] = proj
        self.active_project_id = proj.id
        self._save()
        return proj

    def activate(self, project_id: str) -> ProjectInfo:
        proj = self._projects.get(project_id)
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        p = Path(proj.path)
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
        proj.last_opened_at = _now_iso()
        self.active_project_id = proj.id
        self._save()
        return proj

    def remove(self, project_id: str) -> bool:
        """Remove project from Kenny's registry ONLY (strictly never deletes or modifies files on disk)."""
        if project_id not in self._projects:
            return False
        del self._projects[project_id]
        if self.active_project_id == project_id:
            remaining = self.list_projects()
            self.active_project_id = remaining[0].id if remaining else None
        self._save()
        return True

    def _resolve_in_project(self, project_id: str, rel_path: str = ".") -> tuple[ProjectInfo, Path]:
        proj = self._projects.get(project_id) or self.get_active()
        if proj is None:
            raise FileNotFoundError("No active project selected.")
        root = Path(proj.path).resolve()
        candidate = Path(rel_path or ".")
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise PermissionError(
                f"Path '{rel_path}' escapes project directory '{root}'."
            ) from exc
        return proj, resolved

    def list_files(self, project_id: str, rel_path: str = ".") -> dict[str, Any]:
        proj, target = self._resolve_in_project(project_id, rel_path)
        root = Path(proj.path).resolve()
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {target}")

        skip_dirs = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"}
        entries: list[dict[str, Any]] = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name in skip_dirs:
                continue
            rel = str(item.relative_to(root)).replace("\\", "/")
            entries.append(
                {
                    "name": item.name,
                    "path": rel,
                    "type": "dir" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                }
            )

        current_rel = "." if target == root else str(target.relative_to(root)).replace("\\", "/")
        parent_rel = None
        if target != root:
            parent = target.parent
            parent_rel = "." if parent == root else str(parent.relative_to(root)).replace("\\", "/")

        return {
            "project_id": proj.id,
            "project_name": proj.name,
            "root_path": str(root),
            "current_path": current_rel,
            "parent_path": parent_rel,
            "entries": entries[:300],
        }

    def read_file(self, project_id: str, rel_path: str, max_bytes: int = 250_000) -> dict[str, Any]:
        proj, target = self._resolve_in_project(project_id, rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        size = target.stat().st_size
        raw = target.read_bytes()[:max_bytes]
        text = raw.decode("utf-8", errors="replace")
        return {
            "project_id": proj.id,
            "path": str(target.relative_to(Path(proj.path).resolve())).replace("\\", "/"),
            "full_path": str(target),
            "size": size,
            "truncated": size > max_bytes,
            "content": text,
        }

    def write_file(self, project_id: str, rel_path: str, content: str) -> dict[str, Any]:
        raw = (rel_path or "").strip()
        if not raw or raw in (".", "./", ".\\", "/", "\\") or raw.endswith(("/", "\\")):
            raise ValueError("File path must include a filename, not a directory.")
        proj, target = self._resolve_in_project(project_id, raw)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Target path '{target}' is an existing directory, not a file.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "project_id": proj.id,
            "path": str(target.relative_to(Path(proj.path).resolve())).replace("\\", "/"),
            "full_path": str(target),
            "bytes_written": len(content.encode("utf-8")),
        }

    def create_folder(self, project_id: str, rel_path: str) -> dict[str, Any]:
        proj, target = self._resolve_in_project(project_id, rel_path)
        target.mkdir(parents=True, exist_ok=True)
        return {
            "project_id": proj.id,
            "path": str(target.relative_to(Path(proj.path).resolve())).replace("\\", "/"),
            "full_path": str(target),
        }
