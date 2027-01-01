"""Per-run file change manifest, unified diff builder, and one-click revert tracker.

Stores lightweight JSON manifests and byte-for-byte snapshot backups inside each
active project under `.kenny/runs/`:
  - `.kenny/runs/<timestamp>_<run_id>.json`   (manifest with separate `created`, `changed`, `deleted` lists + SHA-256 hashes + line counters)
  - `.kenny/runs/<timestamp>_<run_id>/<rel>`  (pre-run snapshot backups for `changed` and `deleted`)

Manifest schema keeps three strictly separate lists:
  - `created`: `[{"path": rel, "hash_after": sha256, "additions": int, "deletions": 0, "is_binary": bool}]`
  - `changed`: `[{"path": rel, "hash_before": sha256, "hash_after": sha256, "snapshot_path": "<run_key>/<rel>", "additions": int, "deletions": int, "is_binary": bool}]`
  - `deleted`: `[{"path": rel, "hash_before": sha256, "snapshot_path": "<run_key>/<rel>", "additions": 0, "deletions": int, "is_binary": bool}]`

Works completely independently of Git. Read-only agent runs leave zero files behind.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("kenny.run_tracker")

RUNS_REL_DIR = Path(".kenny") / "runs"
_MAX_GAP_LINES_STORED = 500
_MAX_DIFF_BYTES = 2 * 1024 * 1024  # 2 MB cap per file for text diffing


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_binary_bytes(data: bytes) -> bool:
    if not data:
        return False
    if b"\x00" in data[:8192]:
        return True
    try:
        data[:65536].decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _decode_text_lines(data: bytes) -> list[str]:
    if not data:
        return []
    text = data.decode("utf-8", errors="replace")
    return text.splitlines()


def _split_rel_folder_name(rel_path: str) -> tuple[str, str]:
    posix = str(rel_path or "").replace("\\", "/")
    if "/" in posix:
        folder, filename = posix.rsplit("/", 1)
        return folder, filename
    return "", posix


def _compute_line_stats(before_bytes: bytes | None, after_bytes: bytes | None) -> tuple[int, int, bool]:
    """Return `(additions, deletions, is_binary)` for a before/after byte pair."""
    b_data = before_bytes or b""
    a_data = after_bytes or b""
    if _is_binary_bytes(b_data) or _is_binary_bytes(a_data):
        return 0, 0, True
    before_lines = _decode_text_lines(b_data)
    after_lines = _decode_text_lines(a_data)
    if not before_lines:
        return len(after_lines), 0, False
    if not after_lines:
        return 0, len(before_lines), False
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    additions = 0
    deletions = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "insert":
            additions += j2 - j1
        elif tag == "delete":
            deletions += i2 - i1
        elif tag == "replace":
            deletions += i2 - i1
            additions += j2 - j1
    return additions, deletions, False


def _make_gap_block(
    before_lines: list[str],
    old_start_0: int,
    new_start_0: int,
    count: int,
) -> dict[str, Any]:
    lines: list[dict[str, Any]] = []
    truncated = count > _MAX_GAP_LINES_STORED
    emit_count = min(count, _MAX_GAP_LINES_STORED)
    for offset in range(emit_count):
        lines.append(
            {
                "type": "context",
                "old_no": old_start_0 + offset + 1,
                "new_no": new_start_0 + offset + 1,
                "text": before_lines[old_start_0 + offset],
            }
        )
    return {
        "type": "gap",
        "count": count,
        "truncated": truncated,
        "old_start": old_start_0 + 1,
        "new_start": new_start_0 + 1,
        "lines": lines,
    }


def build_file_diff(
    rel_path: str,
    status: str,
    before_bytes: bytes | None,
    after_bytes: bytes | None,
    *,
    context_lines: int = 3,
) -> dict[str, Any]:
    """Build structured unified diff hunks, collapsible unchanged gaps, and counters."""
    folder, filename = _split_rel_folder_name(rel_path)
    b_data = before_bytes if before_bytes is not None else b""
    a_data = after_bytes if after_bytes is not None else b""

    if (
        len(b_data) > _MAX_DIFF_BYTES
        or len(a_data) > _MAX_DIFF_BYTES
        or _is_binary_bytes(b_data)
        or _is_binary_bytes(a_data)
    ):
        is_bin = _is_binary_bytes(b_data) or _is_binary_bytes(a_data)
        note = (
            "Binary file — text diff unavailable."
            if is_bin
            else "File is too large for inline text diff."
        )
        return {
            "path": rel_path,
            "filename": filename,
            "folder": folder,
            "status": status,
            "additions": 0,
            "deletions": 0,
            "is_binary": is_bin,
            "note": note,
            "hunks": [],
            "blocks": [],
            "unified_diff": "",
        }

    before_lines = _decode_text_lines(b_data) if status != "created" else []
    after_lines = _decode_text_lines(a_data) if status != "deleted" else []

    hunks: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    additions = 0
    deletions = 0

    if status == "created":
        additions = len(after_lines)
        if after_lines:
            hunk_lines = [
                {"type": "add", "old_no": None, "new_no": idx + 1, "text": line}
                for idx, line in enumerate(after_lines)
            ]
            hunk = {
                "type": "hunk",
                "old_start": 0,
                "old_lines": 0,
                "new_start": 1,
                "new_lines": len(after_lines),
                "lines": hunk_lines,
            }
            hunks.append(hunk)
            blocks.append(hunk)
    elif status == "deleted":
        deletions = len(before_lines)
        if before_lines:
            hunk_lines = [
                {"type": "del", "old_no": idx + 1, "new_no": None, "text": line}
                for idx, line in enumerate(before_lines)
            ]
            hunk = {
                "type": "hunk",
                "old_start": 1,
                "old_lines": len(before_lines),
                "new_start": 0,
                "new_lines": 0,
                "lines": hunk_lines,
            }
            hunks.append(hunk)
            blocks.append(hunk)
    else:
        matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
        groups = list(matcher.get_grouped_opcodes(context_lines))
        prev_old_end = 0
        prev_new_end = 0

        for group in groups:
            g_old_start = group[0][1]
            g_old_end = group[-1][2]
            g_new_start = group[0][3]
            g_new_end = group[-1][4]

            if g_old_start > prev_old_end:
                gap_count = g_old_start - prev_old_end
                blocks.append(_make_gap_block(before_lines, prev_old_end, prev_new_end, gap_count))

            hunk_lines: list[dict[str, Any]] = []
            for tag, i1, i2, j1, j2 in group:
                if tag == "equal":
                    for offset in range(i2 - i1):
                        hunk_lines.append(
                            {
                                "type": "context",
                                "old_no": i1 + offset + 1,
                                "new_no": j1 + offset + 1,
                                "text": before_lines[i1 + offset],
                            }
                        )
                elif tag == "delete":
                    for idx in range(i1, i2):
                        deletions += 1
                        hunk_lines.append(
                            {
                                "type": "del",
                                "old_no": idx + 1,
                                "new_no": None,
                                "text": before_lines[idx],
                            }
                        )
                elif tag == "insert":
                    for idx in range(j1, j2):
                        additions += 1
                        hunk_lines.append(
                            {
                                "type": "add",
                                "old_no": None,
                                "new_no": idx + 1,
                                "text": after_lines[idx],
                            }
                        )
                elif tag == "replace":
                    for idx in range(i1, i2):
                        deletions += 1
                        hunk_lines.append(
                            {
                                "type": "del",
                                "old_no": idx + 1,
                                "new_no": None,
                                "text": before_lines[idx],
                            }
                        )
                    for idx in range(j1, j2):
                        additions += 1
                        hunk_lines.append(
                            {
                                "type": "add",
                                "old_no": None,
                                "new_no": idx + 1,
                                "text": after_lines[idx],
                            }
                        )

            hunk = {
                "type": "hunk",
                "old_start": g_old_start + 1,
                "old_lines": g_old_end - g_old_start,
                "new_start": g_new_start + 1,
                "new_lines": g_new_end - g_new_start,
                "lines": hunk_lines,
            }
            hunks.append(hunk)
            blocks.append(hunk)
            prev_old_end = g_old_end
            prev_new_end = g_new_end

        if prev_old_end < len(before_lines):
            blocks.append(
                _make_gap_block(
                    before_lines,
                    prev_old_end,
                    prev_new_end,
                    len(before_lines) - prev_old_end,
                )
            )

    from_name = "/dev/null" if status == "created" else f"a/{rel_path}"
    to_name = "/dev/null" if status == "deleted" else f"b/{rel_path}"
    unified_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_name,
            tofile=to_name,
            n=context_lines,
            lineterm="",
        )
    )
    unified_diff = "\n".join(unified_lines)

    return {
        "path": rel_path,
        "filename": filename,
        "folder": folder,
        "status": status,
        "additions": additions,
        "deletions": deletions,
        "is_binary": False,
        "note": None,
        "hunks": hunks,
        "blocks": blocks,
        "unified_diff": unified_diff,
    }


def _make_run_key(run_id: str, now: datetime | None = None) -> str:
    ts = (now or _now_utc()).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{run_id}"


def _runs_dir_for(workspace_dir: Path) -> Path:
    return workspace_dir.resolve() / RUNS_REL_DIR


def _is_inside_runs_dir(workspace_root: Path, resolved_target: Path) -> bool:
    runs_dir = (workspace_root / RUNS_REL_DIR).resolve()
    try:
        resolved_target.relative_to(runs_dir)
        return True
    except ValueError:
        return False


def _safe_resolve_rel(workspace_root: Path, rel_path: str) -> Path:
    """Resolve a manifest relative path strictly inside `workspace_root`."""
    cleaned = str(rel_path or "").strip()
    if not cleaned or cleaned in (".", "./", ".\\", "/", "\\"):
        raise PermissionError(f"Invalid relative path in run manifest: {rel_path!r}")
    rel = Path(cleaned)
    if rel.is_absolute():
        raise PermissionError(f"Absolute path rejected in run manifest: {rel_path!r}")
    resolved = (workspace_root / rel).resolve()
    try:
        resolved.relative_to(workspace_root)
    except ValueError as exc:
        raise PermissionError(f"Manifest path escapes project root: {rel_path!r}") from exc
    if _is_inside_runs_dir(workspace_root, resolved):
        raise PermissionError(f"Manifest path targets internal .kenny/runs storage: {rel_path!r}")
    return resolved


def _safe_resolve_snapshot(runs_dir: Path, snap_dir: Path, entry: dict[str, Any], rel: str) -> Path:
    """Resolve a snapshot path strictly inside `.kenny/runs/`."""
    runs_resolved = runs_dir.resolve()
    snap_resolved = snap_dir.resolve()
    raw_snap = str(entry.get("snapshot_path") or "").strip()
    if raw_snap:
        snap_rel = Path(raw_snap)
        if snap_rel.is_absolute():
            raise PermissionError(f"Absolute snapshot path rejected: {raw_snap!r}")
        candidate = (runs_resolved / snap_rel).resolve()
        try:
            candidate.relative_to(runs_resolved)
        except ValueError as exc:
            raise PermissionError(f"Snapshot path escapes .kenny/runs/: {raw_snap!r}") from exc
        return candidate
    candidate = (snap_resolved / rel).resolve()
    try:
        candidate.relative_to(snap_resolved)
    except ValueError as exc:
        raise PermissionError(f"Snapshot path escapes backup folder: {rel!r}") from exc
    return candidate


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{path}.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _prune_empty_dirs(start_dir: Path, stop_dir: Path) -> None:
    """Remove empty parent directories strictly inside `stop_dir`."""
    cur = start_dir.resolve()
    stop = stop_dir.resolve()
    while cur != stop:
        try:
            cur.relative_to(stop)
        except ValueError:
            break
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def _entry_path(entry: Any) -> str:
    if isinstance(entry, dict):
        return str(entry.get("path") or "").strip()
    return str(entry or "").strip()


def _normalize_entries(raw_list: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(raw_list, list):
        return result
    for item in raw_list:
        if isinstance(item, dict) and item.get("path"):
            result.append(dict(item))
        elif isinstance(item, str) and item.strip():
            result.append({"path": item.strip()})
    return result


def _sum_line_counts(created: list[dict[str, Any]], changed: list[dict[str, Any]], deleted: list[dict[str, Any]]) -> tuple[int, int]:
    adds = 0
    dels = 0
    for item in (*created, *changed, *deleted):
        adds += int(item.get("additions") or 0)
        dels += int(item.get("deletions") or 0)
    return adds, dels


def _summarize_manifest(manifest: dict[str, Any], manifest_path: Path, runs_dir: Path) -> dict[str, Any]:
    created = _normalize_entries(manifest.get("created"))
    raw_changed = manifest.get("changed") if "changed" in manifest else manifest.get("modified")
    changed = _normalize_entries(raw_changed)
    deleted = _normalize_entries(manifest.get("deleted"))
    snap_name = str(manifest.get("snapshots_dir") or "")
    snap_dir = (runs_dir / snap_name).resolve() if snap_name else None
    has_snapshots = bool(snap_dir and snap_dir.is_dir())
    total_changes = len(created) + len(changed) + len(deleted)
    additions, deletions = _sum_line_counts(created, changed, deleted)
    if additions == 0 and deletions == 0:
        additions = int(manifest.get("additions") or 0)
        deletions = int(manifest.get("deletions") or 0)
    status = str(manifest.get("status") or "active")
    return {
        "run_id": str(manifest.get("run_id") or ""),
        "run_key": str(manifest.get("run_key") or manifest_path.stem),
        "created_at": str(manifest.get("created_at") or ""),
        "reverted_at": manifest.get("reverted_at"),
        "session_id": manifest.get("session_id"),
        "label": str(manifest.get("label") or ""),
        "status": status,
        "reverted": status == "reverted",
        "created": created,
        "changed": changed,
        "deleted": deleted,
        "files_count": total_changes,
        "total_changes": total_changes,
        "additions": additions,
        "deletions": deletions,
        "snapshots_dir": snap_name,
        "has_snapshots": has_snapshots,
        "manifest_path": str(manifest_path),
    }


def make_message_run_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Build the compact run summary payload persisted directly onto an assistant ChatMessage."""
    created = summary.get("created") or []
    changed = summary.get("changed") or []
    deleted = summary.get("deleted") or []
    files_count = int(summary.get("files_count") or (len(created) + len(changed) + len(deleted)))
    return {
        "run_id": str(summary.get("run_id") or ""),
        "run_key": str(summary.get("run_key") or ""),
        "files_count": files_count,
        "created_count": len(created),
        "changed_count": len(changed),
        "deleted_count": len(deleted),
        "additions": int(summary.get("additions") or 0),
        "deletions": int(summary.get("deletions") or 0),
        "reverted": bool(summary.get("reverted") or summary.get("status") == "reverted"),
    }


@dataclass(frozen=True)
class PendingFileChange:
    """Tracks a pre-mutation snapshot and SHA-256 captured before an agent file mutation."""

    rel_path: str
    tool_name: str
    existed_before: bool
    hash_before: str | None
    snapshot_path: Path | None
    snapshot_rel_path: str | None
    snapshot_created_now: bool


class RunSession:
    """Collects file changes, SHA-256 hashes, line stats, and pre-run snapshots for one Agent Mode run."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        session_id: str | None = None,
        label: str = "",
        run_id: str | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.runs_dir = _runs_dir_for(self.workspace_dir)
        now = _now_utc()
        self.run_id = (run_id or uuid.uuid4().hex[:8]).strip()
        self.run_key = _make_run_key(self.run_id, now)
        self.created_at = now.isoformat()
        self.session_id = session_id
        self.label = label.strip()[:160]
        self.manifest_path = self.runs_dir / f"{self.run_key}.json"
        self.snapshots_dir = self.runs_dir / self.run_key

        # Three strictly separate maps keyed by POSIX relative path -> structured entry dict
        self._created: dict[str, dict[str, Any]] = {}
        self._changed: dict[str, dict[str, Any]] = {}
        self._deleted: dict[str, dict[str, Any]] = {}
        self._baseline_by_path: dict[str, tuple[str, str]] = {}  # rel -> (hash_before, snapshot_rel_path)
        self._events: list[dict[str, str]] = []
        self._finalized = False

    @property
    def has_changes(self) -> bool:
        return bool(self._created or self._changed or self._deleted)

    def tracks_path(self, target_path: Path) -> bool:
        """Return True when `target_path` lies inside the project root and outside `.kenny/runs/`."""
        resolved = target_path.resolve()
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError:
            return False
        if _is_inside_runs_dir(self.workspace_dir, resolved):
            return False
        return True

    def _rel_posix(self, target_path: Path) -> str:
        return target_path.resolve().relative_to(self.workspace_dir).as_posix()

    def _read_baseline_bytes(self, rel: str) -> bytes:
        base = self._baseline_by_path.get(rel)
        if base is None:
            return b""
        snap_file = (self.runs_dir / base[1]).resolve()
        return snap_file.read_bytes() if snap_file.is_file() else b""

    def prepare_change(self, target_path: Path, tool_name: str) -> PendingFileChange | None:
        """Snapshot and hash an existing file before modifying or deleting it."""
        if not self.tracks_path(target_path):
            return None
        resolved = target_path.resolve()
        rel = self._rel_posix(resolved)
        existed_before = resolved.is_file()
        hash_before: str | None = None
        snapshot_path: Path | None = None
        snapshot_rel_path: str | None = None
        snapshot_created_now = False

        if existed_before and rel not in self._created:
            existing_baseline = self._baseline_by_path.get(rel)
            if existing_baseline is not None:
                hash_before, snapshot_rel_path = existing_baseline
                snapshot_path = (self.runs_dir / snapshot_rel_path).resolve()
            else:
                raw_bytes = resolved.read_bytes()
                hash_before = _sha256_bytes(raw_bytes)
                candidate_snap = (self.snapshots_dir / rel).resolve()
                try:
                    candidate_snap.relative_to(self.snapshots_dir.resolve())
                except ValueError as exc:
                    raise PermissionError(f"Snapshot path escapes run snapshot directory: {rel!r}") from exc
                candidate_snap.parent.mkdir(parents=True, exist_ok=True)
                candidate_snap.write_bytes(raw_bytes)
                snapshot_path = candidate_snap
                snapshot_rel_path = f"{self.run_key}/{rel}"
                snapshot_created_now = True

        return PendingFileChange(
            rel_path=rel,
            tool_name=tool_name,
            existed_before=existed_before,
            hash_before=hash_before,
            snapshot_path=snapshot_path,
            snapshot_rel_path=snapshot_rel_path,
            snapshot_created_now=snapshot_created_now,
        )

    def abort_change(self, pending: PendingFileChange | None) -> None:
        """Remove a speculative snapshot if the file mutation failed before writing."""
        if pending is None or not pending.snapshot_created_now or pending.snapshot_path is None:
            return
        pending.snapshot_path.unlink(missing_ok=True)
        if self.snapshots_dir.is_dir():
            _prune_empty_dirs(pending.snapshot_path.parent, self.snapshots_dir)
            if not any(self.snapshots_dir.iterdir()):
                self.snapshots_dir.rmdir()

    def commit_change(self, pending: PendingFileChange | None, action: str | None = None) -> None:
        """Record a succeeded file change with SHA-256 hashes and line counts."""
        if pending is None:
            return
        rel = pending.rel_path
        resolved_action = action or ("modify" if pending.existed_before else "create")
        target = (self.workspace_dir / rel).resolve()

        if resolved_action == "delete":
            if rel in self._created:
                # Created and deleted within the same run -> net no-op
                self._created.pop(rel, None)
            else:
                self._changed.pop(rel, None)
                if pending.hash_before and pending.snapshot_rel_path:
                    self._baseline_by_path.setdefault(rel, (pending.hash_before, pending.snapshot_rel_path))
                base_hash, base_snap = self._baseline_by_path.get(
                    rel,
                    (pending.hash_before or "", pending.snapshot_rel_path or ""),
                )
                before_bytes = self._read_baseline_bytes(rel)
                adds, dels, is_bin = _compute_line_stats(before_bytes, b"")
                self._deleted[rel] = {
                    "path": rel,
                    "hash_before": base_hash,
                    "snapshot_path": base_snap,
                    "additions": adds,
                    "deletions": dels,
                    "is_binary": is_bin,
                }
        elif resolved_action in ("create", "modify"):
            after_bytes = target.read_bytes() if target.is_file() else b""
            hash_after = _sha256_bytes(after_bytes) if target.is_file() else ""
            if rel in self._created:
                # Created earlier in this same run -> keep under created with updated hash_after & line count
                adds, dels, is_bin = _compute_line_stats(b"", after_bytes)
                self._created[rel] = {
                    "path": rel,
                    "hash_after": hash_after,
                    "additions": adds,
                    "deletions": dels,
                    "is_binary": is_bin,
                }
            elif rel in self._deleted:
                # Deleted earlier in this same run, now recreated -> move to changed with original snapshot
                prev_del = self._deleted.pop(rel)
                before_bytes = self._read_baseline_bytes(rel)
                adds, dels, is_bin = _compute_line_stats(before_bytes, after_bytes)
                self._changed[rel] = {
                    "path": rel,
                    "hash_before": prev_del["hash_before"],
                    "hash_after": hash_after,
                    "snapshot_path": prev_del["snapshot_path"],
                    "additions": adds,
                    "deletions": dels,
                    "is_binary": is_bin,
                }
            elif pending.existed_before:
                if pending.hash_before and pending.snapshot_rel_path:
                    self._baseline_by_path.setdefault(rel, (pending.hash_before, pending.snapshot_rel_path))
                base_hash, base_snap = self._baseline_by_path.get(
                    rel,
                    (pending.hash_before or "", pending.snapshot_rel_path or ""),
                )
                before_bytes = self._read_baseline_bytes(rel)
                adds, dels, is_bin = _compute_line_stats(before_bytes, after_bytes)
                self._changed[rel] = {
                    "path": rel,
                    "hash_before": base_hash,
                    "hash_after": hash_after,
                    "snapshot_path": base_snap,
                    "additions": adds,
                    "deletions": dels,
                    "is_binary": is_bin,
                }
            else:
                adds, dels, is_bin = _compute_line_stats(b"", after_bytes)
                self._created[rel] = {
                    "path": rel,
                    "hash_after": hash_after,
                    "additions": adds,
                    "deletions": dels,
                    "is_binary": is_bin,
                }
        else:
            raise ValueError(f"Unsupported run change action: {resolved_action!r}")

        self._events.append(
            {
                "action": resolved_action,
                "path": rel,
                "tool": pending.tool_name,
                "timestamp": _now_iso(),
            }
        )
        self._persist()

    def to_manifest(self, status: str = "active") -> dict[str, Any]:
        created_list = [self._created[k] for k in sorted(self._created)]
        changed_list = [self._changed[k] for k in sorted(self._changed)]
        deleted_list = [self._deleted[k] for k in sorted(self._deleted)]
        additions, deletions = _sum_line_counts(created_list, changed_list, deleted_list)
        return {
            "run_id": self.run_id,
            "run_key": self.run_key,
            "created_at": self.created_at,
            "reverted_at": None,
            "session_id": self.session_id,
            "label": self.label,
            "status": status,
            "snapshots_dir": self.run_key,
            "files_count": len(created_list) + len(changed_list) + len(deleted_list),
            "additions": additions,
            "deletions": deletions,
            "created": created_list,
            "changed": changed_list,
            "deleted": deleted_list,
            "events": list(self._events),
        }

    def _persist(self) -> None:
        if self.has_changes:
            _atomic_write_json(self.manifest_path, self.to_manifest(status="active"))
        else:
            self.manifest_path.unlink(missing_ok=True)
            if self.snapshots_dir.is_dir() and not any(self.snapshots_dir.iterdir()):
                self.snapshots_dir.rmdir()

    def finalize(self) -> dict[str, Any] | None:
        """Finalize this run; returns summary dict if any files changed, else None."""
        if self._finalized:
            return self.summary() if self.has_changes else None
        self._finalized = True
        self._persist()
        if not self.has_changes:
            if self.snapshots_dir.is_dir():
                shutil.rmtree(self.snapshots_dir, ignore_errors=True)
            return None
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return _summarize_manifest(self.to_manifest(status="active"), self.manifest_path, self.runs_dir)


def start_run(
    workspace_dir: Path,
    *,
    session_id: str | None = None,
    label: str = "",
    run_id: str | None = None,
) -> RunSession:
    """Create a new per-run tracker session bound to `workspace_dir`."""
    return RunSession(workspace_dir, session_id=session_id, label=label, run_id=run_id)


def _find_manifest_path(runs_dir: Path, run_key: str) -> Path | None:
    cleaned = str(run_key or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return None
    runs_resolved = runs_dir.resolve()
    direct = (runs_resolved / (cleaned if cleaned.endswith(".json") else f"{cleaned}.json")).resolve()
    if direct.parent == runs_resolved and direct.is_file():
        return direct
    for candidate in runs_resolved.glob("*.json"):
        if candidate.stem.endswith(f"_{cleaned}"):
            return candidate
    return None


def find_run_manifest(workspace_dir: Path, run_id_or_key: str) -> dict[str, Any] | None:
    """Load and summarize a manifest matching `run_id_or_key` inside `workspace_dir`, if present."""
    runs_dir = _runs_dir_for(workspace_dir)
    if not runs_dir.is_dir():
        return None
    manifest_path = _find_manifest_path(runs_dir, run_id_or_key)
    if manifest_path is None:
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return _summarize_manifest(raw, manifest_path, runs_dir)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("[RunTracker] Failed reading manifest %s: %s", manifest_path.name, exc)
        return None


def list_runs(workspace_dir: Path) -> list[dict[str, Any]]:
    """List recorded runs under `<workspace_dir>/.kenny/runs/`, newest first."""
    runs_dir = _runs_dir_for(workspace_dir)
    if not runs_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in runs_dir.glob("*.json"):
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            entries.append(_summarize_manifest(raw, path, runs_dir))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("[RunTracker] Skipping unreadable manifest %s: %s", path.name, exc)
            continue
    entries.sort(key=lambda item: (item.get("created_at", ""), item.get("run_key", "")), reverse=True)
    return entries


def get_latest_active_run(workspace_dir: Path) -> dict[str, Any] | None:
    """Return the most recent non-reverted run with changes, or None."""
    for entry in list_runs(workspace_dir):
        if entry.get("status") == "active" and int(entry.get("total_changes") or 0) > 0:
            return entry
    return None


def get_run_diff(workspace_dir: Path, run_id_or_key: str, *, context_lines: int = 3) -> dict[str, Any]:
    """Return full per-file list + unified diff hunks + collapsible context gaps for a run."""
    root = workspace_dir.resolve()
    runs_dir = _runs_dir_for(root)
    if not runs_dir.is_dir():
        return {"ok": False, "error": "No run history found for this project."}

    manifest_path = _find_manifest_path(runs_dir, run_id_or_key)
    if manifest_path is None:
        return {"ok": False, "error": f"Run not found: {run_id_or_key}"}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"Failed to read run manifest {manifest_path.name}: {exc}"}

    if not isinstance(manifest, dict):
        return {"ok": False, "error": f"Invalid run manifest format: {manifest_path.name}"}

    snap_name = str(manifest.get("snapshots_dir") or manifest_path.stem)
    snap_dir = (runs_dir / snap_name).resolve()
    try:
        snap_dir.relative_to(runs_dir.resolve())
    except ValueError:
        return {"ok": False, "error": "Invalid snapshots directory in run manifest."}

    status = str(manifest.get("status") or "active")
    is_reverted = status == "reverted"
    created_entries = _normalize_entries(manifest.get("created"))
    raw_changed = manifest.get("changed") if "changed" in manifest else manifest.get("modified")
    changed_entries = _normalize_entries(raw_changed)
    deleted_entries = _normalize_entries(manifest.get("deleted"))

    files: list[dict[str, Any]] = []
    total_additions = 0
    total_deletions = 0

    for group_status, group_entries in (
        ("created", created_entries),
        ("changed", changed_entries),
        ("deleted", deleted_entries),
    ):
        for entry in group_entries:
            rel = _entry_path(entry)
            folder, filename = _split_rel_folder_name(rel)
            if is_reverted and not snap_dir.is_dir():
                adds = int(entry.get("additions") or 0)
                dels = int(entry.get("deletions") or 0)
                is_bin = bool(entry.get("is_binary", False))
                total_additions += adds
                total_deletions += dels
                files.append(
                    {
                        "path": rel,
                        "filename": filename,
                        "folder": folder,
                        "status": group_status,
                        "additions": adds,
                        "deletions": dels,
                        "is_binary": is_bin,
                        "hash_before": entry.get("hash_before"),
                        "hash_after": entry.get("hash_after"),
                        "note": "This run has been reverted and backup snapshots were cleaned up.",
                        "hunks": [],
                        "blocks": [],
                        "unified_diff": "",
                    }
                )
                continue

            before_bytes: bytes | None = None
            after_bytes: bytes | None = None
            missing_note: str | None = None

            try:
                target = _safe_resolve_rel(root, rel)
            except PermissionError as exc:
                files.append(
                    {
                        "path": rel,
                        "filename": filename,
                        "folder": folder,
                        "status": group_status,
                        "additions": int(entry.get("additions") or 0),
                        "deletions": int(entry.get("deletions") or 0),
                        "is_binary": bool(entry.get("is_binary", False)),
                        "hash_before": entry.get("hash_before"),
                        "hash_after": entry.get("hash_after"),
                        "note": str(exc),
                        "hunks": [],
                        "blocks": [],
                        "unified_diff": "",
                    }
                )
                continue

            if group_status in ("changed", "deleted"):
                try:
                    snap_file = _safe_resolve_snapshot(runs_dir, snap_dir, entry, rel)
                    if snap_file.is_file():
                        before_bytes = snap_file.read_bytes()
                    else:
                        missing_note = "Original backup snapshot is missing."
                except PermissionError as exc:
                    missing_note = str(exc)

            if group_status in ("created", "changed"):
                if target.is_file():
                    after_bytes = target.read_bytes()
                elif not missing_note:
                    missing_note = "File is no longer present in the workspace."

            if missing_note and before_bytes is None and after_bytes is None:
                adds = int(entry.get("additions") or 0)
                dels = int(entry.get("deletions") or 0)
                total_additions += adds
                total_deletions += dels
                files.append(
                    {
                        "path": rel,
                        "filename": filename,
                        "folder": folder,
                        "status": group_status,
                        "additions": adds,
                        "deletions": dels,
                        "is_binary": bool(entry.get("is_binary", False)),
                        "hash_before": entry.get("hash_before"),
                        "hash_after": entry.get("hash_after"),
                        "note": missing_note,
                        "hunks": [],
                        "blocks": [],
                        "unified_diff": "",
                    }
                )
                continue

            diff_item = build_file_diff(
                rel,
                group_status,
                before_bytes,
                after_bytes,
                context_lines=context_lines,
            )
            diff_item["hash_before"] = entry.get("hash_before")
            diff_item["hash_after"] = entry.get("hash_after")
            if missing_note and not diff_item.get("note"):
                diff_item["note"] = missing_note
            total_additions += int(diff_item.get("additions") or 0)
            total_deletions += int(diff_item.get("deletions") or 0)
            files.append(diff_item)

    return {
        "ok": True,
        "run_id": str(manifest.get("run_id") or ""),
        "run_key": str(manifest.get("run_key") or manifest_path.stem),
        "created_at": str(manifest.get("created_at") or ""),
        "reverted_at": manifest.get("reverted_at"),
        "label": str(manifest.get("label") or ""),
        "status": status,
        "reverted": is_reverted,
        "files_count": len(files),
        "created_count": len(created_entries),
        "changed_count": len(changed_entries),
        "deleted_count": len(deleted_entries),
        "additions": total_additions,
        "deletions": total_deletions,
        "files": files,
    }


def revert_run(workspace_dir: Path, run_key: str) -> dict[str, Any]:
    """Revert a specific agent run manifest inside `workspace_dir`."""
    root = workspace_dir.resolve()
    runs_dir = _runs_dir_for(root)
    if not runs_dir.is_dir():
        return {"ok": False, "error": "No run history found for this project."}

    manifest_path = _find_manifest_path(runs_dir, run_key)
    if manifest_path is None:
        return {"ok": False, "error": f"Run not found: {run_key}"}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"Failed to read run manifest {manifest_path.name}: {exc}"}

    if not isinstance(manifest, dict):
        return {"ok": False, "error": f"Invalid run manifest format: {manifest_path.name}"}

    if manifest.get("status") == "reverted":
        return {"ok": False, "error": f"Run '{manifest.get('run_key') or run_key}' has already been reverted."}

    snap_name = str(manifest.get("snapshots_dir") or manifest_path.stem)
    snap_dir = (runs_dir / snap_name).resolve()
    try:
        snap_dir.relative_to(runs_dir.resolve())
    except ValueError:
        return {"ok": False, "error": "Invalid snapshots directory in run manifest."}

    created_entries = _normalize_entries(manifest.get("created"))
    raw_changed = manifest.get("changed") if "changed" in manifest else manifest.get("modified")
    changed_entries = _normalize_entries(raw_changed)
    deleted_entries = _normalize_entries(manifest.get("deleted"))

    deleted_created: list[str] = []
    restored_changed: list[str] = []
    restored_deleted: list[str] = []
    skipped_missing: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    for entry in created_entries:
        rel = _entry_path(entry)
        try:
            target = _safe_resolve_rel(root, rel)
        except PermissionError as exc:
            errors.append(str(exc))
            continue
        if not target.exists():
            skipped_missing.append(rel)
            continue
        if target.is_dir():
            warnings.append(f"Skipped created path '{rel}' because it is now a directory.")
            continue
        try:
            target.unlink()
            deleted_created.append(rel)
        except OSError as exc:
            errors.append(f"Failed to delete created file '{rel}': {exc}")

    def _restore_from_snapshot(entry: dict[str, Any], dest_list: list[str], kind: str) -> None:
        rel = _entry_path(entry)
        try:
            target = _safe_resolve_rel(root, rel)
            snap_file = _safe_resolve_snapshot(runs_dir, snap_dir, entry, rel)
        except PermissionError as exc:
            errors.append(str(exc))
            return
        if not snap_file.is_file():
            warnings.append(f"Missing snapshot backup for {kind} file '{rel}'.")
            return
        if target.exists() and target.is_dir():
            errors.append(f"Cannot restore {kind} file '{rel}' because a directory exists at that path.")
            return
        try:
            snap_bytes = snap_file.read_bytes()
            expected_before = str(entry.get("hash_before") or "").strip().lower()
            if expected_before:
                actual_snap_hash = _sha256_bytes(snap_bytes)
                if actual_snap_hash != expected_before:
                    errors.append(
                        f"Snapshot integrity mismatch for {kind} file '{rel}' "
                        f"(expected {expected_before[:16]}…, got {actual_snap_hash[:16]}…)."
                    )
                    return
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(snap_bytes)
            dest_list.append(rel)
        except OSError as exc:
            errors.append(f"Failed to restore {kind} file '{rel}': {exc}")

    for entry in changed_entries:
        _restore_from_snapshot(entry, restored_changed, "changed")

    for entry in deleted_entries:
        _restore_from_snapshot(entry, restored_deleted, "deleted")

    reverted_at = _now_iso()
    manifest["status"] = "reverted" if not errors else "revert_partial"
    manifest["reverted_at"] = reverted_at
    _atomic_write_json(manifest_path, manifest)

    # Clean up snapshot backups only after everything restored cleanly with no errors or missing snapshots
    if not errors and not warnings and snap_dir.is_dir():
        shutil.rmtree(snap_dir, ignore_errors=True)

    return {
        "ok": not errors,
        "run_id": str(manifest.get("run_id") or ""),
        "run_key": str(manifest.get("run_key") or manifest_path.stem),
        "status": manifest["status"],
        "reverted": manifest["status"] == "reverted",
        "reverted_at": reverted_at,
        "deleted_created": deleted_created,
        "restored_changed": restored_changed,
        "restored_deleted": restored_deleted,
        "skipped_missing": skipped_missing,
        "warnings": warnings,
        "errors": errors,
        "next_active_run": get_latest_active_run(root),
    }


def revert_last_run(workspace_dir: Path) -> dict[str, Any]:
    """Revert the most recent active agent run in `workspace_dir`."""
    latest = get_latest_active_run(workspace_dir)
    if latest is None:
        return {
            "ok": False,
            "error": "No reversible agent run found in this project.",
            "next_active_run": None,
        }
    return revert_run(workspace_dir, str(latest["run_key"]))
