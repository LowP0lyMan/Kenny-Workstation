"""Cross-platform attachment handling: code/text files, images (vision + RapidOCR fallback), and archives (.zip/.rar/.7z)."""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import os
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

from .config import DATA_DIR, ensure_dirs
from .debug import record_debug
from .models import AttachmentRef

logger = logging.getLogger("kenny.attachments")

UPLOADS_DIR = DATA_DIR / "uploads"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024           # 25 MB per uploaded file
MAX_ARCHIVE_EXTRACTED_BYTES = 50 * 1024 * 1024  # 50 MB total extracted per archive
MAX_ARCHIVE_FILES = 300                       # Max files extracted per archive
MAX_TEXT_FILE_CHARS = 30_000                  # Cap for single attached text/code file
MAX_ARCHIVE_TOTAL_CHARS = 40_000              # Total text chars injected from an archive
MAX_ARCHIVE_PER_FILE_CHARS = 8_000            # Per-file cap inside an archive

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
ARCHIVE_EXTS: frozenset[str] = frozenset({".zip", ".rar", ".7z"})
BINARY_SKIP_EXTS: frozenset[str] = frozenset(
    {
        ".exe", ".dll", ".so", ".dylib", ".bin", ".obj", ".o", ".a", ".lib", ".pyc", ".pyo",
        ".pyd", ".class", ".jar", ".war", ".wasm", ".pdf", ".doc", ".docx", ".xls", ".xlsx",
        ".ppt", ".pptx", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff",
        ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".mkv", ".avi", ".mov", ".webm",
        ".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".gguf", ".safetensors",
        ".pt", ".pth", ".onnx", ".ttf", ".otf", ".woff", ".woff2", ".sqlite", ".db",
    }
)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", ".idea", ".vscode", "dist", "build"}
)

EXT_TO_LANG: dict[str, str] = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx", ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "scss", ".json": "json", ".md": "markdown", ".txt": "text",
    ".yaml": "yaml", ".yml": "yaml", ".xml": "xml", ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".gd": "gdscript", ".java": "java", ".kt": "kotlin", ".go": "go", ".rs": "rust",
    ".rb": "ruby", ".php": "php", ".sh": "bash", ".bash": "bash", ".bat": "bat",
    ".cmd": "bat", ".ps1": "powershell", ".log": "log", ".csv": "csv", ".sql": "sql",
    ".toml": "toml", ".ini": "ini", ".cfg": "ini", ".vue": "vue", ".svelte": "svelte",
}

# Lazy CPU-only RapidOCR singleton (never allocates GPU VRAM)
_RAPIDOCR_ENGINE: Any = None
_RAPIDOCR_INIT_FAILED: str | None = None


def _safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    cleaned = "".join(c if (c.isalnum() or c in (".", "-", "_", " ")) else "_" for c in base).strip()
    return cleaned or "attachment"


def _safe_segment(seg: str) -> str:
    cleaned = "".join(c for c in seg if c.isalnum() or c in ("-", "_"))
    return cleaned or "default"


def classify_attachment(filename: str, mime_type: str = "") -> str:
    ext = Path(filename).suffix.lower()
    if ext in ARCHIVE_EXTS:
        return "archive"
    if ext in IMAGE_EXTS or (mime_type or "").lower().startswith("image/"):
        return "image"
    return "text"


def _is_safe_member_path(dest_dir: Path, raw_member_name: str) -> Path | None:
    """Resolve archive member path and reject Zip Slip / absolute / traversal paths."""
    normalized = raw_member_name.replace("\\", "/").lstrip("/")
    if not normalized or normalized.endswith("/"):
        return None
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    # Reject Windows drive letters like C:foo
    if ":" in parts[0]:
        return None
    dest_resolved = dest_dir.resolve()
    target = (dest_resolved / Path(*parts)).resolve()
    try:
        target.relative_to(dest_resolved)
    except ValueError:
        return None
    return target


def build_directory_tree(root: Path, *, max_entries: int = 120) -> tuple[str, int]:
    """Generate a concise indented directory tree preserving folder hierarchy."""
    lines: list[str] = [f"{root.name}/"]
    count = 0
    truncated = False

    def _walk(cur: Path, prefix: str) -> None:
        nonlocal count, truncated
        try:
            items = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        visible = [p for p in items if p.name not in SKIP_DIR_NAMES]
        for idx, item in enumerate(visible):
            if count >= max_entries:
                truncated = True
                return
            is_last = idx == len(visible) - 1
            connector = "└── " if is_last else "├── "
            if item.is_dir():
                lines.append(f"{prefix}{connector}{item.name}/")
                count += 1
                next_prefix = prefix + ("    " if is_last else "│   ")
                _walk(item, next_prefix)
            else:
                size = item.stat().st_size if item.exists() else 0
                lines.append(f"{prefix}{connector}{item.name} ({size:,} B)")
                count += 1

    _walk(root, "")
    if truncated:
        lines.append(f"... (tree truncated at {max_entries} entries)")
    return "\n".join(lines), count


def _collect_archive_text_excerpts(root: Path) -> tuple[str, int]:
    """Read concise UTF-8 excerpts from text/code files inside an extracted archive."""
    chunks: list[str] = []
    total_chars = 0
    files_included = 0
    root_res = root.resolve()

    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_res):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            ext = p.suffix.lower()
            if ext in BINARY_SKIP_EXTS:
                continue
            candidates.append(p)

    for p in candidates:
        if total_chars >= MAX_ARCHIVE_TOTAL_CHARS:
            chunks.append(
                f"\n... (additional archive files omitted from inline prompt; use read_workspace_file / list_workspace_files on '{root_res}' to inspect more)"
            )
            break
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        # Skip binary files containing null bytes
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = str(p.relative_to(root_res)).replace("\\", "/")
        lang = EXT_TO_LANG.get(p.suffix.lower(), "")
        was_trunc = False
        remaining = MAX_ARCHIVE_TOTAL_CHARS - total_chars
        cap = min(MAX_ARCHIVE_PER_FILE_CHARS, remaining)
        if len(text) > cap:
            text = text[:cap]
            was_trunc = True
        header = f"File: {rel}" + (" (truncated)" if was_trunc else "")
        block = f"{header}\n```{lang}\n{text}\n```"
        chunks.append(block)
        total_chars += len(text)
        files_included += 1

    return "\n\n".join(chunks), files_included


def extract_archive_safely(archive_path: Path, dest_dir: Path) -> dict[str, Any]:
    """Safely extract .zip, .7z, or .rar into dest_dir with Zip Slip & archive-bomb guards."""
    ext = archive_path.suffix.lower()
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_files = 0
    extracted_bytes = 0
    warning: str | None = None

    if ext == ".zip":
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    target = _is_safe_member_path(dest_dir, info.filename)
                    if target is None:
                        logger.warning("[Attach] Blocked unsafe zip member path: %r", info.filename)
                        continue
                    if extracted_files >= MAX_ARCHIVE_FILES:
                        warning = f"Archive extraction capped at {MAX_ARCHIVE_FILES} files."
                        break
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        while True:
                            buf = src.read(65536)
                            if not buf:
                                break
                            extracted_bytes += len(buf)
                            if extracted_bytes > MAX_ARCHIVE_EXTRACTED_BYTES:
                                dst.close()
                                target.unlink(missing_ok=True)
                                warning = f"Archive extraction stopped at {MAX_ARCHIVE_EXTRACTED_BYTES // (1024 * 1024)} MB safety limit."
                                break
                            dst.write(buf)
                    if warning:
                        break
                    extracted_files += 1
        except zipfile.BadZipFile as exc:
            return {"ok": False, "error": f"Invalid or corrupted .zip archive: {exc}"}

    elif ext == ".7z":
        try:
            import py7zr  # type: ignore
        except ImportError:
            return {"ok": False, "error": "py7zr is not installed on the server; cannot extract .7z archives."}
        try:
            with py7zr.SevenZipFile(archive_path, mode="r") as sz:
                infos = sz.list()
                safe_names: list[str] = []
                est_bytes = 0
                for info in infos:
                    if info.is_directory:
                        continue
                    target = _is_safe_member_path(dest_dir, info.filename)
                    if target is None:
                        logger.warning("[Attach] Blocked unsafe 7z member path: %r", info.filename)
                        continue
                    if len(safe_names) >= MAX_ARCHIVE_FILES:
                        warning = f"Archive extraction capped at {MAX_ARCHIVE_FILES} files."
                        break
                    est_bytes += int(getattr(info, "uncompressed", 0) or 0)
                    if est_bytes > MAX_ARCHIVE_EXTRACTED_BYTES:
                        warning = f"Archive extraction stopped at {MAX_ARCHIVE_EXTRACTED_BYTES // (1024 * 1024)} MB safety limit."
                        break
                    safe_names.append(info.filename)
                if safe_names:
                    sz.extract(path=dest_dir, targets=safe_names)
                    extracted_files = len(safe_names)
                    extracted_bytes = est_bytes
        except Exception as exc:
            return {"ok": False, "error": f"Failed extracting .7z archive: {exc}"}

    elif ext == ".rar":
        try:
            import rarfile  # type: ignore
        except ImportError:
            return {"ok": False, "error": "rarfile is not installed on the server; cannot extract .rar archives."}
        try:
            with rarfile.RarFile(archive_path, "r") as rf:
                for info in rf.infolist():
                    if info.is_dir():
                        continue
                    target = _is_safe_member_path(dest_dir, info.filename)
                    if target is None:
                        logger.warning("[Attach] Blocked unsafe rar member path: %r", info.filename)
                        continue
                    if extracted_files >= MAX_ARCHIVE_FILES:
                        warning = f"Archive extraction capped at {MAX_ARCHIVE_FILES} files."
                        break
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with rf.open(info, "r") as src, target.open("wb") as dst:
                        while True:
                            buf = src.read(65536)
                            if not buf:
                                break
                            extracted_bytes += len(buf)
                            if extracted_bytes > MAX_ARCHIVE_EXTRACTED_BYTES:
                                dst.close()
                                target.unlink(missing_ok=True)
                                warning = f"Archive extraction stopped at {MAX_ARCHIVE_EXTRACTED_BYTES // (1024 * 1024)} MB safety limit."
                                break
                            dst.write(buf)
                    if warning:
                        break
                    extracted_files += 1
        except Exception as exc:
            msg = str(exc)
            if "cannot find working tool" in msg.lower() or "unrar" in msg.lower() or "bsdtar" in msg.lower():
                return {
                    "ok": False,
                    "error": (
                        "Cannot extract .rar archive because no system unrar/bsdtar/7z extractor "
                        "was found on this OS. Install 'unrar' (e.g. `sudo apt install unrar` on Debian "
                        "or WinRAR/UnRAR on Windows), or upload a .zip / .7z archive."
                    ),
                }
            return {"ok": False, "error": f"Failed extracting .rar archive: {exc}"}
    else:
        return {"ok": False, "error": f"Unsupported archive format: {ext}"}

    tree_text, tree_entries = build_directory_tree(dest_dir)
    return {
        "ok": True,
        "extracted_dir": str(dest_dir.resolve()),
        "file_count": extracted_files,
        "extracted_bytes": extracted_bytes,
        "tree": tree_text,
        "tree_entries": tree_entries,
        "warning": warning,
    }


def run_rapidocr_cpu(image_path: Path) -> tuple[str, str | None]:
    """Run local CPU-only RapidOCR on an image. Returns (extracted_text, error_or_None)."""
    global _RAPIDOCR_ENGINE, _RAPIDOCR_INIT_FAILED
    if _RAPIDOCR_INIT_FAILED is not None:
        return "", _RAPIDOCR_INIT_FAILED

    if _RAPIDOCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            # rapidocr_onnxruntime uses CPU-only ONNXRuntime by default (GPU VRAM stays free for llama-server)
            _RAPIDOCR_ENGINE = RapidOCR()
        except Exception as exc:
            _RAPIDOCR_INIT_FAILED = f"RapidOCR unavailable ({type(exc).__name__}: {exc})"
            logger.warning("[Attach] %s", _RAPIDOCR_INIT_FAILED)
            return "", _RAPIDOCR_INIT_FAILED

    try:
        result, _elapse = _RAPIDOCR_ENGINE(str(image_path))
        if not result:
            return "", None
        lines: list[str] = []
        for item in result:
            # RapidOCR items are [box, text, score]
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], str):
                txt = item[1].strip()
                if txt:
                    lines.append(txt)
        return "\n".join(lines), None
    except Exception as exc:
        logger.warning("[Attach] RapidOCR failed on %s: %s", image_path.name, exc)
        return "", f"RapidOCR error ({type(exc).__name__}: {exc})"


class AttachmentStore:
    """Manages cross-platform per-session attachment storage, archive extraction, and prompt context assembly."""

    def __init__(self, uploads_dir: Path | None = None) -> None:
        ensure_dirs()
        self.uploads_dir = (uploads_dir or UPLOADS_DIR).resolve()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def _session_dir(self, session_id: str) -> Path:
        d = self.uploads_dir / _safe_segment(session_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    async def save_upload(
        self,
        *,
        session_id: str,
        filename: str,
        content_bytes: bytes,
        mime_type: str = "",
    ) -> AttachmentRef:
        if len(content_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"File '{filename}' exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."
            )

        safe_sess = _safe_segment(session_id)
        safe_name = _safe_filename(filename)
        att_id = uuid.uuid4().hex[:12]
        guessed_mime = mime_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        kind = classify_attachment(safe_name, guessed_mime)

        sess_dir = self._session_dir(safe_sess)
        stored_path = (sess_dir / f"{att_id}_{safe_name}").resolve()
        stored_path.write_bytes(content_bytes)

        att = AttachmentRef(
            id=att_id,
            session_id=safe_sess,
            filename=safe_name,
            kind=kind,  # type: ignore[arg-type]
            mime_type=guessed_mime,
            size_bytes=len(content_bytes),
            stored_path=str(stored_path),
            url=f"/api/attachments/{safe_sess}/{att_id}",
        )

        if kind == "archive":
            extract_dir = (sess_dir / f"{att_id}_extracted").resolve()
            info = await asyncio.to_thread(extract_archive_safely, stored_path, extract_dir)
            if info.get("ok"):
                att.extracted_dir = info["extracted_dir"]
                att.archive_tree = info["tree"]
                att.archive_file_count = info["file_count"]
                if info.get("warning"):
                    att.notice = info["warning"]
            else:
                att.notice = info.get("error") or "Archive extraction failed."
                shutil.rmtree(extract_dir, ignore_errors=True)

        record_debug(
            "attachments",
            f"Saved {kind} attachment '{safe_name}' ({len(content_bytes)} B) for session={safe_sess}",
            level="INFO",
            details={
                "id": att.id,
                "kind": att.kind,
                "size_bytes": att.size_bytes,
                "extracted_dir": att.extracted_dir,
                "notice": att.notice,
            },
        )
        return att

    def resolve_file(self, session_id: str, attachment_id: str) -> Path | None:
        safe_sess = _safe_segment(session_id)
        safe_id = _safe_segment(attachment_id)
        sess_dir = self.uploads_dir / safe_sess
        if not sess_dir.is_dir():
            return None
        for item in sess_dir.iterdir():
            if item.is_file() and item.name.startswith(f"{safe_id}_"):
                return item.resolve()
        return None

    async def prepare_for_model(
        self,
        attachments: list[AttachmentRef],
        *,
        supports_vision: bool,
    ) -> tuple[str, list[dict[str, Any]], list[str], list[Path]]:
        """Build prompt text additions, multimodal image payloads, UI notices, and readable archive roots.

        Mutates each AttachmentRef's ocr_status/notice metadata in place so UI & session history record it.
        """
        prompt_blocks: list[str] = []
        vision_images: list[dict[str, Any]] = []
        notices: list[str] = []
        extra_roots: list[Path] = []

        for att in attachments:
            p = Path(att.stored_path) if att.stored_path else self.resolve_file(att.session_id, att.id)
            if p is None or not p.is_file():
                msg = f"Attachment '{att.filename}' could not be found on disk."
                att.notice = msg
                notices.append(msg)
                continue

            if att.kind == "text":
                raw = p.read_bytes()
                text = raw.decode("utf-8", errors="replace")
                truncated = len(text) > MAX_TEXT_FILE_CHARS
                snippet = text[:MAX_TEXT_FILE_CHARS]
                lang = EXT_TO_LANG.get(p.suffix.lower(), "")
                trunc_note = " (truncated)" if truncated else ""
                prompt_blocks.append(
                    f"[Attached file: {att.filename}{trunc_note}]\n```{lang}\n{snippet}\n```"
                )

            elif att.kind == "archive":
                if att.extracted_dir and Path(att.extracted_dir).is_dir():
                    ext_root = Path(att.extracted_dir).resolve()
                    extra_roots.append(ext_root)
                    tree = att.archive_tree or build_directory_tree(ext_root)[0]
                    excerpts, n_text = await asyncio.to_thread(_collect_archive_text_excerpts, ext_root)
                    block_lines = [
                        f"[Attached archive: {att.filename} — extracted to '{ext_root}' ({att.archive_file_count or 0} files)]",
                        "You may also inspect any extracted files using `list_workspace_files` or `read_workspace_file` with the extracted path above.",
                        "Directory tree:",
                        "```text",
                        tree,
                        "```",
                    ]
                    if excerpts:
                        block_lines.append(f"Text/code files included ({n_text}):\n\n{excerpts}")
                    if att.notice:
                        block_lines.append(f"Note: {att.notice}")
                        notices.append(f"{att.filename}: {att.notice}")
                    prompt_blocks.append("\n".join(block_lines))
                else:
                    err_note = att.notice or f"Archive '{att.filename}' could not be extracted."
                    notices.append(err_note)
                    prompt_blocks.append(f"[Attached archive: {att.filename} — {err_note}]")

            elif att.kind == "image":
                if supports_vision:
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    vision_images.append(
                        {
                            "filename": att.filename,
                            "mime_type": att.mime_type or "image/png",
                            "data_b64": b64,
                            "path": str(p),
                        }
                    )
                    att.ocr_status = "vision"
                else:
                    ocr_text, ocr_err = await asyncio.to_thread(run_rapidocr_cpu, p)
                    if ocr_text.strip():
                        att.ocr_status = "ocr_ok"
                        att.ocr_text = ocr_text[:4000]
                        att.notice = "Text extracted via RapidOCR"
                        notices.append(f"{att.filename}: Text extracted via RapidOCR")
                        prompt_blocks.append(f"[OCR extracted from {att.filename}]:\n{ocr_text}")
                        record_debug(
                            "attachments",
                            f"RapidOCR extracted {len(ocr_text)} chars from {att.filename}",
                            level="INFO",
                        )
                    else:
                        att.ocr_status = "skipped"
                        skip_msg = (
                            f"{att.filename}: Image skipped (model has no vision support and OCR returned no text / is unavailable)."
                        )
                        att.notice = skip_msg
                        notices.append(skip_msg)
                        record_debug(
                            "attachments",
                            f"Image skipped for non-vision model: {att.filename} (ocr_err={ocr_err})",
                            level="WARNING",
                        )

        return "\n\n".join(prompt_blocks), vision_images, notices, extra_roots
