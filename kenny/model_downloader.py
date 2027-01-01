"""Safe, resumable local model downloader with pinned SHA-256 checksums (on download & on open).

Stores a JSON sidecar (`<filename>.part.meta.json`) alongside every partial download
(`<filename>.part`) recording:
  - source URL
  - expected SHA-256 (full 64-char hex) and/or expected SHA-256 prefix
  - server ETag
  - total Content-Length

When resuming with an HTTP `Range` header, the server's current `ETag` and total
`Content-Length` (from `Content-Range` or `Content-Length`) are compared against the
sidecar metadata. If they mismatch — or if the sidecar is missing/invalid — the stale
`.part` file is discarded and the download restarts cleanly from byte 0.

Once the full file finishes downloading, its full SHA-256 digest is verified (if an
expected checksum is known) and pinned in `<filename>.sha256.json` alongside the final
model file. Every time the model file is opened or loaded for inference,
`verify_model_file_checksum()` re-verifies the file against its pinned checksum and
logs explicit verification status (`[Checksum] Verified on download finish: ...` and
`[Checksum] Verified on model open: ...`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from .debug import record_debug

logger = logging.getLogger("kenny.model_downloader")

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(?:\d+-\d+|\*)/(\d+|\*)$", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_etag(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _normalize_hex(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    return cleaned or None


def _parse_int_header(raw: str | None) -> int | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned.isdigit():
        return int(cleaned)
    return None


def parse_content_range_total(header_value: str | None) -> int | None:
    """Extract total byte length from an HTTP `Content-Range` header (e.g. `bytes 10-99/100`)."""
    if not header_value:
        return None
    match = _CONTENT_RANGE_RE.match(header_value.strip())
    if not match:
        return None
    total = match.group(1)
    if total == "*" or not total.isdigit():
        return None
    return int(total)


def part_path_for(dest_path: Path) -> Path:
    """Return `<filename>.part` path alongside `dest_path`."""
    return Path(f"{dest_path}.part")


def meta_path_for(dest_path: Path) -> Path:
    """Return `<filename>.part.meta.json` sidecar path alongside `dest_path`."""
    return Path(f"{dest_path}.part.meta.json")


def checksum_path_for(model_path: Path) -> Path:
    """Return `<filename>.sha256.json` pinned checksum manifest path alongside `model_path`."""
    return Path(f"{model_path}.sha256.json")


class DownloadIntegrityError(RuntimeError):
    """Base exception for local model download and checksum integrity failures."""


class ChecksumMismatchError(DownloadIntegrityError):
    """Raised when a model file fails SHA-256 verification (on download or on open)."""

    def __init__(
        self,
        message: str,
        *,
        expected: str,
        actual: str,
        path: Path,
        context: str = "download finish",
        deleted: bool = False,
        quarantined_path: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.expected = expected
        self.actual = actual
        self.path = path
        self.context = context
        self.deleted = deleted
        self.quarantined_path = quarantined_path


class DownloadCancelledError(RuntimeError):
    """Raised when an in-progress download is cancelled cleanly via `cancel_event`."""


@dataclass(frozen=True)
class DownloadResult:
    """Summary returned after a verified download completes."""

    final_path: Path
    bytes_downloaded: int
    total_bytes: int
    sha256: str
    checksum_manifest_path: Path
    etag: str | None
    content_length: int | None
    resumed_from_bytes: int
    restarted_stale_part: bool
    restart_reason: str | None


def compute_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            hasher.update(buf)
    return hasher.hexdigest()


def load_part_metadata(meta_path: Path) -> dict[str, Any] | None:
    """Read `<filename>.part.meta.json`, returning None if missing or unreadable."""
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            logger.warning("[Downloader] Ignoring non-object sidecar metadata: %s", meta_path)
            return None
        return raw
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("[Downloader] Ignoring unreadable sidecar metadata %s: %s", meta_path, exc)
        return None


def save_part_metadata(meta_path: Path, metadata: dict[str, Any]) -> None:
    """Atomically write `<filename>.part.meta.json` using UTF-8 encoding."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{meta_path}.tmp")
    tmp_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(meta_path)


def load_pinned_checksum(model_path: Path) -> dict[str, Any] | None:
    """Load the pinned SHA-256 manifest `<filename>.sha256.json` for `model_path`."""
    cpath = checksum_path_for(model_path)
    if not cpath.is_file():
        return None
    try:
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            logger.warning("[Checksum] Ignoring non-object checksum manifest: %s", cpath)
            return None
        return raw
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("[Checksum] Ignoring unreadable checksum manifest %s: %s", cpath, exc)
        return None


def save_pinned_checksum(
    model_path: Path,
    *,
    sha256: str,
    size_bytes: int,
    sha256_prefix: str | None = None,
    etag: str | None = None,
    url: str | None = None,
    expected_bytes: int | None = None,
    source: str = "download",
) -> Path:
    """Atomically persist the pinned SHA-256 manifest alongside `model_path`."""
    resolved = model_path.resolve()
    cpath = checksum_path_for(resolved)
    norm_sha = _normalize_hex(sha256) or ""
    norm_prefix = _normalize_hex(sha256_prefix) or norm_sha[:16]
    payload: dict[str, Any] = {
        "filename": resolved.name,
        "sha256": norm_sha,
        "sha256_prefix": norm_prefix,
        "size_bytes": int(size_bytes),
        "expected_bytes": expected_bytes,
        "etag": etag,
        "url": url,
        "source": source,
        "pinned_at": _now_iso(),
    }
    save_part_metadata(cpath, payload)
    return cpath


def verify_model_file_checksum(
    model_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_sha256_prefix: str | None = None,
    display_name: str | None = None,
    context: str = "model open",
) -> str:
    """Verify `model_path`'s current SHA-256 against its pinned sidecar and/or expected checksum.

    Logs explicit `[Checksum] Verified on <context>: <path> (OK|MISMATCH)` messages.
    Never deletes the file on open; raises `ChecksumMismatchError` on mismatch so
    callers refuse to silently load modified, replaced, or corrupted model files.
    """
    resolved = model_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved}")

    label = display_name or resolved.name
    pinned = load_pinned_checksum(resolved)
    pinned_sha = _normalize_hex(pinned.get("sha256")) if pinned else None
    pinned_prefix = _normalize_hex(pinned.get("sha256_prefix")) if pinned else None
    req_sha = _normalize_hex(expected_sha256)
    req_prefix = _normalize_hex(expected_sha256_prefix)

    effective_sha = req_sha or pinned_sha
    effective_prefix = req_prefix or pinned_prefix

    if not effective_sha and not effective_prefix:
        msg = f"[Checksum] Verified on {context}: {resolved} (SKIPPED - no pinned checksum)"
        logger.warning(msg)
        record_debug("checksum", msg, level="WARNING", details={"path": str(resolved), "context": context})
        return ""

    actual_sha = compute_sha256(resolved)
    mismatch_reason: str | None = None
    expected_label = ""

    if req_sha and actual_sha != req_sha:
        expected_label = req_sha
        mismatch_reason = f"expected SHA-256 {req_sha[:16]}…, got {actual_sha[:16]}…"
    elif pinned_sha and actual_sha != pinned_sha:
        expected_label = pinned_sha
        mismatch_reason = f"expected pinned SHA-256 {pinned_sha[:16]}…, got {actual_sha[:16]}…"
    elif req_prefix and not actual_sha.startswith(req_prefix):
        expected_label = req_prefix
        mismatch_reason = f"expected SHA-256 prefix {req_prefix}, got {actual_sha[:16]}"
    elif pinned_prefix and not actual_sha.startswith(pinned_prefix):
        expected_label = pinned_prefix
        mismatch_reason = f"expected pinned SHA-256 prefix {pinned_prefix}, got {actual_sha[:16]}"

    if mismatch_reason is not None:
        log_msg = f"[Checksum] Verified on {context}: {resolved} (MISMATCH) — {mismatch_reason}"
        logger.error(log_msg)
        record_debug(
            "checksum",
            log_msg,
            level="ERROR",
            details={
                "path": str(resolved),
                "context": context,
                "result": "MISMATCH",
                "expected": expected_label,
                "actual": actual_sha,
            },
        )
        raise ChecksumMismatchError(
            f"Refused to load {label}: SHA-256 checksum mismatch on {context} ({mismatch_reason}). "
            "The model file appears to have been modified, replaced, or corrupted. "
            "Please delete and re-download it before loading.",
            expected=expected_label,
            actual=actual_sha,
            path=resolved,
            context=context,
            deleted=False,
        )

    ok_msg = f"[Checksum] Verified on {context}: {resolved} (OK) [sha256={actual_sha[:16]}…]"
    logger.info(ok_msg)
    record_debug(
        "checksum",
        ok_msg,
        level="INFO",
        details={
            "path": str(resolved),
            "context": context,
            "result": "OK",
            "sha256": actual_sha,
        },
    )
    return actual_sha


def validate_resume_metadata(
    *,
    saved_meta: dict[str, Any] | None,
    url: str,
    resp_etag: str | None,
    resp_total_length: int | None,
    existing_bytes: int,
    expected_sha256: str | None = None,
    expected_sha256_prefix: str | None = None,
) -> tuple[bool, str | None]:
    """Check whether an existing `.part` file is safe to resume against server headers.

    Returns `(is_valid, mismatch_reason)`.
    """
    if saved_meta is None:
        return False, "missing partial metadata sidecar"

    saved_url = saved_meta.get("url")
    if isinstance(saved_url, str) and saved_url and saved_url != url:
        return False, "download URL changed"

    saved_sha = _normalize_hex(saved_meta.get("expected_sha256"))
    if expected_sha256 and saved_sha and saved_sha != expected_sha256:
        return False, "expected SHA-256 changed"

    saved_prefix = _normalize_hex(saved_meta.get("expected_sha256_prefix"))
    if expected_sha256_prefix and saved_prefix and saved_prefix != expected_sha256_prefix:
        return False, "expected SHA-256 prefix changed"

    saved_etag = _normalize_etag(saved_meta.get("etag"))
    if saved_etag is not None:
        if resp_etag is None:
            return False, f"server omitted ETag (saved {saved_etag})"
        if saved_etag != resp_etag:
            return False, f"ETag mismatch (saved {saved_etag}, server {resp_etag})"
    elif resp_etag is not None and saved_meta.get("content_length") is None:
        return False, f"missing baseline ETag and Content-Length (server ETag {resp_etag})"

    raw_saved_len = saved_meta.get("content_length")
    saved_len = raw_saved_len if isinstance(raw_saved_len, int) and not isinstance(raw_saved_len, bool) else None
    if saved_len is not None and resp_total_length is not None and saved_len != resp_total_length:
        return False, f"Content-Length mismatch (saved {saved_len}, server {resp_total_length})"

    if resp_total_length is not None and existing_bytes > resp_total_length:
        return False, f"partial file ({existing_bytes} B) exceeds remote size ({resp_total_length} B)"

    if saved_len is not None and existing_bytes > saved_len:
        return False, f"partial file ({existing_bytes} B) exceeds saved size ({saved_len} B)"

    return True, None


def _build_metadata(
    *,
    url: str,
    etag: str | None,
    content_length: int | None,
    expected_sha256: str | None,
    expected_sha256_prefix: str | None,
    expected_bytes: int | None,
    filename: str,
) -> dict[str, Any]:
    return {
        "filename": filename,
        "url": url,
        "etag": etag,
        "content_length": content_length,
        "expected_bytes": expected_bytes,
        "expected_sha256": expected_sha256,
        "expected_sha256_prefix": expected_sha256_prefix,
        "updated_at": _now_iso(),
    }


def _discard_partial(part_path: Path, meta_path: Path) -> None:
    part_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


async def download_file_resumable(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_sha256_prefix: str | None = None,
    expected_bytes: int | None = None,
    display_name: str | None = None,
    headers: dict[str, str] | None = None,
    chunk_size: int = 1024 * 512,
    timeout: httpx.Timeout | None = None,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int, float], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_restart: Callable[[str], None] | None = None,
    client: httpx.AsyncClient | None = None,
    quarantine_on_mismatch: bool = False,
) -> DownloadResult:
    """Download `url` to `dest_path` safely with metadata-checked Range resume and pinned SHA-256."""
    dest = dest_path.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = part_path_for(dest)
    meta_path = meta_path_for(dest)
    label = display_name or dest.name

    norm_sha = _normalize_hex(expected_sha256)
    norm_prefix = _normalize_hex(expected_sha256_prefix)
    base_headers = {"User-Agent": "Kenny-AI-Agent/1.0"}
    if headers:
        base_headers.update(headers)

    owns_client = client is None
    http_client = client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout or httpx.Timeout(30.0, read=120.0),
    )

    restarted_stale_part = False
    restart_reason: str | None = None
    resumed_from_bytes = 0
    final_etag: str | None = None
    final_content_length: int | None = None

    def _record_restart(reason: str) -> None:
        nonlocal restarted_stale_part, restart_reason
        restarted_stale_part = True
        restart_reason = reason
        msg = f"[Downloader] Discarded stale partial download for {label} ({reason}); restarting cleanly."
        logger.warning(msg)
        record_debug("checksum", msg, level="WARNING", details={"file": dest.name, "reason": reason})
        if on_restart is not None:
            on_restart(reason)

    try:
        completed_transfer = False
        for attempt in range(2):
            existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
            saved_meta: dict[str, Any] | None = None
            if existing_bytes > 0:
                saved_meta = load_part_metadata(meta_path)
                if saved_meta is None:
                    _discard_partial(part_path, meta_path)
                    existing_bytes = 0
                    _record_restart("missing or unreadable .part.meta.json sidecar")
                else:
                    saved_url = saved_meta.get("url")
                    saved_sha = _normalize_hex(saved_meta.get("expected_sha256"))
                    saved_prefix = _normalize_hex(saved_meta.get("expected_sha256_prefix"))
                    pre_reason: str | None = None
                    if isinstance(saved_url, str) and saved_url and saved_url != url:
                        pre_reason = "download URL changed"
                    elif norm_sha and saved_sha and saved_sha != norm_sha:
                        pre_reason = "expected SHA-256 changed"
                    elif norm_prefix and saved_prefix and saved_prefix != norm_prefix:
                        pre_reason = "expected SHA-256 prefix changed"
                    if pre_reason is not None:
                        _discard_partial(part_path, meta_path)
                        existing_bytes = 0
                        saved_meta = None
                        _record_restart(pre_reason)

            req_headers = dict(base_headers)
            if existing_bytes > 0:
                req_headers["Range"] = f"bytes={existing_bytes}-"

            needs_restart = False
            async with http_client.stream("GET", url, headers=req_headers) as resp:
                resp_etag = _normalize_etag(resp.headers.get("etag"))
                resp_cl = _parse_int_header(resp.headers.get("content-length"))
                resp_range_total = parse_content_range_total(resp.headers.get("content-range"))

                if resp.status_code == 416:
                    if existing_bytes == 0:
                        resp.raise_for_status()
                    is_ok, mismatch = validate_resume_metadata(
                        saved_meta=saved_meta,
                        url=url,
                        resp_etag=resp_etag,
                        resp_total_length=resp_range_total,
                        existing_bytes=existing_bytes,
                        expected_sha256=norm_sha,
                        expected_sha256_prefix=norm_prefix,
                    )
                    if is_ok and resp_range_total is not None and existing_bytes != resp_range_total:
                        is_ok = False
                        mismatch = f"partial size ({existing_bytes} B) differs from remote size ({resp_range_total} B)"
                    if is_ok and expected_bytes is not None and existing_bytes != expected_bytes:
                        is_ok = False
                        mismatch = f"partial size ({existing_bytes} B) differs from expected size ({expected_bytes} B)"

                    if not is_ok:
                        if attempt == 0:
                            _discard_partial(part_path, meta_path)
                            _record_restart(mismatch or "HTTP 416 mismatch")
                            needs_restart = True
                        else:
                            resp.raise_for_status()
                    else:
                        final_etag = resp_etag or (saved_meta.get("etag") if saved_meta else None)
                        final_content_length = (
                            resp_range_total
                            if resp_range_total is not None
                            else (saved_meta.get("content_length") if saved_meta else existing_bytes)
                        )
                        resumed_from_bytes = existing_bytes
                        if on_progress is not None:
                            on_progress(existing_bytes, final_content_length or existing_bytes, 0.0)
                        completed_transfer = True

                elif resp.status_code == 206 and existing_bytes > 0:
                    resp_total = (
                        resp_range_total
                        if resp_range_total is not None
                        else (existing_bytes + resp_cl if resp_cl is not None else None)
                    )
                    is_ok, mismatch = validate_resume_metadata(
                        saved_meta=saved_meta,
                        url=url,
                        resp_etag=resp_etag,
                        resp_total_length=resp_total,
                        existing_bytes=existing_bytes,
                        expected_sha256=norm_sha,
                        expected_sha256_prefix=norm_prefix,
                    )
                    if not is_ok:
                        if attempt == 0:
                            _discard_partial(part_path, meta_path)
                            _record_restart(mismatch or "resume validator mismatch")
                            needs_restart = True
                        else:
                            raise DownloadIntegrityError(
                                f"Failed to safely resume {label}: {mismatch or 'remote metadata mismatch'}."
                            )
                    else:
                        final_etag = resp_etag
                        final_content_length = resp_total
                        resumed_from_bytes = existing_bytes
                        save_part_metadata(
                            meta_path,
                            _build_metadata(
                                url=url,
                                etag=final_etag,
                                content_length=final_content_length,
                                expected_sha256=norm_sha,
                                expected_sha256_prefix=norm_prefix,
                                expected_bytes=expected_bytes,
                                filename=dest.name,
                            ),
                        )
                        total_bytes = final_content_length or expected_bytes or existing_bytes
                        downloaded = existing_bytes
                        if on_progress is not None:
                            on_progress(downloaded, total_bytes, 0.0)
                        started_at = time.monotonic()
                        bytes_this_run = 0
                        with part_path.open("ab") as fh:
                            async for chunk in resp.aiter_bytes(chunk_size=chunk_size):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise DownloadCancelledError(f"Download cancelled for {label}.")
                                fh.write(chunk)
                                chunk_len = len(chunk)
                                downloaded += chunk_len
                                bytes_this_run += chunk_len
                                elapsed = max(time.monotonic() - started_at, 0.001)
                                if on_progress is not None:
                                    on_progress(downloaded, total_bytes, bytes_this_run / elapsed)
                        completed_transfer = True

                else:
                    resp.raise_for_status()
                    if existing_bytes > 0:
                        _record_restart("server ignored Range header; restarting from byte 0")
                    final_etag = resp_etag
                    final_content_length = resp_cl
                    resumed_from_bytes = 0
                    save_part_metadata(
                        meta_path,
                        _build_metadata(
                            url=url,
                            etag=final_etag,
                            content_length=final_content_length,
                            expected_sha256=norm_sha,
                            expected_sha256_prefix=norm_prefix,
                            expected_bytes=expected_bytes,
                            filename=dest.name,
                        ),
                    )
                    total_bytes = final_content_length if final_content_length is not None else (expected_bytes or 0)
                    downloaded = 0
                    if on_progress is not None:
                        on_progress(0, total_bytes, 0.0)
                    started_at = time.monotonic()
                    bytes_this_run = 0
                    with part_path.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=chunk_size):
                            if cancel_event is not None and cancel_event.is_set():
                                raise DownloadCancelledError(f"Download cancelled for {label}.")
                            fh.write(chunk)
                            chunk_len = len(chunk)
                            downloaded += chunk_len
                            bytes_this_run += chunk_len
                            elapsed = max(time.monotonic() - started_at, 0.001)
                            if on_progress is not None:
                                on_progress(downloaded, total_bytes, bytes_this_run / elapsed)
                    completed_transfer = True

            if needs_restart:
                continue
            if completed_transfer:
                break

        if not completed_transfer or not part_path.is_file():
            raise DownloadIntegrityError(f"Download did not complete cleanly for {label}.")

        if on_stage is not None:
            on_stage("verifying")

        actual_sha = await asyncio.to_thread(compute_sha256, part_path)
        mismatch_desc: str | None = None
        expected_label = ""
        if norm_sha and actual_sha != norm_sha:
            expected_label = norm_sha
            mismatch_desc = (
                f"Corrupted download detected for {label}: SHA-256 verification failed "
                f"(expected {norm_sha[:16]}…, got {actual_sha[:16]}…)."
            )
        elif norm_prefix and not actual_sha.startswith(norm_prefix):
            expected_label = norm_prefix
            mismatch_desc = (
                f"Corrupted download detected for {label}: SHA-256 prefix mismatch "
                f"(expected prefix {norm_prefix}, got {actual_sha[:16]})."
            )

        if mismatch_desc is not None:
            quarantined_path: Path | None = None
            deleted = False
            if quarantine_on_mismatch:
                quarantined_path = Path(f"{dest}.corrupted")
                quarantined_path.unlink(missing_ok=True)
                part_path.replace(quarantined_path)
                meta_path.unlink(missing_ok=True)
                action_note = f"Corrupted file was quarantined to {quarantined_path.name}. Please retry the download."
            else:
                _discard_partial(part_path, meta_path)
                deleted = True
                action_note = "The corrupted file was deleted automatically. Please retry the download."

            log_msg = f"[Checksum] Verified on download finish: {dest} (MISMATCH) — {mismatch_desc} {action_note}"
            logger.error(log_msg)
            record_debug(
                "checksum",
                log_msg,
                level="ERROR",
                details={
                    "path": str(dest),
                    "context": "download finish",
                    "result": "MISMATCH",
                    "expected": expected_label,
                    "actual": actual_sha,
                    "deleted": deleted,
                    "quarantined_path": str(quarantined_path) if quarantined_path else None,
                },
            )
            raise ChecksumMismatchError(
                f"{mismatch_desc} {action_note}",
                expected=expected_label,
                actual=actual_sha,
                path=dest,
                context="download finish",
                deleted=deleted,
                quarantined_path=quarantined_path,
            )

        part_path.replace(dest)
        meta_path.unlink(missing_ok=True)
        final_size = dest.stat().st_size
        checksum_manifest_path = save_pinned_checksum(
            dest,
            sha256=actual_sha,
            size_bytes=final_size,
            sha256_prefix=norm_prefix or actual_sha[:16],
            etag=final_etag,
            url=url,
            expected_bytes=expected_bytes,
            source="download_verified" if (norm_sha or norm_prefix) else "download_pinned",
        )
        status_tag = "OK" if (norm_sha or norm_prefix) else "PINNED"
        ok_msg = f"[Checksum] Verified on download finish: {dest} ({status_tag}) [sha256={actual_sha[:16]}…]"
        logger.info(ok_msg)
        record_debug(
            "checksum",
            ok_msg,
            level="INFO",
            details={
                "path": str(dest),
                "context": "download finish",
                "result": status_tag,
                "sha256": actual_sha,
                "checksum_manifest": str(checksum_manifest_path),
            },
        )
        if on_progress is not None:
            on_progress(final_size, final_size, 0.0)

        return DownloadResult(
            final_path=dest,
            bytes_downloaded=final_size,
            total_bytes=final_size,
            sha256=actual_sha,
            checksum_manifest_path=checksum_manifest_path,
            etag=final_etag,
            content_length=final_content_length if final_content_length is not None else final_size,
            resumed_from_bytes=resumed_from_bytes,
            restarted_stale_part=restarted_stale_part,
            restart_reason=restart_reason,
        )
    finally:
        if owns_client:
            await http_client.aclose()
