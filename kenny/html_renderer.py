"""Offline HTML/CSS-to-Image/PDF renderer powered by Playwright (headless Chromium) + Pillow.

Renders self-contained HTML/CSS (including Flexbox, Grid, gradients, and inline SVG)
entirely on CPU (`--disable-gpu`) so GPU VRAM remains untouched for local LLM inference.
"""

from __future__ import annotations

import asyncio
import io
import logging
import sys
import time
from pathlib import Path
from typing import Any

from .debug import record_debug

logger = logging.getLogger("kenny.html_renderer")

SUPPORTED_RENDER_FORMATS: tuple[str, ...] = ("png", "jpg", "jpeg", "pdf")

DEFAULT_IMAGE_WIDTH = 1080
DEFAULT_IMAGE_HEIGHT = 1080
DEFAULT_DEVICE_SCALE_FACTOR = 2
DEFAULT_JPEG_QUALITY = 92
MIN_DIMENSION_PX = 64
MAX_DIMENSION_PX = 4096

RENDER_PRESETS: dict[str, dict[str, Any]] = {
    "square": {"width": 1080, "height": 1080, "format": "png", "label": "Square post / card (1080x1080)"},
    "portrait": {"width": 1080, "height": 1350, "format": "png", "label": "Portrait post (1080x1350)"},
    "story": {"width": 1080, "height": 1920, "format": "png", "label": "Story / vertical infographic (1080x1920)"},
    "a4": {"width": None, "height": None, "format": "pdf", "page_format": "A4", "label": "Article / note / report (A4 PDF)"},
}


class HtmlRenderError(RuntimeError):
    """Actionable error raised when HTML rendering fails or dependencies are missing."""


def normalize_render_format(fmt: str | None, output_path: Path) -> str:
    """Resolve and validate output format from explicit format arg or file extension."""
    explicit = str(fmt or "").strip().lower().lstrip(".")
    suffix = output_path.suffix.strip().lower().lstrip(".")

    chosen = explicit or suffix or "png"
    if chosen not in SUPPORTED_RENDER_FORMATS:
        raise HtmlRenderError(
            f"Unsupported render format {chosen!r}. Supported formats: png, jpg, jpeg, pdf."
        )
    return chosen


def parse_optional_dimension(value: Any, *, name: str) -> int | None:
    """Parse an optional pixel dimension (e.g. '1080', '1080px', 1080) with bounds checking."""
    if value is None:
        return None
    raw = str(value).strip().lower()
    if not raw or raw in ("auto", "none", "a4"):
        return None
    if raw.endswith("px"):
        raw = raw[:-2].strip()
    try:
        num = int(round(float(raw)))
    except ValueError as exc:
        raise HtmlRenderError(f"Invalid {name} value {value!r}; expected integer pixels.") from exc
    return max(MIN_DIMENSION_PX, min(MAX_DIMENSION_PX, num))


def parse_bool_flag(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def wrap_html_document(html: str) -> str:
    """Ensure fragment HTML is wrapped in a valid UTF-8 HTML5 document."""
    body = (html or "").strip()
    if not body:
        raise HtmlRenderError("HTML content for <render_html> is empty.")
    low = body.lower()
    if "<html" in low or "<!doctype" in low:
        return body
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        "  <style>* { box-sizing: border-box; } html, body { margin: 0; padding: 0; }</style>\n"
        "</head>\n"
        "<body>\n"
        f"{body}\n"
        "</body>\n"
        "</html>\n"
    )


def _convert_png_bytes_to_jpeg(png_bytes: bytes, *, quality: int = DEFAULT_JPEG_QUALITY) -> tuple[bytes, int, int]:
    """Convert PNG bytes (including RGBA/transparency) into optimized RGB JPEG bytes via Pillow."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise HtmlRenderError(
            "Pillow is required for JPEG conversion. Install it with: pip install pillow"
        ) from exc

    with Image.open(io.BytesIO(png_bytes)) as img:
        pixel_w, pixel_h = img.size
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb_img = bg
        elif img.mode != "RGB":
            rgb_img = img.convert("RGB")
        else:
            rgb_img = img

        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), pixel_w, pixel_h


def _inspect_png_dimensions(png_bytes: bytes) -> tuple[int | None, int | None]:
    try:
        from PIL import Image
    except ImportError:
        return None, None
    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            return int(img.size[0]), int(img.size[1])
    except Exception:
        return None, None


def _render_sync(
    *,
    html_doc: str,
    output_path: Path,
    fmt: str,
    width: int | None,
    height: int | None,
    full_page: bool,
    device_scale_factor: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    """Run headless Chromium via Playwright synchronously (safe inside asyncio.to_thread on Windows & Linux)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        py_cmd = "py -3" if sys.platform == "win32" else "python3"
        raise HtmlRenderError(
            f"Playwright is not installed. Run: `{py_cmd} -m pip install playwright` "
            f"and `{py_cmd} -m playwright install chromium`."
        ) from exc

    launch_args = [
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--font-render-hinting=none",
    ]
    if sys.platform != "win32":
        launch_args.append("--no-sandbox")

    is_pdf = fmt == "pdf"
    eff_width = width if width is not None else (794 if is_pdf else DEFAULT_IMAGE_WIDTH)
    eff_height = height if height is not None else (1123 if is_pdf else DEFAULT_IMAGE_HEIGHT)

    started = time.monotonic()
    blocked_external_urls: list[str] = []

    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True, args=launch_args)
            except Exception as launch_exc:
                py_cmd = "py -3" if sys.platform == "win32" else "python3"
                raise HtmlRenderError(
                    f"Playwright Chromium failed to launch ({launch_exc}). "
                    f"If Chromium is not installed yet, run: `{py_cmd} -m playwright install chromium`."
                ) from launch_exc

            try:
                context = browser.new_context(
                    viewport={"width": eff_width, "height": eff_height},
                    device_scale_factor=1 if is_pdf else device_scale_factor,
                )
                page = context.new_page()

                # Block external HTTP(S) network requests so rendering is strictly offline & never stalls on CDNs.
                def _offline_route(route: Any) -> None:
                    req_url = str(route.request.url or "")
                    low_url = req_url.lower()
                    if low_url.startswith(("http://", "https://")):
                        if len(blocked_external_urls) < 10:
                            blocked_external_urls.append(req_url)
                        route.abort("blockedbyclient")
                    else:
                        route.continue_()

                page.route("**/*", _offline_route)
                page.set_content(html_doc, wait_until="load", timeout=15000)

                output_path.parent.mkdir(parents=True, exist_ok=True)
                pixel_w: int | None = None
                pixel_h: int | None = None
                page_format: str | None = None

                if is_pdf:
                    pdf_kwargs: dict[str, Any] = {
                        "print_background": True,
                        "prefer_css_page_size": True,
                    }
                    if width is not None and height is not None:
                        pdf_kwargs["width"] = f"{width}px"
                        pdf_kwargs["height"] = f"{height}px"
                    else:
                        pdf_kwargs["format"] = "A4"
                        page_format = "A4"
                    pdf_bytes = page.pdf(**pdf_kwargs)
                    output_path.write_bytes(pdf_bytes)
                    bytes_written = len(pdf_bytes)
                else:
                    png_bytes = page.screenshot(type="png", full_page=full_page)
                    if fmt in ("jpg", "jpeg"):
                        jpg_bytes, pixel_w, pixel_h = _convert_png_bytes_to_jpeg(
                            png_bytes, quality=jpeg_quality
                        )
                        output_path.write_bytes(jpg_bytes)
                        bytes_written = len(jpg_bytes)
                    else:
                        pixel_w, pixel_h = _inspect_png_dimensions(png_bytes)
                        output_path.write_bytes(png_bytes)
                        bytes_written = len(png_bytes)

                context.close()
            finally:
                browser.close()
    except HtmlRenderError:
        raise
    except Exception as exc:
        raise HtmlRenderError(f"HTML rendering failed: {exc}") from exc

    duration_ms = int((time.monotonic() - started) * 1000)
    return {
        "path": str(output_path),
        "filename": output_path.name,
        "format": fmt,
        "width": width if is_pdf else eff_width,
        "height": height if is_pdf else eff_height,
        "page_format": page_format,
        "pixel_width": pixel_w,
        "pixel_height": pixel_h,
        "device_scale_factor": 1 if is_pdf else device_scale_factor,
        "full_page": full_page if not is_pdf else False,
        "bytes_written": bytes_written,
        "duration_ms": duration_ms,
        "blocked_external_urls": blocked_external_urls,
    }


async def render_html_to_file(
    *,
    html: str,
    output_path: Path,
    fmt: str | None = None,
    width: Any = None,
    height: Any = None,
    full_page: Any = False,
    device_scale_factor: int = DEFAULT_DEVICE_SCALE_FACTOR,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> dict[str, Any]:
    """Render self-contained HTML/CSS to a local PNG, JPG/JPEG, or PDF file offline."""
    resolved_fmt = normalize_render_format(fmt, output_path)
    parsed_w = parse_optional_dimension(width, name="width")
    parsed_h = parse_optional_dimension(height, name="height")
    parsed_full_page = parse_bool_flag(full_page, default=False)
    html_doc = wrap_html_document(html)

    record_debug(
        "render_html",
        f"Rendering HTML -> {output_path.name} ({resolved_fmt.upper()})",
        level="INFO",
        details={
            "output_path": str(output_path),
            "format": resolved_fmt,
            "width": parsed_w,
            "height": parsed_h,
            "full_page": parsed_full_page,
            "html_chars": len(html_doc),
        },
    )

    try:
        result = await asyncio.to_thread(
            _render_sync,
            html_doc=html_doc,
            output_path=output_path,
            fmt=resolved_fmt,
            width=parsed_w,
            height=parsed_h,
            full_page=parsed_full_page,
            device_scale_factor=max(1, min(3, int(device_scale_factor))),
            jpeg_quality=max(50, min(100, int(jpeg_quality))),
        )
    except Exception as exc:
        record_debug(
            "render_html",
            f"Render failed for {output_path.name}: {exc}",
            level="ERROR",
            details={"output_path": str(output_path), "format": resolved_fmt, "error": str(exc)},
        )
        raise

    size_label = result.get("page_format") or f"{result['width']}x{result['height']}"
    record_debug(
        "render_html",
        (
            f"Rendered {result['filename']} ({resolved_fmt.upper()}, "
            f"{size_label}, {result['bytes_written']} B) in {result['duration_ms']}ms"
        ),
        level="INFO",
        details=result,
    )
    logger.info(
        "[RenderHTML] Rendered %s (%s, %d bytes) in %dms",
        output_path,
        resolved_fmt,
        result["bytes_written"],
        result["duration_ms"],
    )
    return result
