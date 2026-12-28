"""Native offline Microsoft Office & Visio document tools for Kenny Workstation.

Supports reading and creating native files without MS Office installed and with zero GPU/VRAM load:
  - Word (.docx) via python-docx
  - Excel (.xlsx) via openpyxl
  - PowerPoint (.pptx) via python-pptx
  - Visio (.vsdx) via vsdx

All paths are strictly sandboxed to the active workspace or Kenny's outputs/ directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from .debug import record_debug

logger = logging.getLogger("kenny.office")

SUPPORTED_OFFICE_FORMATS: tuple[str, ...] = ("docx", "xlsx", "pptx", "vsdx")

OFFICE_MIME_TYPES: dict[str, str] = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".vsdx": "application/vnd.ms-visio.drawing.main+xml",
}


class OfficeToolError(RuntimeError):
    """Actionable error raised when reading or creating an Office/Visio file fails."""


class OfficeSandboxError(PermissionError):
    """Raised when a file path attempts to escape the allowed workspace/outputs directory."""


def normalize_office_format(fmt: str | None, target_path: Path) -> str:
    explicit = str(fmt or "").strip().lower().lstrip(".")
    suffix = target_path.suffix.strip().lower().lstrip(".")
    chosen = explicit or suffix
    if chosen not in SUPPORTED_OFFICE_FORMATS:
        raise OfficeToolError(
            f"Unsupported Office format {chosen!r}. Supported formats: {', '.join(SUPPORTED_OFFICE_FORMATS)}."
        )
    return chosen


def resolve_sandboxed_office_path(
    raw_path: str,
    root_dir: Path,
    *,
    extra_roots: list[Path] | None = None,
) -> tuple[Path, Path]:
    """Validate and resolve a file path strictly inside root_dir (or optional extra_roots for reads).

    Returns (resolved_file_path, matched_root_dir).
    """
    cleaned = str(raw_path or "").strip()
    if not cleaned or any(ord(ch) < 32 for ch in cleaned):
        raise OfficeSandboxError("Invalid file path: empty or contains control characters.")
    if cleaned in (".", "./", ".\\", "/", "\\") or cleaned.endswith(("/", "\\")):
        raise OfficeSandboxError(f"Path {cleaned!r} must include a filename, not a directory.")

    parts = [seg for seg in cleaned.replace("\\", "/").split("/") if seg]
    if any(seg == ".." for seg in parts):
        raise OfficeSandboxError(f"Access denied: path traversal ('..') is forbidden ({cleaned!r}).")

    root_resolved = root_dir.resolve()
    cand = Path(cleaned)
    if not cand.is_absolute():
        cand = root_resolved / cand
    resolved = cand.resolve()

    try:
        resolved.relative_to(root_resolved)
        return resolved, root_resolved
    except ValueError:
        pass

    for extra in extra_roots or []:
        extra_res = extra.resolve()
        try:
            resolved.relative_to(extra_res)
            return resolved, extra_res
        except ValueError:
            continue

    raise OfficeSandboxError(
        f"Access denied: path '{raw_path}' is outside the allowed Kenny directory ({root_resolved})."
    )


def _resolve_embedded_image(raw_img_path: str, search_roots: list[Path]) -> Path:
    """Resolve an embedded image path strictly inside allowed workspace/outputs roots."""
    cleaned = str(raw_img_path or "").strip()
    if not cleaned:
        raise OfficeToolError("Image path cannot be empty.")
    for root in search_roots:
        try:
            resolved, _ = resolve_sandboxed_office_path(cleaned, root)
            if resolved.is_file():
                return resolved
        except OfficeSandboxError:
            continue
    raise OfficeToolError(
        f"Embedded image '{cleaned}' was not found inside the active workspace or outputs/ folder."
    )


def _format_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    norm_rows = [
        [str(cell or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip() for cell in r]
        + [""] * (col_count - len(r))
        for r in rows
    ]
    header = norm_rows[0]
    sep = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in norm_rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _read_docx_sync(file_path: Path) -> tuple[str, dict[str, Any]]:
    try:
        import docx
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise OfficeToolError("python-docx is not installed. Run: pip install python-docx") from exc

    doc = docx.Document(str(file_path))
    parts: list[str] = [f"# {file_path.name}"]
    para_count = 0
    table_count = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            para_count += 1
            style_name = (p.style.name if p.style else "") or ""
            low = style_name.lower()
            if low.startswith("heading"):
                digits = "".join(ch for ch in low if ch.isdigit())
                lvl = max(1, min(6, int(digits))) if digits else 2
                parts.append(f"{'#' * lvl} {text}")
            elif "title" in low:
                parts.append(f"# {text}")
            elif "list" in low or "bullet" in low:
                parts.append(f"- {text}")
            else:
                parts.append(text)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            table_count += 1
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_tbl = _format_markdown_table(rows)
            if md_tbl:
                parts.append(md_tbl)

    return "\n\n".join(parts), {"paragraphs": para_count, "tables": table_count}


def _read_xlsx_sync(file_path: Path) -> tuple[str, dict[str, Any]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise OfficeToolError("openpyxl is not installed. Run: pip install openpyxl") from exc

    wb_formulas = openpyxl.load_workbook(str(file_path), data_only=False)
    wb_values = openpyxl.load_workbook(str(file_path), data_only=True)
    parts: list[str] = [f"# {file_path.name}"]
    sheets_meta: list[dict[str, Any]] = []

    try:
        for name in wb_formulas.sheetnames:
            ws_f = wb_formulas[name]
            ws_v = wb_values[name]
            max_r = min(ws_f.max_row or 0, 200)
            max_c = min(ws_f.max_column or 0, 40)
            sheets_meta.append({"name": name, "rows": ws_f.max_row or 0, "cols": ws_f.max_column or 0})
            parts.append(f"## Sheet: {name} ({ws_f.max_row or 0} rows x {ws_f.max_column or 0} cols)")
            rows_out: list[list[str]] = []
            for r_idx in range(1, max_r + 1):
                row_vals: list[str] = []
                any_non_empty = False
                for c_idx in range(1, max_c + 1):
                    f_val = ws_f.cell(r_idx, c_idx).value
                    v_val = ws_v.cell(r_idx, c_idx).value
                    if f_val is None and v_val is None:
                        row_vals.append("")
                    elif isinstance(f_val, str) and f_val.startswith("="):
                        any_non_empty = True
                        if v_val is not None:
                            row_vals.append(f"{f_val} (={v_val})")
                        else:
                            row_vals.append(f_val)
                    else:
                        any_non_empty = True
                        row_vals.append(str(f_val))
                if any_non_empty:
                    rows_out.append(row_vals)
            if rows_out:
                parts.append(_format_markdown_table(rows_out))
            else:
                parts.append("*(empty sheet)*")
    finally:
        wb_formulas.close()
        wb_values.close()

    return "\n\n".join(parts), {"sheets": sheets_meta}


def _read_pptx_sync(file_path: Path) -> tuple[str, dict[str, Any]]:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise OfficeToolError("python-pptx is not installed. Run: pip install python-pptx") from exc

    prs = Presentation(str(file_path))
    parts: list[str] = [f"# {file_path.name}"]
    for idx, slide in enumerate(prs.slides, start=1):
        title_text = ""
        if slide.shapes.title and slide.shapes.title.text:
            title_text = slide.shapes.title.text.strip()
        heading = f"## Slide {idx}" + (f": {title_text}" if title_text else "")
        parts.append(heading)

        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if getattr(shape, "has_table", False):
                rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                md_tbl = _format_markdown_table(rows)
                if md_tbl:
                    parts.append(md_tbl)
            elif getattr(shape, "has_text_frame", False):
                lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                if lines:
                    parts.append("\n".join(f"- {ln}" for ln in lines))

    return "\n\n".join(parts), {"slides": len(prs.slides)}


def _collect_vsdx_shapes(shapes: list[Any], out: list[str], depth: int = 0) -> None:
    indent = "  " * depth
    for shape in shapes or []:
        raw_txt = (getattr(shape, "text", None) or "").strip()
        shape_id = getattr(shape, "ID", None)
        if raw_txt:
            clean = " ".join(raw_txt.splitlines()).strip()
            label = f"[id={shape_id}] " if shape_id is not None else ""
            out.append(f"{indent}- {label}{clean}")
        sub = getattr(shape, "child_shapes", None) or []
        if sub:
            _collect_vsdx_shapes(sub, out, depth + 1)


def _read_vsdx_sync(file_path: Path) -> tuple[str, dict[str, Any]]:
    try:
        from vsdx import VisioFile
    except ImportError as exc:
        raise OfficeToolError("vsdx is not installed. Run: pip install vsdx") from exc

    parts: list[str] = [f"# {file_path.name}"]
    pages_count = 0
    shapes_total = 0

    with VisioFile(str(file_path)) as vis:
        pages_count = len(vis.pages)
        for idx, page in enumerate(vis.pages, start=1):
            p_name = getattr(page, "name", None) or f"Page {idx}"
            parts.append(f"## Page {idx}: {p_name}")
            shape_lines: list[str] = []
            _collect_vsdx_shapes(getattr(page, "child_shapes", None) or [], shape_lines)
            shapes_total += len(shape_lines)
            if shape_lines:
                parts.append("\n".join(shape_lines))
            else:
                parts.append("*(no text shapes)*")

    return "\n\n".join(parts), {"pages": pages_count, "text_shapes": shapes_total}


def _read_office_sync(file_path: Path, fmt: str, max_chars: int) -> dict[str, Any]:
    started = time.monotonic()
    if fmt == "docx":
        md, summary = _read_docx_sync(file_path)
    elif fmt == "xlsx":
        md, summary = _read_xlsx_sync(file_path)
    elif fmt == "pptx":
        md, summary = _read_pptx_sync(file_path)
    elif fmt == "vsdx":
        md, summary = _read_vsdx_sync(file_path)
    else:
        raise OfficeToolError(f"Unsupported format: {fmt}")

    truncated = len(md) > max_chars
    if truncated:
        md = md[:max_chars] + "\n\n... [truncated]"

    return {
        "path": str(file_path),
        "filename": file_path.name,
        "format": fmt,
        "size_bytes": file_path.stat().st_size,
        "markdown": md,
        "truncated": truncated,
        "summary": summary,
        "duration_ms": int((time.monotonic() - started) * 1000),
    }


def _create_docx_sync(output_path: Path, spec: dict[str, Any], image_roots: list[Path]) -> dict[str, Any]:
    try:
        import docx
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls
        from docx.shared import Inches, Pt, RGBColor
    except ImportError as exc:
        raise OfficeToolError("python-docx is not installed. Run: pip install python-docx") from exc

    doc = docx.Document()
    title = str(spec.get("title") or "").strip()
    subtitle = str(spec.get("subtitle") or "").strip()
    if title:
        doc.add_heading(title, level=0)
    if subtitle:
        p_sub = doc.add_paragraph(subtitle)
        for run in p_sub.runs:
            run.italic = True
            run.font.color.rgb = RGBColor(0x55, 0x60, 0x55)

    blocks = spec.get("blocks") or spec.get("sections") or []
    if not isinstance(blocks, list):
        blocks = []

    # Also support flat convenience fields if model omits 'blocks'/'sections'
    if not blocks:
        for para in spec.get("paragraphs") or []:
            blocks.append({"type": "paragraph", "text": str(para)})
        if spec.get("bullets"):
            blocks.append({"type": "bullets", "items": spec["bullets"]})
        if spec.get("table"):
            blocks.append({"type": "table", **spec["table"]})

    tables_added = 0
    images_added = 0

    def _add_table(headers: list[Any], rows: list[list[Any]]) -> None:
        nonlocal tables_added
        all_rows = ([headers] if headers else []) + list(rows or [])
        if not all_rows:
            return
        ncols = max(len(r) for r in all_rows)
        tbl = doc.add_table(rows=len(all_rows), cols=ncols)
        try:
            tbl.style = "Table Grid"
        except Exception:
            pass
        for r_i, row_data in enumerate(all_rows):
            for c_i in range(ncols):
                val = str(row_data[c_i]) if c_i < len(row_data) and row_data[c_i] is not None else ""
                cell = tbl.cell(r_i, c_i)
                cell.text = val
                if headers and r_i == 0:
                    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="E3F2E1"/>')
                    cell._tc.get_or_add_tcPr().append(shading)
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.bold = True
                            run.font.size = Pt(10.5)
        tables_added += 1

    for blk in blocks:
        if isinstance(blk, str):
            doc.add_paragraph(blk)
            continue
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "").strip().lower()

        # Section-style shorthand: {"heading": "...", "paragraphs": [...], "bullets": [...], "table": {...}}
        if not btype:
            if blk.get("heading"):
                lvl = max(1, min(4, int(blk.get("level") or 1)))
                doc.add_heading(str(blk["heading"]), level=lvl)
            if blk.get("text"):
                doc.add_paragraph(str(blk["text"]))
            for p_txt in blk.get("paragraphs") or []:
                doc.add_paragraph(str(p_txt))
            for item in blk.get("bullets") or []:
                doc.add_paragraph(str(item), style="List Bullet")
            for item in blk.get("numbered") or []:
                doc.add_paragraph(str(item), style="List Number")
            if isinstance(blk.get("table"), dict):
                _add_table(blk["table"].get("headers") or [], blk["table"].get("rows") or [])
            if blk.get("image"):
                img_spec = blk["image"] if isinstance(blk["image"], dict) else {"path": str(blk["image"])}
                img_file = _resolve_embedded_image(str(img_spec.get("path") or ""), image_roots)
                w_in = float(img_spec.get("width_inches") or 5.5)
                doc.add_picture(str(img_file), width=Inches(max(1.0, min(6.5, w_in))))
                images_added += 1
            continue

        if btype == "heading":
            lvl = max(1, min(4, int(blk.get("level") or 1)))
            doc.add_heading(str(blk.get("text") or ""), level=lvl)
        elif btype == "paragraph":
            p = doc.add_paragraph()
            run = p.add_run(str(blk.get("text") or ""))
            if blk.get("bold"):
                run.bold = True
            if blk.get("italic"):
                run.italic = True
        elif btype in ("bullets", "list", "bullet_list", "numbered_list"):
            ordered = bool(blk.get("ordered")) or btype == "numbered_list"
            style = "List Number" if ordered else "List Bullet"
            for item in blk.get("items") or []:
                doc.add_paragraph(str(item), style=style)
        elif btype == "table":
            _add_table(blk.get("headers") or [], blk.get("rows") or [])
        elif btype == "image":
            img_file = _resolve_embedded_image(str(blk.get("path") or ""), image_roots)
            w_in = float(blk.get("width_inches") or 5.5)
            doc.add_picture(str(img_file), width=Inches(max(1.0, min(6.5, w_in))))
            if blk.get("caption"):
                cap = doc.add_paragraph(str(blk["caption"]))
                for r in cap.runs:
                    r.italic = True
                    r.font.size = Pt(9.5)
            images_added += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return {"tables": tables_added, "images": images_added}


def _create_xlsx_sync(output_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise OfficeToolError("openpyxl is not installed. Run: pip install openpyxl") from exc

    wb = openpyxl.Workbook()
    sheets = spec.get("sheets")
    if not isinstance(sheets, list) or not sheets:
        sheets = [
            {
                "name": str(spec.get("sheet_name") or spec.get("title") or "Sheet1")[:31],
                "headers": spec.get("headers") or [],
                "rows": spec.get("rows") or [],
            }
        ]

    header_fill = PatternFill(start_color="1E3A1C", end_color="1E3A1C", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    thin = Side(style="thin", color="CBD5E1")
    cell_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    sheet_names_created: list[str] = []
    for idx, sh in enumerate(sheets):
        if not isinstance(sh, dict):
            continue
        raw_name = str(sh.get("name") or f"Sheet{idx + 1}").strip()
        # Excel forbids : \ / ? * [ ] in sheet names and caps length at 31 chars
        for bad_ch in (":", "\\", "/", "?", "*", "[", "]"):
            raw_name = raw_name.replace(bad_ch, "_")
        safe_name = (raw_name or f"Sheet{idx + 1}")[:31]

        ws = wb.active if idx == 0 else wb.create_sheet(title=safe_name)
        ws.title = safe_name
        sheet_names_created.append(safe_name)

        headers = sh.get("headers") or []
        rows = sh.get("rows") or []
        row_offset = 1

        if headers:
            for c_i, h_val in enumerate(headers, start=1):
                cell = ws.cell(row=1, column=c_i, value=h_val)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="left", vertical="center")
                cell.border = cell_border
            ws.freeze_panes = "A2"
            row_offset = 2

        for r_i, row_data in enumerate(rows, start=row_offset):
            if not isinstance(row_data, (list, tuple)):
                row_data = [row_data]
            for c_i, val in enumerate(row_data, start=1):
                cell = ws.cell(row=r_i, column=c_i, value=val)
                cell.border = cell_border

        # Auto-fit column widths gracefully
        for col_idx in range(1, (ws.max_column or 0) + 1):
            max_len = 10
            for r_idx in range(1, (ws.max_row or 0) + 1):
                v = ws.cell(r_idx, col_idx).value
                if v is not None:
                    max_len = max(max_len, min(48, len(str(v)) + 3))
            ws.column_dimensions[get_column_letter(col_idx)].width = max_len

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(output_path))
    return {"sheets": sheet_names_created}


def _create_pptx_sync(output_path: Path, spec: dict[str, Any], image_roots: list[Path]) -> dict[str, Any]:
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except ImportError as exc:
        raise OfficeToolError("python-pptx is not installed. Run: pip install python-pptx") from exc

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slides_spec = spec.get("slides")
    if not isinstance(slides_spec, list) or not slides_spec:
        slides_spec = [
            {
                "title": str(spec.get("title") or "Presentation"),
                "subtitle": str(spec.get("subtitle") or ""),
            }
        ]

    for idx, sl in enumerate(slides_spec):
        if not isinstance(sl, dict):
            continue
        title = str(sl.get("title") or "").strip()
        subtitle = str(sl.get("subtitle") or "").strip()
        bullets = sl.get("bullets") or []
        body_text = str(sl.get("text") or "").strip()
        table_spec = sl.get("table")
        image_spec = sl.get("image")

        is_cover = idx == 0 and subtitle and not bullets and not table_spec and not image_spec
        layout = prs.slide_layouts[0] if is_cover else prs.slide_layouts[5]
        slide = prs.slides.add_slide(layout)

        if slide.shapes.title:
            slide.shapes.title.text = title
            for p in slide.shapes.title.text_frame.paragraphs:
                p.font.bold = True
                p.font.size = Pt(36 if is_cover else 28)

        if is_cover:
            if len(slide.placeholders) > 1:
                slide.placeholders[1].text = subtitle
            continue

        top_cursor = 1.6
        if subtitle:
            tb_sub = slide.shapes.add_textbox(Inches(0.75), Inches(top_cursor), Inches(11.8), Inches(0.6))
            p_sub = tb_sub.text_frame.paragraphs[0]
            p_sub.text = subtitle
            p_sub.font.size = Pt(18)
            p_sub.font.color.rgb = RGBColor(0x55, 0x60, 0x55)
            top_cursor += 0.65

        has_image = bool(image_spec)
        content_width = 6.2 if has_image else 11.8

        if bullets or body_text:
            tb = slide.shapes.add_textbox(Inches(0.75), Inches(top_cursor), Inches(content_width), Inches(4.5))
            tf = tb.text_frame
            tf.word_wrap = True
            first = True
            if body_text:
                p = tf.paragraphs[0]
                p.text = body_text
                p.font.size = Pt(18)
                first = False
            for b in bullets:
                p = tf.paragraphs[0] if first else tf.add_paragraph()
                first = False
                p.text = f"• {b}"
                p.font.size = Pt(18)
                p.space_after = Pt(8)
            top_cursor += 2.6 if table_spec else 0.0

        if isinstance(table_spec, dict):
            headers = table_spec.get("headers") or []
            rows = table_spec.get("rows") or []
            all_rows = ([headers] if headers else []) + list(rows)
            if all_rows:
                ncols = max(len(r) for r in all_rows)
                nrows = len(all_rows)
                tbl_shape = slide.shapes.add_table(
                    nrows, ncols, Inches(0.75), Inches(min(top_cursor, 4.2)), Inches(content_width), Inches(2.4)
                )
                tbl = tbl_shape.table
                for r_i, row_data in enumerate(all_rows):
                    for c_i in range(ncols):
                        val = str(row_data[c_i]) if c_i < len(row_data) and row_data[c_i] is not None else ""
                        cell = tbl.cell(r_i, c_i)
                        cell.text = val
                        for p in cell.text_frame.paragraphs:
                            p.font.size = Pt(13)
                            if headers and r_i == 0:
                                p.font.bold = True

        if image_spec:
            img_dict = image_spec if isinstance(image_spec, dict) else {"path": str(image_spec)}
            img_file = _resolve_embedded_image(str(img_dict.get("path") or ""), image_roots)
            left_in = float(img_dict.get("left") or (7.2 if (bullets or body_text or table_spec) else 2.2))
            top_in = float(img_dict.get("top") or 1.6)
            width_in = float(img_dict.get("width") or 5.4)
            slide.shapes.add_picture(str(img_file), Inches(left_in), Inches(top_in), width=Inches(width_in))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return {"slides": len(prs.slides)}


def _create_vsdx_sync(output_path: Path, spec: dict[str, Any], search_roots: list[Path]) -> dict[str, Any]:
    try:
        from vsdx import VisioFile
    except ImportError as exc:
        raise OfficeToolError("vsdx is not installed. Run: pip install vsdx") from exc

    template_raw = str(spec.get("template_path") or spec.get("template") or "").strip()
    if not template_raw:
        raise OfficeToolError(
            "Creating a Visio (.vsdx) file from scratch without an existing template is not supported by the "
            "Python `vsdx` library. Provide `template_path` pointing to an existing `.vsdx` in your workspace, "
            "or render a crisp diagram/flowchart as PNG/PDF via `<render_html>` with inline SVG."
        )

    template_path = _resolve_embedded_image(template_raw, search_roots)
    edits = spec.get("edits") or []
    context = spec.get("context") or {}
    shapes_edits = spec.get("shapes") or []

    updated_shapes = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with VisioFile(str(template_path)) as vis:
        if isinstance(context, dict) and context:
            vis.apply_text_context(context)
            updated_shapes += len(context)

        for page in vis.pages:
            for shape in getattr(page, "all_shapes", None) or getattr(page, "child_shapes", None) or []:
                cur_text = getattr(shape, "text", None) or ""
                shape_id = str(getattr(shape, "ID", "") or "")
                for ed in edits:
                    if isinstance(ed, dict) and ed.get("find") and str(ed["find"]) in cur_text:
                        shape.text = cur_text.replace(str(ed["find"]), str(ed.get("replace", "")))
                        cur_text = shape.text or ""
                        updated_shapes += 1
                for se in shapes_edits:
                    if isinstance(se, dict) and str(se.get("id", "")) == shape_id and "text" in se:
                        shape.text = str(se["text"])
                        updated_shapes += 1

        vis.save_vsdx(str(output_path))

    return {"template": template_path.name, "updated_shapes": updated_shapes}


def _create_office_sync(
    fmt: str,
    output_path: Path,
    spec: dict[str, Any],
    image_roots: list[Path],
) -> dict[str, Any]:
    started = time.monotonic()
    if fmt == "docx":
        details = _create_docx_sync(output_path, spec, image_roots)
    elif fmt == "xlsx":
        details = _create_xlsx_sync(output_path, spec)
    elif fmt == "pptx":
        details = _create_pptx_sync(output_path, spec, image_roots)
    elif fmt == "vsdx":
        details = _create_vsdx_sync(output_path, spec, image_roots)
    else:
        raise OfficeToolError(f"Unsupported format: {fmt}")

    return {
        "path": str(output_path),
        "filename": output_path.name,
        "format": fmt,
        "size_bytes": output_path.stat().st_size,
        "bytes_written": output_path.stat().st_size,
        "details": details,
        "duration_ms": int((time.monotonic() - started) * 1000),
    }


async def read_office_document(
    file_path: Path,
    *,
    fmt: str | None = None,
    max_chars: int = 24000,
) -> dict[str, Any]:
    """Read a native .docx/.xlsx/.pptx/.vsdx file into structured Markdown asynchronously."""
    if not file_path.exists() or not file_path.is_file():
        raise OfficeToolError(f"Office file not found: {file_path}")
    resolved_fmt = normalize_office_format(fmt, file_path)
    result = await asyncio.to_thread(_read_office_sync, file_path, resolved_fmt, max_chars)
    record_debug(
        "office_tools",
        f"Read {result['filename']} ({resolved_fmt.upper()}, {result['size_bytes']} B) in {result['duration_ms']}ms",
        level="INFO",
        details={"filename": result["filename"], "format": resolved_fmt, "summary": result["summary"]},
    )
    return result


_FENCE_START_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\r?\n?")
_FENCE_END_RE = re.compile(r"\r?\n?\s*```\s*$")


def _strip_markdown_fences(raw: str) -> str:
    """Trim whitespace and strip an optional surrounding markdown code fence."""
    text = raw.strip()
    if text.startswith("```"):
        text = _FENCE_START_RE.sub("", text, count=1)
        text = _FENCE_END_RE.sub("", text, count=1)
        text = text.strip()
    return text


def _office_json_rule_for_error(msg: str) -> str:
    """Return a concise, plain rule tailored to a JSON parser/validation error."""
    low = (msg or "").lower()
    if "extra data" in low:
        return "Output exactly ONE JSON object inside <create_office>...</create_office> with no text after '}'."
    if "expecting ',' delimiter" in low:
        return "Add the missing comma ',' between object properties or array items."
    if "expecting ':' delimiter" in low:
        return "Add the missing colon ':' between each JSON key and its value."
    if "expecting property name" in low:
        return "Enclose every JSON key in double quotes (\") and remove any trailing comma before '}' or ']'."
    if "unterminated string" in low:
        return "Close every string with a double quote (\") and escape inner quotes as \\\"."
    if "expecting value" in low:
        return "Provide a valid JSON value (string, number, array, object, true, false, or null) after ':' or ','."
    if "empty json" in low or "no json object" in low:
        return "Output a single valid JSON object starting with '{' and ending with '}' inside <create_office>...</create_office>."
    return "Fix the JSON syntax so <create_office>...</create_office> contains exactly one valid JSON object."


def _snippet_around_pos(text: str, pos: int, radius: int = 60) -> str:
    """Build a short single-line snippet marking the failing character position."""
    safe_pos = max(0, min(pos, len(text)))
    start = max(0, safe_pos - radius)
    end = min(len(text), safe_pos + radius)
    before = text[start:safe_pos].replace("\r", "\\r").replace("\n", "\\n")
    after = text[safe_pos:end].replace("\r", "\\r").replace("\n", "\\n")
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{before}<<<ERROR HERE>>>{after}{suffix}"


def parse_office_spec_json(raw: str) -> dict[str, Any]:
    """Parse a <create_office> JSON spec tolerantly using raw_decode on the first '{'.

    Strips markdown fences and ignores trailing prose/text after the closing '}'.
    Raises OfficeToolError with line/column, snippet, and a plain fix rule on failure.
    """
    cleaned = _strip_markdown_fences(raw)
    if not cleaned:
        raise OfficeToolError(
            "Empty JSON specification passed to <create_office>. "
            f"Rule: {_office_json_rule_for_error('empty json')}"
        )

    start_idx = cleaned.find("{")
    if start_idx == -1:
        raise OfficeToolError(
            "No JSON object found in <create_office> (expected '{'). "
            f"Rule: {_office_json_rule_for_error('no json object')}"
        )

    decoder = json.JSONDecoder(strict=False)
    try:
        parsed, _end_idx = decoder.raw_decode(cleaned, start_idx)
    except json.JSONDecodeError as exc:
        snippet = _snippet_around_pos(cleaned, exc.pos)
        rule = _office_json_rule_for_error(exc.msg)
        raise OfficeToolError(
            f"Invalid JSON in <create_office>: {exc.msg} at line {exc.lineno}, col {exc.colno}. "
            f"Snippet: {snippet} | Rule: {rule}"
        ) from exc

    if not isinstance(parsed, dict):
        raise OfficeToolError(
            "<create_office> JSON specification must be a JSON object. "
            f"Rule: {_office_json_rule_for_error('no json object')}"
        )
    return parsed


def format_office_correction_prompt(tool_error: str, fmt: str = "", path: str = "") -> str:
    """Build a short, concrete self-correction prompt for a failed <create_office> call."""
    attrs: list[str] = []
    clean_fmt = str(fmt or "").strip().lower().lstrip(".")
    clean_path = str(path or "").strip()
    if clean_fmt:
        attrs.append(f'format="{clean_fmt}"')
    if clean_path:
        attrs.append(f'path="{clean_path}"')
    open_tag = f"<create_office {' '.join(attrs)}>" if attrs else "<create_office>"
    rule = _office_json_rule_for_error(tool_error)
    lines = [
        f"Your previous <create_office> call failed and the file was NOT created.",
        f"Error: {tool_error}",
    ]
    if "Rule:" not in tool_error:
        lines.append(f"Rule: {rule}")
    lines.append(
        f"Reply ONLY with the fixed {open_tag}{{...}}</create_office> block "
        "(one valid JSON object, no markdown fences, no text before or after)."
    )
    return "\n".join(lines)


async def create_office_document(
    *,
    fmt: str | None,
    output_path: Path,
    spec: dict[str, Any] | str,
    image_roots: list[Path],
) -> dict[str, Any]:
    """Create a native .docx/.xlsx/.pptx/.vsdx document from a structured JSON spec asynchronously."""
    resolved_fmt = normalize_office_format(fmt, output_path)
    if isinstance(spec, str):
        spec_dict = parse_office_spec_json(spec)
    elif isinstance(spec, dict):
        spec_dict = spec
    else:
        raise OfficeToolError("<create_office> specification must be a JSON object.")

    result = await asyncio.to_thread(_create_office_sync, resolved_fmt, output_path, spec_dict, image_roots)
    record_debug(
        "office_tools",
        f"Created {result['filename']} ({resolved_fmt.upper()}, {result['size_bytes']} B) in {result['duration_ms']}ms",
        level="INFO",
        details={
            "filename": result["filename"],
            "format": resolved_fmt,
            "size_bytes": result["size_bytes"],
            "details": result["details"],
        },
    )
    return result
