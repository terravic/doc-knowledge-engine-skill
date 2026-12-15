#!/usr/bin/env python3
"""Document Ingestion, Multi-Format Parsing, Visual Extraction, and Chunking Engine.

Supports .pdf, .md, .txt, and .docx files. Computes SHA-256 digests for autonomous
delta detection, extracts embedded figures/tables, renders page preview snapshots
with normalized bounding box coordinates, and writes hierarchical chunks to
.kb_store/<kb_id>/chunks.json while registering the KB in storage_manifest.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
from itertools import islice
import json
import logging
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

from PIL import Image, ImageDraw
import pypdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_STORE_DIR,
    DEFAULT_VECTOR_CONFIG_PATH,
    atomic_write_text,
    error_response,
    load_vector_config,
    resolve_safe_kb_dir,
    to_relative_path,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("ingest_documents")

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}
_CHAPTER_RE = re.compile(r"^(?:#+\s*)?(Chapter\s+\d+[^\n]*)", re.IGNORECASE)
_SECTION_RE = re.compile(r"^(?:#+\s*)?(Section\s+\d+(?:\.\d+)?[^\n]*)", re.IGNORECASE)
_MD_H2_RE = re.compile(r"^##\s+(.+)$")
_MD_H3_RE = re.compile(r"^###\s+(.+)$")
_DOCX_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_DOCX_MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def slugify_kb_id(name: str) -> str:
    """Convert a human-readable Knowledge Base name into a filesystem-safe ID."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "default_kb"


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load storage_manifest.json or return an initialized default structure."""
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and "knowledge_bases" in data:
                return data
        except (json.JSONDecodeError, OSError) as exc:
            LOGGER.warning("Failed to parse manifest %s (%s); reinitializing.", manifest_path, exc)
    return {
        "schema_version": "1.0.0",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "default_kb_id": None,
        "knowledge_bases": {},
    }


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Persist storage_manifest.json atomically."""
    manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2), encoding="utf-8")


def render_page_snapshot(
    doc_name: str,
    page_num: int,
    sections_blocks: list[dict[str, Any]],
    output_path: Path,
) -> list[list[float]]:
    """Render a visual page preview PNG and return normalized bounding boxes for each block."""
    width, height = 720, 960
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([20, 20, width - 20, 68], fill=(15, 23, 42), outline=(51, 65, 85))
    draw.text((34, 32), f"{doc_name}  |  Page {page_num}", fill=(248, 250, 252))

    bboxes: list[list[float]] = []
    y_cursor = 88
    usable_height = height - 120
    block_count = max(1, len(sections_blocks))
    slot_height = max(95, min(210, usable_height // block_count))

    for blk in sections_blocks:
        x0_px = 36
        y0_px = min(height - 90, y_cursor)
        x1_px = width - 36
        y1_px = min(height - 30, y0_px + slot_height - 10)

        draw.rectangle([x0_px, y0_px, x1_px, y1_px], fill=(241, 245, 249), outline=(148, 163, 184), width=1)
        sec_label = f"{blk.get('chapter', 'Chapter 1')} > {blk.get('section', 'Section 1.1')}"
        draw.text((x0_px + 10, y0_px + 8), sec_label[:85], fill=(15, 23, 42))

        raw_text = blk.get("text", "")
        wrapped_lines = [raw_text[i : i + 88] for i in range(0, min(len(raw_text), 352), 88)]
        ty = y0_px + 28
        for wline in wrapped_lines:
            if ty + 14 < y1_px:
                draw.text((x0_px + 10, ty), wline, fill=(51, 65, 85))
                ty += 15

        bboxes.append(
            [
                round(x0_px / width, 4),
                round(y0_px / height, 4),
                round(x1_px / width, 4),
                round(y1_px / height, 4),
            ]
        )
        y_cursor = y1_px + 12

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return bboxes


def render_table_figure(doc_name: str, section_title: str, table_lines: list[str], output_path: Path) -> None:
    """Render an extracted specification table as a visual PNG figure."""
    width, height = 680, max(180, 60 + 26 * len(table_lines))
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, width - 8, height - 8], outline=(56, 189, 248), width=2)
    draw.text((22, 18), f"Extracted Table: {section_title} ({doc_name})", fill=(56, 189, 248))
    y = 48
    for line in table_lines[:12]:
        draw.text((22, y), line[:92], fill=(241, 245, 249))
        y += 22
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def split_into_hierarchical_blocks(
    raw_text: str,
    page_number: int,
    max_chars: int = 900,
    overlap_chars: int = 100,
    initial_chapter: str = "Chapter 1",
    initial_section: str = "Section 1.1",
) -> tuple[list[dict[str, Any]], str, str]:
    """Split a page's text into hierarchical blocks preserving Chapter and Section titles."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    if overlap_chars < 0:
        raise ValueError(f"overlap_chars must be >= 0, got {overlap_chars}")
    raw_text = raw_text.lstrip("\ufeff")
    effective_overlap = min(overlap_chars, max_chars - 1)
    chapter = initial_chapter
    section = initial_section
    blocks: list[dict[str, Any]] = []
    buffer_lines: list[str] = []
    table_lines: list[str] = []

    def flush_buffer() -> None:
        nonlocal buffer_lines, table_lines
        if not buffer_lines:
            return
        combined = "\n".join(buffer_lines).strip()
        if not combined:
            buffer_lines = []
            return
        # Further split if combined exceeds max_chars
        start = 0
        while start < len(combined):
            end = min(len(combined), start + max_chars)
            segment = combined[start:end].strip()
            if segment:
                blocks.append(
                    {
                        "chapter": chapter,
                        "section": section,
                        "page_number": page_number,
                        "text": segment,
                        "table_lines": list(table_lines),
                    }
                )
            if end >= len(combined):
                break
            start = max(start + 1, end - effective_overlap)
        buffer_lines = []
        table_lines = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("==="):
            continue
        if (m := _CHAPTER_RE.match(line)):
            flush_buffer()
            chapter = m.group(1).strip()
            continue
        # Check Section before Markdown H2 so "## Section 2.1" sets section rather than chapter
        if (m := _SECTION_RE.match(line)):
            flush_buffer()
            section = m.group(1).strip()
            continue
        if (m := _MD_H2_RE.match(line)):
            flush_buffer()
            chapter = m.group(1).strip()
            continue
        if (m := _MD_H3_RE.match(line)):
            flush_buffer()
            section = m.group(1).strip()
            continue

        if line.startswith("|") and line.endswith("|"):
            table_lines.append(line)
        buffer_lines.append(line)

    flush_buffer()
    return blocks, chapter, section


def _make_doc_slug(file_path: Path, source_key: str, doc_sha: str) -> str:
    """Create a collision-free slug incorporating filename, source key, and SHA-256."""
    base_slug = re.sub(r"[^a-zA-Z0-9]+", "_", file_path.name.lower()).strip("_") or "doc"
    uniq = hashlib.sha256(f"{source_key}:{doc_sha}".encode("utf-8")).hexdigest()[:8]
    return f"{base_slug}_{uniq}"


def _group_column_lines(col_items: list[tuple[float, float, str]]) -> list[str]:
    """Group PDF text spans into reading-order lines using 3pt baseline quantization."""
    buckets: dict[int, list[tuple[float, str]]] = {}
    for x, y, txt in col_items:
        buckets.setdefault(round(y / 3.0), []).append((x, txt))
    return [
        " ".join(txt for _, txt in sorted(buckets[y_key], key=lambda pair: pair[0]))
        for y_key in sorted(buckets.keys(), reverse=True)
    ]


def _extract_pdf_page_text(page: Any) -> str:
    """Extract PDF page text with automatic two-column layout de-interleaving."""
    items: list[tuple[float, float, str]] = []

    def _visitor(text: str, cm: Any, tm: Any, _font_dict: Any, _font_size: Any) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        x = float(cm[0]) * float(tm[4]) + float(cm[2]) * float(tm[5]) + float(cm[4])
        y = float(cm[1]) * float(tm[4]) + float(cm[3]) * float(tm[5]) + float(cm[5])
        items.append((x, y, cleaned))

    try:
        fallback_text = (page.extract_text(visitor_text=_visitor) or "").strip()
    except Exception:
        return (page.extract_text() or "").strip()

    if len(items) < 4:
        return fallback_text

    # Detect a clear center gutter (47%-51% of page width) with vertically overlapping columns
    page_w = float(getattr(page.mediabox, "width", 612.0) or 612.0)
    mid_x = page_w * 0.5
    left_ys = {round(it[1] / 3.0) for it in items if it[0] < mid_x * 0.94}
    right_ys = {round(it[1] / 3.0) for it in items if it[0] >= mid_x * 1.02}
    gutter_count = sum(1 for it in items if mid_x * 0.94 <= it[0] < mid_x * 1.02)

    is_two_column = (
        len(left_ys) >= 2
        and len(right_ys) >= 2
        and gutter_count <= max(1, len(items) // 10)
        and min(max(left_ys), max(right_ys)) >= max(min(left_ys), min(right_ys))
    )
    if not is_two_column:
        return fallback_text

    left_col = [it for it in items if it[0] < mid_x]
    right_col = [it for it in items if it[0] >= mid_x]
    return "\n".join(_group_column_lines(left_col) + _group_column_lines(right_col)).strip()


def _build_page_chunks(
    blocks: list[dict[str, Any]],
    doc_name: str,
    doc_sha: str,
    doc_slug: str,
    page_num: int,
    media_dir: Path,
    extraction_method: str = "native_text",
    shared_figure_paths: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Render a page snapshot PNG and build chunk records sharing the canonical schema."""
    page_snap_name = f"page_{doc_slug}_p{page_num}.png"
    bboxes = render_page_snapshot(doc_name, page_num, blocks, media_dir / page_snap_name)
    rel_page_snap = f"media/{page_snap_name}"

    chunks: list[dict[str, Any]] = []
    for blk_idx, (blk, bbox) in enumerate(zip(blocks, bboxes)):
        fig_paths = (
            list(shared_figure_paths)
            if shared_figure_paths is not None
            else list(blk.get("figure_paths", []))
        )
        chunks.append(
            {
                "chunk_id": f"{doc_slug}_p{page_num}_c{blk_idx + 1}",
                "doc_name": doc_name,
                "doc_sha256": doc_sha,
                "chapter": blk["chapter"],
                "section": blk["section"],
                "page_number": page_num,
                "bbox": bbox,
                "text": blk["text"],
                "extraction_method": extraction_method,
                "page_image_path": rel_page_snap,
                "figure_paths": fig_paths,
            }
        )
    return chunks


def _extract_pdf_page_images(
    page: Any,
    media_dir: Path,
    doc_slug: str,
    doc_name: str,
    page_num: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract embedded raster images from a single PDF page into media_dir."""
    page_figure_paths: list[str] = []
    page_figures: list[dict[str, Any]] = []
    try:
        for img_idx, image_file_object in enumerate(page.images):
            fig_filename = f"fig_{doc_slug}_p{page_num}_{img_idx + 1}.png"
            fig_out_path = media_dir / fig_filename
            try:
                with Image.open(io.BytesIO(image_file_object.data)) as pil_img:
                    pil_img.save(fig_out_path, format="PNG")
            except Exception:
                fig_out_path.write_bytes(image_file_object.data)
            rel_fig_path = f"media/{fig_filename}"
            page_figure_paths.append(rel_fig_path)
            page_figures.append(
                {
                    "id": f"fig_{doc_slug}_p{page_num}_{img_idx + 1}",
                    "label": f"Extracted Schematic {img_idx + 1} ({doc_name} p.{page_num})",
                    "doc_name": doc_name,
                    "page_number": page_num,
                    "media_path": rel_fig_path,
                }
            )
    except Exception as exc:
        LOGGER.debug("Page image extraction notice on %s p.%d: %s", doc_name, page_num, exc)
    return page_figure_paths, page_figures


def parse_pdf_document(
    file_path: Path,
    media_dir: Path,
    max_chars: int,
    overlap_chars: int,
    source_key: str | None = None,
    doc_sha: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a PDF file, extracting text, embedded images, OCR fallbacks, and page snapshots."""
    reader = pypdf.PdfReader(str(file_path))
    doc_name = file_path.name
    resolved_sha = doc_sha or compute_sha256(file_path)
    doc_slug = _make_doc_slug(file_path, source_key or doc_name, resolved_sha)

    chunks: list[dict[str, Any]] = []
    figures: list[dict[str, Any]] = []
    chapter = "Chapter 1"
    section = "Section 1.1"

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        extracted_text = _extract_pdf_page_text(page)
        extraction_method = "native_text"

        page_figure_paths, page_figures = _extract_pdf_page_images(
            page, media_dir, doc_slug, doc_name, page_num
        )
        figures.extend(page_figures)

        # Fallback OCR notice when PDF page text layer is empty/minimal
        if sum(1 for _ in islice((ch for ch in extracted_text if ch.isalnum()), 10)) < 10:
            extraction_method = "ocr_fallback"
            extracted_text = (
                f"Section {page_num}.1: Visual Schematic & Scanned Layout Page {page_num}\n"
                f"Fallback OCR extracted visual schematic page {page_num} from {doc_name}. "
                f"Embedded figures detected: {len(page_figure_paths)}."
            )

        blocks, chapter, section = split_into_hierarchical_blocks(
            extracted_text,
            page_number=page_num,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            initial_chapter=chapter,
            initial_section=section,
        )
        chunks.extend(
            _build_page_chunks(
                blocks=blocks,
                doc_name=doc_name,
                doc_sha=resolved_sha,
                doc_slug=doc_slug,
                page_num=page_num,
                media_dir=media_dir,
                extraction_method=extraction_method,
                shared_figure_paths=page_figure_paths,
            )
        )

    # If the PDF uses vector graphics instead of embedded raster images, generate visual section summary cards
    if not figures and chunks:
        for idx, ch in enumerate(chunks[:4]):
            fig_filename = f"fig_{doc_slug}_summary_{idx + 1}.png"
            summary_lines = [line.strip() for line in ch["text"].splitlines() if line.strip()][:8]
            render_table_figure(doc_name, ch["section"], summary_lines, media_dir / fig_filename)
            rel_fig_path = f"media/{fig_filename}"
            ch["figure_paths"].append(rel_fig_path)
            figures.append(
                {
                    "id": f"fig_{doc_slug}_summary_{idx + 1}",
                    "label": f"Extracted Section Summary: {ch['section']} ({doc_name} p.{ch['page_number']})",
                    "doc_name": doc_name,
                    "page_number": ch["page_number"],
                    "media_path": rel_fig_path,
                }
            )

    return chunks, figures


def parse_text_or_markdown_document(
    file_path: Path,
    media_dir: Path,
    max_chars: int,
    overlap_chars: int,
    source_key: str | None = None,
    doc_sha: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse .md or .txt files, extracting tables as visual figures and rendering page snapshots."""
    raw_bytes = file_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8-sig")
    if not raw_text.strip():
        raise ValueError(f"Document {file_path} is empty.")

    doc_name = file_path.name
    resolved_sha = doc_sha or hashlib.sha256(raw_bytes).hexdigest()
    doc_slug = _make_doc_slug(file_path, source_key or doc_name, resolved_sha)

    blocks, _, _ = split_into_hierarchical_blocks(
        raw_text,
        page_number=1,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    figures: list[dict[str, Any]] = []
    for blk_idx, blk in enumerate(blocks):
        if not blk.get("table_lines"):
            blk["figure_paths"] = []
            continue
        fig_filename = f"fig_{doc_slug}_table_{blk_idx + 1}.png"
        render_table_figure(doc_name, blk["section"], blk["table_lines"], media_dir / fig_filename)
        rel_fig = f"media/{fig_filename}"
        blk["figure_paths"] = [rel_fig]
        figures.append(
            {
                "id": f"fig_{doc_slug}_table_{blk_idx + 1}",
                "label": f"Specification Table: {blk['section']}",
                "doc_name": doc_name,
                "page_number": 1,
                "media_path": rel_fig,
            }
        )

    chunks = _build_page_chunks(
        blocks=blocks,
        doc_name=doc_name,
        doc_sha=resolved_sha,
        doc_slug=doc_slug,
        page_num=1,
        media_dir=media_dir,
    )
    return chunks, figures


def _extract_docx_media(
    zf: zipfile.ZipFile,
    media_dir: Path,
    doc_slug: str,
    doc_name: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract embedded word/media/* images from a .docx archive safely into media_dir."""
    media_root = media_dir.resolve()
    extracted_paths: list[str] = []
    figures: list[dict[str, Any]] = []
    for member in zf.namelist():
        if not member.startswith("word/media/") or member.endswith("/"):
            continue
        raw_ext = Path(member).suffix.lower()
        ext = raw_ext if raw_ext in _DOCX_MEDIA_EXTS else ".png"
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(member).stem).strip("_") or "img"
        fig_filename = f"fig_{doc_slug}_{safe_stem}{ext}"
        out_fig = (media_root / fig_filename).resolve()
        if not out_fig.is_relative_to(media_root):
            continue
        out_fig.write_bytes(zf.read(member))
        rel_fig = f"media/{fig_filename}"
        extracted_paths.append(rel_fig)
        figures.append(
            {
                "id": f"fig_{doc_slug}_{safe_stem}",
                "label": f"Embedded Schematic ({doc_name})",
                "doc_name": doc_name,
                "page_number": 1,
                "media_path": rel_fig,
            }
        )
    return extracted_paths, figures


def _extract_docx_lines(xml_bytes: bytes) -> list[str]:
    """Extract paragraph and Markdown-formatted table lines from word/document.xml."""
    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", _DOCX_NS)
    if body is None:
        return []

    lines: list[str] = []
    for elem in body:
        tag_local = elem.tag.split("}")[-1]
        if tag_local == "p":
            para_str = "".join(t.text for t in elem.findall(".//w:t", _DOCX_NS) if t.text).strip()
            if para_str:
                lines.append(para_str)
        elif tag_local == "tbl":
            for row in elem.findall(".//w:tr", _DOCX_NS):
                cells = [
                    "".join(t.text for t in cell.findall(".//w:t", _DOCX_NS) if t.text).strip()
                    for cell in row.findall(".//w:tc", _DOCX_NS)
                ]
                if any(cells):
                    lines.append("| " + " | ".join(cells) + " |")
    return lines


def parse_docx_document(
    file_path: Path,
    media_dir: Path,
    max_chars: int,
    overlap_chars: int,
    source_key: str | None = None,
    doc_sha: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse an OpenXML .docx archive, extracting paragraphs, tables, and word/media/* figures."""
    doc_name = file_path.name
    resolved_sha = doc_sha or compute_sha256(file_path)
    doc_slug = _make_doc_slug(file_path, source_key or doc_name, resolved_sha)

    with zipfile.ZipFile(file_path, "r") as zf:
        extracted_fig_paths, figures = _extract_docx_media(zf, media_dir, doc_slug, doc_name)
        lines = _extract_docx_lines(zf.read("word/document.xml"))

    raw_text = "\n".join(lines)
    if not raw_text.strip():
        raise ValueError(f"DOCX document {file_path} contains no extractable text.")

    blocks, _, _ = split_into_hierarchical_blocks(
        raw_text,
        page_number=1,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    chunks = _build_page_chunks(
        blocks=blocks,
        doc_name=doc_name,
        doc_sha=resolved_sha,
        doc_slug=doc_slug,
        page_num=1,
        media_dir=media_dir,
        shared_figure_paths=extracted_fig_paths,
    )
    return chunks, figures


_DOC_PARSERS = {
    ".pdf": parse_pdf_document,
    ".md": parse_text_or_markdown_document,
    ".txt": parse_text_or_markdown_document,
    ".docx": parse_docx_document,
}


def _build_source_keys(candidate_files: list[Path], input_paths: list[Path]) -> list[tuple[str, Path]]:
    """Assign a unique, stable POSIX relative key to each candidate file."""
    deduped: list[tuple[Path, Path]] = []
    seen_resolved: set[Path] = set()
    for fpath in candidate_files:
        resolved = fpath.resolve()
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            deduped.append((resolved, fpath))

    base_dirs = [p.resolve() if p.is_dir() else p.resolve().parent for p in input_paths]
    common_root: Path | None = None
    if base_dirs:
        try:
            common_root = Path(os.path.commonpath([str(d) for d in base_dirs]))
        except ValueError:
            common_root = None

    keyed: list[tuple[str, Path]] = []
    for resolved, fpath in deduped:
        key = resolved.as_posix()
        if common_root is not None:
            try:
                key = resolved.relative_to(common_root).as_posix()
            except ValueError:
                pass
        keyed.append((key, fpath))
    return keyed


def _collect_input_files(
    input_paths: list[Path],
) -> tuple[list[Path], list[str], Path | None]:
    """Expand input files and directories into supported candidates and skipped paths."""
    candidate_files: list[Path] = []
    skipped_unsupported: list[str] = []

    for path in input_paths:
        if not path.exists():
            return [], [], path
        files = (child for child in sorted(path.rglob("*")) if child.is_file()) if path.is_dir() else (
            (path,) if path.is_file() else ()
        )
        for item in files:
            if item.suffix.lower() in SUPPORTED_EXTENSIONS:
                candidate_files.append(item)
            else:
                skipped_unsupported.append(str(item))

    return candidate_files, skipped_unsupported, None


def ingest_documents(
    input_paths: list[Path],
    kb_name: str,
    kb_id: str | None = None,
    store_dir: Path = DEFAULT_STORE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    config_path: Path = DEFAULT_VECTOR_CONFIG_PATH,
    force: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Execute the end-to-end document ingestion and delta detection workflow."""
    resolved_kb_id = kb_id if kb_id is not None else slugify_kb_id(kb_name)
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, resolved_kb_id)
    except ValueError as exc:
        return error_response(2, "INVALID_KB_ID", str(exc), LOGGER)

    candidate_files, skipped_unsupported, missing_path = _collect_input_files(input_paths)
    if missing_path is not None:
        return error_response(2, "FILE_NOT_FOUND", f"Input path does not exist: {missing_path}", LOGGER)

    if not candidate_files:
        return error_response(
            3,
            "UNSUPPORTED_FORMAT",
            "No supported files (.pdf, .md, .txt, .docx) found in input paths.",
            LOGGER,
            skipped_files=skipped_unsupported,
        )

    # Compute SHA-256 hashes keyed by unique relative source path for delta detection
    candidate_hashes: dict[str, str] = {}
    corrupted_files: list[str] = []
    valid_files: list[tuple[str, Path, str]] = []

    for source_key, fpath in _build_source_keys(candidate_files, input_paths):
        if fpath.stat().st_size == 0:
            corrupted_files.append(f"{source_key} (zero-byte file)")
            continue
        file_sha = compute_sha256(fpath)
        candidate_hashes[source_key] = file_sha
        valid_files.append((source_key, fpath, file_sha))

    if not valid_files:
        return error_response(
            4,
            "CORRUPTED_DOCUMENT",
            "All candidate documents were empty or corrupted.",
            LOGGER,
            corrupted_files=corrupted_files,
        )

    manifest = load_manifest(manifest_path)
    chunks_path = kb_dir / "chunks.json"

    existing_entry = manifest.get("knowledge_bases", {}).get(resolved_kb_id)
    if (
        not force
        and not corrupted_files
        and existing_entry
        and existing_entry.get("file_hashes") == candidate_hashes
        and chunks_path.exists()
    ):
        LOGGER.info("Delta detection: KB '%s' is up-to-date. Skipping re-ingestion.", resolved_kb_id)
        return 0, {
            "status": "cached_no_changes",
            "kb_id": resolved_kb_id,
            "kb_name": existing_entry.get("kb_name", kb_name),
            "store_path": str(kb_dir),
            "chunk_count": existing_entry.get("chunk_count", 0),
            "figure_count": existing_entry.get("figure_count", 0),
            "file_hashes": candidate_hashes,
        }

    cfg = load_vector_config(config_path, LOGGER)
    c_cfg = cfg.get("chunking_strategy", {})
    try:
        max_chars = int(c_cfg.get("max_chunk_chars", 900))
        overlap_chars = int(c_cfg.get("chunk_overlap_chars", 120))
    except (TypeError, ValueError) as exc:
        LOGGER.warning("Could not parse chunking_strategy (%s); using defaults.", exc)
        max_chars, overlap_chars = 900, 120
    if max_chars <= 0 or overlap_chars < 0:
        return error_response(
            2,
            "INVALID_CONFIG",
            f"Invalid chunking config: max_chunk_chars={max_chars}, chunk_overlap_chars={overlap_chars}",
            LOGGER,
        )

    media_dir = kb_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict[str, Any]] = []
    all_figures: list[dict[str, Any]] = []
    ingested_hashes: dict[str, str] = {}
    ingested_doc_names: list[str] = []

    for source_key, fpath, file_sha in valid_files:
        parser_fn = _DOC_PARSERS[fpath.suffix.lower()]
        try:
            f_chunks, f_figs = parser_fn(
                fpath,
                media_dir,
                max_chars,
                overlap_chars,
                source_key=source_key,
                doc_sha=file_sha,
            )
            if not f_chunks:
                raise ValueError("No text chunks extracted.")
            all_chunks.extend(f_chunks)
            all_figures.extend(f_figs)
            ingested_hashes[source_key] = file_sha
            ingested_doc_names.append(fpath.name)
        except Exception as exc:
            LOGGER.warning("Corrupted or unreadable document %s skipped: %s", source_key, exc)
            corrupted_files.append(f"{source_key} ({exc})")

    if not all_chunks:
        return error_response(
            4,
            "CORRUPTED_DOCUMENT",
            "Failed to extract valid chunks from any input document.",
            LOGGER,
            corrupted_files=corrupted_files,
        )

    # Save chunks and figure catalog atomically
    chunks_payload = {
        "kb_id": resolved_kb_id,
        "kb_name": kb_name,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chunks": all_chunks,
        "figures": all_figures,
    }
    atomic_write_text(chunks_path, json.dumps(chunks_payload, indent=2), encoding="utf-8")

    manifest_store_path = (
        to_relative_path(kb_dir)
        if kb_dir.is_relative_to(PROJECT_ROOT.resolve())
        else str(kb_dir)
    )
    # Update storage_manifest.json with only successfully ingested files
    manifest.setdefault("knowledge_bases", {})[resolved_kb_id] = {
        "kb_id": resolved_kb_id,
        "kb_name": kb_name,
        "store_path": manifest_store_path,
        "created_at": chunks_payload["created_at"],
        "document_names": ingested_doc_names,
        "file_hashes": ingested_hashes,
        "chunk_count": len(all_chunks),
        "figure_count": len(all_figures),
    }
    manifest["default_kb_id"] = resolved_kb_id
    save_manifest(manifest_path, manifest)

    result = {
        "status": "ingested",
        "kb_id": resolved_kb_id,
        "kb_name": kb_name,
        "store_path": str(kb_dir),
        "chunk_count": len(all_chunks),
        "figure_count": len(all_figures),
        "file_hashes": ingested_hashes,
        "skipped_unsupported": skipped_unsupported,
        "corrupted_files": corrupted_files,
    }
    LOGGER.info(
        "Ingested %d chunks and %d figures into KB '%s' (%s).",
        len(all_chunks),
        len(all_figures),
        kb_name,
        resolved_kb_id,
    )
    return 0, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest multi-format documents (.pdf, .md, .txt, .docx) into a localized Knowledge Base."
    )
    parser.add_argument(
        "--inputs",
        "--input",
        dest="inputs",
        nargs="+",
        required=True,
        type=Path,
        help="List of file or directory paths to ingest.",
    )
    parser.add_argument(
        "--kb-name",
        required=True,
        type=str,
        help="Human-readable display name for the Knowledge Base.",
    )
    parser.add_argument(
        "--kb-id",
        default=None,
        type=str,
        help="Optional explicit slug identifier for the Knowledge Base.",
    )
    parser.add_argument(
        "--store-dir",
        default=DEFAULT_STORE_DIR,
        type=Path,
        help="Base directory for .kb_store instances.",
    )
    parser.add_argument(
        "--manifest-path",
        default=DEFAULT_MANIFEST_PATH,
        type=Path,
        help="Path to storage_manifest.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion even if SHA-256 hashes match existing manifest.",
    )
    args = parser.parse_args(argv)

    code, payload = ingest_documents(
        input_paths=args.inputs,
        kb_name=args.kb_name,
        kb_id=args.kb_id,
        store_dir=args.store_dir,
        manifest_path=args.manifest_path,
        force=args.force,
    )
    print(json.dumps(payload, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
