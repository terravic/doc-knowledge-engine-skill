#!/usr/bin/env python3
"""Dynamic Visual Dashboard Generator (render_dashboard.py).

Injects grounded query results, rendered page snapshots with bounding box
coordinates, extracted schematic figures, and the 2-hop Knowledge Graph subgraph
into assets/dashboard_template.html to produce a standalone dashboard.html artifact.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_DASHBOARD_TEMPLATE_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_STORE_DIR,
    JsonLoadError,
    atomic_write_text,
    error_response,
    is_safe_id,
    load_json_object,
    resolve_project_file,
    resolve_safe_kb_dir,
    to_relative_path,
)
from scripts.llm_client import parse_bool
from scripts.query_engine import execute_query

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("render_dashboard")


_ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_SAFE_IMAGE_DATA_URI_PREFIXES = (
    "data:image/png;base64,",
    "data:image/jpeg;base64,",
    "data:image/webp;base64,",
)
_TEMPLATE_PLACEHOLDERS = (
    "{{KB_NAME}}",
    "{{KB_ID}}",
    "{{QUERY_ID}}",
    "{{TIMESTAMP}}",
    "{{STATUS_CLASS}}",
    "{{GROUNDING_STATUS}}",
    "{{TOP_SCORE}}",
    "{{USER_QUERY}}",
    "{{SYNTHESIZED_ANSWER}}",
    "{{DASHBOARD_JSON_PAYLOAD}}",
)
_TEMPLATE_PLACEHOLDER_RE = re.compile("|".join(re.escape(k) for k in _TEMPLATE_PLACEHOLDERS))
_SCRIPT_JSON_ESCAPE_TABLE = str.maketrans(
    {
        "&": "\\u0026",
        "<": "\\u003c",
        ">": "\\u003e",
        "\u2028": "\\u2028",
        "\u2029": "\\u2029",
    }
)

_EMPTY_DASHBOARD_DEFAULTS: dict[str, Any] = {
    "dashboard_mode": "empty",
    "kb_id": "awaiting_upload",
    "kb_name": "Awaiting Document Upload",
    "query_id": "init",
    "timestamp": "2026-09-22T00:00:00Z",
    "query": "No query submitted yet. Upload a single document (such as a PDF) above to build the local grounding Knowledge Base.",
    "answer": "Awaiting document upload. Once your uploaded file is processed, the prompt edit box will appear so you can ask grounded questions.",
    "abstained": False,
    "grounding_status": "AWAITING UPLOAD",
    "top_score": 0.0,
}


def _is_safe_image_data_uri(uri: Any) -> bool:
    """Return True if uri is a pre-encoded PNG/JPEG/WEBP data URI."""
    return isinstance(uri, str) and uri.startswith(_SAFE_IMAGE_DATA_URI_PREFIXES)


def _detect_image_mime(raw: bytes, suffix: str) -> str:
    """Validate image magic bytes and return the matching MIME type, or empty string."""
    if suffix == ".png" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if suffix in {".jpg", ".jpeg"} and raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if suffix == ".webp" and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return ""


def _resolve_media_root(store_dir: Path, kb_id: str) -> Path | None:
    try:
        return (resolve_safe_kb_dir(store_dir, kb_id) / "media").resolve()
    except ValueError:
        return None


def _image_to_data_uri(
    image_path_str: str,
    store_dir: Path = DEFAULT_STORE_DIR,
    kb_id: str = "",
    _media_root: Path | None = None,
) -> str:
    """Convert a KB-contained PNG/JPG/WEBP image into an inline base64 data URI."""
    if not image_path_str:
        return ""
    media_root = _media_root if _media_root is not None else _resolve_media_root(store_dir, kb_id)
    if media_root is None:
        return ""
    raw_path = Path(image_path_str)
    if ".." in raw_path.parts:
        return ""
    candidate = raw_path.resolve() if raw_path.is_absolute() else (media_root / raw_path.name).resolve()
    if not candidate.is_relative_to(media_root):
        return ""
    suffix = candidate.suffix.lower()
    if suffix not in _ALLOWED_IMAGE_EXTS:
        return ""
    try:
        raw = candidate.read_bytes()
    except OSError:
        return ""
    mime = _detect_image_mime(raw, suffix)
    if not mime:
        return ""
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _resolve_cached_image_uri(
    raw_path: str,
    existing_uri: Any,
    store_dir: Path,
    kb_id: str,
    uri_cache: dict[str, str],
    media_root: Path | None,
) -> str:
    if _is_safe_image_data_uri(existing_uri):
        return str(existing_uri)
    if not raw_path or media_root is None:
        return ""
    cached = uri_cache.get(raw_path)
    if cached is None:
        cached = _image_to_data_uri(raw_path, store_dir=store_dir, kb_id=kb_id, _media_root=media_root)
        uri_cache[raw_path] = cached
    return cached


def enrich_citations(
    citations: list[dict[str, Any]],
    store_dir: Path,
    kb_id: str,
    uri_cache: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Attach inline base64 page image URIs and normalized relative paths to citations."""
    cache = uri_cache if uri_cache is not None else {}
    media_root = _resolve_media_root(store_dir, kb_id) if citations else None
    enriched: list[dict[str, Any]] = []
    for cit in citations:
        c_copy = dict(cit)
        raw_p = c_copy.get("page_image_path", "")
        c_copy["page_image_uri"] = _resolve_cached_image_uri(
            raw_p, c_copy.get("page_image_uri"), store_dir, kb_id, cache, media_root
        )
        c_copy["page_image_path"] = to_relative_path(raw_p) if raw_p else ""
        enriched.append(c_copy)
    return enriched


def enrich_figures(
    figures: list[dict[str, Any]],
    store_dir: Path,
    kb_id: str,
    uri_cache: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Attach inline base64 figure image URIs and normalized relative paths to figures."""
    cache = uri_cache if uri_cache is not None else {}
    media_root = _resolve_media_root(store_dir, kb_id) if figures else None
    enriched: list[dict[str, Any]] = []
    for fig in figures:
        f_copy = dict(fig)
        raw_f = f_copy.get("image_path") or f_copy.get("media_path", "")
        f_copy["image_uri"] = _resolve_cached_image_uri(
            raw_f, f_copy.get("image_uri"), store_dir, kb_id, cache, media_root
        )
        f_copy["image_path"] = to_relative_path(raw_f) if raw_f else ""
        enriched.append(f_copy)
    return enriched


def resolve_status_badge(
    is_empty: bool = False,
    raw_status: Any = None,
    abstained: bool = False,
) -> tuple[str, str]:
    if is_empty:
        return "AWAITING UPLOAD", "status-idle"
    if raw_status == "KB READY":
        return "KB READY", "status-ready"
    if abstained:
        return "ABSTAINED", "status-abstained"
    return "GROUNDED", "status-grounded"


def _write_kb_snapshot(store_dir: Path, kb_id: str, query_id: str, rendered: str) -> str | None:
    kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    if not kb_dir.exists():
        return None
    kb_snapshot_path = (kb_dir / f"dashboard_{query_id}.html").resolve()
    if not kb_snapshot_path.is_relative_to(kb_dir):
        return None
    atomic_write_text(kb_snapshot_path, rendered, encoding="utf-8")
    return to_relative_path(kb_snapshot_path)


def _coerce_finite_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _coerce_nonneg_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, parsed)


def _build_dashboard_payload(
    query_result: dict[str, Any],
    store_dir: Path,
    api_base_url: str,
) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
    """Validate and normalize query_result into the serialized dashboard payload dict."""
    dashboard_mode = str(query_result.get("dashboard_mode", "populated"))
    is_empty = dashboard_mode == "empty"
    defaults = (
        {**_EMPTY_DASHBOARD_DEFAULTS, "query_id": "none"}
        if is_empty
        else {
            "kb_id": "unknown_kb",
            "query_id": "q000000",
            "timestamp": _EMPTY_DASHBOARD_DEFAULTS["timestamp"],
            "query": "",
            "answer": "",
        }
    )

    kb_id = str(query_result.get("kb_id", defaults["kb_id"]))
    if not is_empty and not is_safe_id(kb_id):
        return None, error_response(2, "INVALID_KB_ID", f"Invalid kb_id for dashboard rendering: {kb_id}")
    kb_name = str(query_result.get("kb_name", defaults.get("kb_name", kb_id)))
    query_id = str(query_result.get("query_id", defaults["query_id"]))
    if not is_empty and not is_safe_id(query_id):
        return None, error_response(2, "INVALID_QUERY_ID", f"Invalid query_id for dashboard rendering: {query_id}")

    timestamp = str(query_result.get("timestamp", defaults["timestamp"]))
    user_query = str(query_result.get("query", defaults["query"]))
    answer_text = str(query_result.get("display_answer") or query_result.get("answer", defaults["answer"]))

    try:
        abstained = parse_bool(query_result.get("abstained"), default=False)
    except ValueError as exc:
        return None, error_response(2, "INVALID_RESULT_JSON", f"Invalid 'abstained' flag: {exc}")
    grounding_status, status_class = resolve_status_badge(
        is_empty=is_empty,
        raw_status=query_result.get("grounding_status"),
        abstained=abstained,
    )
    top_score_val = _coerce_finite_float(query_result.get("top_score"), default=0.0)

    raw_citations = query_result.get("citations")
    citations_in = [c for c in raw_citations if isinstance(c, dict)] if isinstance(raw_citations, list) else []
    raw_figures = query_result.get("figures")
    figures_in = [f for f in raw_figures if isinstance(f, dict)] if isinstance(raw_figures, list) else []

    uri_cache: dict[str, str] = {}
    enriched_citations = enrich_citations(
        citations_in, store_dir=store_dir, kb_id=kb_id, uri_cache=uri_cache
    )
    enriched_figures = enrich_figures(
        figures_in, store_dir=store_dir, kb_id=kb_id, uri_cache=uri_cache
    )

    raw_subgraph = query_result.get("subgraph")
    subgraph_nodes = (
        raw_subgraph.get("nodes")
        if isinstance(raw_subgraph, dict) and isinstance(raw_subgraph.get("nodes"), list)
        else []
    )
    subgraph_edges = (
        raw_subgraph.get("edges")
        if isinstance(raw_subgraph, dict) and isinstance(raw_subgraph.get("edges"), list)
        else []
    )

    raw_kg_facts = query_result.get("kg_facts")
    raw_topics = query_result.get("corpus_topics")
    payload = {
        "dashboard_mode": dashboard_mode,
        "api_base_url": api_base_url,
        "kb_id": kb_id,
        "kb_name": kb_name,
        "query": user_query,
        "query_id": query_id,
        "timestamp": timestamp,
        "abstained": abstained,
        "grounding_status": grounding_status,
        "status_class": status_class,
        "top_score": top_score_val,
        "answer": answer_text,
        "citations": enriched_citations,
        "figures": enriched_figures,
        "subgraph": {"nodes": subgraph_nodes, "edges": subgraph_edges},
        "kg_facts": raw_kg_facts if isinstance(raw_kg_facts, list) else [],
        "corpus_topics": raw_topics if isinstance(raw_topics, list) else [],
        "chunk_count": _coerce_nonneg_int(query_result.get("chunk_count"), len(enriched_citations)),
        "node_count": _coerce_nonneg_int(query_result.get("node_count"), len(subgraph_nodes)),
        "edge_count": _coerce_nonneg_int(query_result.get("edge_count"), len(subgraph_edges)),
    }
    return payload, None


def render_dashboard(
    query_result: dict[str, Any],
    output_html_path: Path = Path("dashboard.html"),
    template_path: Path = DEFAULT_DASHBOARD_TEMPLATE_PATH,
    store_dir: Path = DEFAULT_STORE_DIR,
    api_base_url: str = "http://127.0.0.1:8765",
) -> tuple[int, dict[str, Any]]:
    """Render standalone dashboard.html from a query_engine result dictionary or empty state."""
    resolved_tpl = resolve_project_file(template_path)
    try:
        template_html = resolved_tpl.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return error_response(2, "TEMPLATE_NOT_FOUND", f"Dashboard template not found at {template_path}")
    except OSError as exc:
        return error_response(2, "TEMPLATE_READ_ERROR", f"Could not read dashboard template at {template_path}: {exc}")

    dashboard_payload, err = _build_dashboard_payload(query_result, store_dir, api_base_url)
    if err is not None:
        return err
    assert dashboard_payload is not None

    try:
        safe_json = json.dumps(dashboard_payload, indent=2, allow_nan=False).translate(_SCRIPT_JSON_ESCAPE_TABLE)
    except ValueError as exc:
        return error_response(2, "INVALID_RESULT_JSON", f"Dashboard payload contains non-JSON-compliant values: {exc}")

    dashboard_mode = dashboard_payload["dashboard_mode"]
    kb_id = dashboard_payload["kb_id"]
    query_id = dashboard_payload["query_id"]
    grounding_status = dashboard_payload["grounding_status"]
    replacements = {
        "{{KB_NAME}}": html.escape(dashboard_payload["kb_name"], quote=True),
        "{{KB_ID}}": html.escape(kb_id, quote=True),
        "{{QUERY_ID}}": html.escape(query_id, quote=True),
        "{{TIMESTAMP}}": html.escape(dashboard_payload["timestamp"], quote=True),
        "{{STATUS_CLASS}}": html.escape(dashboard_payload["status_class"], quote=True),
        "{{GROUNDING_STATUS}}": html.escape(grounding_status, quote=True),
        "{{TOP_SCORE}}": html.escape(f"{dashboard_payload['top_score']:.4f}", quote=True),
        "{{USER_QUERY}}": html.escape(dashboard_payload["query"], quote=True),
        "{{SYNTHESIZED_ANSWER}}": html.escape(dashboard_payload["answer"], quote=True),
        "{{DASHBOARD_JSON_PAYLOAD}}": safe_json,
    }
    rendered = _TEMPLATE_PLACEHOLDER_RE.sub(lambda m: replacements[m.group(0)], template_html)

    atomic_write_text(output_html_path, rendered, encoding="utf-8")
    snapshot_rel = None if dashboard_mode == "empty" else _write_kb_snapshot(store_dir, kb_id, query_id, rendered)

    summary = {
        "status": "dashboard_rendered",
        "dashboard_mode": dashboard_mode,
        "kb_id": kb_id,
        "query_id": query_id,
        "grounding_status": grounding_status,
        "dashboard_path": to_relative_path(output_html_path),
        "snapshot_path": snapshot_rel,
        "citation_count": len(dashboard_payload["citations"]),
        "figure_count": len(dashboard_payload["figures"]),
    }
    LOGGER.info("Rendered standalone dashboard (%s) to %s", dashboard_mode, to_relative_path(output_html_path))
    return 0, summary


def render_empty_dashboard(
    output_html_path: Path = Path("dashboard.html"),
    template_path: Path = DEFAULT_DASHBOARD_TEMPLATE_PATH,
    store_dir: Path = DEFAULT_STORE_DIR,
    api_base_url: str = "http://127.0.0.1:8765",
) -> tuple[int, dict[str, Any]]:
    """Render an initial empty dashboard ready for single-file upload and KB construction."""
    empty_payload: dict[str, Any] = {
        **_EMPTY_DASHBOARD_DEFAULTS,
        "citations": [],
        "figures": [],
        "subgraph": {"nodes": [], "edges": []},
        "kg_facts": [],
        "corpus_topics": [],
    }
    return render_dashboard(
        query_result=empty_payload,
        output_html_path=output_html_path,
        template_path=template_path,
        store_dir=store_dir,
        api_base_url=api_base_url,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a standalone HTML verification dashboard for a grounded query or an initial empty upload state."
    )
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Render an initial empty UI dashboard ready for single-file upload and Knowledge Base construction.",
    )
    parser.add_argument(
        "--query-result-json",
        default=None,
        type=Path,
        help="Path to an existing JSON result file produced by query_engine.py.",
    )
    parser.add_argument(
        "--query",
        default=None,
        type=str,
        help="User query to execute if --query-result-json is not provided.",
    )
    parser.add_argument(
        "--kb-id",
        default=None,
        type=str,
        help="Target Knowledge Base ID when executing --query directly.",
    )
    parser.add_argument(
        "--kb-name",
        default=None,
        type=str,
        help="Target Knowledge Base display name when executing --query directly.",
    )
    parser.add_argument(
        "--output-html",
        default=PROJECT_ROOT / "dashboard.html",
        type=Path,
        help="Output file path for the generated HTML dashboard.",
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
        "--api-base-url",
        default="http://127.0.0.1:8765",
        type=str,
        help="Local backend API URL used by interactive file upload and prompt execution.",
    )
    args = parser.parse_args(argv)

    if args.empty:
        code, summary = render_empty_dashboard(
            output_html_path=args.output_html,
            store_dir=args.store_dir,
            api_base_url=args.api_base_url,
        )
        print(json.dumps(summary, indent=2))
        return code

    def _emit_error(error_code: str, message: str) -> int:
        _, err = error_response(2, error_code, message)
        print(json.dumps(err, indent=2))
        return 2

    if args.query_result_json:
        try:
            q_res = load_json_object(
                args.query_result_json,
                "RESULT_JSON_NOT_FOUND",
                f"File not found: {args.query_result_json}",
                "INVALID_RESULT_JSON",
                "Failed to read query result JSON",
            )
        except JsonLoadError as exc:
            return _emit_error(exc.error_code, exc.message)
    elif args.query:
        code, q_res = execute_query(
            query=args.query,
            kb_id=args.kb_id,
            kb_name=args.kb_name,
            store_dir=args.store_dir,
            manifest_path=args.manifest_path,
        )
        if code != 0 or q_res.get("status") != "completed":
            print(json.dumps(q_res, indent=2))
            return code
    else:
        return _emit_error("MISSING_ARGUMENT", "Provide --empty, --query-result-json, or --query.")

    code, summary = render_dashboard(
        query_result=q_res,
        output_html_path=args.output_html,
        store_dir=args.store_dir,
        api_base_url=args.api_base_url,
    )
    print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
