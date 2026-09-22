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
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_DASHBOARD_TEMPLATE_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_STORE_DIR,
    to_relative_path,
)
from scripts.query_engine import execute_query

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("render_dashboard")


def _image_to_data_uri(image_path_str: str, store_dir: Path = DEFAULT_STORE_DIR, kb_id: str = "") -> str:
    """Convert a local PNG/JPG image into an inline base64 data URI for standalone viewing."""
    if not image_path_str:
        return ""
    candidates = [
        Path(image_path_str),
        PROJECT_ROOT / image_path_str,
        store_dir / kb_id / image_path_str if kb_id else Path(image_path_str),
        store_dir / kb_id / "media" / Path(image_path_str).name if kb_id else Path(image_path_str),
    ]
    p = next((c for c in candidates if c.exists() and c.is_file()), None)
    if p is None:
        return ""
    try:
        encoded = base64.b64encode(p.read_bytes()).decode("ascii")
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{encoded}"
    except Exception as exc:
        LOGGER.warning("Could not encode image %s: %s", p, exc)
        return ""


def render_dashboard(
    query_result: dict[str, Any],
    output_html_path: Path = Path("dashboard.html"),
    template_path: Path = DEFAULT_DASHBOARD_TEMPLATE_PATH,
    store_dir: Path = DEFAULT_STORE_DIR,
    api_base_url: str = "http://127.0.0.1:8765",
) -> tuple[int, dict[str, Any]]:
    """Render standalone dashboard.html from a query_engine result dictionary or empty state."""
    resolved_tpl = template_path if template_path.exists() else (PROJECT_ROOT / template_path)
    if not resolved_tpl.exists():
        return 2, {
            "status": "error",
            "error_code": "TEMPLATE_NOT_FOUND",
            "message": f"Dashboard template not found at {template_path}",
        }

    template_html = resolved_tpl.read_text(encoding="utf-8")

    dashboard_mode = str(query_result.get("dashboard_mode", "populated"))
    is_empty = dashboard_mode == "empty"

    kb_id = str(query_result.get("kb_id", "awaiting_upload" if is_empty else "unknown_kb"))
    kb_name = str(
        query_result.get(
            "kb_name",
            "Awaiting Document Upload" if is_empty else kb_id,
        )
    )
    query_id = str(query_result.get("query_id", "none" if is_empty else "q000000"))
    timestamp = str(query_result.get("timestamp", "2026-09-22T00:00:00Z"))
    user_query = str(
        query_result.get(
            "query",
            "No query submitted yet. Upload a document above to build the local Knowledge Base."
            if is_empty
            else "",
        )
    )
    answer_text = str(
        query_result.get("display_answer")
        or query_result.get(
            "answer",
            "Awaiting document upload. Once your file is processed into a local Knowledge Base, the prompt edit box will appear so you can ask grounded questions."
            if is_empty
            else "",
        )
    )
    abstained = bool(query_result.get("abstained", False))
    if is_empty:
        grounding_status = "AWAITING UPLOAD"
        status_class = "status-idle"
    elif query_result.get("grounding_status") == "KB READY":
        grounding_status = "KB READY"
        status_class = "status-ready"
    else:
        grounding_status = "ABSTAINED" if abstained else "GROUNDED"
        status_class = "status-abstained" if abstained else "status-grounded"
    top_score = f"{float(query_result.get('top_score', 0.0)):.4f}"

    enriched_citations: list[dict[str, Any]] = []
    for cit in query_result.get("citations", []):
        c_copy = dict(cit)
        raw_p = c_copy.get("page_image_path", "")
        c_copy["page_image_uri"] = (
            c_copy.get("page_image_uri")
            or _image_to_data_uri(raw_p, store_dir=store_dir, kb_id=kb_id)
        )
        c_copy["page_image_path"] = to_relative_path(raw_p) if raw_p else ""
        enriched_citations.append(c_copy)

    enriched_figures: list[dict[str, Any]] = []
    for fig in query_result.get("figures", []):
        f_copy = dict(fig)
        raw_f = f_copy.get("image_path", "")
        f_copy["image_uri"] = (
            f_copy.get("image_uri")
            or _image_to_data_uri(raw_f, store_dir=store_dir, kb_id=kb_id)
        )
        f_copy["image_path"] = to_relative_path(raw_f) if raw_f else ""
        enriched_figures.append(f_copy)

    dashboard_payload = {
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
        "top_score": float(query_result.get("top_score", 0.0)),
        "answer": answer_text,
        "citations": enriched_citations,
        "figures": enriched_figures,
        "subgraph": query_result.get("subgraph", {"nodes": [], "edges": []}),
        "kg_facts": query_result.get("kg_facts", []),
        "corpus_topics": query_result.get("corpus_topics", []),
        "chunk_count": int(query_result.get("chunk_count", len(enriched_citations))),
        "node_count": int(
            query_result.get(
                "node_count",
                len(query_result.get("subgraph", {}).get("nodes", [])),
            )
        ),
        "edge_count": int(
            query_result.get(
                "edge_count",
                len(query_result.get("subgraph", {}).get("edges", [])),
            )
        ),
    }

    rendered = (
        template_html.replace("{{KB_NAME}}", html.escape(kb_name))
        .replace("{{KB_ID}}", html.escape(kb_id))
        .replace("{{QUERY_ID}}", html.escape(query_id))
        .replace("{{TIMESTAMP}}", html.escape(timestamp))
        .replace("{{STATUS_CLASS}}", status_class)
        .replace("{{GROUNDING_STATUS}}", grounding_status)
        .replace("{{TOP_SCORE}}", html.escape(top_score))
        .replace("{{USER_QUERY}}", html.escape(user_query))
        .replace("{{SYNTHESIZED_ANSWER}}", html.escape(answer_text))
        .replace("{{DASHBOARD_JSON_PAYLOAD}}", json.dumps(dashboard_payload, indent=2))
    )

    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    output_html_path.write_text(rendered, encoding="utf-8")

    kb_snapshot_path = store_dir / kb_id / f"dashboard_{query_id}.html"
    if not is_empty and (store_dir / kb_id).exists():
        kb_snapshot_path.write_text(rendered, encoding="utf-8")

    summary = {
        "status": "dashboard_rendered",
        "dashboard_mode": dashboard_mode,
        "kb_id": kb_id,
        "query_id": query_id,
        "grounding_status": grounding_status,
        "dashboard_path": to_relative_path(output_html_path),
        "snapshot_path": (
            to_relative_path(kb_snapshot_path)
            if (not is_empty and (store_dir / kb_id).exists())
            else None
        ),
        "citation_count": len(enriched_citations),
        "figure_count": len(enriched_figures),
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

    if args.query_result_json:
        if not args.query_result_json.exists():
            print(
                json.dumps(
                    {
                        "status": "error",
                        "error_code": "RESULT_JSON_NOT_FOUND",
                        "message": f"File not found: {args.query_result_json}",
                    },
                    indent=2,
                )
            )
            return 2
        q_res = json.loads(args.query_result_json.read_text(encoding="utf-8"))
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
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_code": "MISSING_ARGUMENT",
                    "message": "Provide --empty, --query-result-json, or --query.",
                },
                indent=2,
            )
        )
        return 2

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
