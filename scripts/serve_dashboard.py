#!/usr/bin/env python3
"""Interactive Dashboard Local Backend Server (serve_dashboard.py).

Serves dashboard.html and provides local HTTP endpoints for single-file document
upload, staged Knowledge Base construction with real-time progress reporting,
and grounded prompt execution that dynamically populates the UI dashboard.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.parse
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_DASHBOARD_TEMPLATE_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_STORE_DIR,
    is_safe_id,
    resolve_safe_kb_dir,
    to_relative_path,
)
from scripts.build_knowledge_graph import build_knowledge_graph
from scripts.index_vectors import index_vectors
from scripts.ingest_documents import ingest_documents, slugify_kb_id
from scripts.llm_client import _parse_bool
from scripts.query_engine import execute_query
from scripts.render_dashboard import (
    _image_to_data_uri,
    render_dashboard,
    render_empty_dashboard,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("serve_dashboard")

MAX_REQUEST_BODY_BYTES = 50 * 1024 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_STATE_LOCK = threading.Lock()
_ACTIVE_STATE: dict[str, Any] = {
    "active_kb_id": None,
    "active_kb_name": None,
}


def _allowed_cors_origin(origin: str | None, port: int) -> str | None:
    """Return origin if it is a same-port loopback HTTP origin, else None."""
    if not origin:
        return None
    cleaned = origin.strip()
    try:
        parsed = urllib.parse.urlparse(cleaned)
        origin_port = parsed.port or 80
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or parsed.hostname not in _LOOPBACK_HOSTS
        or origin_port != port
        or parsed.path
        or parsed.params
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return cleaned


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "uploaded_document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_document.pdf"


def _humanize_kb_name(filename: str) -> str:
    stem = Path(filename).stem
    words = re.sub(r"[_\-]+", " ", stem).strip()
    return words.title() if words else "Uploaded Document KB"


def _set_job_state(
    job_id: str,
    jobs: dict[str, dict[str, Any]] | None = None,
    jobs_lock: threading.Lock | None = None,
    **updates: Any,
) -> None:
    store = _JOBS if jobs is None else jobs
    lock = _JOBS_LOCK if jobs_lock is None else jobs_lock
    with lock:
        if job_id in store:
            store[job_id].update(updates)
            store[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()


def get_job_status(
    job_id: str,
    jobs: dict[str, dict[str, Any]] | None = None,
    jobs_lock: threading.Lock | None = None,
) -> dict[str, Any] | None:
    """Return a snapshot of an upload/build job's progress and status."""
    store = _JOBS if jobs is None else jobs
    lock = _JOBS_LOCK if jobs_lock is None else jobs_lock
    with lock:
        job = store.get(job_id)
        return dict(job) if job is not None else None


def _build_initial_kb_ready_payload(
    kb_id: str,
    kb_name: str,
    doc_name: str,
    store_dir: Path,
    api_base_url: str,
) -> dict[str, Any]:
    """Assemble the initial KB overview payload when document processing completes."""
    kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    chunks_path = kb_dir / "chunks.json"
    kg_path = kb_dir / "knowledge_graph.json"

    chunks_data: dict[str, Any] = {}
    if chunks_path.exists():
        try:
            chunks_data = json.loads(chunks_path.read_text(encoding="utf-8-sig"))
        except Exception:
            chunks_data = {}

    kg_data: dict[str, Any] = {}
    if kg_path.exists():
        try:
            kg_data = json.loads(kg_path.read_text(encoding="utf-8-sig"))
        except Exception:
            kg_data = {}

    chunks = chunks_data.get("chunks", [])
    raw_figures = chunks_data.get("figures", [])
    enriched_figures: list[dict[str, Any]] = []
    for fig in raw_figures[:12]:
        f_copy = dict(fig)
        raw_f = f_copy.get("image_path") or f_copy.get("media_path", "")
        f_copy["image_uri"] = _image_to_data_uri(raw_f, store_dir=store_dir, kb_id=kb_id)
        f_copy["image_path"] = to_relative_path(raw_f) if raw_f else ""
        if f_copy["image_uri"]:
            enriched_figures.append(f_copy)

    # Create a preview citation for the first page so the viewer shows the uploaded document immediately
    preview_citations: list[dict[str, Any]] = []
    if chunks:
        first_chunk = chunks[0]
        raw_p = first_chunk.get("page_image_path", "")
        preview_citations.append(
            {
                "chunk_id": first_chunk.get("chunk_id", "c0001"),
                "doc_name": first_chunk.get("doc_name", doc_name),
                "section": first_chunk.get("section", "Document Overview"),
                "page_number": int(first_chunk.get("page_number", 1)),
                "text": str(first_chunk.get("text", ""))[:360],
                "bbox": first_chunk.get("bbox", [0.08, 0.14, 0.92, 0.42]),
                "page_image_path": to_relative_path(raw_p) if raw_p else "",
                "page_image_uri": _image_to_data_uri(raw_p, store_dir=store_dir, kb_id=kb_id),
            }
        )

    all_nodes = kg_data.get("nodes", [])
    all_edges = kg_data.get("links") or kg_data.get("edges", [])
    preview_nodes = all_nodes[:18]
    preview_node_ids = {n.get("id") for n in preview_nodes}
    preview_edges = [
        e
        for e in all_edges
        if e.get("source") in preview_node_ids and e.get("target") in preview_node_ids
    ][:28]

    raw_topics = (
        kg_data.get("corpus_topics")
        or kg_data.get("document_profile", {}).get("top_induced_concepts")
        or kg_data.get("document_profile", {}).get("induced_domain_concepts")
        or []
    )
    corpus_topics = [
        str(t.get("label", "")) if isinstance(t, dict) else str(t)
        for t in raw_topics
        if (isinstance(t, dict) and t.get("label")) or (isinstance(t, str) and t.strip())
    ]
    if not corpus_topics:
        corpus_topics = [
            str(n.get("label", ""))
            for n in all_nodes
            if n.get("type") in ("COMPONENT", "PARAMETER", "SPECIFICATION")
            and len(str(n.get("label", ""))) >= 4
        ][:6]

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "dashboard_mode": "populated",
        "api_base_url": api_base_url,
        "kb_id": kb_id,
        "kb_name": kb_name,
        "doc_name": doc_name,
        "query_id": "kb_ready",
        "timestamp": now_iso,
        "query": f"Document '{doc_name}' indexed into Knowledge Base '{kb_name}'. Enter a prompt above to run a grounded query.",
        "answer": (
            f"Knowledge Base '{kb_name}' ({kb_id}) has been built from '{doc_name}' "
            f"with {len(chunks)} hierarchical chunks, {len(enriched_figures)} extracted visual figures, "
            f"and {len(all_nodes)} Knowledge Graph nodes ({len(all_edges)} edges).\n\n"
            "Use the Prompt Edit Box above to ask any question about this document."
        ),
        "abstained": False,
        "grounding_status": "KB READY",
        "status_class": "status-ready",
        "top_score": 1.0,
        "citations": preview_citations,
        "figures": enriched_figures,
        "subgraph": {"nodes": preview_nodes, "edges": preview_edges},
        "kg_facts": [],
        "corpus_topics": corpus_topics[:6],
        "chunk_count": len(chunks),
        "figure_count": len(enriched_figures),
        "node_count": len(all_nodes),
        "edge_count": len(all_edges),
    }


def _execute_upload_job(
    job_id: str,
    saved_path: Path,
    kb_name: str,
    kb_id: str,
    store_dir: Path,
    manifest_path: Path,
    dashboard_html_path: Path,
    api_base_url: str,
    jobs: dict[str, dict[str, Any]] | None = None,
    jobs_lock: threading.Lock | None = None,
    active_state: dict[str, Any] | None = None,
    state_lock: threading.Lock | None = None,
) -> None:
    """Execute ingestion, Knowledge Graph induction, and vector indexing with stage telemetry."""
    state_dict = _ACTIVE_STATE if active_state is None else active_state
    s_lock = _STATE_LOCK if state_lock is None else state_lock
    try:
        _set_job_state(
            job_id,
            jobs=jobs,
            jobs_lock=jobs_lock,
            status="running",
            progress=22,
            stage="ingest",
            stage_message=f"Working on it: Reading '{saved_path.name}', extracting page snapshots, visual figures, and sections...",
        )
        ing_code, ing_res = ingest_documents(
            input_paths=[saved_path],
            kb_name=kb_name,
            kb_id=kb_id,
            store_dir=store_dir,
            manifest_path=manifest_path,
            force=True,
        )
        if ing_code != 0:
            _set_job_state(
                job_id,
                jobs=jobs,
                jobs_lock=jobs_lock,
                status="error",
                progress=100,
                stage="error",
                stage_message=ing_res.get("message", "Failed to ingest uploaded document."),
                error=ing_res,
            )
            return

        _set_job_state(
            job_id,
            jobs=jobs,
            jobs_lock=jobs_lock,
            status="running",
            progress=58,
            stage="knowledge_graph",
            stage_message="Working on it: Inducing self-contained Knowledge Graph entities, measurements, and relations...",
        )
        kg_code, kg_res = build_knowledge_graph(
            kb_id=kb_id,
            store_dir=store_dir,
        )
        if kg_code != 0:
            _set_job_state(
                job_id,
                jobs=jobs,
                jobs_lock=jobs_lock,
                status="error",
                progress=100,
                stage="error",
                stage_message=kg_res.get("message", "Failed to build Knowledge Graph."),
                error=kg_res,
            )
            return

        _set_job_state(
            job_id,
            jobs=jobs,
            jobs_lock=jobs_lock,
            status="running",
            progress=84,
            stage="index_vectors",
            stage_message="Working on it: Generating 384-D L2-normalized vector embeddings in SQLite and NumPy...",
        )
        vec_code, vec_res = index_vectors(
            kb_id=kb_id,
            store_dir=store_dir,
        )
        if vec_code != 0:
            _set_job_state(
                job_id,
                jobs=jobs,
                jobs_lock=jobs_lock,
                status="error",
                progress=100,
                stage="error",
                stage_message=vec_res.get("message", "Failed to index dense vectors."),
                error=vec_res,
            )
            return

        ready_payload = _build_initial_kb_ready_payload(
            kb_id=kb_id,
            kb_name=kb_name,
            doc_name=saved_path.name,
            store_dir=store_dir,
            api_base_url=api_base_url,
        )
        render_dashboard(
            query_result=ready_payload,
            output_html_path=dashboard_html_path,
            store_dir=store_dir,
            api_base_url=api_base_url,
        )
        with s_lock:
            state_dict["active_kb_id"] = kb_id
            state_dict["active_kb_name"] = kb_name

        _set_job_state(
            job_id,
            jobs=jobs,
            jobs_lock=jobs_lock,
            status="completed",
            progress=100,
            stage="ready",
            stage_message=f"Knowledge Base '{kb_name}' is ready! Enter your prompt below.",
            kb_id=kb_id,
            kb_name=kb_name,
            doc_name=saved_path.name,
            dashboard_payload=ready_payload,
        )
    except Exception as exc:
        LOGGER.exception("Upload job %s failed", job_id)
        _set_job_state(
            job_id,
            jobs=jobs,
            jobs_lock=jobs_lock,
            status="error",
            progress=100,
            stage="error",
            stage_message=f"Error processing document: {exc}",
        )


def start_upload_job(
    filename: str,
    file_bytes: bytes,
    kb_name: str | None = None,
    store_dir: Path = DEFAULT_STORE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dashboard_html_path: Path = PROJECT_ROOT / "dashboard.html",
    api_base_url: str = "http://127.0.0.1:8765",
    async_mode: bool = True,
    jobs: dict[str, dict[str, Any]] | None = None,
    jobs_lock: threading.Lock | None = None,
    active_state: dict[str, Any] | None = None,
    state_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Save an uploaded document to a job-scoped directory and start or run KB construction."""
    safe_name = _sanitize_filename(filename)
    job_id = "job_" + uuid.uuid4().hex[:10]
    job_upload_dir = store_dir / "uploads" / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = job_upload_dir / safe_name
    saved_path.write_bytes(file_bytes)

    resolved_kb_name = (kb_name or "").strip() or _humanize_kb_name(safe_name)
    resolved_kb_id = slugify_kb_id(resolved_kb_name)

    initial_job = {
        "job_id": job_id,
        "status": "running",
        "progress": 10,
        "stage": "upload_received",
        "stage_message": f"Working on it: Uploaded '{safe_name}' ({len(file_bytes)} bytes). Starting ingestion...",
        "filename": safe_name,
        "kb_id": resolved_kb_id,
        "kb_name": resolved_kb_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    store = _JOBS if jobs is None else jobs
    lock = _JOBS_LOCK if jobs_lock is None else jobs_lock
    with lock:
        store[job_id] = initial_job

    worker_kwargs = {
        "job_id": job_id,
        "saved_path": saved_path,
        "kb_name": resolved_kb_name,
        "kb_id": resolved_kb_id,
        "store_dir": store_dir,
        "manifest_path": manifest_path,
        "dashboard_html_path": dashboard_html_path,
        "api_base_url": api_base_url,
        "jobs": store,
        "jobs_lock": lock,
        "active_state": active_state,
        "state_lock": state_lock,
    }
    if async_mode:
        worker = threading.Thread(
            target=_execute_upload_job,
            kwargs=worker_kwargs,
            daemon=True,
        )
        worker.start()
    else:
        _execute_upload_job(**worker_kwargs)

    return get_job_status(job_id, jobs=store, jobs_lock=lock) or initial_job


def execute_interactive_query(
    query: str,
    kb_id: str | None = None,
    kb_name: str | None = None,
    store_dir: Path = DEFAULT_STORE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dashboard_html_path: Path = PROJECT_ROOT / "dashboard.html",
    api_base_url: str = "http://127.0.0.1:8765",
    llm_config: dict[str, Any] | None = None,
    active_state: dict[str, Any] | None = None,
    state_lock: threading.Lock | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run query_engine.py for a user prompt, update dashboard.html, and return enriched payload."""
    state_dict = _ACTIVE_STATE if active_state is None else active_state
    s_lock = _STATE_LOCK if state_lock is None else state_lock
    if kb_id:
        target_kb_id: str | None = kb_id
    elif kb_name:
        target_kb_id = None
    else:
        with s_lock:
            target_kb_id = state_dict.get("active_kb_id")

    code, q_res = execute_query(
        query=query,
        kb_id=target_kb_id,
        kb_name=kb_name,
        store_dir=store_dir,
        manifest_path=manifest_path,
        llm_config=llm_config,
    )
    if code != 0 or q_res.get("status") != "completed":
        return code, q_res

    resolved_kb_id = str(q_res.get("kb_id", target_kb_id or "unknown_kb"))
    resolved_kb_name = str(q_res.get("kb_name", kb_name or resolved_kb_id))
    abstained = bool(q_res.get("abstained", False))
    grounding_status = "ABSTAINED" if abstained else "GROUNDED"
    status_class = "status-abstained" if abstained else "status-grounded"

    # Load KB totals for header counters and grounded fallback visuals
    kb_overview = _build_initial_kb_ready_payload(
        kb_id=resolved_kb_id,
        kb_name=resolved_kb_name,
        doc_name=resolved_kb_name,
        store_dir=store_dir,
        api_base_url=api_base_url,
    )

    if abstained:
        enriched_citations: list[dict[str, Any]] = []
        enriched_figures: list[dict[str, Any]] = []
        q_subgraph: dict[str, Any] = {"nodes": [], "edges": []}
    else:
        enriched_citations = []
        for cit in q_res.get("citations", []):
            c_copy = dict(cit)
            raw_p = c_copy.get("page_image_path", "")
            c_copy["page_image_uri"] = _image_to_data_uri(raw_p, store_dir=store_dir, kb_id=resolved_kb_id)
            c_copy["page_image_path"] = to_relative_path(raw_p) if raw_p else ""
            enriched_citations.append(c_copy)

        enriched_figures = []
        for fig in q_res.get("figures", []):
            f_copy = dict(fig)
            raw_f = f_copy.get("image_path") or f_copy.get("media_path", "")
            f_copy["image_uri"] = _image_to_data_uri(raw_f, store_dir=store_dir, kb_id=resolved_kb_id)
            f_copy["image_path"] = to_relative_path(raw_f) if raw_f else ""
            if f_copy["image_uri"]:
                enriched_figures.append(f_copy)

        if not enriched_figures:
            enriched_figures = kb_overview.get("figures", [])

        q_subgraph = q_res.get("subgraph", {"nodes": [], "edges": []})
        if not q_subgraph.get("nodes"):
            q_subgraph = kb_overview.get("subgraph", {"nodes": [], "edges": []})

    q_res_enriched = dict(q_res)
    if q_res.get("display_answer") and not abstained:
        q_res_enriched["answer"] = q_res["display_answer"]
    q_res_enriched["dashboard_mode"] = "populated"
    q_res_enriched["api_base_url"] = api_base_url
    q_res_enriched["grounding_status"] = grounding_status
    q_res_enriched["status_class"] = status_class
    q_res_enriched["citations"] = enriched_citations
    q_res_enriched["figures"] = enriched_figures
    q_res_enriched["subgraph"] = q_subgraph
    q_res_enriched["chunk_count"] = kb_overview.get("chunk_count", len(enriched_citations))
    q_res_enriched["node_count"] = kb_overview.get("node_count", len(q_subgraph.get("nodes", [])))
    q_res_enriched["edge_count"] = kb_overview.get("edge_count", len(q_subgraph.get("edges", [])))
    if not q_res_enriched.get("corpus_topics"):
        q_res_enriched["corpus_topics"] = kb_overview.get("corpus_topics", [])

    render_dashboard(
        query_result=q_res_enriched,
        output_html_path=dashboard_html_path,
        store_dir=store_dir,
        api_base_url=api_base_url,
    )
    return 0, q_res_enriched


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    store_dir: Path = DEFAULT_STORE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dashboard_html_path: Path = PROJECT_ROOT / "dashboard.html",
    start_empty: bool = True,
) -> ThreadingHTTPServer:
    """Create and configure a ThreadingHTTPServer for interactive UI uploads and queries."""
    server_jobs: dict[str, dict[str, Any]] = {}
    server_jobs_lock = threading.Lock()
    server_active_state: dict[str, Any] = {
        "active_kb_id": None,
        "active_kb_name": None,
    }
    server_state_lock = threading.Lock()
    runtime_ctx: dict[str, Any] = {"api_base_url": f"http://{host}:{port}", "actual_port": port}

    class DashboardRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            LOGGER.info("%s - %s", self.address_string(), fmt % args)

        def _cors_origin(self) -> str | None:
            return _allowed_cors_origin(self.headers.get("Origin"), int(runtime_ctx["actual_port"]))

        def _send_cors_headers(self) -> None:
            allowed = self._cors_origin()
            if allowed:
                self.send_header("Access-Control-Allow-Origin", allowed)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            origin = self.headers.get("Origin")
            if origin and not self._cors_origin():
                self.send_response(403)
                self.end_headers()
                return
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            api_base_url = str(runtime_ctx["api_base_url"])

            if route in ("/", "/dashboard.html"):
                if not dashboard_html_path.exists():
                    render_empty_dashboard(
                        output_html_path=dashboard_html_path,
                        store_dir=store_dir,
                        api_base_url=api_base_url,
                    )
                html_bytes = dashboard_html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if route == "/api/health":
                with server_state_lock:
                    active_kb_id = server_active_state.get("active_kb_id")
                    active_kb_name = server_active_state.get("active_kb_name")
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "active_kb_id": active_kb_id,
                        "active_kb_name": active_kb_name,
                    },
                )
                return

            if route.startswith("/api/job/"):
                job_id = route.split("/api/job/", 1)[1].strip("/")
                job = get_job_status(job_id, jobs=server_jobs, jobs_lock=server_jobs_lock)
                if job is None:
                    self._send_json(404, {"status": "error", "message": f"Job not found: {job_id}"})
                else:
                    self._send_json(200, job)
                return

            self._send_json(404, {"status": "error", "message": f"Unknown route: {route}"})

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            if origin and not self._cors_origin():
                self._send_json(403, {"status": "error", "message": "Cross-origin requests are not allowed."})
                return

            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            api_base_url = str(runtime_ctx["api_base_url"])

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"status": "error", "message": "Invalid Content-Length header."})
                return
            if length < 0:
                self._send_json(400, {"status": "error", "message": "Invalid Content-Length header."})
                return
            if length > MAX_REQUEST_BODY_BYTES:
                self._send_json(413, {"status": "error", "message": "Payload exceeds maximum allowed size."})
                return

            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"status": "error", "message": f"Invalid JSON payload: {exc}"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"status": "error", "message": "Request body must be a JSON object."})
                return

            if route == "/api/upload":
                raw_filename = body.get("filename")
                raw_b64 = body.get("content_base64")
                kb_name = body.get("kb_name")
                if not isinstance(raw_filename, str) or not isinstance(raw_b64, str):
                    self._send_json(
                        400,
                        {"status": "error", "message": "'filename' and 'content_base64' must be strings."},
                    )
                    return
                filename = raw_filename.strip()
                content_b64 = raw_b64.strip()
                if not filename or not content_b64:
                    self._send_json(
                        400,
                        {"status": "error", "message": "Both 'filename' and 'content_base64' are required."},
                    )
                    return
                if kb_name is not None and not isinstance(kb_name, str):
                    self._send_json(400, {"status": "error", "message": "'kb_name' must be a string."})
                    return
                try:
                    file_bytes = base64.b64decode(content_b64, validate=True)
                except Exception as exc:
                    self._send_json(400, {"status": "error", "message": f"Invalid base64 file content: {exc}"})
                    return

                job_info = start_upload_job(
                    filename=filename,
                    file_bytes=file_bytes,
                    kb_name=kb_name,
                    store_dir=store_dir,
                    manifest_path=manifest_path,
                    dashboard_html_path=dashboard_html_path,
                    api_base_url=api_base_url,
                    async_mode=True,
                    jobs=server_jobs,
                    jobs_lock=server_jobs_lock,
                    active_state=server_active_state,
                    state_lock=server_state_lock,
                )
                self._send_json(202, job_info)
                return

            if route == "/api/query":
                raw_query = body.get("query")
                if not isinstance(raw_query, str) or not raw_query.strip():
                    self._send_json(400, {"status": "error", "message": "Query prompt cannot be empty."})
                    return
                query_text = raw_query.strip()
                kb_id = body.get("kb_id")
                kb_name = body.get("kb_name")
                if kb_id is not None and (not isinstance(kb_id, str) or not is_safe_id(kb_id)):
                    self._send_json(400, {"status": "error", "message": "Invalid 'kb_id' parameter."})
                    return
                if kb_name is not None and not isinstance(kb_name, str):
                    self._send_json(400, {"status": "error", "message": "'kb_name' must be a string."})
                    return

                raw_llm_cfg = body.get("llm_config")
                safe_llm_config: dict[str, Any] | None = None
                if raw_llm_cfg is not None:
                    if not isinstance(raw_llm_cfg, dict):
                        self._send_json(400, {"status": "error", "message": "'llm_config' must be a JSON object."})
                        return
                    if "api_url" in raw_llm_cfg or "ollama_host" in raw_llm_cfg:
                        self._send_json(
                            400,
                            {
                                "status": "error",
                                "message": "Overriding 'api_url' or 'ollama_host' over HTTP is not permitted.",
                            },
                        )
                        return
                    safe_llm_config = {}
                    for key in ("model", "ollama_model"):
                        if key in raw_llm_cfg and raw_llm_cfg[key] is not None:
                            if not isinstance(raw_llm_cfg[key], str):
                                self._send_json(
                                    400,
                                    {"status": "error", "message": f"llm_config.{key} must be a string."},
                                )
                                return
                            safe_llm_config[key] = raw_llm_cfg[key]
                    if "use_ollama" in raw_llm_cfg:
                        try:
                            safe_llm_config["use_ollama"] = _parse_bool(raw_llm_cfg["use_ollama"])
                        except ValueError as exc:
                            self._send_json(400, {"status": "error", "message": str(exc)})
                            return

                code, q_payload = execute_interactive_query(
                    query=query_text,
                    kb_id=kb_id,
                    kb_name=kb_name,
                    store_dir=store_dir,
                    manifest_path=manifest_path,
                    dashboard_html_path=dashboard_html_path,
                    api_base_url=api_base_url,
                    llm_config=safe_llm_config,
                    active_state=server_active_state,
                    state_lock=server_state_lock,
                )
                http_code = 200 if code == 0 else 400
                self._send_json(http_code, q_payload)
                return

            self._send_json(404, {"status": "error", "message": f"Unknown POST route: {route}"})

    server = ThreadingHTTPServer((host, port), DashboardRequestHandler)
    actual_port = server.server_address[1]
    url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    actual_api_base_url = f"http://{url_host}:{actual_port}"
    runtime_ctx["actual_port"] = actual_port
    runtime_ctx["api_base_url"] = actual_api_base_url
    if start_empty or not dashboard_html_path.exists():
        render_empty_dashboard(
            output_html_path=dashboard_html_path,
            store_dir=store_dir,
            api_base_url=actual_api_base_url,
        )
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the local interactive UI Dashboard server with single-file upload and grounded prompt execution."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        type=str,
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        default=8765,
        type=int,
        help="TCP port to bind (default: 8765).",
    )
    parser.add_argument(
        "--output-html",
        default=PROJECT_ROOT / "dashboard.html",
        type=Path,
        help="Path to the dashboard.html file to render and serve.",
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
        "--keep-existing",
        action="store_true",
        help="Do not overwrite dashboard.html with an empty state on server startup if it already exists.",
    )
    args = parser.parse_args(argv)

    server = create_dashboard_server(
        host=args.host,
        port=args.port,
        store_dir=args.store_dir,
        manifest_path=args.manifest_path,
        dashboard_html_path=args.output_html,
        start_empty=not args.keep_existing,
    )
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    LOGGER.info("Interactive Document Knowledge Explorer server listening at %s", url)
    print(
        json.dumps(
            {
                "status": "server_listening",
                "url": url,
                "dashboard_path": to_relative_path(args.output_html),
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down dashboard server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
