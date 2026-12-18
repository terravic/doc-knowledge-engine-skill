#!/usr/bin/env python3
"""Interactive Dashboard Local Backend Server (serve_dashboard.py).

Serves dashboard.html and provides local HTTP endpoints for single-file document
upload, staged Knowledge Base construction with real-time progress reporting,
and grounded prompt execution that dynamically populates the UI dashboard.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
from itertools import islice
import json
import logging
from pathlib import Path
import re
import socket
import sys
import threading
from typing import Any
import urllib.parse
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_STORE_DIR,
    is_safe_id,
    read_json_or_empty,
    resolve_safe_kb_dir,
    slugify_kb_id,
    to_relative_path,
    utc_now_iso,
)
from scripts.build_knowledge_graph import build_knowledge_graph
from scripts.index_vectors import index_vectors
from scripts.ingest_documents import ingest_documents
from scripts.llm_client import LOOPBACK_HOSTS, parse_bool
from scripts.query_engine import execute_query
from scripts.render_dashboard import (
    enrich_citations,
    enrich_figures,
    render_dashboard,
    render_empty_dashboard,
    resolve_status_badge,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("serve_dashboard")

MAX_REQUEST_BODY_BYTES = 50 * 1024 * 1024
_MAX_STORED_JOBS = 50
_MAX_RETAINED_PAYLOADS = 3
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_KB_WORD_SEP_RE = re.compile(r"[_\-]+")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_STATE_LOCK = threading.Lock()
_ACTIVE_STATE: dict[str, Any] = {
    "active_kb_id": None,
    "active_kb_name": None,
}


def _format_base_url(host: str, port: int) -> str:
    client_host = "127.0.0.1" if host == "0.0.0.0" else ("::1" if host == "::" else host)
    url_host = f"[{client_host}]" if ":" in client_host and not client_host.startswith("[") else client_host
    return f"http://{url_host}:{port}"


def _is_ipv6_host(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip("[]")).version == 6
    except ValueError:
        return False


def _allowed_cors_origin(origin: str | None, port: int) -> str | None:
    """Return origin if it is a same-port loopback HTTP origin, else None."""
    if not origin:
        return None
    cleaned = origin.strip()
    try:
        parsed = urllib.parse.urlparse(cleaned)
        origin_port = 80 if parsed.port is None else parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or parsed.hostname not in LOOPBACK_HOSTS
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
    raw = filename or "uploaded_document.pdf"
    base = re.split(r"[\\/]", raw)[-1]
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "uploaded_document.pdf"


def _humanize_kb_name(filename: str) -> str:
    stem = Path(filename).stem
    words = _KB_WORD_SEP_RE.sub(" ", stem).strip()
    return words.title() if words else "Uploaded Document KB"


def _evict_finished_jobs(store: dict[str, dict[str, Any]]) -> None:
    if len(store) < _MAX_STORED_JOBS:
        return
    for old_id in list(store.keys()):
        if len(store) < _MAX_STORED_JOBS:
            break
        if store[old_id].get("status") != "running":
            del store[old_id]


def _trim_retained_payloads(store: dict[str, dict[str, Any]]) -> None:
    """Keep full base64 dashboard_payload only on the most recent completed jobs to bound RAM."""
    payload_ids = [jid for jid, job in store.items() if "dashboard_payload" in job]
    for old_id in payload_ids[:-_MAX_RETAINED_PAYLOADS]:
        store[old_id].pop("dashboard_payload", None)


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


def _extract_corpus_topics(kg_data: dict[str, Any], all_nodes: list[dict[str, Any]]) -> list[str]:
    raw_topics = kg_data.get("document_profile", {}).get("top_induced_concepts", [])
    topics: list[str] = []
    for item in raw_topics:
        if isinstance(item, dict) and item.get("label"):
            topics.append(str(item["label"]))
        elif isinstance(item, str) and item.strip():
            topics.append(item)
        if len(topics) >= 6:
            return topics
    if topics:
        return topics
    return list(
        islice(
            (
                str(n.get("label", ""))
                for n in all_nodes
                if n.get("type") in ("COMPONENT", "PARAMETER", "SPECIFICATION")
                and len(str(n.get("label", ""))) >= 4
            ),
            6,
        )
    )


def _build_preview_subgraph(
    all_nodes: list[dict[str, Any]],
    all_edges: list[dict[str, Any]],
) -> dict[str, Any]:
    preview_nodes = all_nodes[:18]
    preview_node_ids = {n.get("id") for n in preview_nodes}
    preview_edges = list(
        islice(
            (
                e
                for e in all_edges
                if e.get("source") in preview_node_ids and e.get("target") in preview_node_ids
            ),
            28,
        )
    )
    return {"nodes": preview_nodes, "edges": preview_edges}


def _load_kb_snapshot_data(
    kb_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Load KB chunks, figures, graph nodes/edges, and topics without encoding any PNGs."""
    chunks_data = read_json_or_empty(kb_dir / "chunks.json")
    kg_data = read_json_or_empty(kb_dir / "knowledge_graph.json")
    chunks = chunks_data.get("chunks", [])
    raw_figures = chunks_data.get("figures", [])
    all_nodes = kg_data.get("nodes", [])
    all_edges = kg_data.get("links", [])
    corpus_topics = _extract_corpus_topics(kg_data, all_nodes)
    return chunks, raw_figures, all_nodes, all_edges, corpus_topics


def _enrich_valid_figures(
    raw_figures: list[dict[str, Any]],
    store_dir: Path,
    kb_id: str,
    uri_cache: dict[str, str],
) -> list[dict[str, Any]]:
    return [
        fig
        for fig in enrich_figures(raw_figures, store_dir=store_dir, kb_id=kb_id, uri_cache=uri_cache)
        if fig["image_uri"]
    ]


def _build_initial_kb_ready_payload(
    kb_id: str,
    kb_name: str,
    doc_name: str,
    store_dir: Path,
    api_base_url: str,
) -> dict[str, Any]:
    """Assemble the initial KB overview payload when document processing completes."""
    kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    chunks, raw_figures, all_nodes, all_edges, corpus_topics = _load_kb_snapshot_data(kb_dir)

    uri_cache: dict[str, str] = {}
    enriched_figures = _enrich_valid_figures(raw_figures[:12], store_dir, kb_id, uri_cache)

    preview_citations: list[dict[str, Any]] = []
    if chunks:
        first_chunk = chunks[0]
        preview_citations = enrich_citations(
            [
                {
                    "chunk_id": first_chunk.get("chunk_id", "c0001"),
                    "doc_name": first_chunk.get("doc_name", doc_name),
                    "section": first_chunk.get("section", "Document Overview"),
                    "page_number": int(first_chunk.get("page_number", 1)),
                    "text": str(first_chunk.get("text", ""))[:360],
                    "bbox": first_chunk.get("bbox", [0.08, 0.14, 0.92, 0.42]),
                    "page_image_path": first_chunk.get("page_image_path", ""),
                }
            ],
            store_dir=store_dir,
            kb_id=kb_id,
            uri_cache=uri_cache,
        )

    grounding_status, status_class = resolve_status_badge(False, "KB READY", False)
    return {
        "dashboard_mode": "populated",
        "api_base_url": api_base_url,
        "kb_id": kb_id,
        "kb_name": kb_name,
        "doc_name": doc_name,
        "query_id": "kb_ready",
        "timestamp": utc_now_iso(),
        "query": f"Document '{doc_name}' indexed into Knowledge Base '{kb_name}'. Enter a prompt above to run a grounded query.",
        "answer": (
            f"Knowledge Base '{kb_name}' ({kb_id}) has been built from '{doc_name}' "
            f"with {len(chunks)} hierarchical chunks, {len(enriched_figures)} extracted visual figures, "
            f"and {len(all_nodes)} Knowledge Graph nodes ({len(all_edges)} edges).\n\n"
            "Use the Prompt Edit Box above to ask any question about this document."
        ),
        "abstained": False,
        "grounding_status": grounding_status,
        "status_class": status_class,
        "top_score": 1.0,
        "citations": preview_citations,
        "figures": enriched_figures,
        "subgraph": _build_preview_subgraph(all_nodes, all_edges),
        "kg_facts": [],
        "corpus_topics": corpus_topics,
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
    job_store = _JOBS if jobs is None else jobs
    j_lock = _JOBS_LOCK if jobs_lock is None else jobs_lock
    state_dict = _ACTIVE_STATE if active_state is None else active_state
    s_lock = _STATE_LOCK if state_lock is None else state_lock

    def update_job(**updates: Any) -> None:
        with j_lock:
            if job_id in job_store:
                job_store[job_id].update(updates)
                job_store[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
                if "dashboard_payload" in updates:
                    _trim_retained_payloads(job_store)

    def fail_job(message: str, error: dict[str, Any] | None = None) -> None:
        extra = {"error": error} if error is not None else {}
        update_job(status="error", progress=100, stage="error", stage_message=message, **extra)

    try:
        update_job(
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
            fail_job(ing_res.get("message", "Failed to ingest uploaded document."), ing_res)
            return

        update_job(
            status="running",
            progress=58,
            stage="knowledge_graph",
            stage_message="Working on it: Inducing self-contained Knowledge Graph entities, measurements, and relations...",
        )
        kg_code, kg_res = build_knowledge_graph(kb_id=kb_id, store_dir=store_dir)
        if kg_code != 0:
            fail_job(kg_res.get("message", "Failed to build Knowledge Graph."), kg_res)
            return

        update_job(
            status="running",
            progress=84,
            stage="index_vectors",
            stage_message="Working on it: Generating 384-D L2-normalized vector embeddings in SQLite and NumPy...",
        )
        vec_code, vec_res = index_vectors(kb_id=kb_id, store_dir=store_dir)
        if vec_code != 0:
            fail_job(vec_res.get("message", "Failed to index dense vectors."), vec_res)
            return

        ready_payload = _build_initial_kb_ready_payload(
            kb_id=kb_id,
            kb_name=kb_name,
            doc_name=saved_path.name,
            store_dir=store_dir,
            api_base_url=api_base_url,
        )
        r_code, r_res = render_dashboard(
            query_result=ready_payload,
            output_html_path=dashboard_html_path,
            store_dir=store_dir,
            api_base_url=api_base_url,
        )
        if r_code != 0:
            fail_job(r_res.get("message", "Failed to render dashboard."), r_res)
            return
        with s_lock:
            state_dict["active_kb_id"] = kb_id
            state_dict["active_kb_name"] = kb_name

        update_job(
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
        fail_job(f"Error processing document: {exc}")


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
        _evict_finished_jobs(store)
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
    abstained = bool(q_res.get("abstained", False))
    grounding_status, status_class = resolve_status_badge(False, None, abstained)

    kb_dir = resolve_safe_kb_dir(store_dir, resolved_kb_id)
    snapshot_cache: tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[str],
    ] | None = None

    def get_snapshot() -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[str],
    ]:
        nonlocal snapshot_cache
        if snapshot_cache is None:
            snapshot_cache = _load_kb_snapshot_data(kb_dir)
        return snapshot_cache

    if abstained:
        enriched_citations: list[dict[str, Any]] = []
        enriched_figures: list[dict[str, Any]] = []
        q_subgraph: dict[str, Any] = {"nodes": [], "edges": []}
    else:
        uri_cache: dict[str, str] = {}
        enriched_citations = enrich_citations(
            q_res.get("citations", []), store_dir=store_dir, kb_id=resolved_kb_id, uri_cache=uri_cache
        )
        enriched_figures = _enrich_valid_figures(
            q_res.get("figures", []), store_dir, resolved_kb_id, uri_cache
        )
        if not enriched_figures:
            _, kb_raw_figures, _, _, _ = get_snapshot()
            enriched_figures = _enrich_valid_figures(
                kb_raw_figures[:12], store_dir, resolved_kb_id, uri_cache
            )

        q_subgraph = q_res.get("subgraph", {"nodes": [], "edges": []})
        if not q_subgraph.get("nodes"):
            _, _, kb_nodes, kb_edges, _ = get_snapshot()
            q_subgraph = _build_preview_subgraph(kb_nodes, kb_edges)

    corpus_topics = q_res.get("corpus_topics")
    if not corpus_topics:
        _, _, _, _, corpus_topics = get_snapshot()

    if "chunk_count" in q_res and "node_count" in q_res and "edge_count" in q_res:
        chunk_count = int(q_res["chunk_count"])
        node_count = int(q_res["node_count"])
        edge_count = int(q_res["edge_count"])
    else:
        kb_chunks, _, kb_nodes, kb_edges, _ = get_snapshot()
        chunk_count, node_count, edge_count = len(kb_chunks), len(kb_nodes), len(kb_edges)

    display_answer = q_res.get("display_answer")
    q_res_enriched = {
        **q_res,
        "answer": display_answer if (display_answer and not abstained) else q_res.get("answer", ""),
        "dashboard_mode": "populated",
        "api_base_url": api_base_url,
        "grounding_status": grounding_status,
        "status_class": status_class,
        "citations": enriched_citations,
        "figures": enriched_figures,
        "subgraph": q_subgraph,
        "chunk_count": chunk_count,
        "node_count": node_count,
        "edge_count": edge_count,
        "corpus_topics": corpus_topics,
    }

    r_code, r_res = render_dashboard(
        query_result=q_res_enriched,
        output_html_path=dashboard_html_path,
        store_dir=store_dir,
        api_base_url=api_base_url,
    )
    if r_code != 0:
        return r_code, r_res
    return 0, q_res_enriched


def _parse_http_llm_config(raw_llm_cfg: Any) -> dict[str, Any] | None:
    """Validate and sanitize optional llm_config received over HTTP (fail-closed)."""
    if raw_llm_cfg is None:
        return None
    if not isinstance(raw_llm_cfg, dict):
        raise ValueError("'llm_config' must be a JSON object.")
    if "api_url" in raw_llm_cfg or "ollama_host" in raw_llm_cfg:
        raise ValueError("Overriding 'api_url' or 'ollama_host' over HTTP is not permitted.")

    safe_cfg: dict[str, Any] = {}
    for key in ("model", "ollama_model"):
        val = raw_llm_cfg.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            raise ValueError(f"llm_config.{key} must be a string.")
        safe_cfg[key] = val
    if "use_ollama" in raw_llm_cfg:
        safe_cfg["use_ollama"] = parse_bool(raw_llm_cfg["use_ollama"])
    return safe_cfg


@dataclass
class _ServerContext:
    store_dir: Path
    manifest_path: Path
    dashboard_html_path: Path
    actual_port: int = 0
    api_base_url: str = ""
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    jobs_lock: threading.Lock = field(default_factory=threading.Lock)
    active_state: dict[str, Any] = field(
        default_factory=lambda: {"active_kb_id": None, "active_kb_name": None}
    )
    state_lock: threading.Lock = field(default_factory=threading.Lock)


class _DashboardHTTPServer(ThreadingHTTPServer):
    ctx: _ServerContext


class _DashboardHTTPServerV6(_DashboardHTTPServer):
    address_family = socket.AF_INET6


class _DashboardRequestHandler(BaseHTTPRequestHandler):
    server: _DashboardHTTPServer
    timeout = 30

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)

    def _cors_origin(self) -> str | None:
        return _allowed_cors_origin(self.headers.get("Origin"), self.server.ctx.actual_port)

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
        ctx = self.server.ctx
        route = urllib.parse.urlparse(self.path).path

        if route in ("/", "/dashboard.html"):
            try:
                html_bytes = ctx.dashboard_html_path.read_bytes()
            except FileNotFoundError:
                render_empty_dashboard(
                    output_html_path=ctx.dashboard_html_path,
                    store_dir=ctx.store_dir,
                    api_base_url=ctx.api_base_url,
                )
                html_bytes = ctx.dashboard_html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if route == "/api/health":
            with ctx.state_lock:
                active_kb_id = ctx.active_state.get("active_kb_id")
                active_kb_name = ctx.active_state.get("active_kb_name")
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
            job = get_job_status(job_id, jobs=ctx.jobs, jobs_lock=ctx.jobs_lock)
            if job is None:
                self._send_json(404, {"status": "error", "message": f"Job not found: {job_id}"})
            else:
                self._send_json(200, job)
            return

        self._send_json(404, {"status": "error", "message": f"Unknown route: {route}"})

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"status": "error", "message": "Invalid Content-Length header."})
            return None
        if length < 0:
            self._send_json(400, {"status": "error", "message": "Invalid Content-Length header."})
            return None
        if length > MAX_REQUEST_BODY_BYTES:
            self._send_json(413, {"status": "error", "message": "Payload exceeds maximum allowed size."})
            return None

        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"status": "error", "message": f"Invalid JSON payload: {exc}"})
            return None
        if not isinstance(body, dict):
            self._send_json(400, {"status": "error", "message": "Request body must be a JSON object."})
            return None
        return body

    def _handle_upload(self, body: dict[str, Any]) -> None:
        ctx = self.server.ctx
        raw_filename = body.get("filename")
        raw_b64 = body.get("content_base64")
        kb_name = body.get("kb_name")
        if not isinstance(raw_filename, str) or not isinstance(raw_b64, str):
            self._send_json(400, {"status": "error", "message": "'filename' and 'content_base64' must be strings."})
            return
        filename = raw_filename.strip()
        content_b64 = raw_b64.strip()
        if not filename or not content_b64:
            self._send_json(400, {"status": "error", "message": "Both 'filename' and 'content_base64' are required."})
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
            store_dir=ctx.store_dir,
            manifest_path=ctx.manifest_path,
            dashboard_html_path=ctx.dashboard_html_path,
            api_base_url=ctx.api_base_url,
            async_mode=True,
            jobs=ctx.jobs,
            jobs_lock=ctx.jobs_lock,
            active_state=ctx.active_state,
            state_lock=ctx.state_lock,
        )
        self._send_json(202, job_info)

    def _handle_query(self, body: dict[str, Any]) -> None:
        ctx = self.server.ctx
        raw_query = body.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            self._send_json(400, {"status": "error", "message": "Query prompt cannot be empty."})
            return
        kb_id = body.get("kb_id")
        kb_name = body.get("kb_name")
        if kb_id is not None and (not isinstance(kb_id, str) or not is_safe_id(kb_id)):
            self._send_json(400, {"status": "error", "message": "Invalid 'kb_id' parameter."})
            return
        if kb_name is not None and not isinstance(kb_name, str):
            self._send_json(400, {"status": "error", "message": "'kb_name' must be a string."})
            return
        try:
            safe_llm_config = _parse_http_llm_config(body.get("llm_config"))
        except ValueError as exc:
            self._send_json(400, {"status": "error", "message": str(exc)})
            return

        code, q_payload = execute_interactive_query(
            query=raw_query.strip(),
            kb_id=kb_id,
            kb_name=kb_name,
            store_dir=ctx.store_dir,
            manifest_path=ctx.manifest_path,
            dashboard_html_path=ctx.dashboard_html_path,
            api_base_url=ctx.api_base_url,
            llm_config=safe_llm_config,
            active_state=ctx.active_state,
            state_lock=ctx.state_lock,
        )
        self._send_json(200 if code == 0 else 400, q_payload)

    def do_POST(self) -> None:
        origin = self.headers.get("Origin")
        if origin and not self._cors_origin():
            self._send_json(403, {"status": "error", "message": "Cross-origin requests are not allowed."})
            return

        route = urllib.parse.urlparse(self.path).path
        body = self._read_json_body()
        if body is None:
            return

        if route == "/api/upload":
            self._handle_upload(body)
            return
        if route == "/api/query":
            self._handle_query(body)
            return
        self._send_json(404, {"status": "error", "message": f"Unknown POST route: {route}"})


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    store_dir: Path = DEFAULT_STORE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dashboard_html_path: Path = PROJECT_ROOT / "dashboard.html",
    start_empty: bool = True,
) -> ThreadingHTTPServer:
    """Create and configure a ThreadingHTTPServer for interactive UI uploads and queries."""
    bind_host = host.strip("[]")
    server_cls = _DashboardHTTPServerV6 if _is_ipv6_host(bind_host) else _DashboardHTTPServer
    server = server_cls((bind_host, port), _DashboardRequestHandler)
    actual_port = server.server_address[1]
    actual_api_base_url = _format_base_url(bind_host, actual_port)
    server.ctx = _ServerContext(
        store_dir=store_dir,
        manifest_path=manifest_path,
        dashboard_html_path=dashboard_html_path,
        actual_port=actual_port,
        api_base_url=actual_api_base_url,
    )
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
    url = _format_base_url(args.host, actual_port)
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
