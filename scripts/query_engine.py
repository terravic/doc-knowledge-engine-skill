#!/usr/bin/env python3
"""Hybrid Retrieval Engine, Knowledge Graph 2-Hop Traversal, and Strict Grounding Gate.

Executes Dense Vector Search + Lexical BM25-Weighted Overlap + 2-Hop Knowledge Graph
expansion against a localized Knowledge Base (.kb_store/<kb_id>/). Enforces the
Closed-Book Document Grounding Policy and returns the mandatory exact abstention
string when a query cannot be substantiated by the ingested documents.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_STORE_DIR,
    DEFAULT_VECTOR_CONFIG_PATH,
    atomic_write_text,
    is_safe_id,
    resolve_project_file,
    resolve_safe_kb_dir,
    to_relative_path,
)
from scripts.index_vectors import compute_embedding, tokenize_terms
from scripts.ingest_documents import load_manifest, slugify_kb_id
from scripts.llm_client import generate_grounded_llm_answer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("query_engine")

MANDATORY_ABSTENTION_MESSAGE = (
    "I cannot answer this question based on the provided document(s)."
)

CLOSED_BOOK_SYSTEM_PROMPT_TEMPLATE = """You are a strictly grounded document assistant. Answer the user's question using ONLY 
the provided context excerpts from the ingested document(s). 
DO NOT use any external knowledge, training data assumptions, or unstated facts.
If the provided context does not contain sufficient information to answer the question, 
respond EXACTLY with: "I cannot answer this question based on the provided document(s)."
"""


def resolve_target_kb(
    manifest: dict[str, Any],
    query: str,
    kb_id: str | None = None,
    kb_name: str | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve or disambiguate the target Knowledge Base from storage_manifest.json."""
    kbs: dict[str, Any] = manifest.get("knowledge_bases", {})
    if not kbs:
        return None, {
            "status": "error",
            "error_code": "NO_KNOWLEDGE_BASE",
            "message": "No Knowledge Bases are currently registered in storage_manifest.json.",
        }

    if kb_id:
        if kb_id in kbs:
            return kb_id, None
        slug = slugify_kb_id(kb_id)
        if slug in kbs:
            return slug, None
        return None, {
            "status": "error",
            "error_code": "KB_NOT_FOUND",
            "message": f"Knowledge Base '{kb_id}' was not found in storage_manifest.json.",
            "available_knowledge_bases": list(kbs.keys()),
        }

    if kb_name:
        for cid, entry in kbs.items():
            if entry.get("kb_name", "").lower() == kb_name.strip().lower():
                return cid, None
        slug = slugify_kb_id(kb_name)
        if slug in kbs:
            return slug, None
        return None, {
            "status": "error",
            "error_code": "KB_NOT_FOUND",
            "message": f"Knowledge Base named '{kb_name}' was not found.",
            "available_knowledge_bases": list(kbs.keys()),
        }

    if len(kbs) == 1:
        only_id = next(iter(kbs.keys()))
        return only_id, None

    # Disambiguate across multiple KBs by matching query terms against KB metadata
    q_terms = set(tokenize_terms(query))
    scores: list[tuple[int, str]] = []
    for cid, entry in kbs.items():
        meta_text = " ".join(
            [
                cid,
                entry.get("kb_name", ""),
                " ".join(entry.get("document_names", [])),
            ]
        )
        m_terms = set(tokenize_terms(meta_text))
        overlap = len(q_terms & m_terms)
        scores.append((overlap, cid))

    scores.sort(reverse=True)
    if scores[0][0] > 0 and scores[0][0] > scores[1][0]:
        return scores[0][1], None

    return None, {
        "status": "disambiguation_required",
        "message": (
            "Multiple Knowledge Bases are registered and the query could not be "
            "unambiguously matched to a single domain. Please specify --kb-id or --kb-name."
        ),
        "available_knowledge_bases": [
            {
                "kb_id": cid,
                "kb_name": entry.get("kb_name", cid),
                "documents": entry.get("document_names", []),
            }
            for cid, entry in kbs.items()
        ],
    }


def load_vectors_matrix(kb_dir: Path, chunk_count: int, dim: int = 384) -> np.ndarray:
    """Load and validate chunk embeddings from vectors.npy or vectors.db; fail closed on mismatch."""
    if chunk_count == 0:
        return np.zeros((0, dim), dtype=np.float32)

    errors: list[str] = []
    npy_path = kb_dir / "vectors.npy"
    if npy_path.exists():
        try:
            mat = np.load(str(npy_path))
            if mat.ndim == 2 and mat.shape == (chunk_count, dim):
                return mat.astype(np.float32, copy=False)
            errors.append(
                f"vectors.npy shape mismatch: expected ({chunk_count}, {dim}), got {mat.shape}"
            )
        except Exception as exc:
            errors.append(f"vectors.npy unreadable: {exc}")

    db_path = kb_dir / "vectors.db"
    if db_path.exists():
        mat = np.zeros((chunk_count, dim), dtype=np.float32)
        loaded_rows: set[int] = set()
        try:
            conn = sqlite3.connect(str(db_path))
            try:
                cur = conn.cursor()
                for row_idx, emb_dim, blob in cur.execute(
                    "SELECT row_idx, embedding_dim, vector_blob FROM chunk_vectors ORDER BY row_idx ASC"
                ):
                    if emb_dim != dim or len(blob) != dim * 4:
                        raise ValueError(
                            f"vectors.db dimension mismatch at row {row_idx}: expected {dim}, got {emb_dim} ({len(blob)} bytes)"
                        )
                    if 0 <= row_idx < chunk_count:
                        mat[row_idx] = np.frombuffer(blob, dtype=np.float32)
                        loaded_rows.add(row_idx)
            finally:
                conn.close()
        except sqlite3.Error as exc:
            errors.append(f"vectors.db unreadable: {exc}")
        else:
            if len(loaded_rows) == chunk_count:
                return mat
            errors.append(
                f"vectors.db row count mismatch: expected {chunk_count}, loaded {len(loaded_rows)}"
            )

    detail = "; ".join(errors) if errors else f"Neither vectors.npy nor vectors.db found in {kb_dir}"
    raise ValueError(f"Vector index missing or invalid (run index_vectors.py): {detail}")


def expand_2hop_subgraph(
    kg_data: dict[str, Any],
    query_terms: set[str],
    seed_chunk_ids: set[str],
    max_nodes: int = 40,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Perform 2-hop Knowledge Graph expansion and compute chunk graph centrality boosts."""
    nodes: list[dict[str, Any]] = kg_data.get("nodes", [])
    links: list[dict[str, Any]] = kg_data.get("links", [])
    node_map = {n["id"]: n for n in nodes}

    # Adjacency list (undirected for 2-hop neighborhood discovery, preserving directed edge data)
    adj: dict[str, list[dict[str, Any]]] = {n["id"]: [] for n in nodes}
    for edge in links:
        src, dst = edge["source"], edge["target"]
        if src in adj:
            adj[src].append(edge)
        if dst in adj:
            adj[dst].append(edge)

    # Identify seed nodes matching query terms or belonging to top candidate chunks
    seed_nodes: set[str] = set()
    for n in nodes:
        n_terms = set(tokenize_terms(n.get("label", "")))
        if n_terms & query_terms:
            seed_nodes.add(n["id"])
        elif set(n.get("chunk_ids", [])) & seed_chunk_ids:
            seed_nodes.add(n["id"])

    # Deterministic 2-hop BFS traversal across PYTHONHASHSEED values
    ordered_seeds = sorted(seed_nodes)
    visited_nodes: dict[str, int] = {nid: 0 for nid in ordered_seeds}
    frontier: list[str] = ordered_seeds
    active_edges: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()

    for hop in range(1, 3):
        next_frontier: set[str] = set()
        for nid in frontier:
            for edge in adj.get(nid, []):
                ekey = (edge["source"], edge["target"], edge.get("relation", "LINK"))
                if ekey not in seen_edge_keys:
                    seen_edge_keys.add(ekey)
                    active_edges.append(edge)
                neighbor = edge["target"] if edge["source"] == nid else edge["source"]
                if neighbor not in visited_nodes and len(visited_nodes) < max_nodes:
                    visited_nodes[neighbor] = hop
                    next_frontier.add(neighbor)
        frontier = sorted(next_frontier)

    # Compute chunk centrality boosts based on participation in the 2-hop neighborhood
    chunk_graph_scores: dict[str, float] = {}
    for nid, hop_dist in visited_nodes.items():
        node_obj = node_map.get(nid, {})
        hop_weight = 1.0 if hop_dist == 0 else (0.65 if hop_dist == 1 else 0.35)
        for cid in node_obj.get("chunk_ids", []):
            chunk_graph_scores[cid] = chunk_graph_scores.get(cid, 0.0) + hop_weight

    if chunk_graph_scores:
        max_cg = max(chunk_graph_scores.values())
        if max_cg > 0:
            chunk_graph_scores = {k: min(1.0, v / max_cg) for k, v in chunk_graph_scores.items()}

    def _make_short_label(n_obj: dict[str, Any]) -> str:
        raw = str(n_obj.get("label", n_obj.get("id", ""))).strip()
        ntype = str(n_obj.get("type", "ENTITY"))
        if ntype == "SECTION":
            # Keep "Section X.Y" concise in graph view; full title shows on click
            parts = raw.split(":")
            if len(parts) > 1 and len(parts[0]) <= 16:
                return parts[0].strip()
        if ntype == "PROCEDURE_STEP":
            parts = raw.split(":")
            if len(parts) > 1 and len(parts[0]) <= 12:
                return parts[0].strip()
        if len(raw) <= 18:
            return raw
        return raw[:16].rstrip() + "..."

    type_priority = {
        "SECTION": 0,
        "COMPONENT": 1,
        "PROCEDURE_STEP": 2,
        "PARAMETER": 3,
        "SPECIFICATION": 4,
        "FIGURE": 5,
        "WARNING": 6,
        "DOCUMENT": 7,
    }
    visual_limit = min(max_nodes, 16)
    ranked_nids = sorted(
        [nid for nid in visited_nodes if nid in node_map and node_map[nid].get("type") != "DOCUMENT"],
        key=lambda nid: (
            type_priority.get(node_map[nid].get("type", "ENTITY"), 8),
            visited_nodes[nid],
            -len(adj.get(nid, [])),
            nid,
        ),
    )[:visual_limit]

    subgraph_nodes = [
        {
            "id": nid,
            "label": node_map[nid].get("label", nid),
            "short_label": _make_short_label(node_map[nid]),
            "type": node_map[nid].get("type", "ENTITY"),
            "hop": visited_nodes[nid],
            "doc_name": node_map[nid].get("doc_name", ""),
            "page_number": node_map[nid].get("page_number", 1),
            "chunk_ids": node_map[nid].get("chunk_ids", []),
        }
        for nid in ranked_nids
    ]
    allowed_ids = {n["id"] for n in subgraph_nodes}
    subgraph_edges = [
        {
            "source": e["source"],
            "target": e["target"],
            "relation": e.get("relation", "LINK"),
        }
        for e in active_edges
        if e["source"] in allowed_ids and e["target"] in allowed_ids
    ]

    return chunk_graph_scores, {"nodes": subgraph_nodes, "edges": subgraph_edges}


def execute_query(
    query: str,
    kb_id: str | None = None,
    kb_name: str | None = None,
    top_k: int | None = None,
    store_dir: Path = DEFAULT_STORE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    config_path: Path = DEFAULT_VECTOR_CONFIG_PATH,
    llm_config: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run hybrid search, 2-hop graph expansion, and strict closed-book grounding validation."""
    if kb_id is not None and not is_safe_id(kb_id):
        return 2, {
            "status": "error",
            "error_code": "INVALID_KB_ID",
            "message": f"Invalid kb_id '{kb_id}': must match [A-Za-z0-9_-]{{1,128}}.",
        }

    manifest = load_manifest(manifest_path)
    resolved_kb_id, disambig_or_err = resolve_target_kb(manifest, query, kb_id=kb_id, kb_name=kb_name)
    if disambig_or_err is not None:
        code = 2 if disambig_or_err.get("status") == "error" else 0
        return code, disambig_or_err

    assert resolved_kb_id is not None
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, resolved_kb_id)
    except ValueError as exc:
        return 2, {
            "status": "error",
            "error_code": "INVALID_KB_ID",
            "message": str(exc),
        }

    kb_entry = manifest["knowledge_bases"][resolved_kb_id]
    chunks_path = kb_dir / "chunks.json"
    kg_path = kb_dir / "knowledge_graph.json"

    if not chunks_path.exists():
        return 2, {
            "status": "error",
            "error_code": "KB_CORRUPTED",
            "message": f"Missing chunks.json in {kb_dir}",
        }

    chunks_payload = json.loads(chunks_path.read_text(encoding="utf-8-sig"))
    chunks: list[dict[str, Any]] = chunks_payload.get("chunks", [])
    figures: list[dict[str, Any]] = chunks_payload.get("figures", [])
    kg_data = (
        json.loads(kg_path.read_text(encoding="utf-8-sig"))
        if kg_path.exists()
        else {"nodes": [], "links": []}
    )

    # Load retrieval & grounding gate parameters
    w_vec, w_lex, w_kg = 0.45, 0.40, 0.15
    min_grounding_score = 0.22
    min_matched_query_terms = 1
    min_term_coverage = 0.25
    abstention_message = MANDATORY_ABSTENTION_MESSAGE
    dim = 384
    configured_top_k = 4
    resolved_cfg = resolve_project_file(config_path)
    if resolved_cfg.exists():
        try:
            cfg = json.loads(resolved_cfg.read_text(encoding="utf-8-sig"))
            dim = int(cfg.get("embedding_config", {}).get("embedding_dimension", 384))
            r_cfg = cfg.get("retrieval_config", {})
            configured_top_k = int(r_cfg.get("top_k_chunks", 5))
            fw = r_cfg.get("fusion_weights", {})
            w_vec = float(fw.get("dense_vector_similarity", 0.45))
            w_lex = float(fw.get("lexical_bm25_overlap", 0.40))
            w_kg = float(fw.get("knowledge_graph_centrality", 0.15))
            gg = r_cfg.get("grounding_gate", {})
            min_grounding_score = float(gg.get("min_grounding_score", 0.22))
            min_matched_query_terms = int(gg.get("min_matched_query_terms", 1))
            min_term_coverage = float(gg.get("min_term_coverage_ratio", 0.25))
            abstention_message = str(gg.get("mandatory_abstention_message") or MANDATORY_ABSTENTION_MESSAGE)
        except Exception:
            pass

    if dim <= 0:
        return 2, {
            "status": "error",
            "error_code": "INVALID_CONFIG",
            "message": f"Embedding dimension must be > 0, got {dim}",
        }

    resolved_top_k = configured_top_k if top_k is None else top_k
    if resolved_top_k < 1:
        return 2, {
            "status": "error",
            "error_code": "INVALID_TOP_K",
            "message": f"--top-k must be >= 1, got {resolved_top_k}",
        }

    query_terms = tokenize_terms(query)
    query_term_set = set(query_terms)
    query_emb = compute_embedding(query, dim=dim)
    try:
        matrix = load_vectors_matrix(kb_dir, len(chunks), dim=dim)
    except ValueError as exc:
        return 2, {
            "status": "error",
            "error_code": "VECTORS_INVALID",
            "message": str(exc),
        }

    # 1. Dense cosine similarity
    if len(chunks) > 0:
        dense_scores = np.clip(matrix @ query_emb, 0.0, 1.0)
    else:
        dense_scores = np.zeros(0, dtype=np.float32)

    # 2. Lexical BM25-style weighted overlap with corpus-intrinsic IDF
    doc_freqs: dict[str, int] = {}
    chunk_term_sets: list[set[str]] = []
    for chunk in chunks:
        ctext = f"{chunk.get('doc_name', '')} {chunk.get('section', '')} {chunk.get('text', '')}"
        cset = set(tokenize_terms(ctext))
        chunk_term_sets.append(cset)
        for tok in cset:
            doc_freqs[tok] = doc_freqs.get(tok, 0) + 1

    total_docs = max(1, len(chunks))
    lexical_scores: list[float] = []
    matched_terms_per_chunk: list[set[str]] = []

    in_corpus_query_terms = {qt for qt in query_term_set if doc_freqs.get(qt, 0) > 0}
    q_weights: dict[str, float] = {}
    for qt in query_term_set:
        df = doc_freqs.get(qt, 0)
        if df == 0 and len(in_corpus_query_terms) >= 2:
            # Conversational query words absent from the document should not dominate total_q_weight
            q_weights[qt] = 0.25
        else:
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            num_boost = 1.6 if any(ch.isdigit() for ch in qt) else 1.0
            q_weights[qt] = max(0.2, idf) * num_boost

    total_q_weight = sum(q_weights.values()) or 1.0

    for idx, cset in enumerate(chunk_term_sets):
        matched = query_term_set & cset
        matched_terms_per_chunk.append(matched)
        score = sum(q_weights[t] for t in matched) / total_q_weight
        lexical_scores.append(min(1.0, score))

    # Universal structural discourse markers (Table of Contents leaders & numbered enumeration steps)
    toc_leader_re = re.compile(r"(?:\.{2,}|\s{3,})\s*(\d{1,3})\b")
    proc_step_re = re.compile(
        r"(?:^|\n)\s*(?:Step\s*\d+|[1-9]\d?[\.\)]\s+[A-Z]|\([1-9a-z]\)\s+)",
        re.IGNORECASE,
    )

    def _is_toc_chunk(ch: dict[str, Any]) -> bool:
        sec_l = str(ch.get("section", "")).lower()
        txt = str(ch.get("text", ""))
        txt_l = txt.lower()
        if "table of contents" in sec_l or "table of contents" in txt_l:
            return True
        if sec_l.strip() in ("contents", "index"):
            return True
        leader_hits = len(toc_leader_re.findall(txt))
        return leader_hits >= 3

    toc_target_pages: set[int] = set()
    for ch in chunks:
        if _is_toc_chunk(ch):
            for raw_line in str(ch.get("text", "")).splitlines():
                line_terms = set(tokenize_terms(raw_line))
                if len(line_terms & query_term_set) >= 1:
                    for m_pg in toc_leader_re.finditer(raw_line):
                        try:
                            toc_target_pages.add(int(m_pg.group(1)))
                        except ValueError:
                            pass

    non_toc_exists = any(not _is_toc_chunk(c) for c in chunks)

    # Seed chunks for graph expansion (preferring non-ToC chunks)
    preliminary_pairs = sorted(
        range(len(chunks)),
        key=lambda i: (
            (0.15 if (_is_toc_chunk(chunks[i]) and non_toc_exists) else 1.0)
            * (0.5 * float(dense_scores[i]) + 0.5 * lexical_scores[i])
        ),
        reverse=True,
    )
    seed_chunk_ids = {chunks[i]["chunk_id"] for i in preliminary_pairs[:3]}

    # 3. Knowledge Graph 2-Hop expansion
    kg_scores_map, subgraph_view = expand_2hop_subgraph(
        kg_data=kg_data,
        query_terms=query_term_set,
        seed_chunk_ids=seed_chunk_ids,
    )

    # 4. Hybrid Fusion Scoring with Universal Structural Discourse Boosting
    scored_chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        cid = chunk["chunk_id"]
        v_score = float(dense_scores[idx])
        l_score = lexical_scores[idx]
        g_score = kg_scores_map.get(cid, 0.0)
        fused = (w_vec * v_score) + (w_lex * l_score) + (w_kg * g_score)

        is_toc = _is_toc_chunk(chunk)
        if is_toc and non_toc_exists:
            fused *= 0.15
        else:
            if int(chunk.get("page_number", 0)) in toc_target_pages and l_score > 0.05:
                fused = min(1.0, fused + 0.28)
            step_hits = len(proc_step_re.findall(str(chunk.get("text", ""))))
            if l_score >= 0.20 and step_hits >= 1:
                fused = min(1.0, fused + min(0.20, 0.06 * step_hits))

        scored_chunks.append(
            {
                "chunk": chunk,
                "fused_score": round(fused, 4),
                "vector_score": round(v_score, 4),
                "lexical_score": round(l_score, 4),
                "graph_score": round(g_score, 4),
                "matched_terms": sorted(matched_terms_per_chunk[idx]),
                "is_toc": is_toc,
            }
        )

    scored_chunks.sort(key=lambda item: item["fused_score"], reverse=True)
    top_candidates = scored_chunks[:resolved_top_k]

    # 5. Strict Grounding & Abstention Gate
    union_matched_terms: set[str] = set()
    for item in top_candidates[:2]:
        union_matched_terms.update(item["matched_terms"])

    term_coverage_ratio = (
        len(union_matched_terms) / len(query_term_set) if query_term_set else 0.0
    )
    best_score = top_candidates[0]["fused_score"] if top_candidates else 0.0
    best_lexical = max((c["lexical_score"] for c in top_candidates[:2]), default=0.0)

    is_grounded = (
        bool(top_candidates)
        and best_score >= min_grounding_score
        and len(union_matched_terms) >= min_matched_query_terms
        and term_coverage_ratio >= min_term_coverage
        and best_lexical >= 0.20
    )

    query_hash = hashlib.sha256(f"{resolved_kb_id}:{query}".encode("utf-8")).hexdigest()[:12]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not is_grounded:
        result_payload = {
            "status": "completed",
            "query_id": query_hash,
            "timestamp": timestamp,
            "kb_id": resolved_kb_id,
            "kb_name": kb_entry.get("kb_name", resolved_kb_id),
            "query": query,
            "abstained": True,
            "grounding_status": "ABSTAINED",
            "top_score": round(best_score, 4),
            "term_coverage_ratio": round(term_coverage_ratio, 4),
            "answer": abstention_message,
            "closed_book_prompt": CLOSED_BOOK_SYSTEM_PROMPT_TEMPLATE,
            "citations": [],
            "figures": [],
            "subgraph": {"nodes": [], "edges": []},
        }
        LOGGER.info(
            "Grounding Gate ABSTAINED for query '%s' (score=%.4f, coverage=%.2f).",
            query,
            best_score,
            term_coverage_ratio,
        )
        return 0, result_payload

    # Select substantiated chunks for citation synthesis (excluding ToC chunks when body chunks match)
    non_toc_candidates = [c for c in top_candidates if not c.get("is_toc")]
    candidate_pool = non_toc_candidates if non_toc_candidates else top_candidates
    substantiated = [
        c for c in candidate_pool if c["lexical_score"] > 0.15 or c["fused_score"] >= best_score * 0.72
    ][:3]
    if not substantiated:
        substantiated = candidate_pool[:2]

    answer_lines: list[str] = []
    citations_list: list[dict[str, Any]] = []
    linked_figure_paths: set[str] = set()
    cited_pages: list[int] = []

    for idx_s, item in enumerate(substantiated):
        ch = item["chunk"]
        cited_pages.append(int(ch.get("page_number", 1)))
        citation_tag = (
            f"[Source: {ch['doc_name']}, Section: {ch['section']}, Page: {ch['page_number']}]"
        )
        # Clean out any stray dotted ToC leader lines from the passage
        clean_lines = [
            ln.strip()
            for ln in str(ch["text"]).splitlines()
            if ln.strip() and len(toc_leader_re.findall(ln)) == 0
        ]
        cleaned_passage = "\n".join(clean_lines).strip() or str(ch["text"]).strip()
        if idx_s == 0:
            answer_lines.append(
                f"Grounded Answer ({ch['section']}, Page {ch['page_number']}):\n{cleaned_passage} {citation_tag}"
            )
        else:
            answer_lines.append(f"Supporting Evidence ({ch['section']}, Page {ch['page_number']}):\n{cleaned_passage} {citation_tag}")

        citations_list.append(
            {
                "chunk_id": ch["chunk_id"],
                "doc_name": ch["doc_name"],
                "chapter": ch.get("chapter", "Chapter 1"),
                "section": ch["section"],
                "page_number": ch["page_number"],
                "bbox": ch.get("bbox", [0.05, 0.15, 0.95, 0.45]),
                "text": cleaned_passage,
                "page_image_path": to_relative_path(kb_dir / ch["page_image_path"]) if ch.get("page_image_path") else "",
                "fused_score": item["fused_score"],
            }
        )
        for fp in ch.get("figure_paths", []):
            linked_figure_paths.add(fp)

    # Sort figures by closeness to the cited answer pages so Title/ToC images never crowd out answer visuals
    primary_page = cited_pages[0] if cited_pages else 1
    candidate_figs: list[tuple[int, dict[str, Any]]] = []
    for fig in figures:
        is_exact_link = fig.get("media_path") in linked_figure_paths
        same_doc = fig.get("doc_name") in {c["doc_name"] for c in citations_list}
        if is_exact_link or same_doc:
            fig_page = int(fig.get("page_number", 1))
            dist_key = (0 if fig_page == primary_page else 1, abs(fig_page - primary_page), 0 if is_exact_link else 1)
            candidate_figs.append(
                (
                    dist_key,
                    {
                        "id": fig["id"],
                        "label": fig["label"],
                        "doc_name": fig["doc_name"],
                        "page_number": fig_page,
                        "image_path": to_relative_path(kb_dir / fig["media_path"]),
                    },
                )
            )
    candidate_figs.sort(key=lambda pair: pair[0])
    matched_figures: list[dict[str, Any]] = [pair[1] for pair in candidate_figs[:6]]

    # Also include the cited page snapshots in matched_figures if no embedded schematic was on the exact cited page
    if citations_list and not any(f["page_number"] == primary_page for f in matched_figures):
        c0 = citations_list[0]
        if c0.get("page_image_path"):
            matched_figures.insert(
                0,
                {
                    "id": f"fig_cited_p{c0['page_number']}",
                    "label": f"Cited Section Visual: {c0['section']} ({c0['doc_name']} p.{c0['page_number']})",
                    "doc_name": c0["doc_name"],
                    "page_number": c0["page_number"],
                    "image_path": c0["page_image_path"],
                },
            )

    # Extract human-readable Knowledge Graph triples for the query subgraph
    sub_node_map = {n["id"]: n for n in subgraph_view.get("nodes", [])}
    kg_facts: list[dict[str, str]] = []
    for edge in subgraph_view.get("edges", []):
        src_n = sub_node_map.get(edge["source"])
        dst_n = sub_node_map.get(edge["target"])
        if src_n and dst_n:
            rel_name = edge.get("relation", "LINK")
            if rel_name != "PART_OF" or (src_n.get("type") != "SECTION" and dst_n.get("type") != "SECTION"):
                kg_facts.append(
                    {
                        "source": str(src_n.get("label", edge["source"])),
                        "source_type": str(src_n.get("type", "ENTITY")),
                        "relation": str(rel_name),
                        "target": str(dst_n.get("label", edge["target"])),
                        "target_type": str(dst_n.get("type", "ENTITY")),
                        "doc_name": str(src_n.get("doc_name") or dst_n.get("doc_name") or ""),
                    }
                )

    corpus_topics: list[str] = []
    profile_path = kb_dir / "document_profile.json"
    if profile_path.exists():
        try:
            prof = json.loads(profile_path.read_text(encoding="utf-8-sig"))
            corpus_topics = [
                c["label"] for c in prof.get("induced_domain_concepts", [])[:10] if "label" in c
            ]
        except Exception:
            pass

    if kg_facts:
        kg_summary_lines = [
            f"- {f['source']} [{f['relation']}] -> {f['target']}" for f in kg_facts[:5]
        ]
        answer_lines.append(
            "Knowledge Graph Grounded Relationships:\n" + "\n".join(kg_summary_lines)
        )

    # 6. Synthesize a clean, concise grounded answer (via LLM when configured, or discourse synthesis)
    llm_answer = generate_grounded_llm_answer(
        query=query,
        citations=citations_list,
        kg_facts=kg_facts,
        llm_config=llm_config,
    )
    if llm_answer:
        display_answer = llm_answer
    else:
        display_blocks: list[str] = []
        for idx_c, cit in enumerate(citations_list[:2]):
            raw_lines = [ln.strip() for ln in str(cit.get("text", "")).splitlines() if ln.strip()]
            merged_lines: list[str] = []
            for ln in raw_lines:
                is_new_item = bool(re.match(r"^(?:[1-9]\d?[\.\)]|Step\s+\d+|[-*])\s+", ln, re.IGNORECASE))
                if not merged_lines or is_new_item or merged_lines[-1].endswith((".", "!", "?", ":")):
                    merged_lines.append(ln)
                else:
                    merged_lines[-1] = f"{merged_lines[-1]} {ln}"
            body_text = "\n".join(merged_lines).strip()
            if idx_c == 0:
                display_blocks.append(f"{cit['section']} (Page {cit['page_number']}):\n{body_text}")
            else:
                display_blocks.append(f"Additional Detail - {cit['section']} (Page {cit['page_number']}):\n{body_text}")
        display_answer = "\n\n".join(display_blocks).strip()

    synthesized_answer = "\n\n".join(answer_lines)
    result_payload = {
        "status": "completed",
        "query_id": query_hash,
        "timestamp": timestamp,
        "kb_id": resolved_kb_id,
        "kb_name": kb_entry.get("kb_name", resolved_kb_id),
        "query": query,
        "abstained": False,
        "grounding_status": "GROUNDED",
        "top_score": round(best_score, 4),
        "term_coverage_ratio": round(term_coverage_ratio, 4),
        "answer": synthesized_answer,
        "display_answer": display_answer,
        "closed_book_prompt": CLOSED_BOOK_SYSTEM_PROMPT_TEMPLATE,
        "citations": citations_list,
        "figures": matched_figures,
        "subgraph": subgraph_view,
        "kg_facts": kg_facts[:12],
        "corpus_topics": corpus_topics,
    }
    LOGGER.info(
        "Grounding Gate PASSED for query '%s' (score=%.4f, citations=%d).",
        query,
        best_score,
        len(citations_list),
    )
    return 0, result_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute strictly grounded hybrid retrieval against a localized Knowledge Base."
    )
    parser.add_argument(
        "--query",
        required=True,
        type=str,
        help="User question to evaluate against the Knowledge Base.",
    )
    parser.add_argument(
        "--kb-id",
        default=None,
        type=str,
        help="Target Knowledge Base identifier.",
    )
    parser.add_argument(
        "--kb-name",
        default=None,
        type=str,
        help="Target Knowledge Base human-readable display name.",
    )
    parser.add_argument(
        "--top-k",
        default=None,
        type=int,
        help="Number of top candidate chunks to retrieve (overrides vector_index_config.json).",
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
        "--output-json",
        default=None,
        type=Path,
        help="Optional file path to save the structured query result JSON.",
    )
    args = parser.parse_args(argv)

    code, payload = execute_query(
        query=args.query,
        kb_id=args.kb_id,
        kb_name=args.kb_name,
        top_k=args.top_k,
        store_dir=args.store_dir,
        manifest_path=args.manifest_path,
    )
    if args.output_json:
        atomic_write_text(args.output_json, json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
