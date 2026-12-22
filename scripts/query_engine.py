#!/usr/bin/env python3
"""Hybrid Retrieval Engine, Knowledge Graph 2-Hop Traversal, and Strict Grounding Gate.

Executes Dense Vector Search + Lexical BM25-Weighted Overlap + 2-Hop Knowledge Graph
expansion against a localized Knowledge Base (.kb_store/<kb_id>/). Enforces the
Closed-Book Document Grounding Policy and returns the mandatory exact abstention
string when a query cannot be substantiated by the ingested documents.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import heapq
from itertools import islice
import json
import logging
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
    JsonLoadError,
    atomic_write_json,
    error_response,
    extract_chunks_and_figures,
    is_safe_id,
    load_json_object,
    load_manifest,
    load_vector_config,
    read_json_or_empty,
    resolve_safe_kb_dir,
    slugify_kb_id,
    to_relative_path,
    utc_now_iso,
)
from scripts.index_vectors import compute_embedding, tokenize_terms
from scripts.llm_client import MANDATORY_ABSTENTION_MESSAGE, generate_grounded_llm_answer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("query_engine")

CLOSED_BOOK_SYSTEM_PROMPT_TEMPLATE = f"""You are a strictly grounded document assistant. Answer the user's question using ONLY 
the provided context excerpts from the ingested document(s). 
DO NOT use any external knowledge, training data assumptions, or unstated facts.
If the provided context does not contain sufficient information to answer the question, 
respond EXACTLY with: "{MANDATORY_ABSTENTION_MESSAGE}"
"""

_TOC_LEADER_RE = re.compile(r"(?:\.{2,}|\s{3,})\s*(\d{1,3})\b")
_PROC_STEP_RE = re.compile(
    r"(?:^|\n)\s*(?:Step\s*\d+|[1-9]\d?[\.\)]\s+[A-Z]|\([1-9a-z]\)\s+)",
    re.IGNORECASE,
)
_HAS_DIGIT_RE = re.compile(r"\d")
_HOP_WEIGHTS = {0: 1.0, 1: 0.65, 2: 0.35}
_TOC_PENALTY_FACTOR = 0.15
_TOC_TARGET_PAGE_BOOST = 0.28
_TOC_TARGET_MIN_LEXICAL = 0.05
_MIN_GROUNDED_LEXICAL_SCORE = 0.20
_PROC_STEP_BOOST_PER_HIT = 0.06
_PROC_STEP_MAX_BOOST = 0.20
_COLON_PREFIX_LIMITS = {"SECTION": 16, "PROCEDURE_STEP": 12}
_TYPE_PRIORITY = {
    "SECTION": 0,
    "COMPONENT": 1,
    "PROCEDURE_STEP": 2,
    "PARAMETER": 3,
    "SPECIFICATION": 4,
    "FIGURE": 5,
    "WARNING": 6,
    "DOCUMENT": 7,
}


@dataclass(frozen=True)
class _RetrievalConfig:
    dim: int = 384
    top_k: int = 5
    w_vec: float = 0.45
    w_lex: float = 0.40
    w_kg: float = 0.15
    min_grounding_score: float = 0.22
    min_matched_query_terms: int = 1
    min_term_coverage: float = 0.25
    abstention_message: str = MANDATORY_ABSTENTION_MESSAGE


def _load_retrieval_config(config_path: Path) -> _RetrievalConfig:
    cfg = load_vector_config(config_path, LOGGER)
    if not cfg:
        return _RetrievalConfig()
    try:
        r_cfg = cfg.get("retrieval_config", {})
        fw = r_cfg.get("fusion_weights", {})
        gg = r_cfg.get("grounding_gate", {})
        return _RetrievalConfig(
            dim=int(cfg.get("embedding_config", {}).get("embedding_dimension", 384)),
            top_k=int(r_cfg.get("top_k_chunks", 5)),
            w_vec=float(fw.get("dense_vector_similarity", 0.45)),
            w_lex=float(fw.get("lexical_bm25_overlap", 0.40)),
            w_kg=float(fw.get("knowledge_graph_centrality", 0.15)),
            min_grounding_score=float(gg.get("min_grounding_score", 0.22)),
            min_matched_query_terms=int(gg.get("min_matched_query_terms", 1)),
            min_term_coverage=float(gg.get("min_term_coverage_ratio", 0.25)),
            abstention_message=str(gg.get("mandatory_abstention_message") or MANDATORY_ABSTENTION_MESSAGE),
        )
    except Exception as exc:
        LOGGER.warning("Could not parse retrieval config (%s); using defaults.", exc)
        return _RetrievalConfig()


def _make_short_label(n_obj: dict[str, Any]) -> str:
    """Format a compact graph node label; full title displays on click."""
    raw = str(n_obj.get("label", n_obj.get("id", ""))).strip()
    prefix_limit = _COLON_PREFIX_LIMITS.get(str(n_obj.get("type", "ENTITY")))
    if prefix_limit is not None:
        head, sep, _ = raw.partition(":")
        if sep and len(head) <= prefix_limit:
            return head.strip()
    return raw if len(raw) <= 18 else raw[:16].rstrip() + "..."


def _count_matches_capped(pattern: re.Pattern[str], text: str, limit: int) -> int:
    """Count regex matches up to limit without scanning the remainder of text."""
    return sum(1 for _ in islice(pattern.finditer(text), limit))


def _is_toc_chunk(ch: dict[str, Any]) -> bool:
    sec_l = str(ch.get("section", "")).lower()
    if "table of contents" in sec_l or sec_l.strip() in ("contents", "index"):
        return True
    txt = str(ch.get("text", ""))
    if "table of contents" in txt.lower():
        return True
    return _count_matches_capped(_TOC_LEADER_RE, txt, 3) >= 3


def _score_lexical_bm25(
    chunks: list[dict[str, Any]],
    query_term_set: set[str],
) -> tuple[np.ndarray, list[set[str]]]:
    """Compute corpus-intrinsic BM25-weighted lexical overlap in a single pass via NumPy."""
    n = len(chunks)
    if n == 0 or not query_term_set:
        return np.zeros(n, dtype=np.float64), [set() for _ in range(n)]

    q_list = sorted(query_term_set)
    q_index = {qt: i for i, qt in enumerate(q_list)}
    hits = np.zeros((n, len(q_list)), dtype=np.float64)
    matched_terms_per_chunk: list[set[str]] = []

    for row_idx, chunk in enumerate(chunks):
        ctext = f"{chunk.get('doc_name', '')} {chunk.get('section', '')} {chunk.get('text', '')}"
        matched = query_term_set.intersection(tokenize_terms(ctext))
        matched_terms_per_chunk.append(matched)
        for tok in matched:
            hits[row_idx, q_index[tok]] = 1.0

    df = hits.sum(axis=0)
    in_corpus_count = int(np.count_nonzero(df))
    idf = np.log1p((max(1, n) - df + 0.5) / (df + 0.5))
    num_boost = np.array(
        [1.6 if _HAS_DIGIT_RE.search(qt) else 1.0 for qt in q_list],
        dtype=np.float64,
    )
    raw_weights = np.maximum(0.2, idf) * num_boost
    # Conversational query words absent from the document should not dominate total_q_weight
    q_weights = np.where(df == 0, 0.25, raw_weights) if in_corpus_count >= 2 else raw_weights
    total_q_weight = float(q_weights.sum()) or 1.0
    lexical_scores = np.minimum(1.0, (hits @ q_weights) / total_q_weight)
    return lexical_scores, matched_terms_per_chunk


def _extract_toc_target_pages(
    chunks: list[dict[str, Any]],
    toc_flags: list[bool],
    query_term_set: set[str],
) -> set[int]:
    """Extract target page numbers referenced by ToC lines matching any query term."""
    toc_target_pages: set[int] = set()
    for ch, is_toc in zip(chunks, toc_flags):
        if not is_toc:
            continue
        for raw_line in str(ch.get("text", "")).splitlines():
            if query_term_set.isdisjoint(tokenize_terms(raw_line)):
                continue
            for m_pg in _TOC_LEADER_RE.finditer(raw_line):
                toc_target_pages.add(int(m_pg.group(1)))
    return toc_target_pages


def _select_matched_figures(
    figures: list[dict[str, Any]],
    citations_list: list[dict[str, Any]],
    linked_figure_paths: set[str],
    cited_pages: list[int],
    kb_dir: Path,
) -> list[dict[str, Any]]:
    """Rank figures by proximity to the primary cited page so Title/ToC images do not crowd out answer visuals."""
    primary_page = cited_pages[0] if cited_pages else 1
    cited_doc_names = {c["doc_name"] for c in citations_list}
    candidate_figs: list[tuple[tuple[int, int, int], int, int, dict[str, Any]]] = []
    for idx, fig in enumerate(figures):
        media_path = fig.get("media_path")
        if not isinstance(media_path, str) or not media_path.strip():
            continue
        is_exact_link = media_path in linked_figure_paths
        if not (is_exact_link or fig.get("doc_name") in cited_doc_names):
            continue
        fig_page = int(fig.get("page_number", 1))
        dist_key = (0 if fig_page == primary_page else 1, abs(fig_page - primary_page), 0 if is_exact_link else 1)
        candidate_figs.append((dist_key, idx, fig_page, fig))

    top_figs = heapq.nsmallest(6, candidate_figs, key=lambda item: (item[0], item[1]))
    matched_figures = [
        {
            "id": fig.get("id", f"fig_{idx + 1}"),
            "label": fig.get("label", "Extracted Figure"),
            "doc_name": fig.get("doc_name", ""),
            "page_number": fig_page,
            "image_path": to_relative_path(kb_dir / fig["media_path"]),
        }
        for _, idx, fig_page, fig in top_figs
    ]

    # Include the cited page snapshot if no embedded schematic was on the exact cited page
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
    return matched_figures


def _extract_kg_facts(subgraph_view: dict[str, Any]) -> list[dict[str, str]]:
    """Extract human-readable Knowledge Graph triples from the query subgraph."""
    sub_node_map = {n["id"]: n for n in subgraph_view.get("nodes", [])}
    kg_facts: list[dict[str, str]] = []
    for edge in subgraph_view.get("edges", []):
        src_n = sub_node_map.get(edge["source"])
        dst_n = sub_node_map.get(edge["target"])
        if not (src_n and dst_n):
            continue
        rel_name = edge.get("relation", "LINK")
        if rel_name == "PART_OF" and (src_n.get("type") == "SECTION" or dst_n.get("type") == "SECTION"):
            continue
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
    return kg_facts


def _load_corpus_topics(kb_dir: Path) -> list[str]:
    prof = read_json_or_empty(kb_dir / "document_profile.json")
    return [c["label"] for c in prof.get("induced_domain_concepts", [])[:10] if "label" in c]


def resolve_target_kb(
    manifest: dict[str, Any],
    query: str,
    kb_id: str | None = None,
    kb_name: str | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve or disambiguate the target Knowledge Base from storage_manifest.json."""
    raw_kbs = manifest.get("knowledge_bases")
    kbs: dict[str, Any] = (
        {k: v for k, v in raw_kbs.items() if isinstance(v, dict)}
        if isinstance(raw_kbs, dict)
        else {}
    )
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


def _load_vectors_from_npy(
    npy_path: Path,
    chunk_count: int,
    dim: int,
) -> tuple[np.ndarray | None, str | None]:
    try:
        mat = np.load(str(npy_path))
    except FileNotFoundError:
        return None, None
    except Exception as exc:
        return None, f"vectors.npy unreadable: {exc}"
    if mat.ndim != 2 or mat.shape != (chunk_count, dim):
        return None, f"vectors.npy shape mismatch: expected ({chunk_count}, {dim}), got {mat.shape}"
    mat_f32 = mat.astype(np.float32, copy=False)
    if not np.isfinite(mat_f32).all():
        return None, "vectors.npy contains non-finite (NaN/Inf) values"
    return mat_f32, None


def _read_sqlite_vector_rows(
    cursor: sqlite3.Cursor,
    mat: np.ndarray,
    chunk_count: int,
    dim: int,
) -> tuple[int, str | None]:
    """Stream and validate vector blobs from a SQLite cursor directly into mat."""
    loaded_rows: set[int] = set()
    for row_idx, emb_dim, blob in cursor:
        if (
            not isinstance(row_idx, int)
            or isinstance(row_idx, bool)
            or not isinstance(blob, (bytes, bytearray, memoryview))
        ):
            return 0, f"vectors.db contains malformed row types at row_idx={row_idx!r}"
        if emb_dim != dim or len(blob) != dim * 4:
            return 0, (
                f"vectors.db dimension mismatch at row {row_idx}: expected {dim}, got {emb_dim} ({len(blob)} bytes)"
            )
        if 0 <= row_idx < chunk_count:
            mat[row_idx] = np.frombuffer(blob, dtype=np.float32)
            loaded_rows.add(row_idx)
    return len(loaded_rows), None


def _load_vectors_from_sqlite(
    db_path: Path,
    chunk_count: int,
    dim: int,
) -> tuple[np.ndarray | None, str | None]:
    if not db_path.exists():
        return None, None
    mat = np.zeros((chunk_count, dim), dtype=np.float32)
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            cursor = conn.execute(
                "SELECT row_idx, embedding_dim, vector_blob FROM chunk_vectors ORDER BY row_idx ASC"
            )
            loaded_count, row_err = _read_sqlite_vector_rows(cursor, mat, chunk_count, dim)
    except sqlite3.Error as exc:
        return None, f"vectors.db unreadable: {exc}"

    if row_err is not None:
        return None, row_err
    if loaded_count != chunk_count:
        return None, f"vectors.db row count mismatch: expected {chunk_count}, loaded {loaded_count}"
    if not np.isfinite(mat).all():
        return None, "vectors.db contains non-finite (NaN/Inf) values"
    return mat, None


def load_vectors_matrix(kb_dir: Path, chunk_count: int, dim: int = 384) -> np.ndarray:
    """Load and validate chunk embeddings from vectors.npy or vectors.db; fail closed on mismatch."""
    if chunk_count == 0:
        return np.zeros((0, dim), dtype=np.float32)

    errors: list[str] = []
    for loader, path in (
        (_load_vectors_from_npy, kb_dir / "vectors.npy"),
        (_load_vectors_from_sqlite, kb_dir / "vectors.db"),
    ):
        mat, err = loader(path, chunk_count, dim)
        if mat is not None:
            return mat
        if err is not None:
            errors.append(err)

    detail = "; ".join(errors) if errors else f"Neither vectors.npy nor vectors.db found in {kb_dir}"
    raise ValueError(f"Vector index missing or invalid (run index_vectors.py): {detail}")


def _is_seed_node(node: dict[str, Any], seed_chunk_ids: set[str], query_terms: set[str]) -> bool:
    if seed_chunk_ids and not seed_chunk_ids.isdisjoint(node.get("chunk_ids", ())):
        return True
    return bool(query_terms) and not query_terms.isdisjoint(tokenize_terms(node.get("label", "")))


def _traverse_2hop_bfs(
    ordered_seeds: list[str],
    adj: dict[str, list[dict[str, Any]]],
    max_nodes: int,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Run deterministic 2-hop BFS across PYTHONHASHSEED values and collect traversed edges."""
    visited_nodes: dict[str, int] = {nid: 0 for nid in ordered_seeds}
    frontier = ordered_seeds
    active_edges: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()

    for hop in range(1, 3):
        next_frontier: set[str] = set()
        for nid in frontier:
            for edge in adj.get(nid, ()):
                ekey = (edge["source"], edge["target"], edge.get("relation", "LINK"))
                if ekey not in seen_edge_keys:
                    seen_edge_keys.add(ekey)
                    active_edges.append(edge)
                neighbor = edge["target"] if edge["source"] == nid else edge["source"]
                if neighbor in visited_nodes or len(visited_nodes) >= max_nodes:
                    continue
                visited_nodes[neighbor] = hop
                next_frontier.add(neighbor)
        frontier = sorted(next_frontier)

    return visited_nodes, active_edges


def _build_visual_subgraph(
    visited_nodes: dict[str, int],
    active_edges: list[dict[str, Any]],
    node_map: dict[str, dict[str, Any]],
    adj: dict[str, list[dict[str, Any]]],
    max_nodes: int,
) -> dict[str, Any]:
    """Rank and project the 2-hop neighborhood into a compact visual subgraph payload."""
    visual_limit = min(max_nodes, 16)
    ranked_nids = sorted(
        [nid for nid in visited_nodes if nid in node_map and node_map[nid].get("type") != "DOCUMENT"],
        key=lambda nid: (
            _TYPE_PRIORITY.get(node_map[nid].get("type", "ENTITY"), 8),
            visited_nodes[nid],
            -len(adj.get(nid, ())),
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
    return {"nodes": subgraph_nodes, "edges": subgraph_edges}


def expand_2hop_subgraph(
    kg_data: dict[str, Any],
    query_terms: set[str],
    seed_chunk_ids: set[str],
    max_nodes: int = 40,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Perform 2-hop Knowledge Graph expansion and compute chunk graph centrality boosts."""
    raw_nodes = kg_data.get("nodes")
    raw_links = kg_data.get("links")
    nodes: list[dict[str, Any]] = (
        [n for n in raw_nodes if isinstance(n, dict) and isinstance(n.get("id"), str)]
        if isinstance(raw_nodes, list)
        else []
    )
    links: list[dict[str, Any]] = (
        [
            e
            for e in raw_links
            if isinstance(e, dict)
            and isinstance(e.get("source"), str)
            and isinstance(e.get("target"), str)
        ]
        if isinstance(raw_links, list)
        else []
    )

    # Identify seed nodes first so we skip building the adjacency list when no seeds match
    seed_nodes = {n["id"] for n in nodes if _is_seed_node(n, seed_chunk_ids, query_terms)}
    if not seed_nodes:
        return {}, {"nodes": [], "edges": []}

    node_map = {n["id"]: n for n in nodes}
    # Adjacency list (undirected for 2-hop neighborhood discovery, preserving directed edge data)
    adj: dict[str, list[dict[str, Any]]] = {n["id"]: [] for n in nodes}
    for edge in links:
        src, dst = edge["source"], edge["target"]
        if src in adj:
            adj[src].append(edge)
        if dst in adj:
            adj[dst].append(edge)

    visited_nodes, active_edges = _traverse_2hop_bfs(sorted(seed_nodes), adj, max_nodes)

    # Compute chunk centrality boosts based on participation in the 2-hop neighborhood
    chunk_graph_scores: dict[str, float] = {}
    for nid, hop_dist in visited_nodes.items():
        node_obj = node_map.get(nid, {})
        hop_weight = _HOP_WEIGHTS.get(hop_dist, _HOP_WEIGHTS[2])
        for cid in node_obj.get("chunk_ids", ()):
            chunk_graph_scores[cid] = chunk_graph_scores.get(cid, 0.0) + hop_weight

    if chunk_graph_scores:
        max_cg = max(chunk_graph_scores.values())
        if max_cg > 0:
            chunk_graph_scores = {k: min(1.0, v / max_cg) for k, v in chunk_graph_scores.items()}

    subgraph = _build_visual_subgraph(visited_nodes, active_edges, node_map, adj, max_nodes)
    return chunk_graph_scores, subgraph


def _score_and_fuse_chunks(
    chunks: list[dict[str, Any]],
    kg_data: dict[str, Any],
    matrix: np.ndarray,
    query_emb: np.ndarray,
    query_term_set: set[str],
    rcfg: _RetrievalConfig,
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run vectorized dense + BM25 lexical + 2-hop KG fusion and return top-k candidates."""
    n = len(chunks)
    if n == 0:
        return [], {"nodes": [], "edges": []}

    dense_f64 = np.clip(matrix @ query_emb, 0.0, 1.0).astype(np.float64, copy=False)
    lexical_scores, matched_terms_per_chunk = _score_lexical_bm25(chunks, query_term_set)

    toc_flags = [_is_toc_chunk(ch) for ch in chunks]
    toc_mask = np.asarray(toc_flags, dtype=bool)
    non_toc_exists = bool(np.any(~toc_mask))
    toc_target_pages = _extract_toc_target_pages(chunks, toc_flags, query_term_set)

    # Seed chunks for graph expansion (preferring non-ToC chunks) with deterministic tie-breaking
    toc_mult = np.where(toc_mask & non_toc_exists, _TOC_PENALTY_FACTOR, 1.0)
    prelim_scores = toc_mult * (0.5 * dense_f64 + 0.5 * lexical_scores)
    seed_indices = heapq.nlargest(3, range(n), key=lambda i: (float(prelim_scores[i]), -i))
    seed_chunk_ids = {chunks[i]["chunk_id"] for i in seed_indices}

    kg_scores_map, subgraph_view = expand_2hop_subgraph(
        kg_data=kg_data,
        query_terms=query_term_set,
        seed_chunk_ids=seed_chunk_ids,
    )

    graph_scores = np.fromiter(
        (kg_scores_map.get(c["chunk_id"], 0.0) for c in chunks),
        dtype=np.float64,
        count=n,
    )
    fused = (rcfg.w_vec * dense_f64) + (rcfg.w_lex * lexical_scores) + (rcfg.w_kg * graph_scores)
    if non_toc_exists:
        fused = np.where(toc_mask, fused * _TOC_PENALTY_FACTOR, fused)
    if toc_target_pages:
        pages = np.fromiter((int(c.get("page_number", 0)) for c in chunks), dtype=np.int64, count=n)
        page_mask = (~toc_mask) & (lexical_scores > _TOC_TARGET_MIN_LEXICAL) & np.isin(pages, list(toc_target_pages))
        fused = np.where(page_mask, np.minimum(1.0, fused + _TOC_TARGET_PAGE_BOOST), fused)

    proc_candidates = np.flatnonzero((~toc_mask) & (lexical_scores >= _MIN_GROUNDED_LEXICAL_SCORE))
    for idx in proc_candidates:
        step_hits = _count_matches_capped(_PROC_STEP_RE, str(chunks[idx].get("text", "")), 4)
        if step_hits >= 1:
            fused[idx] = min(1.0, fused[idx] + min(_PROC_STEP_MAX_BOOST, _PROC_STEP_BOOST_PER_HIT * step_hits))

    fused_rounded = np.round(fused, 4)
    top_indices = heapq.nlargest(top_k, range(n), key=lambda i: (float(fused_rounded[i]), -i))
    top_candidates = [
        {
            "chunk": chunks[idx],
            "fused_score": float(fused_rounded[idx]),
            "vector_score": round(float(dense_f64[idx]), 4),
            "lexical_score": round(float(lexical_scores[idx]), 4),
            "graph_score": round(float(graph_scores[idx]), 4),
            "matched_terms": sorted(matched_terms_per_chunk[idx]),
            "is_toc": toc_flags[idx],
        }
        for idx in top_indices
    ]
    return top_candidates, subgraph_view


def _evaluate_grounding_gate(
    top_candidates: list[dict[str, Any]],
    query_term_set: set[str],
    rcfg: _RetrievalConfig,
) -> tuple[bool, float, float]:
    """Evaluate closed-book grounding criteria and return (is_grounded, best_score, term_coverage_ratio)."""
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
        and best_score >= rcfg.min_grounding_score
        and len(union_matched_terms) >= rcfg.min_matched_query_terms
        and term_coverage_ratio >= rcfg.min_term_coverage
        and best_lexical >= _MIN_GROUNDED_LEXICAL_SCORE
    )
    return is_grounded, best_score, term_coverage_ratio


def _build_grounded_response(
    query: str,
    base_payload: dict[str, Any],
    top_candidates: list[dict[str, Any]],
    best_score: float,
    figures: list[dict[str, Any]],
    subgraph_view: dict[str, Any],
    kb_dir: Path,
    llm_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble citations, matched figures, KG facts, and synthesized answer for a grounded query."""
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
            if ln.strip() and _TOC_LEADER_RE.search(ln) is None
        ]
        cleaned_passage = "\n".join(clean_lines).strip() or str(ch["text"]).strip()
        prefix = "Grounded Answer" if idx_s == 0 else "Supporting Evidence"
        answer_lines.append(
            f"{prefix} ({ch['section']}, Page {ch['page_number']}):\n{cleaned_passage} {citation_tag}"
        )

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
        linked_figure_paths.update(ch.get("figure_paths", ()))

    matched_figures = _select_matched_figures(
        figures, citations_list, linked_figure_paths, cited_pages, kb_dir
    )
    kg_facts = _extract_kg_facts(subgraph_view)
    corpus_topics = _load_corpus_topics(kb_dir)

    if kg_facts:
        kg_summary_lines = [
            f"- {f['source']} [{f['relation']}] -> {f['target']}" for f in kg_facts[:5]
        ]
        answer_lines.append(
            "Knowledge Graph Grounded Relationships:\n" + "\n".join(kg_summary_lines)
        )

    display_answer = generate_grounded_llm_answer(
        query=query,
        citations=citations_list,
        kg_facts=kg_facts,
        llm_config=llm_config,
    )

    LOGGER.info(
        "Grounding Gate PASSED for query '%s' (score=%.4f, citations=%d).",
        query,
        best_score,
        len(citations_list),
    )
    return {
        **base_payload,
        "abstained": False,
        "grounding_status": "GROUNDED",
        "answer": "\n\n".join(answer_lines),
        "display_answer": display_answer,
        "citations": citations_list,
        "figures": matched_figures,
        "subgraph": subgraph_view,
        "kg_facts": kg_facts[:12],
        "corpus_topics": corpus_topics,
    }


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
        return error_response(2, "INVALID_KB_ID", f"Invalid kb_id '{kb_id}': must match [A-Za-z0-9_-]{{1,128}}.")

    manifest = load_manifest(manifest_path, LOGGER)
    resolved_kb_id, disambig_or_err = resolve_target_kb(manifest, query, kb_id=kb_id, kb_name=kb_name)
    if disambig_or_err is not None:
        code = 2 if disambig_or_err.get("status") == "error" else 0
        return code, disambig_or_err

    assert resolved_kb_id is not None
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, resolved_kb_id)
    except ValueError as exc:
        return error_response(2, "INVALID_KB_ID", str(exc))

    kb_entry = manifest["knowledge_bases"][resolved_kb_id]
    chunks_path = kb_dir / "chunks.json"
    try:
        chunks_payload = load_json_object(
            chunks_path,
            "KB_CORRUPTED",
            f"Missing chunks.json in {kb_dir}",
            "KB_CORRUPTED",
            f"Invalid chunks.json in {kb_dir}",
        )
        chunks, figures = extract_chunks_and_figures(
            chunks_payload, chunks_path, invalid_code="KB_CORRUPTED"
        )
    except JsonLoadError as exc:
        return error_response(exc.exit_code, exc.error_code, exc.message)

    kg_data = read_json_or_empty(kb_dir / "knowledge_graph.json") or {"nodes": [], "links": []}
    kg_nodes = kg_data.get("nodes") if isinstance(kg_data.get("nodes"), list) else []
    kg_links = kg_data.get("links") if isinstance(kg_data.get("links"), list) else []

    rcfg = _load_retrieval_config(config_path)
    if rcfg.dim <= 0:
        return error_response(2, "INVALID_CONFIG", f"Embedding dimension must be > 0, got {rcfg.dim}")

    resolved_top_k = rcfg.top_k if top_k is None else top_k
    if resolved_top_k < 1:
        return error_response(2, "INVALID_TOP_K", f"--top-k must be >= 1, got {resolved_top_k}")

    query_term_set = set(tokenize_terms(query))
    query_emb = compute_embedding(query, dim=rcfg.dim)
    try:
        matrix = load_vectors_matrix(kb_dir, len(chunks), dim=rcfg.dim)
    except ValueError as exc:
        return error_response(2, "VECTORS_INVALID", str(exc))

    top_candidates, subgraph_view = _score_and_fuse_chunks(
        chunks=chunks,
        kg_data=kg_data,
        matrix=matrix,
        query_emb=query_emb,
        query_term_set=query_term_set,
        rcfg=rcfg,
        top_k=resolved_top_k,
    )
    is_grounded, best_score, term_coverage_ratio = _evaluate_grounding_gate(
        top_candidates, query_term_set, rcfg
    )

    query_hash = hashlib.sha256(f"{resolved_kb_id}:{query}".encode("utf-8")).hexdigest()[:12]
    base_payload: dict[str, Any] = {
        "status": "completed",
        "query_id": query_hash,
        "timestamp": utc_now_iso(),
        "kb_id": resolved_kb_id,
        "kb_name": kb_entry.get("kb_name", resolved_kb_id),
        "query": query,
        "top_score": round(best_score, 4),
        "term_coverage_ratio": round(term_coverage_ratio, 4),
        "closed_book_prompt": CLOSED_BOOK_SYSTEM_PROMPT_TEMPLATE,
        "chunk_count": len(chunks),
        "node_count": len(kg_nodes),
        "edge_count": len(kg_links),
    }

    if not is_grounded:
        LOGGER.info(
            "Grounding Gate ABSTAINED for query '%s' (score=%.4f, coverage=%.2f).",
            query,
            best_score,
            term_coverage_ratio,
        )
        return 0, {
            **base_payload,
            "abstained": True,
            "grounding_status": "ABSTAINED",
            "answer": rcfg.abstention_message,
            "citations": [],
            "figures": [],
            "subgraph": {"nodes": [], "edges": []},
        }

    return 0, _build_grounded_response(
        query=query,
        base_payload=base_payload,
        top_candidates=top_candidates,
        best_score=best_score,
        figures=figures,
        subgraph_view=subgraph_view,
        kb_dir=kb_dir,
        llm_config=llm_config,
    )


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
        atomic_write_json(args.output_json, payload)
    print(json.dumps(payload, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
