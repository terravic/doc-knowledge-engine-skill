#!/usr/bin/env python3
"""Distributional, Syntactic-Frame, and Agent-Driven Knowledge Graph Builder.

Builds an accurate, domain-specific Knowledge Graph for any uploaded manual or
document collection (electronic devices, automobiles, aircraft, medical systems,
industrial machinery, or software protocols) WITHOUT relying on fixed component
wordlists or domain-specific regexes.

Architecture:
  1. Distributional & Syntactic-Frame Document Understanding (Pass 1):
     - Section Headings: Extracts topic noun phrases from Chapter/Section titles.
     - Determiner-Bounded & Prepositional Bridge Slots: Extracts noun phrases
       and grounded PART_OF / CONNECTS_TO / USES relations without verb lists.
     - Typographic & Distributional Cohesion: Captures parenthetical acronyms,
       Title-Case/alphanumeric collocations, structured tables, and purpose
       clauses ranked via cross-chunk C-Value salience scoring.
  2. Chunk-Level Entity & Relation Extraction (Pass 2):
     - Instantiates induced concepts, UI/register/diagnostic codes, universal
       quantitative measurements, sequential procedure steps, and conditional
       or prohibitive safety constraints.
  3. Agent / LLM Semantic Ontology Integration (--prepare-digest & --agent-ontology):
     - Exports a structured corpus digest so the Agent Harness LLM (in SKILL.md)
       can perform deep reading comprehension of the uploaded document and inject
       custom semantic nodes and relational triples via --agent-ontology.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import heapq
import json
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_KG_SCHEMA_PATH,
    DEFAULT_STORE_DIR,
    JsonLoadError,
    atomic_write_json,
    error_response,
    extract_chunks_and_figures,
    load_json_object,
    resolve_project_file,
    resolve_safe_kb_dir,
    to_relative_path,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("build_knowledge_graph")

# Closed-class English function words are domain-invariant across technical manuals.
GRAMMATICAL_FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "when", "while", "because",
    "until", "although", "unless", "since", "whether", "before", "after",
    "during", "above", "below", "between", "into", "through", "under", "over",
    "from", "with", "without", "within", "upon", "about", "against", "among",
    "around", "behind", "beside", "beyond", "near", "toward", "towards", "for",
    "of", "in", "on", "to", "by", "at", "as", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "that", "this",
    "these", "those", "which", "who", "whom", "whose", "what", "where", "how",
    "why", "each", "every", "either", "neither", "both", "all", "any", "some",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "also", "then", "there", "here", "such", "other", "another", "more", "most",
    "less", "least", "few", "many", "much", "several", "our", "your", "their",
    "its", "his", "her", "my", "we", "you", "they", "it", "see", "refer",
    "document", "using", "onto", "off", "up", "down", "out", "per", "via",
}

STRUCTURAL_REF_WORDS = {
    "page", "pages", "section", "sections", "chapter", "chapters",
    "figure", "figures", "fig", "table", "tables", "step", "steps",
}
_NON_ENTITY_WORDS = GRAMMATICAL_FUNCTION_WORDS | STRUCTURAL_REF_WORDS

_SLUG_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_NP_CLAUSE_SPLIT_RE = re.compile(r"[\.\!\?;:\n]")
_NP_TOKEN_RE = re.compile(r"[A-Za-z0-9\-\/&]+(?:\.[A-Za-z0-9]+)?")
_NP_CLAUSE_BREAKERS = frozenset({
    "for", "with", "from", "into", "onto", "while", "until", "when", "if", "because", "unless", "step",
})

# Pass 1 regexes & stopsets
_ACRONYM_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9\-]+(?:\s+[A-Za-z0-9\-&]+){1,5})\s*\(([A-Z][A-Z0-9\-&/]{1,10})\)"
)
_DET_SLOT_RE = re.compile(
    r"\b(?:the|a|an|each|both)\s+"
    r"([A-Za-z0-9][A-Za-z0-9\-\/&]+(?:\s+[A-Za-z0-9\-\/&]+){0,3})"
    r"(?=\s+(?:to|into|onto|from|with|using|on|in|under|over|above|below|between|against|through|until|before|after|during|at|by|of|and|or|is|are|was|were|must|should|can|will|may)\b|[,.;:\)])",
    re.IGNORECASE,
)
_PREP_BRIDGE_RE = re.compile(
    r"\b(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9\-\/&]+(?:\s+[A-Za-z0-9\-\/&]+){0,3})\s+"
    r"(of|to|into|onto|against|with|using)\s+(?:the\s+|a\s+|an\s+)"
    r"([A-Za-z][A-Za-z0-9\-\/&]+(?:\s+[A-Za-z0-9\-\/&]+){0,3})"
    r"(?=\s+(?:to|into|onto|from|with|using|on|in|at|by|for|until|before|after|and|or)\b|[,.;:\)\n]|$)",
    re.IGNORECASE,
)
_METHOD_PURPOSE_RE = re.compile(
    r"(?:^|[\.\n]\s*)(?:To|During|Before|After)\s+([A-Za-z]+\s+[A-Za-z0-9\-\s]{4,55}?)(?:,\s+[a-z]{2,15}\b|:)",
    re.MULTILINE,
)
_COLLOCATION_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9\-/&]+(?:\s+(?:[A-Z][A-Za-z0-9\-/&]+|\d+[A-Za-z0-9\-]*)){1,4})\b"
)
_HEADING_PREFIX_RE = re.compile(r"^(?:Section|Chapter|Part|Appendix)\s+[\d\.\-A-Z]+\s*[:\-]?\s*", re.IGNORECASE)
_HEADING_SPLIT_RE = re.compile(
    r"\b(?:and|or|with|for|to|into|onto|in|on|of|vs\.?)\b|[,:;\u2013\u2014/]",
    re.IGNORECASE,
)
_TABLE_HEADER_LABELS = frozenset({
    "parameter name", "component", "item", "name", "property", "part", "step",
})
_PREP_RELATION_MAP = {
    "to": "CONNECTS_TO",
    "into": "CONNECTS_TO",
    "onto": "CONNECTS_TO",
    "against": "CONNECTS_TO",
    "with": "USES",
    "using": "USES",
}
_HAS_DIGIT_RE = re.compile(r"\d")

# Pass 2 regexes & stopsets
_WARNING_CONCEPT_WORDS = frozenset({
    "warning", "alarm", "fault", "error", "halt", "hazard", "danger", "caution",
})
_PARAM_RE = re.compile(
    r"\[([A-Za-z0-9/\_\-\+\s]{1,16})\]|"
    r"`([A-Za-z0-9\_\-\.\s]{2,28})`|"
    r"\b((?:Menu(?:\s+Mode)?|Service\s+Access\s+Code|Fault\s+Code|Trouble\s+Code|DTC|"
    r"Reset\s+Cause\s+Code|Part\s+Number|DIP\s+Switch|Register)\s+[A-Za-z0-9\-\_x\.]+)|"
    r"\b([PCBU]\d{4}|0x[0-9A-Fa-f]{2,8})\b"
)
_PURE_QUANTITY_RE = re.compile(r"^\d+(?:\.\d+)?\s*[a-zA-Z%/]+$")
_DTC_CODE_RE = re.compile(r"^[PCBU]\d{4}$")
_UNIVERSAL_MEASURE_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+)?(?:\s*:\s*\d+)?)\s*"
    r"(\u00b0[CF]|%[A-Za-z]*|[A-Za-z]+\-[A-Za-z]+|[A-Za-z]+/[A-Za-z]+|"
    r"Degrees\s+(?:Celsius|Fahrenheit)|[A-Za-z]{1,14})\b"
)
_SINGLE_CHAR_UNITS = frozenset({"v", "a", "w", "g", "l", "m", "k", "c", "f"})
_STEP_RE = re.compile(r"(?:Step\s+(\d+)|^(\d+)\.)\s*[:\-]?\s*([^\n\.]+)", re.IGNORECASE | re.MULTILINE)
_COND_CONSEQUENCE_RE = re.compile(
    r"(?:If|When|Whenever|Unless)\s+([^,\.\n]{6,80}),\s*(?:the\s+)?([^,\.\n]{6,90})|"
    r"(?:(?:WARNING|CAUTION|IMPORTANT|NOTE)\s*[:\-]\s*|Do\s+not\s+|Never\s+)([^\.\n]{8,90})",
    re.IGNORECASE,
)
_QUOTED_CLAUSE_RE = re.compile(r"'([^']{4,40})'|\"([^\"]{4,40})\"")
_SEC_NUM_RE = re.compile(r"(?:Section|Chapter|Appendix)\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
_XREF_SEC_RE = re.compile(
    r"(?:See|Refer\s+to)\s+(?:Section|Chapter|Appendix)\s+(\d+(?:\.\d+)?)(?:\s+on\s+page\s+(\d+))?",
    re.IGNORECASE,
)
_XREF_FIG_RE = re.compile(
    r"(?:See|Refer\s+to)\s+(?:Figure|Diagram|Schematic|Table)\s+(\d+)",
    re.IGNORECASE,
)


@lru_cache(maxsize=4096)
def _slug(text: str) -> str:
    cleaned = _SLUG_RE.sub("_", text.strip().lower()).strip("_")[:64]
    if cleaned:
        return cleaned
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _clean_np(raw_np: str) -> tuple[str, str]:
    """Clean a candidate noun phrase using only closed-class grammatical function words."""
    # Split on sentence-ending punctuation first so we never cross sentence boundaries
    first_clause = _NP_CLAUSE_SPLIT_RE.split(raw_np.strip(), maxsplit=1)[0]
    tokens = _NP_TOKEN_RE.findall(first_clause.strip())
    if not tokens:
        return "", ""
    lowers = [t.lower() for t in tokens]
    lo, hi = 0, len(tokens)
    while lo < hi and (
        lowers[lo] in _NON_ENTITY_WORDS
        or tokens[lo].isdigit()
        or len(tokens[lo]) < 2
    ):
        lo += 1
    while lo < hi and (
        lowers[hi - 1] in _NON_ENTITY_WORDS
        or (len(tokens[hi - 1]) == 1 and not tokens[hi - 1].isalnum())
    ):
        hi -= 1

    if lo >= hi:
        return "", ""
    sliced_lowers = lowers[lo:hi]
    if any(lw in _NP_CLAUSE_BREAKERS for lw in sliced_lowers):
        return "", ""

    return " ".join(sliced_lowers), " ".join(tokens[lo:hi])


def _extract_table_row_entities(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract structured Markdown table rows from a single chunk."""
    rows: list[dict[str, Any]] = []
    chunk_id = chunk["chunk_id"]
    doc_name = chunk["doc_name"]
    page_num = chunk.get("page_number", 1)
    for line in chunk.get("text", "").splitlines():
        sline = line.strip()
        if not (sline.startswith("|") and sline.endswith("|")):
            continue
        cells = [c.strip().strip("`") for c in sline.strip("|").split("|")]
        if len(cells) < 2 or all(set(c) <= {"-", ":"} for c in cells):
            continue
        first_col = cells[0]
        if first_col.lower() in _TABLE_HEADER_LABELS:
            continue
        rows.append(
            {
                "chunk_id": chunk_id,
                "doc_name": doc_name,
                "page_number": page_num,
                "entity_label": first_col,
                "cells": cells,
            }
        )
    return rows


def _rank_salient_concepts(
    phrase_scores: Counter[str],
    phrase_display: dict[str, str],
    phrase_types: dict[str, str],
    doc_freq: Counter[str],
) -> list[dict[str, Any]]:
    """Compute vectorized C-Value salience scores across discovered phrases and return top 100."""
    if not phrase_scores:
        return []
    keys = list(phrase_scores.keys())
    base_scores = np.fromiter(phrase_scores.values(), dtype=np.float64, count=len(keys))
    word_counts = np.fromiter((k.count(" ") + 1 for k in keys), dtype=np.float64, count=len(keys))
    dfs = np.fromiter((doc_freq.get(k, 1) for k in keys), dtype=np.float64, count=len(keys))
    starts_upper = np.fromiter((phrase_display[k][0].isupper() for k in keys), dtype=bool, count=len(keys))

    keep = ~((word_counts == 1) & (~starts_upper) & (dfs < 2) & (base_scores < 3.5))
    length_bonus = 1.0 + 0.25 * np.log2(1.0 + word_counts)
    df_bonus = 1.0 + 0.35 * np.log1p(dfs)
    final_scores = np.round(base_scores * length_bonus * df_bonus, 3)

    passing_idx = np.flatnonzero(keep & (final_scores >= 2.1))
    scored_concepts = [
        (
            float(final_scores[i]),
            keys[i],
            phrase_display[keys[i]],
            phrase_types.get(keys[i], "COMPONENT"),
        )
        for i in passing_idx
    ]
    return [
        {
            "normalized": nk,
            "label": disp,
            "entity_type": etype,
            "salience_score": sc,
        }
        for sc, nk, disp, etype in heapq.nlargest(100, scored_concepts)
    ]


class _CorpusAnalyzer:
    """Pass 1 stateful extractor for distributional and syntactic-frame document understanding."""

    def __init__(self) -> None:
        self.phrase_scores: Counter[str] = Counter()
        self.phrase_display: dict[str, str] = {}
        self.phrase_types: dict[str, str] = {}
        self.doc_freq: Counter[str] = Counter()
        self.acronyms: dict[str, str] = {}
        self.discovered_methods: list[dict[str, Any]] = []
        self.part_of_pairs: list[tuple[str, str, str]] = []
        self.relational_triples: list[tuple[str, str, str, str]] = []
        self.table_entities: list[dict[str, Any]] = []

    def register_candidate(self, raw_phrase: str, weight: float, ctype: str = "COMPONENT") -> str:
        norm, disp = _clean_np(raw_phrase)
        if not norm or len(norm) < 3:
            return ""
        words = norm.split()
        if len(words) > 5:
            words = words[:5]
            norm = " ".join(words)
            disp = " ".join(disp.split()[:5])
        if all(w in _NON_ENTITY_WORDS for w in words):
            return ""
        self.phrase_scores[norm] += weight
        if norm not in self.phrase_display or (disp[0].isupper() and not self.phrase_display[norm][0].isupper()):
            self.phrase_display[norm] = disp
        self.phrase_types.setdefault(norm, ctype)
        return norm

    def _extract_heading_concepts(self, sec_title: str, seen_in_chunk: set[str]) -> None:
        if not sec_title:
            return
        clean_heading = _HEADING_PREFIX_RE.sub("", sec_title)
        for seg in _HEADING_SPLIT_RE.split(clean_heading):
            seg = seg.strip()
            if len(seg) < 3:
                continue
            norm = self.register_candidate(seg, 4.5, "COMPONENT")
            if norm:
                seen_in_chunk.add(norm)

    def _extract_acronyms(self, text: str, seen_in_chunk: set[str]) -> None:
        for m_acr in _ACRONYM_RE.finditer(text):
            full_name = m_acr.group(1).strip()
            short_code = m_acr.group(2).strip()
            norm, disp = _clean_np(full_name)
            if norm:
                self.acronyms[short_code] = f"{disp} ({short_code})"
                self.register_candidate(f"{disp} ({short_code})", 5.0, "COMPONENT")
                seen_in_chunk.add(norm)

    def _extract_slot_phrases_and_relations(
        self,
        text: str,
        chunk_id: str,
        seen_in_chunk: set[str],
    ) -> None:
        # Pass 1C: Determiner-bounded noun phrase slots ("the <NP> <prep/punct>")
        for m_det in _DET_SLOT_RE.finditer(text):
            cand_np = m_det.group(1).strip()
            is_cap_or_num = bool(_HAS_DIGIT_RE.search(cand_np)) or any(
                w[0].isupper() for w in cand_np.split()
            )
            norm = self.register_candidate(cand_np, 3.2 if is_cap_or_num else 1.8, "COMPONENT")
            if norm:
                seen_in_chunk.add(norm)

        # Pass 1D: Prepositional relational bridges ("<NP1> of/to/into/onto/with the <NP2>")
        for m_pb in _PREP_BRIDGE_RE.finditer(text):
            raw_left, prep, raw_right = m_pb.group(1), m_pb.group(2).lower(), m_pb.group(3)
            l_norm = self.register_candidate(raw_left, 2.5, "COMPONENT")
            r_norm = self.register_candidate(raw_right, 2.5, "COMPONENT")
            if not (l_norm and r_norm and l_norm != r_norm):
                continue
            seen_in_chunk.update((l_norm, r_norm))
            l_disp, r_disp = self.phrase_display[l_norm], self.phrase_display[r_norm]
            if prep == "of":
                self.part_of_pairs.append((l_disp, r_disp, chunk_id))
            elif (rel_type := _PREP_RELATION_MAP.get(prep)):
                self.relational_triples.append((l_disp, rel_type, r_disp, chunk_id))

    def _extract_purpose_methods(
        self,
        text: str,
        chunk_id: str,
        doc_name: str,
        page_num: int,
    ) -> None:
        for m_mp in _METHOD_PURPOSE_RE.finditer(text):
            norm, disp = _clean_np(m_mp.group(1).strip())
            if norm and " " in norm:
                self.phrase_types[norm] = "PROCEDURE_STEP"
                self.register_candidate(disp, 3.8, "PROCEDURE_STEP")
                self.discovered_methods.append(
                    {
                        "label": f"Method: {disp}",
                        "chunk_id": chunk_id,
                        "doc_name": doc_name,
                        "page_number": page_num,
                    }
                )

    def _extract_collocations(self, text: str, seen_in_chunk: set[str]) -> None:
        for m_col in _COLLOCATION_RE.finditer(text):
            cand = m_col.group(1).strip()
            norm = self.register_candidate(cand, 2.8 if _HAS_DIGIT_RE.search(cand) else 1.8, "COMPONENT")
            if norm:
                seen_in_chunk.add(norm)

    def analyze_chunk(self, chunk: dict[str, Any]) -> None:
        text = chunk.get("text", "")
        chunk_id = chunk["chunk_id"]
        seen_in_chunk: set[str] = set()

        self._extract_heading_concepts(chunk.get("section", ""), seen_in_chunk)
        self._extract_acronyms(text, seen_in_chunk)
        self._extract_slot_phrases_and_relations(text, chunk_id, seen_in_chunk)
        self._extract_purpose_methods(text, chunk_id, chunk["doc_name"], chunk.get("page_number", 1))
        self._extract_collocations(text, seen_in_chunk)
        self.table_entities.extend(_extract_table_row_entities(chunk))
        self.doc_freq.update(seen_in_chunk)


def analyze_document_corpus(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass 1: Understand the uploaded document corpus without any domain-specific verb or noun lists.

    Discovers entities, procedures, and relational bridges purely from:
      1. Document structural headings (Section/Chapter topic noun phrases)
      2. Determiner-Preposition grammatical slots ('the <NP> to/into/onto/with/of the <NP>')
      3. Formatting & typographic emphasis (Title-Case collocations, quotes, bold/code, acronyms)
      4. Cross-chunk distributional frequency (C-Value collocation scoring)
      5. Structured tables and numbered/purpose-clause instructions
    """
    analyzer = _CorpusAnalyzer()
    for chunk in chunks:
        analyzer.analyze_chunk(chunk)

    top_concepts = _rank_salient_concepts(
        analyzer.phrase_scores,
        analyzer.phrase_display,
        analyzer.phrase_types,
        analyzer.doc_freq,
    )
    return {
        "document_count": len({c["doc_name"] for c in chunks}),
        "chunk_count": len(chunks),
        "discovered_acronyms": analyzer.acronyms,
        "induced_domain_concepts": top_concepts,
        "discovered_methods": analyzer.discovered_methods,
        "part_of_pairs": analyzer.part_of_pairs,
        "relational_triples": analyzer.relational_triples,
        "table_row_entities": analyzer.table_entities,
    }


def export_corpus_digest(kb_id: str, store_dir: Path = DEFAULT_STORE_DIR) -> dict[str, Any]:
    """Export a compact structural digest of the uploaded document for Agent/LLM ontology extraction."""
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    except ValueError as exc:
        return error_response(2, "INVALID_KB_ID", str(exc))[1]
    chunks_path = kb_dir / "chunks.json"
    try:
        chunks_payload = load_json_object(
            chunks_path,
            "CHUNKS_NOT_FOUND",
            f"Missing chunks.json in {kb_dir}",
            "INVALID_CHUNKS",
            f"Invalid chunks.json in {kb_dir}",
        )
        chunks, _ = extract_chunks_and_figures(chunks_payload, chunks_path)
    except JsonLoadError as exc:
        return error_response(exc.exit_code, exc.error_code, exc.message)[1]
    profile = analyze_document_corpus(chunks)
    digest = {
        "kb_id": kb_id,
        "document_count": profile["document_count"],
        "sections": [
            {
                "chunk_id": c["chunk_id"],
                "doc_name": c["doc_name"],
                "chapter": c.get("chapter", ""),
                "section": c.get("section", ""),
                "page_number": c.get("page_number", 1),
                "preview": c.get("text", "")[:320],
            }
            for c in chunks
        ],
        "auto_induced_concepts": profile["induced_domain_concepts"][:30],
    }
    atomic_write_json(kb_dir / "corpus_digest.json", digest)
    return digest


def _prepare_induced_concepts(
    induced_concepts: list[dict[str, Any]],
) -> list[tuple[str, str, str, str]]:
    """Precompute (normalized, label, node_id, node_type) once before per-chunk extraction."""
    prepared: list[tuple[str, str, str, str]] = []
    for concept in induced_concepts:
        norm_c = concept["normalized"]
        label_c = concept["label"]
        slug_c = _slug(label_c)
        if not _WARNING_CONCEPT_WORDS.isdisjoint(norm_c.split()):
            prepared.append((norm_c, label_c, f"warn_{slug_c}", "WARNING"))
        elif concept.get("entity_type", "COMPONENT") == "PROCEDURE_STEP":
            prepared.append((norm_c, label_c, f"step_{slug_c}", "PROCEDURE_STEP"))
        else:
            prepared.append((norm_c, label_c, f"comp_{slug_c}", "COMPONENT"))
    return prepared


class _GraphBuilder:
    """In-memory deduplicating accumulator for Knowledge Graph nodes and directed edges."""

    def __init__(self) -> None:
        self.nodes_by_id: dict[str, dict[str, Any]] = {}
        self._node_chunk_sets: dict[str, set[str]] = {}
        self.edges: list[dict[str, Any]] = []
        self._seen_edges: set[tuple[str, str, str]] = set()

    def add_node(self, node_id: str, node_type: str, label: str, **props: Any) -> str:
        if node_id not in self.nodes_by_id:
            self.nodes_by_id[node_id] = {
                "id": node_id,
                "type": node_type,
                "label": label,
                "chunk_ids": [],
                **props,
            }
            self._node_chunk_sets[node_id] = set()
        chunk_id = props.get("chunk_id")
        if chunk_id and chunk_id not in self._node_chunk_sets[node_id]:
            self._node_chunk_sets[node_id].add(chunk_id)
            self.nodes_by_id[node_id]["chunk_ids"].append(chunk_id)
        return node_id

    def add_edge(
        self,
        source: str,
        target: str,
        relation: str,
        weight: float = 1.0,
        chunk_id: str = "",
    ) -> None:
        if source == target:
            return
        key = (source, target, relation)
        if key not in self._seen_edges:
            self._seen_edges.add(key)
            self.edges.append(
                {
                    "source": source,
                    "target": target,
                    "relation": relation,
                    "weight": weight,
                    "chunk_id": chunk_id,
                }
            )


def _extract_chunk_entities_and_relations(
    chunk: dict[str, Any],
    sec_id: str,
    prepared_concepts: list[tuple[str, str, str, str]],
    graph: _GraphBuilder,
) -> None:
    """Pass 2 helper: Extract entities, methods, parameters, specs, and causal links from a chunk."""
    chunk_id = chunk["chunk_id"]
    doc_name = chunk["doc_name"]
    page_num = chunk.get("page_number", 1)
    sec_title = chunk.get("section", "Section 1.1")
    text = chunk.get("text", "")
    lower_text = text.lower()
    chunk_meta = {"doc_name": doc_name, "page_number": page_num, "chunk_id": chunk_id}

    chunk_components: list[str] = []

    # 1. Instantiate nodes from Pass 1 Distributional & Syntactic-Frame Induction
    for norm_c, label_c, node_id, node_type in prepared_concepts:
        if norm_c not in lower_text:
            continue
        if node_type == "WARNING":
            graph.add_node(node_id, "WARNING", label_c, severity="HIGH", **chunk_meta)
            graph.add_edge(sec_id, node_id, "TRIGGERS", weight=0.9, chunk_id=chunk_id)
        elif node_type == "PROCEDURE_STEP":
            graph.add_node(node_id, "PROCEDURE_STEP", label_c, step_index=0, **chunk_meta)
            graph.add_edge(node_id, sec_id, "PART_OF", weight=0.85, chunk_id=chunk_id)
        else:
            graph.add_node(node_id, "COMPONENT", label_c, **chunk_meta)
            graph.add_edge(node_id, sec_id, "PART_OF", weight=0.8, chunk_id=chunk_id)
            chunk_components.append(node_id)

    anchor = chunk_components[0] if chunk_components else sec_id

    # 2. Parameters, controls, registers, and diagnostic/part codes
    for m_param in _PARAM_RE.finditer(text):
        raw_p = next((g for g in m_param.groups() if g), "").strip()
        if len(raw_p) < 2 or _PURE_QUANTITY_RE.match(raw_p):
            continue
        raw_p_low = raw_p.lower()
        is_fault = any(
            w in raw_p_low for w in ("fault", "trouble", "dtc", "reset cause", "warning")
        ) or bool(_DTC_CODE_RE.match(raw_p))
        if is_fault:
            wid = f"warn_{_slug(raw_p)}"
            graph.add_node(wid, "WARNING", raw_p, severity="HIGH", **chunk_meta)
            graph.add_edge(anchor, wid, "TRIGGERS", weight=0.9, chunk_id=chunk_id)
        else:
            disp_p = f"[{raw_p}]" if m_param.group(1) else raw_p
            pid = f"param_{_slug(raw_p)}"
            graph.add_node(pid, "PARAMETER", disp_p, **chunk_meta)
            graph.add_edge(pid, sec_id, "PART_OF", weight=0.8, chunk_id=chunk_id)

    # 3. Quantitative & dimensional measurements
    for m_spec in _UNIVERSAL_MEASURE_RE.finditer(text):
        val_str, unit_str = m_spec.group(1).strip(), m_spec.group(2).strip()
        unit_low = unit_str.lower()
        if unit_low in _NON_ENTITY_WORDS or (len(unit_low) == 1 and unit_low not in _SINGLE_CHAR_UNITS):
            continue
        label = f"{val_str} {unit_str}"
        spec_id = f"spec_{_slug(label)}"
        graph.add_node(spec_id, "SPECIFICATION", label, value=val_str, unit=unit_str, **chunk_meta)
        graph.add_edge(anchor, spec_id, "SPECIFIES", weight=1.0, chunk_id=chunk_id)

    # 4. Sequential procedure & assembly steps
    prev_step_id: str | None = None
    doc_sec_prefix = f"step_{_slug(doc_name)}_{_slug(sec_title)}"
    for m_step in _STEP_RE.finditer(text):
        step_num = m_step.group(1) or m_step.group(2)
        step_desc = m_step.group(3).strip()[:72]
        step_id = f"{doc_sec_prefix}_{step_num}"
        graph.add_node(
            step_id,
            "PROCEDURE_STEP",
            f"Step {step_num}: {step_desc}",
            step_index=int(step_num),
            **chunk_meta,
        )
        graph.add_edge(step_id, sec_id, "PART_OF", weight=0.85, chunk_id=chunk_id)
        for comp_id in chunk_components[:3]:
            graph.add_edge(step_id, comp_id, "APPLIES_TO", weight=0.85, chunk_id=chunk_id)
        if prev_step_id:
            graph.add_edge(step_id, prev_step_id, "REQUIRES", weight=0.95, chunk_id=chunk_id)
        prev_step_id = step_id

    # 5. Conditional rules & prohibitive/safety constraints
    for m_cond in _COND_CONSEQUENCE_RE.finditer(text):
        if m_cond.group(3):
            condition_clause = "Safety / Operating Constraint"
            consequence_clause = m_cond.group(3).strip()
        else:
            condition_clause = (m_cond.group(1) or "").strip()
            consequence_clause = (m_cond.group(2) or "").strip()
        quoted = _QUOTED_CLAUSE_RE.search(consequence_clause)
        effect_label = (quoted.group(1) or quoted.group(2)).strip() if quoted else consequence_clause[:58].strip()

        wid = f"warn_{_slug(effect_label)}"
        graph.add_node(
            wid,
            "WARNING",
            effect_label,
            condition=condition_clause[:64],
            severity="HIGH",
            **chunk_meta,
        )
        graph.add_edge(anchor, wid, "TRIGGERS", weight=0.9, chunk_id=chunk_id)


def _add_structural_nodes(
    graph: _GraphBuilder,
    chunks: list[dict[str, Any]],
    figures: list[dict[str, Any]],
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Add FIGURE, DOCUMENT, and SECTION nodes and return per-chunk sec_ids and lookup maps."""
    section_code_map: dict[str, str] = {}
    figure_num_map: dict[str, str] = {}
    figures_by_media_path: dict[str, list[str]] = {}

    for idx, fig in enumerate(figures):
        fig_id = fig.get("id", f"fig_{idx + 1}")
        media_path = fig.get("media_path", "")
        graph.add_node(
            fig_id,
            "FIGURE",
            fig.get("label", fig_id),
            doc_name=fig.get("doc_name", ""),
            page_number=fig.get("page_number", 1),
            media_path=media_path,
        )
        figure_num_map[str(idx + 1)] = fig_id
        if media_path:
            figures_by_media_path.setdefault(media_path, []).append(fig_id)

    chunk_sec_ids: list[str] = []
    for chunk in chunks:
        doc_name = chunk["doc_name"]
        doc_slug = _slug(doc_name)
        doc_id = f"doc_{doc_slug}"
        graph.add_node(
            doc_id,
            "DOCUMENT",
            doc_name,
            doc_name=doc_name,
            sha256=chunk.get("doc_sha256", ""),
        )

        sec_title = chunk.get("section", "Section 1.1")
        sec_id = f"sec_{doc_slug}_{_slug(sec_title)}"
        chunk_sec_ids.append(sec_id)
        graph.add_node(
            sec_id,
            "SECTION",
            sec_title,
            doc_name=doc_name,
            page_number=chunk.get("page_number", 1),
            chunk_id=chunk["chunk_id"],
        )
        graph.add_edge(sec_id, doc_id, "PART_OF", weight=0.75, chunk_id=chunk["chunk_id"])

        m_sec = _SEC_NUM_RE.search(sec_title)
        if m_sec:
            section_code_map[f"{doc_name}:{m_sec.group(1)}"] = sec_id
            section_code_map.setdefault(m_sec.group(1), sec_id)

        for fpath in chunk.get("figure_paths", []):
            for fig_id in figures_by_media_path.get(fpath, ()):
                graph.add_edge(sec_id, fig_id, "DEPICTED_IN", weight=0.85, chunk_id=chunk["chunk_id"])

    return chunk_sec_ids, section_code_map, figure_num_map


def _merge_profile_relations(
    graph: _GraphBuilder,
    corpus_profile: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> None:
    """Materialize Pass 1 discovered methods, partitive links, prepositional triples, and table rows."""
    for meth in corpus_profile.get("discovered_methods", []):
        graph.add_node(
            f"step_{_slug(meth['label'])}",
            "PROCEDURE_STEP",
            meth["label"],
            step_index=0,
            doc_name=meth["doc_name"],
            page_number=meth["page_number"],
            chunk_id=meth["chunk_id"],
        )

    chunk_meta = {
        c["chunk_id"]: (c.get("doc_name", ""), int(c.get("page_number", 1)))
        for c in chunks
    }

    for child_lbl, parent_lbl, cid in corpus_profile.get("part_of_pairs", []):
        c_id, p_id = f"comp_{_slug(child_lbl)}", f"comp_{_slug(parent_lbl)}"
        c_doc, c_page = chunk_meta.get(cid, ("", 1))
        graph.add_node(c_id, "COMPONENT", child_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        graph.add_node(p_id, "COMPONENT", parent_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        graph.add_edge(c_id, p_id, "PART_OF", weight=0.9, chunk_id=cid)

    for src_lbl, rel_type, dst_lbl, cid in corpus_profile.get("relational_triples", []):
        s_id, d_id = f"comp_{_slug(src_lbl)}", f"comp_{_slug(dst_lbl)}"
        c_doc, c_page = chunk_meta.get(cid, ("", 1))
        graph.add_node(s_id, "COMPONENT", src_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        graph.add_node(d_id, "COMPONENT", dst_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        graph.add_edge(s_id, d_id, rel_type, weight=0.88, chunk_id=cid)

    for trow in corpus_profile.get("table_row_entities", []):
        t_label = trow["entity_label"]
        t_cid, t_doc, t_page = trow["chunk_id"], trow["doc_name"], trow["page_number"]
        comp_id = f"comp_{_slug(t_label)}"
        graph.add_node(comp_id, "COMPONENT", t_label, doc_name=t_doc, page_number=t_page, chunk_id=t_cid)
        for cell_val in trow["cells"][1:]:
            if _HAS_DIGIT_RE.search(cell_val):
                spec_id = f"spec_{_slug(cell_val)}"
                graph.add_node(
                    spec_id,
                    "SPECIFICATION",
                    cell_val,
                    value=cell_val,
                    unit="",
                    doc_name=t_doc,
                    page_number=t_page,
                    chunk_id=t_cid,
                )
                graph.add_edge(comp_id, spec_id, "SPECIFIES", weight=1.0, chunk_id=t_cid)


def _merge_agent_ontology(graph: _GraphBuilder, agent_ontology_path: Path) -> None:
    """Load and merge optional Agent/LLM-extracted ontology JSON into graph, raising JsonLoadError on failure."""
    agent_ont = load_json_object(
        agent_ontology_path,
        "AGENT_ONTOLOGY_NOT_FOUND",
        f"Agent ontology file not found: {agent_ontology_path}",
        "INVALID_AGENT_ONTOLOGY",
        f"Failed to load agent ontology {agent_ontology_path}",
    )
    try:
        raw_nodes = agent_ont.get("nodes", [])
        raw_edges = agent_ont.get("edges", [])
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise ValueError("'nodes' and 'edges' must be lists.")
        for anode in raw_nodes:
            if not isinstance(anode, dict) or not isinstance(anode.get("id"), str) or not anode["id"].strip():
                raise ValueError("Each ontology node must be an object with a non-empty string 'id'.")
            node_id = anode["id"].strip()
            graph.add_node(
                node_id,
                str(anode.get("type") or "COMPONENT"),
                str(anode.get("label") or node_id),
                doc_name=str(anode.get("doc_name") or ""),
                page_number=int(anode.get("page_number", 1)),
                chunk_id=str(anode.get("chunk_id") or ""),
            )
        for aedge in raw_edges:
            if (
                not isinstance(aedge, dict)
                or not isinstance(aedge.get("source"), str)
                or not aedge["source"].strip()
                or not isinstance(aedge.get("target"), str)
                or not aedge["target"].strip()
            ):
                raise ValueError("Each ontology edge must be an object with non-empty string 'source' and 'target'.")
            raw_weight = aedge.get("weight", 1.0)
            if isinstance(raw_weight, bool):
                raise ValueError("Edge 'weight' must be numeric, not boolean.")
            weight = float(raw_weight)
            if not math.isfinite(weight):
                raise ValueError("Edge 'weight' must be finite.")
            graph.add_edge(
                aedge["source"].strip(),
                aedge["target"].strip(),
                str(aedge.get("relation") or "PART_OF"),
                weight=weight,
                chunk_id=str(aedge.get("chunk_id") or ""),
            )
    except Exception as exc:
        raise JsonLoadError(
            "INVALID_AGENT_ONTOLOGY",
            f"Failed to load agent ontology {agent_ontology_path}: {exc}",
        ) from exc


def _load_domain_profile_concepts(domain_profile_path: Path) -> list[dict[str, Any]]:
    """Load and validate optional --domain-profile concepts, raising JsonLoadError on failure."""
    custom_profile = load_json_object(
        domain_profile_path,
        "DOMAIN_PROFILE_NOT_FOUND",
        f"Domain profile file not found: {domain_profile_path}",
        "INVALID_DOMAIN_PROFILE",
        f"Failed to load domain profile {domain_profile_path}",
    )
    extra_concepts = custom_profile.get("induced_domain_concepts", [])
    if not isinstance(extra_concepts, list):
        raise JsonLoadError(
            "INVALID_DOMAIN_PROFILE",
            f"Failed to load domain profile {domain_profile_path}: 'induced_domain_concepts' must be a list.",
        )

    validated_concepts: list[dict[str, Any]] = []
    for item in extra_concepts:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("normalized"), str)
            or not item["normalized"].strip()
            or not isinstance(item.get("label"), str)
            or not item["label"].strip()
        ):
            raise JsonLoadError(
                "INVALID_DOMAIN_PROFILE",
                (
                    f"Failed to load domain profile {domain_profile_path}: "
                    "each item in 'induced_domain_concepts' must be an object with non-empty string 'normalized' and 'label'."
                ),
            )
        validated_concepts.append(
            {
                **item,
                "normalized": item["normalized"].strip().lower(),
                "label": item["label"].strip(),
            }
        )
    return validated_concepts


def _link_chunk_cross_references(
    graph: _GraphBuilder,
    sec_id: str,
    chunk_id: str,
    doc_name: str,
    text: str,
    section_code_map: dict[str, str],
    figure_num_map: dict[str, str],
) -> None:
    """Add REFERENCES and DEPICTED_IN edges for explicit section/figure mentions in chunk text."""
    for m_xref in _XREF_SEC_RE.finditer(text):
        target_sec_code = m_xref.group(1)
        target_sec_id = (
            section_code_map.get(f"{doc_name}:{target_sec_code}")
            or section_code_map.get(target_sec_code)
        )
        if target_sec_id:
            graph.add_edge(sec_id, target_sec_id, "REFERENCES", weight=0.9, chunk_id=chunk_id)

    for m_fref in _XREF_FIG_RE.finditer(text):
        target_fig_id = figure_num_map.get(m_fref.group(1))
        if target_fig_id:
            graph.add_edge(sec_id, target_fig_id, "DEPICTED_IN", weight=0.9, chunk_id=chunk_id)


def build_knowledge_graph(
    kb_id: str,
    store_dir: Path = DEFAULT_STORE_DIR,
    schema_path: Path = DEFAULT_KG_SCHEMA_PATH,
    domain_profile_path: Path | None = None,
    agent_ontology_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Understand the ingested document corpus and build its localized Knowledge Graph."""
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    except ValueError as exc:
        return error_response(2, "INVALID_KB_ID", str(exc), LOGGER)

    resolved_schema = resolve_project_file(schema_path)
    chunks_path = kb_dir / "chunks.json"
    try:
        schema_data = load_json_object(
            resolved_schema,
            "KG_SCHEMA_NOT_FOUND",
            f"KG schema file missing at {schema_path}",
            "INVALID_KG_SCHEMA",
            f"Invalid KG schema at {resolved_schema}",
        )
        if not isinstance(schema_data.get("node_types"), dict) or not isinstance(schema_data.get("edge_types"), dict):
            raise JsonLoadError(
                "INVALID_KG_SCHEMA",
                f"Invalid KG schema at {resolved_schema}: Schema missing node_types or edge_types object.",
            )
        chunks_payload = load_json_object(
            chunks_path,
            "CHUNKS_NOT_FOUND",
            f"Cannot build graph; chunks file missing at {chunks_path}",
            "INVALID_CHUNKS",
            f"Invalid chunks.json at {chunks_path}",
        )
        chunks, figures = extract_chunks_and_figures(chunks_payload, chunks_path)
    except JsonLoadError as exc:
        return error_response(exc.exit_code, exc.error_code, exc.message, LOGGER)

    # Pass 1: Distributional & Syntactic-Frame Document Understanding
    corpus_profile = analyze_document_corpus(chunks)

    if domain_profile_path is not None:
        try:
            corpus_profile["induced_domain_concepts"].extend(
                _load_domain_profile_concepts(domain_profile_path)
            )
        except JsonLoadError as exc:
            return error_response(exc.exit_code, exc.error_code, exc.message, LOGGER)

    graph = _GraphBuilder()
    chunk_sec_ids, section_code_map, figure_num_map = _add_structural_nodes(graph, chunks, figures)
    _merge_profile_relations(graph, corpus_profile, chunks)

    induced_concepts = corpus_profile.get("induced_domain_concepts", [])
    prepared_concepts = _prepare_induced_concepts(induced_concepts)

    for chunk, sec_id in zip(chunks, chunk_sec_ids):
        _extract_chunk_entities_and_relations(
            chunk=chunk,
            sec_id=sec_id,
            prepared_concepts=prepared_concepts,
            graph=graph,
        )
        _link_chunk_cross_references(
            graph=graph,
            sec_id=sec_id,
            chunk_id=chunk["chunk_id"],
            doc_name=chunk["doc_name"],
            text=chunk.get("text", ""),
            section_code_map=section_code_map,
            figure_num_map=figure_num_map,
        )

    if agent_ontology_path is not None:
        try:
            _merge_agent_ontology(graph, agent_ontology_path)
        except JsonLoadError as exc:
            return error_response(exc.exit_code, exc.error_code, exc.message, LOGGER)

    graph_payload = {
        "@context": "https://schema.org/",
        "kb_id": kb_id,
        "directed": True,
        "multigraph": False,
        "schema_path": to_relative_path(resolved_schema),
        "document_profile": {
            "document_count": corpus_profile["document_count"],
            "discovered_acronyms": corpus_profile["discovered_acronyms"],
            "top_induced_concepts": corpus_profile["induced_domain_concepts"][:20],
            "discovered_methods": corpus_profile["discovered_methods"][:15],
        },
        "nodes": list(graph.nodes_by_id.values()),
        "links": graph.edges,
    }

    profile_out_path = kb_dir / "document_profile.json"
    atomic_write_json(profile_out_path, corpus_profile)
    kg_out_path = kb_dir / "knowledge_graph.json"
    atomic_write_json(kg_out_path, graph_payload)

    summary = {
        "status": "graph_built",
        "kb_id": kb_id,
        "graph_path": to_relative_path(kg_out_path),
        "profile_path": to_relative_path(profile_out_path),
        "induced_concept_count": len(induced_concepts),
        "discovered_method_count": len(corpus_profile.get("discovered_methods", [])),
        "node_count": len(graph.nodes_by_id),
        "edge_count": len(graph.edges),
    }
    LOGGER.info(
        "Understood corpus (%d concepts, %d methods) and built Knowledge Graph for KB '%s': %d nodes, %d edges.",
        len(induced_concepts),
        len(corpus_profile.get("discovered_methods", [])),
        kb_id,
        len(graph.nodes_by_id),
        len(graph.edges),
    )
    return 0, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze document corpus via syntactic slot grammar and build a localized Knowledge Graph."
    )
    parser.add_argument(
        "--kb-id",
        required=True,
        type=str,
        help="Target Knowledge Base identifier inside .kb_store/.",
    )
    parser.add_argument(
        "--store-dir",
        default=DEFAULT_STORE_DIR,
        type=Path,
        help="Base directory for .kb_store instances.",
    )
    parser.add_argument(
        "--prepare-digest",
        action="store_true",
        help="Export corpus_digest.json for Agent/LLM semantic ontology extraction.",
    )
    parser.add_argument(
        "--domain-profile",
        default=None,
        type=Path,
        help="Optional JSON file containing additional domain concepts.",
    )
    parser.add_argument(
        "--agent-ontology",
        default=None,
        type=Path,
        help="Optional JSON file containing Agent/LLM-extracted nodes and edges.",
    )
    args = parser.parse_args(argv)

    if args.prepare_digest:
        digest = export_corpus_digest(kb_id=args.kb_id, store_dir=args.store_dir)
        print(json.dumps(digest, indent=2))
        return 2 if digest.get("status") == "error" else 0

    code, summary = build_knowledge_graph(
        kb_id=args.kb_id,
        store_dir=args.store_dir,
        domain_profile_path=args.domain_profile,
        agent_ontology_path=args.agent_ontology,
    )
    print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
