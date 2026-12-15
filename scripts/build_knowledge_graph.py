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
import hashlib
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
    DEFAULT_KG_SCHEMA_PATH,
    DEFAULT_STORE_DIR,
    atomic_write_text,
    error_response,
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
    while tokens and (
        tokens[0].lower() in _NON_ENTITY_WORDS
        or tokens[0].isdigit()
        or len(tokens[0]) < 2
    ):
        tokens.pop(0)
    while tokens and (
        tokens[-1].lower() in _NON_ENTITY_WORDS
        or (len(tokens[-1]) == 1 and not tokens[-1].isalnum())
    ):
        tokens.pop()

    if not tokens:
        return "", ""
    if any(t.lower() in _NP_CLAUSE_BREAKERS for t in tokens):
        return "", ""

    norm = " ".join(t.lower() for t in tokens)
    display = " ".join(tokens)
    return norm, display


def analyze_document_corpus(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass 1: Understand the uploaded document corpus without any domain-specific verb or noun lists.

    Discovers entities, procedures, and relational bridges purely from:
      1. Document structural headings (Section/Chapter topic noun phrases)
      2. Determiner-Preposition grammatical slots ('the <NP> to/into/onto/with/of the <NP>')
      3. Formatting & typographic emphasis (Title-Case collocations, quotes, bold/code, acronyms)
      4. Cross-chunk distributional frequency (C-Value collocation scoring)
      5. Structured tables and numbered/purpose-clause instructions
    """
    phrase_scores: Counter[str] = Counter()
    phrase_display: dict[str, str] = {}
    phrase_types: dict[str, str] = {}
    doc_freq: Counter[str] = Counter()
    acronyms: dict[str, str] = {}
    discovered_methods: list[dict[str, Any]] = []
    part_of_pairs: list[tuple[str, str, str]] = []
    relational_triples: list[tuple[str, str, str, str]] = []
    table_entities: list[dict[str, Any]] = []

    def register_candidate(raw_phrase: str, weight: float, ctype: str = "COMPONENT") -> str:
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
        phrase_scores[norm] += weight
        if norm not in phrase_display or (disp[0].isupper() and not phrase_display[norm][0].isupper()):
            phrase_display[norm] = disp
        phrase_types.setdefault(norm, ctype)
        return norm

    for chunk in chunks:
        text = chunk.get("text", "")
        chunk_id = chunk["chunk_id"]
        doc_name = chunk["doc_name"]
        page_num = chunk.get("page_number", 1)
        sec_title = chunk.get("section", "")
        seen_in_chunk: set[str] = set()

        # Pass 1A: Section headings
        if sec_title:
            clean_heading = _HEADING_PREFIX_RE.sub("", sec_title)
            for seg in _HEADING_SPLIT_RE.split(clean_heading):
                seg = seg.strip()
                if len(seg) < 3:
                    continue
                norm = register_candidate(seg, 4.5, "COMPONENT")
                if norm:
                    seen_in_chunk.add(norm)

        # Pass 1B: Parenthetical acronyms & definitions
        for m_acr in _ACRONYM_RE.finditer(text):
            full_name = m_acr.group(1).strip()
            short_code = m_acr.group(2).strip()
            norm, disp = _clean_np(full_name)
            if norm:
                acronyms[short_code] = f"{disp} ({short_code})"
                register_candidate(f"{disp} ({short_code})", 5.0, "COMPONENT")
                seen_in_chunk.add(norm)

        # Pass 1C: Determiner-bounded noun phrase slots ("the <NP> <prep/punct>")
        for m_det in _DET_SLOT_RE.finditer(text):
            cand_np = m_det.group(1).strip()
            is_cap_or_num = any(
                w[0].isupper() or any(c.isdigit() for c in w) for w in cand_np.split() if w
            )
            norm = register_candidate(cand_np, 3.2 if is_cap_or_num else 1.8, "COMPONENT")
            if norm:
                seen_in_chunk.add(norm)

        # Pass 1D: Prepositional relational bridges ("<NP1> of/to/into/onto/with the <NP2>")
        for m_pb in _PREP_BRIDGE_RE.finditer(text):
            raw_left, prep, raw_right = m_pb.group(1), m_pb.group(2).lower(), m_pb.group(3)
            l_norm = register_candidate(raw_left, 2.5, "COMPONENT")
            r_norm = register_candidate(raw_right, 2.5, "COMPONENT")
            if not (l_norm and r_norm and l_norm != r_norm):
                continue
            seen_in_chunk.update((l_norm, r_norm))
            l_disp, r_disp = phrase_display[l_norm], phrase_display[r_norm]
            if prep == "of":
                part_of_pairs.append((l_disp, r_disp, chunk_id))
            elif prep in {"to", "into", "onto", "against"}:
                relational_triples.append((l_disp, "CONNECTS_TO", r_disp, chunk_id))
            elif prep in {"with", "using"}:
                relational_triples.append((l_disp, "USES", r_disp, chunk_id))

        # Pass 1E: Purpose clauses & procedures ("To <verb> <goal>, ...")
        for m_mp in _METHOD_PURPOSE_RE.finditer(text):
            norm, disp = _clean_np(m_mp.group(1).strip())
            if norm and len(norm.split()) >= 2:
                phrase_types[norm] = "PROCEDURE_STEP"
                register_candidate(disp, 3.8, "PROCEDURE_STEP")
                discovered_methods.append(
                    {
                        "label": f"Method: {disp}",
                        "chunk_id": chunk_id,
                        "doc_name": doc_name,
                        "page_number": page_num,
                    }
                )

        # Pass 1F: Multi-word Title-Case & alphanumeric collocations
        for m_col in _COLLOCATION_RE.finditer(text):
            cand = m_col.group(1).strip()
            norm = register_candidate(cand, 2.8 if any(ch.isdigit() for ch in cand) else 1.8, "COMPONENT")
            if norm:
                seen_in_chunk.add(norm)

        # Pass 1G: Structured Markdown table rows
        for line in text.splitlines():
            sline = line.strip()
            if not (sline.startswith("|") and sline.endswith("|")):
                continue
            cells = [c.strip().strip("`") for c in sline.strip("|").split("|")]
            if len(cells) < 2 or all(set(c) <= {"-", ":"} for c in cells):
                continue
            first_col = cells[0]
            if first_col.lower() in _TABLE_HEADER_LABELS:
                continue
            table_entities.append(
                {
                    "chunk_id": chunk_id,
                    "doc_name": doc_name,
                    "page_number": page_num,
                    "entity_label": first_col,
                    "cells": cells,
                }
            )

        for nk in seen_in_chunk:
            doc_freq[nk] += 1

    # C-Value / salience ranking across discovered phrases
    scored_concepts: list[tuple[float, str, str, str]] = []
    for norm_key, base_score in phrase_scores.items():
        words = norm_key.split()
        if (
            len(words) == 1
            and not phrase_display[norm_key][0].isupper()
            and doc_freq.get(norm_key, 1) < 2
            and base_score < 3.5
        ):
            continue
        length_bonus = 1.0 + 0.25 * math.log2(1 + len(words))
        df_bonus = 1.0 + 0.35 * math.log(1 + doc_freq.get(norm_key, 1))
        final_score = round(base_score * length_bonus * df_bonus, 3)
        if final_score >= 2.1:
            scored_concepts.append(
                (
                    final_score,
                    norm_key,
                    phrase_display[norm_key],
                    phrase_types.get(norm_key, "COMPONENT"),
                )
            )

    scored_concepts.sort(reverse=True)
    top_concepts = [
        {
            "normalized": nk,
            "label": disp,
            "entity_type": etype,
            "salience_score": sc,
        }
        for sc, nk, disp, etype in scored_concepts[:100]
    ]

    return {
        "document_count": len({c["doc_name"] for c in chunks}),
        "chunk_count": len(chunks),
        "discovered_acronyms": acronyms,
        "induced_domain_concepts": top_concepts,
        "discovered_methods": discovered_methods,
        "part_of_pairs": part_of_pairs,
        "relational_triples": relational_triples,
        "table_row_entities": table_entities,
    }


def export_corpus_digest(kb_id: str, store_dir: Path = DEFAULT_STORE_DIR) -> dict[str, Any]:
    """Export a compact structural digest of the uploaded document for Agent/LLM ontology extraction."""
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    except ValueError as exc:
        return {"status": "error", "error_code": "INVALID_KB_ID", "message": str(exc)}
    chunks_path = kb_dir / "chunks.json"
    try:
        chunks_payload = json.loads(chunks_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"status": "error", "error_code": "CHUNKS_NOT_FOUND", "message": f"Missing chunks.json in {kb_dir}"}
    chunks = chunks_payload.get("chunks", [])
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
    digest_path = kb_dir / "corpus_digest.json"
    atomic_write_text(digest_path, json.dumps(digest, indent=2), encoding="utf-8")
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


def _extract_chunk_entities_and_relations(
    chunk: dict[str, Any],
    sec_id: str,
    prepared_concepts: list[tuple[str, str, str, str]],
    add_node_fn: Any,
    add_edge_fn: Any,
) -> None:
    """Pass 2 helper: Extract entities, methods, parameters, specs, and causal links from a chunk."""
    chunk_id = chunk["chunk_id"]
    doc_name = chunk["doc_name"]
    page_num = chunk.get("page_number", 1)
    sec_title = chunk.get("section", "Section 1.1")
    text = chunk.get("text", "")
    lower_text = text.lower()

    chunk_components: list[str] = []

    # 1. Instantiate nodes from Pass 1 Distributional & Syntactic-Frame Induction
    for norm_c, label_c, node_id, node_type in prepared_concepts:
        if norm_c not in lower_text:
            continue
        if node_type == "WARNING":
            add_node_fn(
                node_id,
                "WARNING",
                label_c,
                severity="HIGH",
                doc_name=doc_name,
                page_number=page_num,
                chunk_id=chunk_id,
            )
            add_edge_fn(sec_id, node_id, "TRIGGERS", weight=0.9, chunk_id=chunk_id)
        elif node_type == "PROCEDURE_STEP":
            add_node_fn(
                node_id,
                "PROCEDURE_STEP",
                label_c,
                step_index=0,
                doc_name=doc_name,
                page_number=page_num,
                chunk_id=chunk_id,
            )
            add_edge_fn(node_id, sec_id, "PART_OF", weight=0.85, chunk_id=chunk_id)
        else:
            add_node_fn(
                node_id,
                "COMPONENT",
                label_c,
                doc_name=doc_name,
                page_number=page_num,
                chunk_id=chunk_id,
            )
            add_edge_fn(node_id, sec_id, "PART_OF", weight=0.8, chunk_id=chunk_id)
            chunk_components.append(node_id)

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
            add_node_fn(
                wid,
                "WARNING",
                raw_p,
                severity="HIGH",
                doc_name=doc_name,
                page_number=page_num,
                chunk_id=chunk_id,
            )
            src = chunk_components[0] if chunk_components else sec_id
            add_edge_fn(src, wid, "TRIGGERS", weight=0.9, chunk_id=chunk_id)
        else:
            disp_p = f"[{raw_p}]" if m_param.group(1) else raw_p
            pid = f"param_{_slug(raw_p)}"
            add_node_fn(
                pid,
                "PARAMETER",
                disp_p,
                doc_name=doc_name,
                page_number=page_num,
                chunk_id=chunk_id,
            )
            add_edge_fn(pid, sec_id, "PART_OF", weight=0.8, chunk_id=chunk_id)

    # 3. Quantitative & dimensional measurements
    for m_spec in _UNIVERSAL_MEASURE_RE.finditer(text):
        val_str, unit_str = m_spec.group(1).strip(), m_spec.group(2).strip()
        unit_low = unit_str.lower()
        if unit_low in _NON_ENTITY_WORDS or (len(unit_low) == 1 and unit_low not in _SINGLE_CHAR_UNITS):
            continue
        label = f"{val_str} {unit_str}"
        spec_id = f"spec_{_slug(label)}"
        add_node_fn(
            spec_id,
            "SPECIFICATION",
            label,
            value=val_str,
            unit=unit_str,
            doc_name=doc_name,
            page_number=page_num,
            chunk_id=chunk_id,
        )
        anchor = chunk_components[0] if chunk_components else sec_id
        add_edge_fn(anchor, spec_id, "SPECIFIES", weight=1.0, chunk_id=chunk_id)

    # 4. Sequential procedure & assembly steps
    prev_step_id: str | None = None
    doc_sec_prefix = f"step_{_slug(doc_name)}_{_slug(sec_title)}"
    for m_step in _STEP_RE.finditer(text):
        step_num = m_step.group(1) or m_step.group(2)
        step_desc = m_step.group(3).strip()[:72]
        label = f"Step {step_num}: {step_desc}"
        step_id = f"{doc_sec_prefix}_{step_num}"
        add_node_fn(
            step_id,
            "PROCEDURE_STEP",
            label,
            step_index=int(step_num),
            doc_name=doc_name,
            page_number=page_num,
            chunk_id=chunk_id,
        )
        add_edge_fn(step_id, sec_id, "PART_OF", weight=0.85, chunk_id=chunk_id)
        for comp_id in chunk_components[:3]:
            add_edge_fn(step_id, comp_id, "APPLIES_TO", weight=0.85, chunk_id=chunk_id)
        if prev_step_id:
            add_edge_fn(step_id, prev_step_id, "REQUIRES", weight=0.95, chunk_id=chunk_id)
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
        if quoted:
            effect_label = (quoted.group(1) or quoted.group(2)).strip()
        else:
            effect_label = consequence_clause[:58].strip()

        wid = f"warn_{_slug(effect_label)}"
        add_node_fn(
            wid,
            "WARNING",
            effect_label,
            condition=condition_clause[:64],
            severity="HIGH",
            doc_name=doc_name,
            page_number=page_num,
            chunk_id=chunk_id,
        )
        src = chunk_components[0] if chunk_components else sec_id
        add_edge_fn(src, wid, "TRIGGERS", weight=0.9, chunk_id=chunk_id)


def _load_json_object(
    path: Path,
    not_found_code: str,
    not_found_msg: str,
    invalid_code: str,
    invalid_prefix: str,
) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
    """Read and parse a JSON object file, returning standardized error tuples on failure."""
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None, error_response(2, not_found_code, not_found_msg, LOGGER)
    except Exception as exc:
        return None, error_response(2, invalid_code, f"{invalid_prefix}: {exc}", LOGGER)
    try:
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object.")
    except Exception as exc:
        return None, error_response(2, invalid_code, f"{invalid_prefix}: {exc}", LOGGER)
    return parsed, None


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
    schema_data, schema_err = _load_json_object(
        resolved_schema,
        "KG_SCHEMA_NOT_FOUND",
        f"KG schema file missing at {schema_path}",
        "INVALID_KG_SCHEMA",
        f"Invalid KG schema at {resolved_schema}",
    )
    if schema_err is not None:
        return schema_err
    assert schema_data is not None
    if not isinstance(schema_data.get("node_types"), dict) or not isinstance(schema_data.get("edge_types"), dict):
        return error_response(
            2,
            "INVALID_KG_SCHEMA",
            f"Invalid KG schema at {resolved_schema}: Schema missing node_types or edge_types object.",
            LOGGER,
        )

    chunks_path = kb_dir / "chunks.json"
    try:
        chunks_payload = json.loads(chunks_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return error_response(
            2,
            "CHUNKS_NOT_FOUND",
            f"Cannot build graph; chunks file missing at {chunks_path}",
            LOGGER,
        )
    chunks: list[dict[str, Any]] = chunks_payload.get("chunks", [])
    figures: list[dict[str, Any]] = chunks_payload.get("figures", [])

    # Pass 1: Distributional & Syntactic-Frame Document Understanding
    corpus_profile = analyze_document_corpus(chunks)

    if domain_profile_path is not None:
        custom_profile, prof_err = _load_json_object(
            domain_profile_path,
            "DOMAIN_PROFILE_NOT_FOUND",
            f"Domain profile file not found: {domain_profile_path}",
            "INVALID_DOMAIN_PROFILE",
            f"Failed to load domain profile {domain_profile_path}",
        )
        if prof_err is not None:
            return prof_err
        assert custom_profile is not None
        extra_concepts = custom_profile.get("induced_domain_concepts", [])
        if not isinstance(extra_concepts, list):
            return error_response(
                2,
                "INVALID_DOMAIN_PROFILE",
                f"Failed to load domain profile {domain_profile_path}: 'induced_domain_concepts' must be a list.",
                LOGGER,
            )
        corpus_profile["induced_domain_concepts"].extend(extra_concepts)

    profile_out_path = kb_dir / "document_profile.json"
    atomic_write_text(profile_out_path, json.dumps(corpus_profile, indent=2), encoding="utf-8")

    nodes_by_id: dict[str, dict[str, Any]] = {}
    node_chunk_sets: dict[str, set[str]] = {}
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_node(node_id: str, node_type: str, label: str, **props: Any) -> str:
        if node_id not in nodes_by_id:
            nodes_by_id[node_id] = {
                "id": node_id,
                "type": node_type,
                "label": label,
                "chunk_ids": [],
                **props,
            }
            node_chunk_sets[node_id] = set()
        chunk_id = props.get("chunk_id")
        if chunk_id and chunk_id not in node_chunk_sets[node_id]:
            node_chunk_sets[node_id].add(chunk_id)
            nodes_by_id[node_id]["chunk_ids"].append(chunk_id)
        return node_id

    def add_edge(
        source: str,
        target: str,
        relation: str,
        weight: float = 1.0,
        chunk_id: str = "",
    ) -> None:
        if source == target:
            return
        key = (source, target, relation)
        if key not in seen_edges:
            seen_edges.add(key)
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "relation": relation,
                    "weight": weight,
                    "chunk_id": chunk_id,
                }
            )

    section_code_map: dict[str, str] = {}
    figure_num_map: dict[str, str] = {}
    figures_by_media_path: dict[str, list[str]] = {}

    for idx, fig in enumerate(figures):
        fig_id = fig.get("id", f"fig_{idx + 1}")
        media_path = fig.get("media_path", "")
        add_node(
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

    for chunk in chunks:
        doc_name = chunk["doc_name"]
        doc_id = f"doc_{_slug(doc_name)}"
        add_node(
            doc_id,
            "DOCUMENT",
            doc_name,
            doc_name=doc_name,
            sha256=chunk.get("doc_sha256", ""),
        )

        sec_title = chunk.get("section", "Section 1.1")
        sec_id = f"sec_{_slug(doc_name)}_{_slug(sec_title)}"
        add_node(
            sec_id,
            "SECTION",
            sec_title,
            doc_name=doc_name,
            page_number=chunk.get("page_number", 1),
            chunk_id=chunk["chunk_id"],
        )
        add_edge(sec_id, doc_id, "PART_OF", weight=0.75, chunk_id=chunk["chunk_id"])

        m_sec = _SEC_NUM_RE.search(sec_title)
        if m_sec:
            section_code_map[f"{doc_name}:{m_sec.group(1)}"] = sec_id
            section_code_map.setdefault(m_sec.group(1), sec_id)

        for fpath in chunk.get("figure_paths", []):
            for fig_id in figures_by_media_path.get(fpath, ()):
                add_edge(sec_id, fig_id, "DEPICTED_IN", weight=0.85, chunk_id=chunk["chunk_id"])

    # Add discovered methods from syntactic purpose clauses ("To <perform method>:")
    for meth in corpus_profile.get("discovered_methods", []):
        m_id = f"step_{_slug(meth['label'])}"
        add_node(
            m_id,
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

    # Add partitive "<Child> of the <Parent>" hierarchy links discovered in Pass 1
    for child_lbl, parent_lbl, cid in corpus_profile.get("part_of_pairs", []):
        c_id = f"comp_{_slug(child_lbl)}"
        p_id = f"comp_{_slug(parent_lbl)}"
        c_doc, c_page = chunk_meta.get(cid, ("", 1))
        add_node(c_id, "COMPONENT", child_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        add_node(p_id, "COMPONENT", parent_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        add_edge(c_id, p_id, "PART_OF", weight=0.9, chunk_id=cid)

    # Add prepositional relational bridges ("<NP1> to/into/onto/with the <NP2>") discovered in Pass 1
    for src_lbl, rel_type, dst_lbl, cid in corpus_profile.get("relational_triples", []):
        s_id = f"comp_{_slug(src_lbl)}"
        d_id = f"comp_{_slug(dst_lbl)}"
        c_doc, c_page = chunk_meta.get(cid, ("", 1))
        add_node(s_id, "COMPONENT", src_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        add_node(d_id, "COMPONENT", dst_lbl, doc_name=c_doc, page_number=c_page, chunk_id=cid)
        add_edge(s_id, d_id, rel_type, weight=0.88, chunk_id=cid)

    # Add structured table row entities and specifications
    for trow in corpus_profile.get("table_row_entities", []):
        t_label = trow["entity_label"]
        t_cid = trow["chunk_id"]
        t_doc = trow["doc_name"]
        t_page = trow["page_number"]
        comp_id = f"comp_{_slug(t_label)}"
        add_node(
            comp_id,
            "COMPONENT",
            t_label,
            doc_name=t_doc,
            page_number=t_page,
            chunk_id=t_cid,
        )
        for cell_val in trow["cells"][1:]:
            if any(ch.isdigit() for ch in cell_val):
                spec_id = f"spec_{_slug(cell_val)}"
                add_node(
                    spec_id,
                    "SPECIFICATION",
                    cell_val,
                    value=cell_val,
                    unit="",
                    doc_name=t_doc,
                    page_number=t_page,
                    chunk_id=t_cid,
                )
                add_edge(comp_id, spec_id, "SPECIFIES", weight=1.0, chunk_id=t_cid)

    induced_concepts = corpus_profile.get("induced_domain_concepts", [])
    prepared_concepts = _prepare_induced_concepts(induced_concepts)

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        doc_name = chunk["doc_name"]
        sec_title = chunk.get("section", "Section 1.1")
        sec_id = f"sec_{_slug(doc_name)}_{_slug(sec_title)}"
        text = chunk.get("text", "")

        _extract_chunk_entities_and_relations(
            chunk=chunk,
            sec_id=sec_id,
            prepared_concepts=prepared_concepts,
            add_node_fn=add_node,
            add_edge_fn=add_edge,
        )

        for m_xref in _XREF_SEC_RE.finditer(text):
            target_sec_code = m_xref.group(1)
            target_sec_id = (
                section_code_map.get(f"{doc_name}:{target_sec_code}")
                or section_code_map.get(target_sec_code)
            )
            if target_sec_id:
                add_edge(sec_id, target_sec_id, "REFERENCES", weight=0.9, chunk_id=chunk_id)

        for m_fref in _XREF_FIG_RE.finditer(text):
            target_fig_id = figure_num_map.get(m_fref.group(1))
            if target_fig_id:
                add_edge(sec_id, target_fig_id, "DEPICTED_IN", weight=0.9, chunk_id=chunk_id)

    # Merge optional Agent/LLM-extracted nodes and edges (--agent-ontology)
    if agent_ontology_path is not None:
        agent_ont, ont_err = _load_json_object(
            agent_ontology_path,
            "AGENT_ONTOLOGY_NOT_FOUND",
            f"Agent ontology file not found: {agent_ontology_path}",
            "INVALID_AGENT_ONTOLOGY",
            f"Failed to load agent ontology {agent_ontology_path}",
        )
        if ont_err is not None:
            return ont_err
        assert agent_ont is not None
        try:
            for anode in agent_ont.get("nodes", []):
                if not isinstance(anode, dict) or not anode.get("id"):
                    raise ValueError("Each ontology node must be an object with a non-empty 'id'.")
                add_node(
                    anode["id"],
                    anode.get("type", "COMPONENT"),
                    anode.get("label", anode["id"]),
                    doc_name=anode.get("doc_name", ""),
                    page_number=anode.get("page_number", 1),
                    chunk_id=anode.get("chunk_id", ""),
                )
            for aedge in agent_ont.get("edges", []):
                if not isinstance(aedge, dict) or not aedge.get("source") or not aedge.get("target"):
                    raise ValueError("Each ontology edge must be an object with 'source' and 'target'.")
                add_edge(
                    aedge["source"],
                    aedge["target"],
                    aedge.get("relation", "PART_OF"),
                    weight=float(aedge.get("weight", 1.0)),
                    chunk_id=aedge.get("chunk_id", ""),
                )
        except Exception as exc:
            return error_response(
                2,
                "INVALID_AGENT_ONTOLOGY",
                f"Failed to load agent ontology {agent_ontology_path}: {exc}",
                LOGGER,
            )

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
        "nodes": list(nodes_by_id.values()),
        "links": edges,
    }

    kg_out_path = kb_dir / "knowledge_graph.json"
    atomic_write_text(kg_out_path, json.dumps(graph_payload, indent=2), encoding="utf-8")

    summary = {
        "status": "graph_built",
        "kb_id": kb_id,
        "graph_path": to_relative_path(kg_out_path),
        "profile_path": to_relative_path(profile_out_path),
        "induced_concept_count": len(induced_concepts),
        "discovered_method_count": len(corpus_profile.get("discovered_methods", [])),
        "node_count": len(nodes_by_id),
        "edge_count": len(edges),
    }
    LOGGER.info(
        "Understood corpus (%d concepts, %d methods) and built Knowledge Graph for KB '%s': %d nodes, %d edges.",
        len(induced_concepts),
        len(corpus_profile.get("discovered_methods", [])),
        kb_id,
        len(nodes_by_id),
        len(edges),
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
