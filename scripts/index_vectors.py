#!/usr/bin/env python3
"""Dense Vector Embedding Generator and Local SQLite/NumPy Vector Store Builder.

Computes deterministic 384-dimensional L2-normalized dense embeddings for all
chunks in .kb_store/<kb_id>/chunks.json and stores them locally in both SQLite
(.kb_store/<kb_id>/vectors.db) and NumPy binary format (.kb_store/<kb_id>/vectors.npy).
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from functools import lru_cache
import hashlib
from itertools import pairwise
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_STORE_DIR,
    DEFAULT_VECTOR_CONFIG_PATH,
    JsonLoadError,
    error_response,
    extract_chunks_and_figures,
    load_json_object,
    load_vector_config,
    resolve_safe_kb_dir,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("index_vectors")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was",
    "were", "have", "has", "had", "not", "but", "what", "when", "where", "how",
    "can", "will", "should", "would", "could", "our", "your", "their", "about",
    "which", "there", "been", "being", "than", "then", "also", "only", "do",
    "does", "did", "to", "in", "on", "of", "is", "it", "by", "at", "or", "be",
    "as", "an", "if", "so", "my", "me", "we", "us", "you", "who", "why", "any",
}


_TOKEN_RE = re.compile(r"(?:[^\W_]|[-.])+", flags=re.UNICODE)
_HAS_DIGIT_RE = re.compile(r"\d")


def _restore_silent_e(base: str) -> str:
    """Restore a dropped silent 'e' on short CVC stems (e.g. 'storing' -> 'store')."""
    if len(base) >= 3 and base[-1] not in "aeiouy" and (len(base) < 4 or base[-2] in "aeiou"):
        return base + "e"
    return base


@lru_cache(maxsize=4096)
def _stem_word(word: str) -> str:
    """Apply universal deterministic English suffix normalization (Porter-style root extraction)."""
    if len(word) <= 3 or not word.isascii() or _HAS_DIGIT_RE.search(word):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ation") and len(word) > 7:
        return word[:-5] + "e"
    if word.endswith("ments") and len(word) > 7:
        return word[:-5]
    if word.endswith("ment") and len(word) > 6:
        return word[:-4]
    if word.endswith("ing") and len(word) > 5:
        return _restore_silent_e(word[:-3])
    if word.endswith("ed") and len(word) > 4:
        return _restore_silent_e(word[:-2])
    if word.endswith("es") and len(word) > 4 and not word.endswith(("ses", "xes", "zes")):
        return word[:-1]
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize_terms(text: str) -> list[str]:
    """Extract normalized alphanumeric tokens and morphological stems excluding stopwords."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    cleaned: list[str] = []
    for tok in raw_tokens:
        tok = tok.strip(".-")
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) >= 2 or tok.isdigit():
            cleaned.append(tok)
            stemmed = _stem_word(tok)
            if stemmed != tok and len(stemmed) >= 2 and stemmed not in STOPWORDS:
                cleaned.append(stemmed)
    return cleaned


def compute_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Compute a deterministic L2-normalized dense vector via signed feature hashing."""
    if dim <= 0:
        raise ValueError(f"Embedding dimension must be > 0, got {dim}")
    tokens = tokenize_terms(text)
    if not tokens:
        return np.zeros(dim, dtype=np.float32)

    # Deduplicate repeating features before hashing; higher weight for numbers/technical IDs
    feature_weights: dict[str, float] = {}
    for tok, count in Counter(tokens).items():
        w = 2.2 if _HAS_DIGIT_RE.search(tok) else 1.4
        feature_weights[f"u:{tok}"] = w * count

    for (a, b), count in Counter(pairwise(tokens)).items():
        feature_weights[f"b:{a}_{b}"] = 1.8 * count

    # Character 4-grams for morphological/prefix resilience
    joined = " ".join(tokens)
    if len(joined) >= 4:
        for gram, count in Counter(joined[i : i + 4] for i in range(0, len(joined) - 3, 2)).items():
            feature_weights[f"c:{gram}"] = 0.45 * count

    blake2b = hashlib.blake2b
    digests = b"".join(blake2b(feat.encode("utf-8"), digest_size=8).digest() for feat in feature_weights)
    h_vals = np.frombuffer(digests, dtype="<u8")
    weights = np.fromiter(feature_weights.values(), dtype=np.float64, count=len(feature_weights))

    signs = np.where(((h_vals >> np.uint64(32)) & np.uint64(1)) == 0, 1.0, -1.0)
    signed_weights = signs * weights
    u_dim = np.uint64(dim)
    idx1 = (h_vals % u_dim).astype(np.intp)
    idx2 = ((h_vals >> np.uint64(16)) % u_dim).astype(np.intp)
    acc = (
        np.bincount(idx1, weights=signed_weights, minlength=dim)
        - 0.5 * np.bincount(idx2, weights=signed_weights, minlength=dim)
    )

    vec = acc.astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def index_vectors(
    kb_id: str,
    store_dir: Path = DEFAULT_STORE_DIR,
    config_path: Path = DEFAULT_VECTOR_CONFIG_PATH,
) -> tuple[int, dict[str, Any]]:
    """Generate and persist dense vector embeddings for a Knowledge Base."""
    try:
        kb_dir = resolve_safe_kb_dir(store_dir, kb_id)
    except ValueError as exc:
        return error_response(2, "INVALID_KB_ID", str(exc), LOGGER)

    chunks_path = kb_dir / "chunks.json"
    try:
        chunks_payload = load_json_object(
            chunks_path,
            "CHUNKS_NOT_FOUND",
            f"Cannot index vectors; chunks.json missing at {chunks_path}",
            "INVALID_CHUNKS",
            f"Invalid chunks.json at {chunks_path}",
        )
        chunks, _ = extract_chunks_and_figures(chunks_payload, chunks_path)
    except JsonLoadError as exc:
        return error_response(exc.exit_code, exc.error_code, exc.message, LOGGER)

    cfg = load_vector_config(config_path, LOGGER)
    raw_emb_cfg = cfg.get("embedding_config")
    emb_cfg = raw_emb_cfg if isinstance(raw_emb_cfg, dict) else {}
    try:
        raw_dim = emb_cfg.get("embedding_dimension", 384)
        if isinstance(raw_dim, bool):
            raise TypeError("embedding_dimension must be an integer, not a boolean")
        dim = int(raw_dim)
    except (TypeError, ValueError):
        dim = 384
    if dim <= 0:
        return error_response(
            2,
            "INVALID_CONFIG",
            f"Embedding dimension must be > 0, got {dim}",
            LOGGER,
        )

    matrix = np.zeros((len(chunks), dim), dtype=np.float32)
    db_path = kb_dir / "vectors.db"
    npy_path = kb_dir / "vectors.npy"

    tmp_db: Path | None = None
    tmp_npy: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=kb_dir, prefix=".vectors_", suffix=".db.tmp", delete=False) as tf_db:
            tmp_db = Path(tf_db.name)
        with tempfile.NamedTemporaryFile(dir=kb_dir, prefix=".vectors_", suffix=".npy.tmp", delete=False) as tf_npy:
            tmp_npy = Path(tf_npy.name)
        with closing(sqlite3.connect(str(tmp_db))) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE chunk_vectors (
                    row_idx INTEGER PRIMARY KEY,
                    chunk_id TEXT UNIQUE NOT NULL,
                    doc_name TEXT NOT NULL,
                    section TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL
                )
                """
            )
            rows = []
            for idx, chunk in enumerate(chunks):
                composite_text = (
                    f"{chunk.get('doc_name', '')} {chunk.get('chapter', '')} "
                    f"{chunk.get('section', '')} {chunk.get('text', '')}"
                )
                emb = compute_embedding(composite_text, dim=dim)
                matrix[idx] = emb
                rows.append(
                    (
                        idx,
                        chunk["chunk_id"],
                        chunk.get("doc_name", ""),
                        chunk.get("section", ""),
                        int(chunk.get("page_number", 1)),
                        dim,
                        emb.tobytes(),
                    )
                )
            cur.executemany(
                """
                INSERT INTO chunk_vectors (
                    row_idx, chunk_id, doc_name, section, page_number, embedding_dim, vector_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

        with tmp_npy.open("wb") as fh:
            np.save(fh, matrix)
        os.replace(tmp_db, db_path)
        os.replace(tmp_npy, npy_path)
    except Exception:
        if tmp_db is not None:
            tmp_db.unlink(missing_ok=True)
        if tmp_npy is not None:
            tmp_npy.unlink(missing_ok=True)
        raise

    summary = {
        "status": "vectors_indexed",
        "kb_id": kb_id,
        "vector_count": len(chunks),
        "embedding_dimension": dim,
        "sqlite_path": str(db_path),
        "numpy_path": str(npy_path),
    }
    LOGGER.info(
        "Indexed %d vectors (%d-D) for KB '%s' in SQLite and NumPy.",
        len(chunks),
        dim,
        kb_id,
    )
    return 0, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate and persist local dense vector embeddings for a Knowledge Base."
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
    args = parser.parse_args(argv)
    code, summary = index_vectors(kb_id=args.kb_id, store_dir=args.store_dir)
    print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
