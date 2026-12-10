#!/usr/bin/env python3
"""Dense Vector Embedding Generator and Local SQLite/NumPy Vector Store Builder.

Computes deterministic 384-dimensional L2-normalized dense embeddings for all
chunks in .kb_store/<kb_id>/chunks.json and stores them locally in both SQLite
(.kb_store/<kb_id>/vectors.db) and NumPy binary format (.kb_store/<kb_id>/vectors.npy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any
import uuid

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import (
    DEFAULT_STORE_DIR,
    DEFAULT_VECTOR_CONFIG_PATH,
    resolve_project_file,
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


def _stem_word(word: str) -> str:
    """Apply universal deterministic English suffix normalization (Porter-style root extraction)."""
    if len(word) <= 3 or not word.isascii() or any(ch.isdigit() for ch in word):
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
        base = word[:-3]
        if len(base) >= 3 and base[-1] not in "aeiouy" and (len(base) < 4 or base[-2] in "aeiou"):
            return base + "e"
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 3 and base[-1] not in "aeiouy" and (len(base) < 4 or base[-2] in "aeiou"):
            return base + "e"
        return base
    if word.endswith("es") and len(word) > 4 and not word.endswith(("ses", "xes", "zes")):
        return word[:-1]
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize_terms(text: str) -> list[str]:
    """Extract normalized alphanumeric tokens and morphological stems excluding stopwords."""
    raw_tokens = re.findall(r"(?:[^\W_]|[-.])+", text.lower(), flags=re.UNICODE)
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
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_terms(text)
    if not tokens:
        return vec

    features: list[tuple[str, float]] = []
    # Unigrams (higher weight for numbers and technical identifiers)
    for tok in tokens:
        weight = 2.2 if any(ch.isdigit() for ch in tok) else 1.4
        features.append((f"u:{tok}", weight))

    # Bigrams
    for idx in range(len(tokens) - 1):
        features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", 1.8))

    # Character 4-grams for morphological/prefix resilience
    joined = " ".join(tokens)
    for idx in range(0, max(0, len(joined) - 3), 2):
        features.append((f"c:{joined[idx : idx + 4]}", 0.45))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_val = int.from_bytes(digest, "little")
        bucket = h_val % dim
        sign = 1.0 if ((h_val >> 32) & 1) == 0 else -1.0
        bucket2 = (h_val >> 16) % dim
        vec[bucket] += sign * weight
        vec[bucket2] += (-sign) * (weight * 0.5)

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
        err = {
            "status": "error",
            "error_code": "INVALID_KB_ID",
            "message": str(exc),
        }
        LOGGER.error(err["message"])
        return 2, err

    chunks_path = kb_dir / "chunks.json"
    if not chunks_path.exists():
        err = {
            "status": "error",
            "error_code": "CHUNKS_NOT_FOUND",
            "message": f"Cannot index vectors; chunks.json missing at {chunks_path}",
        }
        LOGGER.error(err["message"])
        return 2, err

    dim = 384
    resolved_cfg = resolve_project_file(config_path)
    if resolved_cfg.exists():
        try:
            cfg = json.loads(resolved_cfg.read_text(encoding="utf-8-sig"))
            dim = int(cfg.get("embedding_config", {}).get("embedding_dimension", 384))
        except Exception:
            dim = 384
    if dim <= 0:
        err = {
            "status": "error",
            "error_code": "INVALID_CONFIG",
            "message": f"Embedding dimension must be > 0, got {dim}",
        }
        LOGGER.error(err["message"])
        return 2, err

    data = json.loads(chunks_path.read_text(encoding="utf-8-sig"))
    chunks: list[dict[str, Any]] = data.get("chunks", [])

    matrix = np.zeros((len(chunks), dim), dtype=np.float32)
    db_path = kb_dir / "vectors.db"
    npy_path = kb_dir / "vectors.npy"
    tmp_db = kb_dir / f".vectors_{uuid.uuid4().hex[:8]}.db.tmp"
    tmp_npy = kb_dir / f".vectors_{uuid.uuid4().hex[:8]}.npy.tmp"

    conn = sqlite3.connect(str(tmp_db))
    try:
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
        for idx, chunk in enumerate(chunks):
            composite_text = (
                f"{chunk.get('doc_name', '')} {chunk.get('chapter', '')} "
                f"{chunk.get('section', '')} {chunk.get('text', '')}"
            )
            emb = compute_embedding(composite_text, dim=dim)
            matrix[idx] = emb
            cur.execute(
                """
                INSERT INTO chunk_vectors (
                    row_idx, chunk_id, doc_name, section, page_number, embedding_dim, vector_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idx,
                    chunk["chunk_id"],
                    chunk.get("doc_name", ""),
                    chunk.get("section", ""),
                    int(chunk.get("page_number", 1)),
                    dim,
                    emb.tobytes(),
                ),
            )
        conn.commit()
    except Exception:
        conn.close()
        tmp_db.unlink(missing_ok=True)
        raise
    else:
        conn.close()

    try:
        with tmp_npy.open("wb") as fh:
            np.save(fh, matrix)
        os.replace(tmp_db, db_path)
        os.replace(tmp_npy, npy_path)
    except Exception:
        tmp_db.unlink(missing_ok=True)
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
