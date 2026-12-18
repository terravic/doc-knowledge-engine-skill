"""Localized Document Knowledge Base and Visual Q&A Skill (local-doc-kb)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_DIR = Path(os.environ.get("LOCAL_DOC_KB_STORE", "").strip() or ".kb_store")
DEFAULT_MANIFEST_PATH = Path(
    os.environ.get("LOCAL_DOC_KB_MANIFEST", "").strip() or "assets/storage_manifest.json"
)
DEFAULT_VECTOR_CONFIG_PATH = PROJECT_ROOT / "references/vector_index_config.json"
DEFAULT_KG_SCHEMA_PATH = PROJECT_ROOT / "references/kg_schema.json"
DEFAULT_DASHBOARD_TEMPLATE_PATH = PROJECT_ROOT / "assets/dashboard_template.html"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SLUG_SEP_RE = re.compile(r"[^a-zA-Z0-9]+")


class JsonLoadError(Exception):
    """Structured error raised when a required JSON object file is missing or invalid."""

    def __init__(self, error_code: str, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.exit_code = exit_code


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify_kb_id(name: str) -> str:
    """Convert a human-readable Knowledge Base name into a filesystem-safe ID (<= 128 chars)."""
    cleaned = _SLUG_SEP_RE.sub("_", name.strip().lower()).strip("_")
    if not cleaned:
        return "default_kb"
    if len(cleaned) <= 128:
        return cleaned
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:8]
    prefix = cleaned[:119].rstrip("_")
    return f"{prefix}_{digest}" if prefix else f"kb_{digest}"


def is_safe_id(value: str) -> bool:
    """Return True if value is a safe single-segment filesystem identifier."""
    return isinstance(value, str) and bool(_SAFE_ID_RE.fullmatch(value))


def resolve_safe_kb_dir(store_dir: Path, kb_id: str) -> Path:
    """Validate kb_id and return a resolved KB directory strictly contained within store_dir."""
    if not is_safe_id(kb_id):
        raise ValueError(f"Invalid kb_id '{kb_id}': must match [A-Za-z0-9_-]{{1,128}}.")
    base = store_dir.resolve()
    target = (base / kb_id).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError(f"KB directory escapes store_dir for kb_id '{kb_id}'.")
    return target


def resolve_project_file(path: Path) -> Path:
    """Resolve a config/asset path, falling back to PROJECT_ROOT when CWD differs."""
    if path.exists():
        return path
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return candidate
    return path


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically via a sibling temporary file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: Any, indent: int = 2) -> None:
    """Serialize payload as UTF-8 JSON and write atomically."""
    atomic_write_text(path, json.dumps(payload, indent=indent), encoding="utf-8")


def to_relative_path(path: Path | str) -> str:
    """Convert a path to a POSIX path relative to the project root."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        if ".kb_store" in p.parts:
            idx = p.parts.index(".kb_store")
            return Path(*p.parts[idx:]).as_posix()
        return p.name


def error_response(
    exit_code: int,
    error_code: str,
    message: str,
    logger: logging.Logger | None = None,
    **extra: Any,
) -> tuple[int, dict[str, Any]]:
    """Build a standard error payload, log it when a logger is provided, and pair with exit_code."""
    payload: dict[str, Any] = {
        "status": "error",
        "error_code": error_code,
        "message": message,
        **extra,
    }
    if logger is not None:
        logger.error(message)
    return exit_code, payload


def read_json_or_empty(
    path: Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Read a JSON object file if present; return empty dict on missing or unreadable file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except Exception as exc:
        if logger is not None:
            logger.warning("Could not read %s (%s); using defaults.", path.name, exc)
        return {}
    return data if isinstance(data, dict) else {}


def load_json_object(
    path: Path,
    not_found_code: str,
    not_found_msg: str,
    invalid_code: str,
    invalid_prefix: str,
) -> dict[str, Any]:
    """Read and parse a required JSON object file, raising JsonLoadError on failure."""
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise JsonLoadError(not_found_code, not_found_msg) from exc
    except Exception as exc:
        raise JsonLoadError(invalid_code, f"{invalid_prefix}: {exc}") from exc
    try:
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object.")
    except Exception as exc:
        raise JsonLoadError(invalid_code, f"{invalid_prefix}: {exc}") from exc
    return parsed


def extract_chunks_and_figures(
    chunks_payload: dict[str, Any],
    source_path: Path,
    invalid_code: str = "INVALID_CHUNKS",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate and extract 'chunks' and optional 'figures' lists from a loaded chunks.json dict."""
    raw_chunks = chunks_payload.get("chunks", [])
    if not isinstance(raw_chunks, list) or not all(
        isinstance(c, dict)
        and isinstance(c.get("chunk_id"), str)
        and c["chunk_id"].strip()
        and isinstance(c.get("doc_name"), str)
        and c["doc_name"].strip()
        for c in raw_chunks
    ):
        raise JsonLoadError(
            invalid_code,
            f"Invalid chunks.json at {source_path}: 'chunks' must be a list of objects with non-empty 'chunk_id' and 'doc_name'.",
        )
    raw_figures = chunks_payload.get("figures", [])
    if raw_figures is None:
        raw_figures = []
    if not isinstance(raw_figures, list) or not all(isinstance(f, dict) for f in raw_figures):
        raise JsonLoadError(
            invalid_code,
            f"Invalid chunks.json at {source_path}: 'figures' must be a list of objects.",
        )
    return raw_chunks, raw_figures


def load_vector_config(
    config_path: Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Load vector_index_config.json if present; return empty dict on missing or unreadable file."""
    return read_json_or_empty(resolve_project_file(config_path), logger=logger)


def load_manifest(
    manifest_path: Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Load storage_manifest.json or return an initialized default structure."""
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and isinstance(data.get("knowledge_bases"), dict):
            return data
        if logger is not None:
            logger.warning("Manifest %s missing valid 'knowledge_bases' object; reinitializing.", manifest_path)
    except FileNotFoundError:
        pass
    except (json.JSONDecodeError, OSError) as exc:
        if logger is not None:
            logger.warning("Failed to parse manifest %s (%s); reinitializing.", manifest_path, exc)
    return {
        "schema_version": "1.0.0",
        "updated_at": utc_now_iso(),
        "default_kb_id": None,
        "knowledge_bases": {},
    }


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Persist storage_manifest.json atomically."""
    manifest["updated_at"] = utc_now_iso()
    atomic_write_json(manifest_path, manifest)
