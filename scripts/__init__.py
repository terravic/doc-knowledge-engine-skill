"""Localized Document Knowledge Base and Visual Q&A Skill (local-doc-kb)."""

from pathlib import Path
import os
import re
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_DIR = Path(os.environ.get("LOCAL_DOC_KB_STORE", "").strip() or ".kb_store")
DEFAULT_MANIFEST_PATH = Path(
    os.environ.get("LOCAL_DOC_KB_MANIFEST", "").strip() or "assets/storage_manifest.json"
)
DEFAULT_VECTOR_CONFIG_PATH = PROJECT_ROOT / "references/vector_index_config.json"
DEFAULT_KG_SCHEMA_PATH = PROJECT_ROOT / "references/kg_schema.json"
DEFAULT_DASHBOARD_TEMPLATE_PATH = PROJECT_ROOT / "assets/dashboard_template.html"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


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


def to_relative_path(path: Path | str) -> str:
    """Convert a path to a POSIX path relative to the project root."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        if ".kb_store" in p.parts:
            idx = p.parts.index(".kb_store")
            return Path(*p.parts[idx:]).as_posix()
        return p.name
