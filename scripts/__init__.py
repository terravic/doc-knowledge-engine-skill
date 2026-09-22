"""Localized Document Knowledge Base and Visual Q&A Skill (local-doc-kb)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_DIR = Path(os.environ.get("LOCAL_DOC_KB_STORE", ".kb_store"))
DEFAULT_MANIFEST_PATH = Path(
    os.environ.get("LOCAL_DOC_KB_MANIFEST", "assets/storage_manifest.json")
)
DEFAULT_VECTOR_CONFIG_PATH = Path("references/vector_index_config.json")
DEFAULT_KG_SCHEMA_PATH = Path("references/kg_schema.json")
DEFAULT_DASHBOARD_TEMPLATE_PATH = Path("assets/dashboard_template.html")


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
