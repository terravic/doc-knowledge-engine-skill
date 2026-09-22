"""Smoke and Structural Verification Tests for the local-doc-kb Skill.

Verifies directory layout, script CLI --help execution, sample data presence,
and relative path and character encoding integrity across project files.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_project_structure_exists() -> None:
    """Verify all required files and directories exist relative to the project root."""
    required_paths = [
        PROJECT_ROOT / "SKILL.md",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "LICENSE",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "documents" / "prd.md",
        PROJECT_ROOT / "references" / "kg_schema.json",
        PROJECT_ROOT / "references" / "vector_index_config.json",
        PROJECT_ROOT / "references" / "query_rubric.md",
        PROJECT_ROOT / "assets" / "dashboard_template.html",
        PROJECT_ROOT / "assets" / "skill_workflow_overview.png",
        PROJECT_ROOT / "assets" / "storage_manifest.json",
        PROJECT_ROOT / "scripts" / "ingest_documents.py",
        PROJECT_ROOT / "scripts" / "build_knowledge_graph.py",
        PROJECT_ROOT / "scripts" / "index_vectors.py",
        PROJECT_ROOT / "scripts" / "query_engine.py",
        PROJECT_ROOT / "scripts" / "render_dashboard.py",
        PROJECT_ROOT / "scripts" / "serve_dashboard.py",
        PROJECT_ROOT / "scripts" / "generate_sample_docs.py",
    ]
    for p in required_paths:
        assert p.exists(), f"Missing required file or directory: {p.relative_to(PROJECT_ROOT)}"


def test_cli_scripts_help_exit_zero() -> None:
    """Verify all Python CLI scripts respond cleanly to --help with exit code 0."""
    scripts = [
        "scripts/generate_sample_docs.py",
        "scripts/ingest_documents.py",
        "scripts/build_knowledge_graph.py",
        "scripts/index_vectors.py",
        "scripts/query_engine.py",
        "scripts/render_dashboard.py",
        "scripts/serve_dashboard.py",
    ]
    for rel_script in scripts:
        proc = subprocess.run(
            [sys.executable, rel_script, "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{rel_script} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_character_encoding_and_relative_paths() -> None:
    """Verify UTF-8 text encoding, standard character ranges, and relative path formatting."""
    symbol_range = re.compile(
        "["
        "\U0001F300-\U0001F5FF"
        "\U0001F600-\U0001F64F"
        "\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\u2600-\u26FF"
        "\u2700-\u27BF"
        "]+",
        flags=re.UNICODE,
    )

    text_extensions = {".md", ".py", ".json", ".html", ".txt"}
    for file_path in PROJECT_ROOT.rglob("*"):
        if not file_path.is_file():
            continue
        if "__pycache__" in file_path.parts or ".pytest_cache" in file_path.parts:
            continue
        if file_path.suffix.lower() not in text_extensions:
            continue

        rel = file_path.relative_to(PROJECT_ROOT)
        content = file_path.read_text(encoding="utf-8")
        sym_match = symbol_range.search(content)
        assert sym_match is None, f"Unexpected symbol character in {rel}: {repr(sym_match.group(0))}"
        home_prefix = "/" + "home" + "/"
        usr_prefix = "/" + "usr" + "/" + "local"
        assert home_prefix not in content, f"Non-relative path found in {rel}"
        assert usr_prefix not in content, f"Non-relative path found in {rel}"
