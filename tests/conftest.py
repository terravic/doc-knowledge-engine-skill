"""Shared pytest fixtures ensuring environment and global state isolation."""

from __future__ import annotations

import pytest

from scripts import llm_client, serve_dashboard


@pytest.fixture(autouse=True)
def isolate_ambient_env_and_server_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent outbound LLM calls, local Ollama hits, or server state leakage across tests."""
    for env_var in ("LLM_API_KEY", "LLM_API_URL", "LLM_MODEL", "OLLAMA_MODEL"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "")

    with llm_client._ollama_model_cache_lock:
        llm_client._ollama_model_cache.clear()
    with serve_dashboard._STATE_LOCK:
        serve_dashboard._ACTIVE_STATE["active_kb_id"] = None
        serve_dashboard._ACTIVE_STATE["active_kb_name"] = None
    with serve_dashboard._JOBS_LOCK:
        serve_dashboard._JOBS.clear()

    yield

    with llm_client._ollama_model_cache_lock:
        llm_client._ollama_model_cache.clear()
    with serve_dashboard._STATE_LOCK:
        serve_dashboard._ACTIVE_STATE["active_kb_id"] = None
        serve_dashboard._ACTIVE_STATE["active_kb_name"] = None
    with serve_dashboard._JOBS_LOCK:
        serve_dashboard._JOBS.clear()
