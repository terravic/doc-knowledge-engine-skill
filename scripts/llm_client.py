"""Universal Grounded LLM Answer Synthesizer for local-doc-kb.

Provides grounded answer synthesis over retrieved document passages and Knowledge Graph
triples. Automatically connects to an available language model runtime:
1. Remote Chat Completions REST Endpoint (via LLM_API_URL and LLM_API_KEY)
2. Local Ollama Model Server (via OLLAMA_HOST, default http://127.0.0.1:11434)
3. Deterministic Corpus Discourse Synthesizer (offline fallback that reconstructs
   coherent paragraphs and procedural steps directly from retrieved passages without
   repeating source tags on every line)
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

LOGGER = logging.getLogger("llm_client")

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OLLAMA_MODEL_CACHE_TTL_SEC = 30.0
_OLLAMA_MODEL_CACHE_MAX = 8
_ollama_model_cache_lock = threading.Lock()
_ollama_model_cache: dict[str, tuple[float, str]] = {}

MANDATORY_ABSTENTION_MESSAGE = (
    "I cannot answer this question based on the provided document(s)."
)

_WHITESPACE_RE = re.compile(r"\s+")
_TOC_LINE_RE = re.compile(r"(?:\.{3,}|\s\.\s\.\s\.)\s*\d+$")
_REFLOW_STEP_RE = re.compile(r"^(?:[1-9]\d?[\.\)]|Step\s+\d+|\([1-9a-z]\)|[-*])\s+", re.IGNORECASE)
_NUMBERED_STEP_RE = re.compile(r"^(?:[1-9]\d?[\.\)]|Step\s+\d+|\([1-9a-z]\))\s+", re.IGNORECASE)
_QUERY_WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_QUERY_STOPWORDS = frozenset({
    "how", "what", "where", "when", "why", "who", "which", "the", "and",
    "for", "with", "from", "into", "can", "does",
})


def _validate_http_url(url: str) -> urllib.parse.ParseResult:
    """Validate that url uses http or https with a non-empty hostname and valid optional port."""
    if not isinstance(url, str):
        raise ValueError(f"Unsupported or invalid URL (only http/https allowed): {url!r}")
    parsed = urllib.parse.urlparse(url.strip())
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Unsupported or invalid URL port: {url!r}") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or (port is not None and port <= 0):
        raise ValueError(f"Unsupported or invalid URL (only http/https allowed): {url!r}")
    return parsed


def parse_bool(value: Any, default: bool = True) -> bool:
    """Parse boolean config values strictly so strings like 'false' or '0' evaluate False."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off", ""}:
            return False
        raise ValueError(f"Invalid boolean value: {value!r}")
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Invalid boolean value: {value!r}")


def _open_http(req_or_url: urllib.request.Request | str, timeout: float):
    """Open an http/https URL, bypassing ambient proxies for loopback addresses."""
    raw_url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else req_or_url
    parsed = _validate_http_url(raw_url)
    if parsed.hostname in LOOPBACK_HOSTS:
        return _LOOPBACK_OPENER.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)

GROUNDED_SYSTEM_PROMPT = f"""You are a Grounded Document Intelligence Assistant.
Your task is to answer the user's question clearly, concisely, and directly using ONLY the provided document excerpts.

Rules:
1. Ground every fact, parameter, control name, and step strictly in the provided excerpts. Do not extrapolate from outside knowledge.
2. If the excerpts describe a procedure or "how-to" operation, present a clear, numbered step-by-step guide using the exact controls, indicators, and settings stated in the document.
3. Keep your tone helpful, natural, and direct. Mention the primary section and page naturally once (for example: "According to Section 'Entering into Memory' (Page 42), follow these steps:"), and NEVER attach repetitive "[Source: ...]" brackets to every line.
4. Only if the provided excerpts contain no relevant information to answer the user's question, respond with the exact phrase:
{MANDATORY_ABSTENTION_MESSAGE}"""


def _call_remote_chat_api(
    prompt: str,
    api_key: str,
    api_url: str,
    model: str = "default",
    timeout_sec: float = 12.0,
) -> str | None:
    """Call a standard JSON chat completions endpoint."""
    url = api_url.strip().rstrip("/")
    _validate_http_url(url)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 900,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with _open_http(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        LOGGER.warning("Remote chat endpoint call failed: %s", exc)
        return None
    if not isinstance(body, dict):
        return None
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None
    cleaned = str(message.get("content") or "").strip()
    return cleaned or None


def _discover_ollama_model(base: str) -> str | None:
    """Query a local Ollama server's /api/tags endpoint for its first installed model."""
    now = time.monotonic()
    with _ollama_model_cache_lock:
        cached = _ollama_model_cache.get(base)
        if cached is not None and (now - cached[0]) < _OLLAMA_MODEL_CACHE_TTL_SEC:
            return cached[1]
    try:
        with _open_http(f"{base}/api/tags", timeout=1.5) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(tags_data, dict):
        return None
    models = tags_data.get("models")
    if not isinstance(models, list):
        return None
    for entry in models:
        if not isinstance(entry, dict):
            continue
        raw_name = entry.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        if name:
            with _ollama_model_cache_lock:
                if len(_ollama_model_cache) >= _OLLAMA_MODEL_CACHE_MAX:
                    _ollama_model_cache.pop(next(iter(_ollama_model_cache)))
                _ollama_model_cache[base] = (now, name)
            return name
    return None


def _resolve_ollama_host(cfg: dict[str, Any]) -> str:
    """Resolve Ollama host while allowing explicit empty string to disable Ollama."""
    if "ollama_host" in cfg and cfg["ollama_host"] is not None:
        return str(cfg["ollama_host"]).strip()
    env_ollama = os.environ.get("OLLAMA_HOST")
    if env_ollama is None:
        return "http://127.0.0.1:11434"
    return env_ollama.strip()


def _call_local_ollama(
    prompt: str,
    host: str = "http://127.0.0.1:11434",
    model: str | None = None,
    timeout_sec: float = 8.0,
) -> str | None:
    """Call a local Ollama server if running on the machine."""
    base = host.strip().rstrip("/")
    _validate_http_url(base)
    selected_model = (
        (model.strip() if isinstance(model, str) else "")
        or os.environ.get("OLLAMA_MODEL", "").strip()
        or _discover_ollama_model(base)
    )
    if not selected_model:
        return None

    payload = {
        "model": selected_model,
        "system": GROUNDED_SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        f"{base}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _open_http(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        LOGGER.warning("Ollama call failed: %s", exc)
        return None
    cleaned = str(body.get("response") or "").strip() if isinstance(body, dict) else ""
    return cleaned or None


def _reflow_pdf_lines_into_sentences(raw_text: str) -> list[str]:
    """Reflow hard-wrapped PDF lines into coherent sentences and numbered steps."""
    raw_lines = [
        _WHITESPACE_RE.sub(" ", ln).strip()
        for ln in raw_text.splitlines()
        if ln.strip() and not _TOC_LINE_RE.search(ln.strip())
    ]
    if not raw_lines:
        return []

    merged: list[str] = []
    for ln in raw_lines:
        is_step = bool(_REFLOW_STEP_RE.match(ln))
        is_short_heading = (
            len(ln) < 55
            and ln[0].isupper()
            and not ln.endswith((".", ":", ";", ","))
            and len(ln.split()) <= 7
        )
        if not merged or is_step or is_short_heading:
            merged.append(ln)
            continue
        prev = merged[-1]
        if not prev.endswith((".", "!", "?", ":")) and len(prev) < 220:
            merged[-1] = f"{prev} {ln}"
        else:
            merged.append(ln)
    return merged


def synthesize_grounded_discourse_answer(
    query: str,
    citations: list[dict[str, Any]],
) -> str:
    """Universal discourse-level grounded answer synthesizer.

    Reflows broken PDF lines into complete sentences, prioritizes sentences and
    procedural sequences that directly address the query terms, and formats a
    readable response without repetitive source tags.
    """
    if not citations:
        return MANDATORY_ABSTENTION_MESSAGE

    primary = citations[0]
    p_doc = primary.get("doc_name", "document")
    p_sec = primary.get("section", "Document Section")
    p_page = primary.get("page_number", 1)

    q_words = {
        w.lower()
        for w in _QUERY_WORD_RE.findall(query)
        if w.lower() not in _QUERY_STOPWORDS
    }

    collected_units: list[str] = []
    seen_norm: set[str] = set()

    for cit in citations[:3]:
        sec_norm = _NON_ALNUM_RE.sub(" ", str(cit.get("section", "")).lower()).strip()
        for u in _reflow_pdf_lines_into_sentences(cit.get("text", "")):
            norm = _NON_ALNUM_RE.sub(" ", u.lower()).strip()
            if len(norm) < 6 or norm in seen_norm or norm == sec_norm:
                continue
            seen_norm.add(norm)
            collected_units.append(u)

    if not collected_units:
        raw_fallback = _WHITESPACE_RE.sub(" ", primary.get("text", "")).strip()
        return f"According to {p_doc} (Page {p_page}, {p_sec}):\n\n{raw_fallback}"

    numbered_steps = [u for u in collected_units if _NUMBERED_STEP_RE.match(u)]
    if len(numbered_steps) >= 2:
        lead_in = next(
            (u for u in collected_units if not _NUMBERED_STEP_RE.match(u) and len(u) >= 20),
            "",
        )
        body_lines = ([lead_in] if lead_in else []) + numbered_steps[:8]
        return f"According to {p_doc} (Page {p_page}, Section: {p_sec}):\n\n" + "\n".join(body_lines)

    scored_units: list[tuple[float, int, str]] = []
    for idx, u in enumerate(collected_units):
        u_lower = u.lower()
        overlap = sum(1 for qw in q_words if qw in u_lower or qw[:4] in u_lower)
        score = overlap * 2.5 + (1.5 if idx < 4 else 0.0) + (0.8 if ":" in u or ";" in u else 0.0)
        scored_units.append((score, idx, u))

    scored_units.sort(key=lambda item: (-item[0], item[1]))
    selected = sorted(scored_units[:6], key=lambda item: item[1])

    formatted_lines = [f"- {u}" if not u.startswith("-") else u for _, _, u in selected]
    return f"According to {p_doc} (Page {p_page}, Section: {p_sec}):\n\n" + "\n".join(formatted_lines)


def generate_grounded_llm_answer(
    query: str,
    citations: list[dict[str, Any]],
    kg_facts: list[dict[str, str]] | None = None,
    llm_config: dict[str, Any] | None = None,
) -> str:
    """Generate a natural, grounded answer to the user's query using an LLM or discourse synthesizer."""
    if not citations:
        return MANDATORY_ABSTENTION_MESSAGE

    cfg = llm_config or {}
    context_blocks: list[str] = []
    for idx, cit in enumerate(citations[:4], start=1):
        context_blocks.append(
            f"--- EXCERPT {idx} (Document: {cit.get('doc_name')}, Section: {cit.get('section')}, Page: {cit.get('page_number')}) ---\n"
            f"{cit.get('text', '').strip()}"
        )
    if kg_facts:
        rel_lines = [f"* {f['source']} [{f['relation']}] -> {f['target']}" for f in kg_facts[:6]]
        context_blocks.append("--- EXTRACTED DOCUMENT RELATIONSHIPS ---\n" + "\n".join(rel_lines))

    full_prompt = (
        f"USER QUESTION:\n{query}\n\n"
        f"RETRIEVED DOCUMENT EXCERPTS:\n" + "\n\n".join(context_blocks) + "\n\n"
        f"Provide a clear, helpful, and well-structured answer grounded strictly in the excerpts above:"
    )

    # 1. Try Remote Chat Completions API if key & URL are provided
    api_key = str(cfg.get("api_key") or os.environ.get("LLM_API_KEY") or "").strip()
    api_url = str(cfg.get("api_url") or os.environ.get("LLM_API_URL") or "").strip()
    if api_key and api_url:
        ans = _call_remote_chat_api(
            full_prompt,
            api_key=api_key,
            api_url=api_url,
            model=str(cfg.get("model") or os.environ.get("LLM_MODEL") or "default"),
        )
        if ans:
            return ans

    # 2. Try Local Ollama Server if enabled and configured
    ollama_host = _resolve_ollama_host(cfg)
    use_ollama = parse_bool(cfg.get("use_ollama"), default=True)
    if use_ollama and ollama_host:
        ans = _call_local_ollama(full_prompt, host=ollama_host, model=cfg.get("ollama_model"))
        if ans:
            return ans

    # 3. Universal Discourse Grounded Answer Synthesis
    return synthesize_grounded_discourse_answer(query, citations)
