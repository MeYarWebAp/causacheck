from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import random
import re
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests


# ---------------------------------------------------------------------------
# Core Output & Report Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class VariableExtractionReport:
    question: str
    claim: dict[str, Any]
    influencing_variable: str
    depending_variable: str
    region: str
    horizon: str
    search_terms: list[str]
    llm_used: bool


@dataclass
class LiteraturePaperRecord:
    title: str
    authors: str
    year: int | None
    venue: str
    citations: int
    url: str
    has_empirical_data: bool
    data_signals: list[str]
    detected_sources: list[str]
    abstract_excerpt: str
    finding_summary: str


@dataclass
class LiteratureReviewReport:
    question: str
    influencing_variable: str
    depending_variable: str
    region: str
    papers: list[LiteraturePaperRecord]
    empirical_papers: list[LiteraturePaperRecord]
    prior_data_sources: list[str]
    synthesis_text: str
    llm_used: bool
    source_note: str


@dataclass
class DomainExpansionReport:
    question: str
    claim: dict[str, Any]
    influencing_variable: str
    depending_variable: str
    domain_variables: list[dict[str, Any]]
    domain_dag_edges: list[tuple[str, str, str]]
    domain_dag_dot: str
    llm_used: bool


@dataclass
class ProxyAvailabilityReport:
    question: str
    claim: dict[str, Any]
    domain_expansion: DomainExpansionReport
    stage1_catalog_df: pd.DataFrame
    stage2_catalog_df: pd.DataFrame
    proxy_mapping_df: pd.DataFrame
    provenance_df: pd.DataFrame
    timeseries_df: pd.DataFrame
    available_node_specs: list[dict[str, Any]]
    all_node_specs: list[dict[str, Any]]
    available_dag_edges: list[tuple[str, str, str]]
    available_dag_dot: str
    scope_summary: dict[str, Any]
    data_source_note: str
    announcement_text: str
    llm_used: bool


@dataclass
class GNNTrainingReport:
    avail_report: ProxyAvailabilityReport
    sub_ts: pd.DataFrame
    diagnostics_df: pd.DataFrame
    edges: list[tuple[str, str, str]]
    dot_graph: str
    node_ids: list[str]
    epochs: int
    mc_samples: int
    metrics: dict[str, Any]
    epoch_history_df: pd.DataFrame
    learned_edge_weights_df: pd.DataFrame
    uncertainty_df: pd.DataFrame
    model_state: dict[str, Any]
    run_count: int = 1


@dataclass
class WorkflowResult:
    claim: dict[str, Any] = field(default_factory=dict)
    catalog_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    indicators: pd.DataFrame = field(default_factory=pd.DataFrame)
    timeseries: pd.DataFrame = field(default_factory=pd.DataFrame)
    provenance_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    epoch_history_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    learned_edge_weights_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    uncertainty_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    dot_graph: str = ""
    step_graph_dot: str = ""
    graph_edges: list[tuple[str, str, str]] = field(default_factory=list)
    node_names: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    shap_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    edge_xai_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    marginal_effects_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    scope_summary: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    summary_llm_used: bool = False
    data_source_note: str = ""
    llm_used: bool = False


# ---------------------------------------------------------------------------
# Secrets, LLM Client (Groq + Ollama + Gemini), Caches & Error Surfacing
# ---------------------------------------------------------------------------
_LAST_LLM_ERROR: str | None = None
_ACTIVE_PROVIDER_OVERRIDE: str | None = None
_ACTIVE_OLLAMA_MODEL_OVERRIDE: str | None = None
_ACTIVE_GROQ_MODEL_OVERRIDE: str | None = None
_CLAIM_CACHE: dict[str, tuple[dict[str, Any], bool]] = {}
_LITERATURE_CACHE: dict[tuple[str, str, str, str], LiteratureReviewReport] = {}
_DOMAIN_CACHE: dict[tuple[str, str, str, str, str], DomainExpansionReport] = {}
_WB_INDICATOR_CACHE: dict[str, list[dict[str, Any]]] = {}
_WB_SERIES_CACHE: dict[tuple[str, str], pd.Series] = {}
_FRED_SERIES_CACHE: dict[tuple[str, str], pd.Series] = {}
_WB_CATALOG_CACHE: list[dict[str, Any]] | None = None


def get_last_llm_error() -> str | None:
    return _LAST_LLM_ERROR


def clear_llm_caches() -> None:
    _CLAIM_CACHE.clear()
    _LITERATURE_CACHE.clear()
    _DOMAIN_CACHE.clear()


def set_runtime_llm_config(
    provider: str | None = None,
    ollama_model: str | None = None,
    groq_model: str | None = None,
) -> None:
    global _ACTIVE_PROVIDER_OVERRIDE, _ACTIVE_OLLAMA_MODEL_OVERRIDE, _ACTIVE_GROQ_MODEL_OVERRIDE
    if provider is not None:
        p = provider.strip().lower()
        _ACTIVE_PROVIDER_OVERRIDE = None if p in ("", "default") else p
    if ollama_model is not None:
        m = ollama_model.strip()
        _ACTIVE_OLLAMA_MODEL_OVERRIDE = m or None
    if groq_model is not None:
        gm = groq_model.strip()
        _ACTIVE_GROQ_MODEL_OVERRIDE = gm or None


def _get_secret_or_env(name: str) -> str | None:
    try:
        import streamlit as st

        if name in st.secrets and str(st.secrets[name]).strip():
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    env_val = os.getenv(name, "").strip()
    return env_val or None


def _get_llm_provider_mode() -> str:
    if _ACTIVE_PROVIDER_OVERRIDE:
        return _ACTIVE_PROVIDER_OVERRIDE
    raw = (_get_secret_or_env("LLM_PROVIDER") or "groq").strip().lower()
    return raw or "groq"


def _get_groq_api_key() -> str | None:
    return _get_secret_or_env("GROQ_API_KEY")


def _get_groq_model(default: str = "openai/gpt-oss-20b") -> str:
    if _ACTIVE_GROQ_MODEL_OVERRIDE:
        return _ACTIVE_GROQ_MODEL_OVERRIDE
    return _get_secret_or_env("GROQ_MODEL") or default


def _get_ollama_base_url() -> str:
    url = (_get_secret_or_env("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
    return url.rstrip("/")


def _get_ollama_model(default: str = "llama3.2") -> str:
    if _ACTIVE_OLLAMA_MODEL_OVERRIDE:
        return _ACTIVE_OLLAMA_MODEL_OVERRIDE
    return _get_secret_or_env("OLLAMA_MODEL") or default


def _get_ollama_timeout() -> float:
    raw = _get_secret_or_env("OLLAMA_TIMEOUT")
    if raw:
        try:
            return max(5.0, float(raw))
        except ValueError:
            pass
    return 45.0


def _get_gemini_api_key() -> str | None:
    return _get_secret_or_env("GEMINI_API_KEY") or _get_secret_or_env("GOOGLE_API_KEY")


def _get_gemini_model(default: str = "gemini-4-hydrogen") -> str:
    return _get_secret_or_env("GEMINI_MODEL") or default


def _get_gemini_fallback_model() -> str | None:
    fb = _get_secret_or_env("GEMINI_FALLBACK_MODEL")
    primary = _get_gemini_model()
    if fb and fb != primary:
        return fb
    return None


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()


def _is_transient_unavailable(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "503" in msg
        or "UNAVAILABLE" in msg
        or "high demand" in msg.lower()
        or "temporarily unavailable" in msg.lower()
    )


def _call_with_retry(
    fn: Callable[[], tuple[Any, str | None]],
    max_retries: int = 1,
    base_delay: float = 0.4,
) -> tuple[Any, str | None, bool]:
    last_err: str | None = None
    for attempt in range(max_retries + 1):
        try:
            res, err = fn()
            if res is not None:
                return res, None, False
            last_err = err
            return None, last_err, False
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if _is_transient_unavailable(exc) and attempt < max_retries:
                sleep_for = base_delay * (2 ** attempt) + random.uniform(0.05, 0.25)
                time.sleep(sleep_for)
                continue
            should_try_fallback = _is_quota_error(exc) or _is_transient_unavailable(exc)
            return None, last_err, should_try_fallback
    return None, last_err, False


def _parse_json_payload(raw: str, source_label: str) -> tuple[dict[str, Any] | None, str | None]:
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL
    ).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None, f"Invalid JSON from '{source_label}': {exc}"
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc2:
            return None, f"Invalid JSON block from '{source_label}': {exc2}"
    if not isinstance(parsed, dict):
        return None, f"Parsed JSON from '{source_label}' was not a dict."
    return parsed, None


def _invoke_groq_chat(
    prompt: str,
    model_name: str,
    api_key: str,
    json_mode: bool,
    max_tokens: int,
    force_json_schema: bool = True,
) -> tuple[str | None, str | None]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    if json_mode and force_json_schema:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=30.0,
    )
    if not resp.ok:
        detail = resp.text.strip()[:300]
        return None, f"Groq HTTP {resp.status_code} ({model_name}): {detail}"
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return None, f"Empty choices from Groq model '{model_name}'."
    content = (((choices[0] or {}).get("message") or {}).get("content") or "").strip()
    if not content:
        return None, f"Empty response from Groq model '{model_name}'."
    return content, None


def _call_groq_json(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 1536,
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = _get_groq_api_key()
    if not api_key:
        return None, "No GROQ_API_KEY found in Streamlit secrets or environment."
    model_name = (model or "").strip() or _get_groq_model()
    tokens = max(512, int(max_output_tokens))
    try:
        raw, err = _invoke_groq_chat(
            prompt, model_name, api_key, json_mode=True, max_tokens=tokens, force_json_schema=True
        )
        if err and "json_validate_failed" in err:
            raw, err = _invoke_groq_chat(
                prompt, model_name, api_key, json_mode=True, max_tokens=tokens, force_json_schema=False
            )
        if err or not raw:
            return None, err or f"Groq JSON failed for '{model_name}'."
        return _parse_json_payload(raw, f"groq:{model_name}")
    except Exception as exc:
        return None, f"Groq connection/error ({model_name}): {type(exc).__name__}: {exc}"


def _call_groq_text(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 1200,
) -> tuple[str | None, str | None]:
    api_key = _get_groq_api_key()
    if not api_key:
        return None, "No GROQ_API_KEY found in Streamlit secrets or environment."
    model_name = (model or "").strip() or _get_groq_model()
    try:
        return _invoke_groq_chat(
            prompt, model_name, api_key, json_mode=False, max_tokens=max(256, int(max_output_tokens))
        )
    except Exception as exc:
        return None, f"Groq connection/error ({model_name}): {type(exc).__name__}: {exc}"


def _invoke_ollama_chat(
    prompt: str,
    model_name: str,
    json_mode: bool,
    max_tokens: int,
) -> tuple[str | None, str | None]:
    base_url = _get_ollama_base_url()
    timeout = _get_ollama_timeout()
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.2},
    }
    if json_mode:
        payload["format"] = "json"

    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
    if not resp.ok:
        detail = resp.text.strip()[:300]
        return None, f"Ollama HTTP {resp.status_code} ({model_name}): {detail}"
    data = resp.json()
    content = ((data.get("message") or {}).get("content") or "").strip()
    if not content:
        return None, f"Empty response from Ollama model '{model_name}'."
    return content, None


def _call_ollama_json(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 1536,
) -> tuple[dict[str, Any] | None, str | None]:
    model_name = (model or "").strip() or _get_ollama_model()
    try:
        raw, err = _invoke_ollama_chat(prompt, model_name, json_mode=True, max_tokens=max_output_tokens)
        if err or not raw:
            return None, err or f"Ollama JSON failed for '{model_name}'."
        return _parse_json_payload(raw, f"ollama:{model_name}")
    except Exception as exc:
        return None, f"Ollama connection/error ({model_name}): {type(exc).__name__}: {exc}"


def _call_ollama_text(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 1200,
) -> tuple[str | None, str | None]:
    model_name = (model or "").strip() or _get_ollama_model()
    try:
        return _invoke_ollama_chat(prompt, model_name, json_mode=False, max_tokens=max_output_tokens)
    except Exception as exc:
        return None, f"Ollama connection/error ({model_name}): {type(exc).__name__}: {exc}"


def _invoke_gemini_json_once(
    prompt: str,
    model_name: str,
    api_key: str,
    max_output_tokens: int,
) -> tuple[dict[str, Any] | None, str | None]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=max_output_tokens,
        ),
    )
    raw = (getattr(response, "text", None) or "").strip()
    if not raw:
        return None, f"Empty response text from model '{model_name}'."
    return _parse_json_payload(raw, model_name)


def _call_gemini_json(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 4096,
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = _get_gemini_api_key()
    if not api_key:
        return None, "No GEMINI_API_KEY or GOOGLE_API_KEY found in Streamlit secrets or environment."

    primary_model = (model or "").strip() or _get_gemini_model()
    parsed, err, should_try_fallback = _call_with_retry(
        lambda: _invoke_gemini_json_once(prompt, primary_model, api_key, max_output_tokens),
        max_retries=1,
        base_delay=0.4,
    )
    if parsed is not None:
        return parsed, None

    fallback_model = _get_gemini_fallback_model()
    if should_try_fallback and fallback_model:
        fb_parsed, fb_err, _ = _call_with_retry(
            lambda: _invoke_gemini_json_once(prompt, fallback_model, api_key, max_output_tokens),
            max_retries=1,
            base_delay=0.3,
        )
        if fb_parsed is not None:
            return fb_parsed, None
        return None, (
            f"Primary ({primary_model}) failed [{err}]; fallback ({fallback_model}) failed [{fb_err}]"
        )

    return None, err


def _invoke_gemini_text_once(
    prompt: str,
    model_name: str,
    api_key: str,
    max_output_tokens: int,
) -> tuple[str | None, str | None]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(max_output_tokens=max_output_tokens),
    )
    txt = (getattr(response, "text", None) or "").strip()
    if not txt:
        return None, f"Empty text response from model '{model_name}'."
    return txt, None


def _call_gemini_text(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 1200,
) -> tuple[str | None, str | None]:
    api_key = _get_gemini_api_key()
    if not api_key:
        return None, "No GEMINI_API_KEY or GOOGLE_API_KEY found in Streamlit secrets or environment."

    primary_model = (model or "").strip() or _get_gemini_model()
    txt, err, should_try_fallback = _call_with_retry(
        lambda: _invoke_gemini_text_once(prompt, primary_model, api_key, max_output_tokens),
        max_retries=1,
        base_delay=0.4,
    )
    if txt is not None:
        return txt, None

    fallback_model = _get_gemini_fallback_model()
    if should_try_fallback and fallback_model:
        fb_txt, fb_err, _ = _call_with_retry(
            lambda: _invoke_gemini_text_once(prompt, fallback_model, api_key, max_output_tokens),
            max_retries=1,
            base_delay=0.3,
        )
        if fb_txt is not None:
            return fb_txt, None
        return None, (
            f"Primary ({primary_model}) failed [{err}]; fallback ({fallback_model}) failed [{fb_err}]"
        )

    return None, err


def _call_llm_json(
    prompt: str,
    max_output_tokens: int = 2048,
) -> tuple[dict[str, Any] | None, bool]:
    global _LAST_LLM_ERROR
    _LAST_LLM_ERROR = None
    mode = _get_llm_provider_mode()

    if mode in ("none", "fallback", "heuristic", "offline"):
        _LAST_LLM_ERROR = "LLM disabled by provider selection; using local heuristic fallback."
        return None, False

    errors: list[str] = []

    if mode == "groq":
        parsed, err = _call_groq_json(prompt, max_output_tokens=max_output_tokens)
        if parsed is not None:
            return parsed, True
        _LAST_LLM_ERROR = err or "Groq JSON call failed."
        return None, False

    if mode in ("ollama", "auto"):
        parsed, err = _call_ollama_json(prompt, max_output_tokens=max_output_tokens)
        if parsed is not None:
            return parsed, True
        if err:
            errors.append(err)
        if mode == "ollama":
            _LAST_LLM_ERROR = " | ".join(errors)
            return None, False

    if mode in ("groq", "auto") and _get_groq_api_key():
        parsed, err = _call_groq_json(prompt, max_output_tokens=max_output_tokens)
        if parsed is not None:
            return parsed, True
        if err:
            errors.append(err)

    if mode in ("gemini", "auto"):
        parsed, err = _call_gemini_json(prompt, max_output_tokens=max_output_tokens)
        if parsed is not None:
            return parsed, True
        if err:
            errors.append(err)

    _LAST_LLM_ERROR = " | ".join(errors) if errors else "No LLM provider succeeded."
    return None, False


def _call_llm_text(
    prompt: str,
    max_output_tokens: int = 1200,
) -> tuple[str | None, bool]:
    global _LAST_LLM_ERROR
    _LAST_LLM_ERROR = None
    mode = _get_llm_provider_mode()

    if mode in ("none", "fallback", "heuristic", "offline"):
        _LAST_LLM_ERROR = "LLM disabled by provider selection; using local template summary."
        return None, False

    errors: list[str] = []

    if mode == "groq":
        txt, err = _call_groq_text(prompt, max_output_tokens=max_output_tokens)
        if txt is not None:
            return txt, True
        _LAST_LLM_ERROR = err or "Groq text call failed."
        return None, False

    if mode in ("ollama", "auto"):
        txt, err = _call_ollama_text(prompt, max_output_tokens=max_output_tokens)
        if txt is not None:
            return txt, True
        if err:
            errors.append(err)
        if mode == "ollama":
            _LAST_LLM_ERROR = " | ".join(errors)
            return None, False

    if mode in ("groq", "auto") and _get_groq_api_key():
        txt, err = _call_groq_text(prompt, max_output_tokens=max_output_tokens)
        if txt is not None:
            return txt, True
        if err:
            errors.append(err)

    if mode in ("gemini", "auto"):
        txt, err = _call_gemini_text(prompt, max_output_tokens=max_output_tokens)
        if txt is not None:
            return txt, True
        if err:
            errors.append(err)

    _LAST_LLM_ERROR = " | ".join(errors) if errors else "No LLM provider succeeded."
    return None, False


# ---------------------------------------------------------------------------
# Text & Graph Helpers
# ---------------------------------------------------------------------------
def _extract_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "what", "when",
        "where", "which", "does", "into", "about", "how", "are", "is", "of",
        "to", "in", "on", "by", "an", "a", "lead", "leads", "leading",
    }
    seen: list[str] = []
    for tok in tokens:
        if len(tok) > 2 and tok not in stop and tok not in seen:
            seen.append(tok)
    return seen


def _slug_node(label: str, fallback: str, used_ids: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", label.strip())
    base = re.sub(r"_+", "_", base).strip("_")
    if not base or base[0].isdigit():
        base = f"{fallback}_{base}" if base else fallback
    candidate = base
    counter = 2
    while candidate in used_ids:
        candidate = f"{base}_{counter}"
        counter += 1
    used_ids.add(candidate)
    return candidate


_BANNED_STANDALONE_LABELS = {
    "more", "most", "less", "fewer", "fewest", "higher", "highest",
    "lower", "lowest", "increase", "increases", "decrease", "decreases",
    "grow", "grows", "drop", "drops", "family", "members", "income", "incomes",
    "intermediate channel", "macro & structural context", "macroeconomic context",
}


def _clean_noun_phrase(raw_val: Any, fallback_phrase: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw_val or "")).strip(" \t\r\n\"'.,?!")
    if not cleaned or cleaned.lower() in _BANNED_STANDALONE_LABELS:
        return fallback_phrase
    return cleaned


def _heuristic_claim_from_question(question: str) -> dict[str, Any]:
    q_clean = re.sub(r"\s+", " ", question.strip())
    match = re.search(
        r"(?:does|do|can|will|would)?\s*(.+?)\s+(?:lead to|leads to|cause|causes|affect|affects|drive|drives|increase|increases|reduce|reduces)\s+(.+?)[\?\.]*$",
        q_clean,
        flags=re.IGNORECASE,
    )
    if match:
        raw_inf = re.sub(
            r"^(?:more|higher|lower|fewer|less|increasing|decreasing)\s+",
            "",
            match.group(1).strip(),
            flags=re.IGNORECASE,
        ).strip()
        raw_dep = re.sub(
            r"^(?:higher|lower|more|greater|increasing|decreasing)\s+",
            "",
            match.group(2).strip(),
            flags=re.IGNORECASE,
        ).strip()
        inf_var = _clean_noun_phrase(raw_inf, "Influencing Factor")
        dep_var = _clean_noun_phrase(raw_dep, "Depending Outcome")
    else:
        kws = _extract_keywords(q_clean)
        inf_var = " ".join(kws[:2]).title() if len(kws) >= 2 else "Influencing Factor"
        dep_var = " ".join(kws[2:4]).title() if len(kws) >= 4 else "Depending Outcome"

    return {
        "treatment": inf_var,
        "outcome": dep_var,
        "influencing_variable": inf_var,
        "depending_variable": dep_var,
        "region": "WLD",
        "horizon": "Annual",
        "search_terms": list(dict.fromkeys([inf_var, dep_var] + _extract_keywords(q_clean)[:4]))[:6],
    }


def _filter_acyclic_edges(
    node_ids: list[str], edges: list[tuple[str, str, str]]
) -> list[tuple[str, str, str]]:
    valid_ids = set(node_ids)
    accepted: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def introduces_cycle(src: str, dst: str) -> bool:
        if src == dst:
            return True
        adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
        for u, v, _ in accepted:
            adj[u].append(v)
        adj[src].append(dst)

        visited: set[str] = set()
        stack: list[str] = [dst]
        while stack:
            curr = stack.pop()
            if curr == src:
                return True
            if curr not in visited:
                visited.add(curr)
                stack.extend(adj.get(curr, []))
        return False

    for u, v, rel in edges:
        if u in valid_ids and v in valid_ids and (u, v) not in seen and not introduces_cycle(u, v):
            seen.add((u, v))
            accepted.append((u, v, rel))
    return accepted


def build_dag_from_specs(
    node_specs: list[dict[str, Any]],
    graph_name: str = "CausalGraph",
    include_status_tag: bool = True,
    custom_edges: list[tuple[str, str, str]] | None = None,
) -> tuple[list[tuple[str, str, str]], str]:
    node_ids = [n["id"] for n in node_specs]

    if custom_edges is not None:
        edges = _filter_acyclic_edges(node_ids, custom_edges)
    else:
        confounders = [n["id"] for n in node_specs if n["role"] == "Confounder"]
        treatments = [n["id"] for n in node_specs if n["role"] == "Treatment"]
        mediators = [n["id"] for n in node_specs if n["role"] == "Mediator"]
        outcomes = [n["id"] for n in node_specs if n["role"] == "Outcome"]

        candidate_edges: list[tuple[str, str, str]] = []
        for c in confounders:
            for t in treatments:
                candidate_edges.append((c, t, "Confounder -> Influencing"))
            for o in outcomes:
                candidate_edges.append((c, o, "Confounder -> Depending"))
        for t in treatments:
            for m in mediators:
                candidate_edges.append((t, m, "Influencing -> Mediator"))
            for o in outcomes:
                candidate_edges.append((t, o, "Influencing -> Depending"))
        for m in mediators:
            for o in outcomes:
                candidate_edges.append((m, o, "Mediator -> Depending"))

        edges = _filter_acyclic_edges(node_ids, candidate_edges)

    role_colors = {
        "Confounder": "#FFF4E5",
        "Treatment": "#E8F0FE",
        "Mediator": "#F3E8FD",
        "Outcome": "#E6F4EA",
    }
    dot_lines = [
        f"digraph {graph_name} {{",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
    ]
    for n in node_specs:
        fill = role_colors.get(n["role"], "#F8F9FA")
        if include_status_tag:
            tag = "REAL DATA" if n.get("is_real") else "NO REAL DATA"
            lbl = f'{n["label"]}\\n({n["role"]} | {tag})'
        else:
            lbl = f'{n["label"]}\\n({n["role"]})'
        dot_lines.append(f'  {n["id"]} [label="{lbl}", fillcolor="{fill}"];')

    for u, v, role in edges:
        style = f' [label="{role}"]'
        if "Mediator" in role or "Related" in role:
            style = f' [label="{role}", penwidth=2.0]'
        elif "Depending" in role and "Influencing" in role:
            style = f' [label="{role}", style=dashed]'
        dot_lines.append(f"  {u} -> {v}{style};")
    dot_lines.append("}")
    return edges, "\n".join(dot_lines)


def build_pipeline_stepper_dot(active_step: int = 1) -> str:
    steps = [
        (1, "1. Extract"),
        (2, "2. Prior Papers"),
        (3, "3. Domain DAG"),
        (4, "4. Proxies"),
        (5, "5. Data Check"),
        (6, "6. Diagnostics"),
        (7, "7. Train & Learn"),
        (8, "8. Confirm"),
        (9, "9. XAI"),
        (10, "10. Summary"),
    ]
    lines = [
        "digraph PipelineStepper {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=9];',
    ]
    for num, label in steps:
        fill = "#D2E3FC" if num == active_step else ("#E6F4EA" if num < active_step else "#F8F9FA")
        penwidth = "2.0" if num == active_step else "1.0"
        lines.append(f'  Step{num} [label="{label}", fillcolor="{fill}", penwidth={penwidth}];')
    for idx in range(len(steps) - 1):
        lines.append(f"  Step{steps[idx][0]} -> Step{steps[idx + 1][0]};")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 1/10: Variable Extraction
# ---------------------------------------------------------------------------
def parse_claim(question: str) -> tuple[dict[str, Any], bool]:
    prov_tag = (
        f"{_get_llm_provider_mode()}:{_get_groq_model()}:{_get_ollama_model()}:{_get_gemini_model()}"
    )
    norm_q = re.sub(r"\s+", " ", question.strip().lower())
    cache_key = f"{prov_tag}|{norm_q}"
    if cache_key in _CLAIM_CACHE:
        cached_claim, cached_llm = _CLAIM_CACHE[cache_key]
        return dict(cached_claim), cached_llm

    fallback = _heuristic_claim_from_question(question)

    prompt = f"""Extract the causal influencing variable and depending variable from the user's question as complete, clear noun phrases.

Rules:
1. NEVER return a bare quantifier, comparative, or truncated word (NEVER return "more", "higher", "lower", "less", "family", "incomes", "increase", "decrease").
2. Keep full substantive noun phrases.
3. Return "region" as an ISO-3 code if a specific country/region is mentioned (e.g., "DEU", "USA"), otherwise "WLD".
4. Return "horizon" as "Monthly", "Quarterly", or "Annual" (default "Annual").
5. Return "search_terms" as 3 to 6 concise noun phrases for dataset lookup.

Question: {question}

Respond strictly with valid JSON matching this structure:
{{
  "influencing_variable": "Urbanization Rate",
  "depending_variable": "Fertility Rate",
  "region": "WLD",
  "horizon": "Annual",
  "search_terms": ["urbanization", "fertility rate", "birth rate"]
}}
"""
    data, ok = _call_llm_json(prompt, max_output_tokens=1536)
    if ok and isinstance(data, dict):
        inf_var = _clean_noun_phrase(
            data.get("influencing_variable") or data.get("treatment"),
            fallback["influencing_variable"],
        )
        dep_var = _clean_noun_phrase(
            data.get("depending_variable") or data.get("outcome"),
            fallback["depending_variable"],
        )
        region = str(data.get("region") or "WLD").strip().upper() or "WLD"
        horizon = str(data.get("horizon") or "Annual").strip() or "Annual"
        raw_terms = data.get("search_terms")
        if isinstance(raw_terms, list) and raw_terms:
            terms = [str(t).strip() for t in raw_terms if str(t).strip()][:6]
        else:
            terms = fallback["search_terms"]

        result = {
            "treatment": inf_var,
            "outcome": dep_var,
            "influencing_variable": inf_var,
            "depending_variable": dep_var,
            "region": region,
            "horizon": horizon,
            "search_terms": list(dict.fromkeys(terms))[:6],
        }
        _CLAIM_CACHE[cache_key] = (dict(result), True)
        return result, True

    _CLAIM_CACHE[cache_key] = (dict(fallback), False)
    return fallback, False


def extract_initial_variables(question: str) -> VariableExtractionReport:
    claim, llm_used = parse_claim(question)
    influencing = _clean_noun_phrase(
        claim.get("influencing_variable") or claim.get("treatment"),
        "Influencing Factor",
    )
    depending = _clean_noun_phrase(
        claim.get("depending_variable") or claim.get("outcome"),
        "Depending Outcome",
    )
    region = str(claim.get("region") or "WLD").strip()
    horizon = str(claim.get("horizon") or "Annual").strip()
    raw_terms = claim.get("search_terms") or []
    search_terms = [str(t).strip() for t in raw_terms if str(t).strip()] or [
        influencing,
        depending,
    ]

    claim["treatment"] = influencing
    claim["outcome"] = depending
    claim["influencing_variable"] = influencing
    claim["depending_variable"] = depending
    claim["search_terms"] = search_terms

    return VariableExtractionReport(
        question=question,
        claim=claim,
        influencing_variable=influencing,
        depending_variable=depending,
        region=region,
        horizon=horizon,
        search_terms=search_terms,
        llm_used=llm_used,
    )


# ---------------------------------------------------------------------------
# Step 2/10: Academic Literature & Empirical Data Check
# ---------------------------------------------------------------------------
_EMPIRICAL_DATA_KEYWORDS = [
    "dataset", "data set", "panel data", "time series", "time-series",
    "regression", "econometric", "empirical", "survey", "census",
    "sample", "observations", "cohort", "microdata", "administrative data",
    "world bank", "fred", "eurostat", "oecd", "difference-in-differences",
    "instrumental variable", "fixed effects", "ols", "var", "granger",
]

_PRIOR_DATA_SOURCE_PATTERNS: dict[str, list[str]] = {
    "World Bank": ["world bank", "world development indicators", "wdi"],
    "FRED": ["fred", "federal reserve economic data", "st. louis fed"],
    "Eurostat": ["eurostat"],
    "OECD": ["oecd"],
    "IMF": ["international monetary fund", "imf", "world economic outlook"],
    "WHO": ["world health organization", "who"],
    "Our World in Data": ["our world in data", "owid"],
    "UN Data": ["united nations", "un data", "undp", "unicef"],
}


def _detect_prior_data_sources(text: str) -> list[str]:
    low = f" {(text or '').lower()} "
    detected: list[str] = []
    for canonical, patterns in _PRIOR_DATA_SOURCE_PATTERNS.items():
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low)
            for pat in patterns
        ):
            detected.append(canonical)
    return detected


def _reconstruct_openalex_abstract(inv_index: Any) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    pos_word: list[tuple[int, str]] = []
    for word, positions in inv_index.items():
        if isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int):
                    pos_word.append((pos, str(word)))
    pos_word.sort(key=lambda item: item[0])
    return " ".join(w for _, w in pos_word)


def _detect_empirical_data_signals(text: str) -> tuple[bool, list[str]]:
    low = text.lower()
    matched = [kw for kw in _EMPIRICAL_DATA_KEYWORDS if kw in low]
    return (len(matched) > 0), matched[:5]


def _search_openalex_papers(query: str, max_results: int = 8) -> list[dict[str, Any]]:
    q_clean = re.sub(r"\s+", " ", query.strip())
    if not q_clean:
        return []
    try:
        params: dict[str, Any] = {
            "search": q_clean,
            "per-page": max_results,
            "sort": "relevance_score:desc",
        }
        contact_email = _get_secret_or_env("OPENALEX_EMAIL")
        if contact_email:
            params["mailto"] = contact_email
        resp = requests.get("https://api.openalex.org/works", params=params, timeout=8.0)
        if not resp.ok:
            return []
        results = resp.json().get("results") or []
        out: list[dict[str, Any]] = []
        for item in results:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            authors_raw = item.get("authorships") or []
            author_names = [
                str(((a.get("author") or {}).get("display_name")) or "").strip()
                for a in authors_raw[:4]
                if ((a.get("author") or {}).get("display_name"))
            ]
            loc = item.get("primary_location") or {}
            src_obj = loc.get("source") or {}
            venue = str(src_obj.get("display_name") or item.get("type") or "Academic Work").strip()
            url = str(loc.get("landing_page_url") or item.get("id") or "").strip()
            year_val = item.get("publication_year")
            yr = int(year_val) if isinstance(year_val, int) else None
            cites = int(item.get("cited_by_count") or 0)
            out.append({
                "title": title,
                "authors": ", ".join(author_names) if author_names else "Authors unlisted",
                "year": yr,
                "venue": venue,
                "citations": cites,
                "url": url,
                "abstract": abstract,
            })
        return out
    except Exception:
        return []


def search_prior_empirical_studies(
    question: str,
    influencing_variable: str,
    depending_variable: str,
    region: str = "WLD",
    max_papers: int = 6,
) -> LiteratureReviewReport:
    prov_tag = (
        f"{_get_llm_provider_mode()}:{_get_groq_model()}:{_get_ollama_model()}:{_get_gemini_model()}"
    )
    cache_key = (
        prov_tag,
        influencing_variable.strip().lower(),
        depending_variable.strip().lower(),
        region.strip().upper(),
    )
    if cache_key in _LITERATURE_CACHE:
        return _LITERATURE_CACHE[cache_key]

    region_hint = "" if region.strip().upper() in ("", "WLD", "GLOBAL") else f" {region.strip()}"
    query = f"{influencing_variable} {depending_variable}{region_hint} empirical data"
    raw_papers = _search_openalex_papers(query, max_results=max(6, max_papers + 2))
    if not raw_papers:
        raw_papers = _search_openalex_papers(
            f"{influencing_variable} {depending_variable}", max_results=max(6, max_papers + 2)
        )

    papers: list[LiteraturePaperRecord] = []
    all_detected_sources: list[str] = []

    for p in raw_papers[:max_papers]:
        combined_txt = f"{p['title']}. {p['venue']}. {p['abstract']}"
        has_data, signals = _detect_empirical_data_signals(combined_txt)
        detected_srcs = _detect_prior_data_sources(combined_txt)
        for ds in detected_srcs:
            if ds not in all_detected_sources:
                all_detected_sources.append(ds)

        excerpt = (p["abstract"][:280] + "...") if len(p["abstract"]) > 280 else p["abstract"]
        if not excerpt:
            excerpt = f"Study indexed under {p['venue']} ({p['year'] or 'n.d.'}) examining {influencing_variable} and {depending_variable}."

        default_finding = (
            f"Discusses empirical evidence linking {influencing_variable} and {depending_variable} "
            f"({', '.join(signals[:3])})."
            if has_data
            else f"Addresses {influencing_variable} and {depending_variable} without explicit dataset keywords in its abstract."
        )
        papers.append(
            LiteraturePaperRecord(
                title=p["title"],
                authors=p["authors"],
                year=p["year"],
                venue=p["venue"],
                citations=p["citations"],
                url=p["url"],
                has_empirical_data=has_data,
                data_signals=signals,
                detected_sources=detected_srcs,
                abstract_excerpt=excerpt,
                finding_summary=default_finding,
            )
        )

    empirical_papers = [pr for pr in papers if pr.has_empirical_data]
    llm_used = False

    if empirical_papers:
        paper_digest = "\n".join(
            f"- Title: {pr.title} ({pr.year or 'n.d.'}, citations={pr.citations}) | "
            f"Data Sources: {', '.join(pr.detected_sources) if pr.detected_sources else 'unspecified'} | "
            f"Signals: {', '.join(pr.data_signals)} | Abstract: {pr.abstract_excerpt}"
            for pr in empirical_papers[:5]
        )
        prompt = f"""Summarize what existing data-based academic studies have found about the relationship between "{influencing_variable}" and "{depending_variable}" for the question: "{question}".

Rules:
1. Base your summary strictly on the provided paper titles, data sources, data signals, and abstracts. Do not invent exact statistics or sample sizes not stated in the abstracts.
2. Write 1 to 2 clear paragraphs (no bullet lists, no tables) explaining what data sources/approaches these papers use and what directional findings or caveats they report.
3. Also return a short "paper_findings" list with concise one-sentence summaries per paper.

Papers:
{paper_digest}

Respond strictly with valid JSON:
{{
  "synthesis": "Concise paragraph summarizing existing data-backed studies.",
  "paper_findings": ["One-sentence summary for paper 1"]
}}
"""
        parsed, ok = _call_llm_json(prompt, max_output_tokens=1024)
        if ok and isinstance(parsed, dict):
            llm_used = True
            syn_txt = str(parsed.get("synthesis") or "").strip()
            findings_list = parsed.get("paper_findings")
            if isinstance(findings_list, list):
                for idx, f_txt in enumerate(findings_list[: len(empirical_papers)]):
                    if str(f_txt).strip():
                        empirical_papers[idx].finding_summary = str(f_txt).strip()
            synthesis_text = syn_txt or (
                f"Found {len(empirical_papers)} academic studies mentioning empirical data or quantitative methods "
                f"around {influencing_variable} and {depending_variable}. Review the paper cards below to see their "
                f"data signals, detected data sources, and reported abstracts before deciding whether to run our own Bayesian Temporal GNN."
            )
        else:
            synthesis_text = (
                f"Found {len(empirical_papers)} academic studies mentioning empirical data or quantitative methods "
                f"around {influencing_variable} and {depending_variable}. Review the paper cards below to see their "
                f"data signals, detected data sources, and reported abstracts before deciding whether to run our own Bayesian Temporal GNN."
            )
    else:
        synthesis_text = (
            f"No prior papers with explicit empirical dataset signals were found in the top retrieved matches for "
            f"\"{question}\" ({influencing_variable} -> {depending_variable}). You can proceed directly to our own "
            f"Bayesian Temporal GNN pipeline to build a domain DAG, match indicator proxies, and estimate temporal effects."
        )

    prior_src_note = (
        f" Detected prior-study data sources: {', '.join(all_detected_sources)}."
        if all_detected_sources
        else ""
    )
    source_note = (
        f"Queried OpenAlex scholarly works for '{influencing_variable}' and '{depending_variable}' "
        f"(region hint: {region}); retrieved {len(papers)} papers, of which {len(empirical_papers)} show empirical data signals."
        f"{prior_src_note}"
    )
    report = LiteratureReviewReport(
        question=question,
        influencing_variable=influencing_variable,
        depending_variable=depending_variable,
        region=region,
        papers=papers,
        empirical_papers=empirical_papers,
        prior_data_sources=all_detected_sources,
        synthesis_text=synthesis_text,
        llm_used=llm_used,
        source_note=source_note,
    )
    _LITERATURE_CACHE[cache_key] = report
    return report


# ---------------------------------------------------------------------------
# Step 3/10: Domain Knowledge Expansion & Domain DAG
# ---------------------------------------------------------------------------
def expand_domain_variables(
    extraction: VariableExtractionReport,
    confirmed_influencing: str | None = None,
    confirmed_depending: str | None = None,
    prior_data_sources: list[str] | None = None,
) -> DomainExpansionReport:
    inf_var = _clean_noun_phrase(
        confirmed_influencing if confirmed_influencing is not None else extraction.influencing_variable,
        extraction.influencing_variable,
    )
    dep_var = _clean_noun_phrase(
        confirmed_depending if confirmed_depending is not None else extraction.depending_variable,
        extraction.depending_variable,
    )
    region = str(extraction.claim.get("region") or "WLD").strip()
    prior_sources = [str(s).strip() for s in (prior_data_sources or []) if str(s).strip()]
    prov_tag = (
        f"{_get_llm_provider_mode()}:{_get_groq_model()}:{_get_ollama_model()}:{_get_gemini_model()}"
    )

    domain_cache_key = (
        prov_tag,
        re.sub(r"\s+", " ", extraction.question.strip().lower()),
        inf_var.lower(),
        dep_var.lower(),
        f"{region.lower()}|{','.join(s.lower() for s in prior_sources)}",
    )
    if domain_cache_key in _DOMAIN_CACHE:
        return _DOMAIN_CACHE[domain_cache_key]

    claim = dict(extraction.claim)
    claim["influencing_variable"] = inf_var
    claim["depending_variable"] = dep_var
    claim["treatment"] = inf_var
    claim["outcome"] = dep_var
    claim["prior_study_sources"] = prior_sources

    prompt = f"""You are a domain-knowledge causal graph specialist.
Given a confirmed influencing variable (cause/treatment) and a confirmed depending variable (effect/outcome), identify domain-relevant variables and directed causal relationships grounded in established domain expertise.

Requirements:
1. Never use generic placeholders like "Intermediate Channel" or "Macro & Structural Context". Name concrete, domain-specific variables tailored to "{inf_var}" and "{dep_var}".
2. Identify 1 to 3 upstream/contextual variables with role "Confounder" that plausibly influence "{inf_var}", "{dep_var}", or both.
3. Identify 1 to 3 domain pathway variables with role "Mediator" that plausibly mediate or shape the relationship between "{inf_var}" and "{dep_var}".
4. Provide directed "edges" using exact variable labels (including "{inf_var}" and "{dep_var}") with a concise "relation" description. Ensure the graph has no cycles (it must be a DAG).
5. Provide 3 to 6 "extra_search_terms" for empirical indicator lookup.

Question: {extraction.question}
Confirmed Influencing Variable: {inf_var}
Confirmed Depending Variable: {dep_var}
Region: {region}

Respond strictly with valid JSON matching this structure:
{{
  "variables": [
    {{"label": "GDP Per Capita", "role": "Confounder", "relation": "Upstream economic factor"}},
    {{"label": "Female Labor Force Participation", "role": "Mediator", "relation": "Pathway linking cause and outcome"}}
  ],
  "edges": [
    {{"from": "{inf_var}", "to": "Female Labor Force Participation", "relation": "Influences mediator"}},
    {{"from": "Female Labor Force Participation", "to": "{dep_var}", "relation": "Affects outcome"}}
  ],
  "extra_search_terms": ["{inf_var}", "{dep_var}", "GDP per capita"]
}}
"""
    llm_data, ok = _call_llm_json(prompt, max_output_tokens=1536)
    llm_used = False

    used_ids: set[str] = set()
    domain_vars: list[dict[str, Any]] = []
    label_to_id: dict[str, str] = {}

    def add_domain_node(label: str, role: str, relation: str, prefix: str) -> str | None:
        clean_lbl = re.sub(r"\s+", " ", str(label or "")).strip()
        if not clean_lbl or clean_lbl.lower() in _BANNED_STANDALONE_LABELS:
            return None
        node_id = _slug_node(clean_lbl, prefix, used_ids)
        domain_vars.append({
            "id": node_id,
            "label": clean_lbl,
            "role": role,
            "relation": relation,
            "binding": None,
        })
        label_to_id[clean_lbl.lower()] = node_id
        return node_id

    add_domain_node(inf_var, "Treatment", "Confirmed influencing variable", "Influencing")
    add_domain_node(dep_var, "Outcome", "Confirmed depending variable", "Depending")

    raw_edges: list[dict[str, Any]] = []
    extra_terms: list[str] = []

    if ok and isinstance(llm_data, dict):
        vars_raw = llm_data.get("variables")
        added_extra = 0
        if isinstance(vars_raw, list) and vars_raw:
            for idx, item in enumerate(vars_raw[:6]):
                if not isinstance(item, dict):
                    continue
                role_str = str(item.get("role", "")).strip().lower()
                role = "Confounder" if role_str == "confounder" else "Mediator"
                default_rel = (
                    f"Upstream factor affecting {inf_var} or {dep_var}"
                    if role == "Confounder"
                    else f"Domain pathway linking {inf_var} and {dep_var}"
                )
                rel = str(item.get("relation") or default_rel).strip()
                if add_domain_node(item.get("label", ""), role, rel, f"{role}_{idx + 1}"):
                    added_extra += 1

            if added_extra > 0:
                llm_used = True

        if isinstance(llm_data.get("edges"), list):
            raw_edges = [e for e in llm_data["edges"] if isinstance(e, dict)]
        if isinstance(llm_data.get("extra_search_terms"), list):
            extra_terms = [
                str(t).strip() for t in llm_data["extra_search_terms"] if str(t).strip()
            ][:6]

    if not any(v["role"] == "Confounder" for v in domain_vars):
        add_domain_node(
            "Housing Costs & Economic Conditions",
            "Confounder",
            f"Upstream factor influencing {inf_var} or {dep_var}",
            "Confounder_1",
        )
    if not any(v["role"] == "Mediator" for v in domain_vars):
        add_domain_node(
            "Female Labor Force Participation & Childcare",
            "Mediator",
            f"Domain pathway linking {inf_var} and {dep_var}",
            "Mediator_1",
        )

    if not extra_terms:
        extra_terms = list(
            dict.fromkeys(
                [v["label"] for v in domain_vars] + _extract_keywords(f"{inf_var} {dep_var}")[:3]
            )
        )[:6]

    mapped_edges: list[tuple[str, str, str]] = []
    for edge_item in raw_edges:
        src_key = str(edge_item.get("from", "")).strip().lower()
        dst_key = str(edge_item.get("to", "")).strip().lower()
        rel = str(edge_item.get("relation") or "Domain causal link").strip()
        if src_key in label_to_id and dst_key in label_to_id:
            mapped_edges.append((label_to_id[src_key], label_to_id[dst_key], rel))

    domain_edges, domain_dot = build_dag_from_specs(
        domain_vars,
        graph_name="DomainKnowledgeDAG",
        include_status_tag=False,
        custom_edges=mapped_edges if mapped_edges else None,
    )

    merged_terms = list(dict.fromkeys((claim.get("search_terms") or []) + extra_terms))[:8]
    claim["search_terms"] = merged_terms
    claim["domain_expansion"] = {
        "influencing_variable": inf_var,
        "depending_variable": dep_var,
        "variables": [
            {"label": v["label"], "role": v["role"], "relation": v["relation"]}
            for v in domain_vars
        ],
        "edges": [{"from": u, "to": v, "relation": r} for u, v, r in domain_edges],
    }

    report = DomainExpansionReport(
        question=extraction.question,
        claim=claim,
        influencing_variable=inf_var,
        depending_variable=dep_var,
        domain_variables=domain_vars,
        domain_dag_edges=domain_edges,
        domain_dag_dot=domain_dot,
        llm_used=llm_used,
    )
    if llm_used:
        _DOMAIN_CACHE[domain_cache_key] = report
    return report


# ---------------------------------------------------------------------------
# Steps 4–5/10: Multi-Candidate Concept Search & Verified Data Alignment
# ---------------------------------------------------------------------------
_SEED_INDICATORS: list[dict[str, str]] = [
    {"source": "World Bank", "id": "SP.URB.TOTL.IN.ZS", "title": "Urban population (% of total population)", "unit": "%"},
    {"source": "World Bank", "id": "SP.URB.GROW", "title": "Urban population growth (annual %)", "unit": "annual %"},
    {"source": "World Bank", "id": "SP.DYN.TFRT.IN", "title": "Fertility rate, total (births per woman)", "unit": "births per woman"},
    {"source": "World Bank", "id": "SP.DYN.CBRT.IN", "title": "Birth rate, crude (per 1,000 people)", "unit": "per 1,000"},
    {"source": "World Bank", "id": "SL.TLF.CACT.FE.ZS", "title": "Labor force participation rate, female (% of female population ages 15+)", "unit": "%"},
    {"source": "World Bank", "id": "SL.TLF.TOTL.IN", "title": "Labor force, total", "unit": "people"},
    {"source": "World Bank", "id": "SL.UEM.TOTL.ZS", "title": "Unemployment, total (% of total labor force)", "unit": "%"},
    {"source": "World Bank", "id": "NY.GDP.PCAP.KD", "title": "GDP per capita (constant 2015 US$)", "unit": "constant US$"},
    {"source": "World Bank", "id": "NY.GNP.PCAP.CD", "title": "GNI per capita, Atlas method (current US$)", "unit": "current US$"},
    {"source": "World Bank", "id": "SI.POV.GINI", "title": "Gini index", "unit": "index"},
    {"source": "World Bank", "id": "SE.TER.ENRR", "title": "School enrollment, tertiary (% gross)", "unit": "% gross"},
    {"source": "World Bank", "id": "SE.SEC.ENRR", "title": "School enrollment, secondary (% gross)", "unit": "% gross"},
    {"source": "World Bank", "id": "SP.DYN.LE00.IN", "title": "Life expectancy at birth, total (years)", "unit": "years"},
    {"source": "World Bank", "id": "SP.DYN.IMRT.IN", "title": "Mortality rate, infant (per 1,000 live births)", "unit": "per 1,000"},
    {"source": "World Bank", "id": "FP.CPI.TOTL.ZG", "title": "Inflation, consumer prices (annual %)", "unit": "annual %"},
    {"source": "World Bank", "id": "SP.POP.TOTL", "title": "Population, total", "unit": "people"},
    {"source": "World Bank", "id": "SP.POP.GROW", "title": "Population growth (annual %)", "unit": "annual %"},
    {"source": "World Bank", "id": "EN.ATM.CO2E.PC", "title": "CO2 emissions (metric tons per capita)", "unit": "metric tons"},
    {"source": "World Bank", "id": "EG.USE.ELEC.KH.PC", "title": "Electric power consumption (kWh per capita)", "unit": "kWh"},
    {"source": "World Bank", "id": "IT.NET.USER.ZS", "title": "Individuals using the Internet (% of population)", "unit": "%"},
]

_CONCEPT_QUERY_EXPANSIONS: list[tuple[set[str], list[str]]] = [
    ({"urban", "urbanization", "city", "cities", "metropolitan"}, ["urban population", "urban growth", "SP.URB.TOTL.IN.ZS", "SP.URB.GROW"]),
    ({"fertility", "birth", "births", "family", "household", "children"}, ["fertility rate", "births per woman", "crude birth rate", "SP.DYN.TFRT.IN", "SP.DYN.CBRT.IN", "SP.POP.GROW"]),
    ({"labor", "work", "employment", "female", "women", "childcare", "unemployment"}, ["female labor force", "labor force participation", "unemployment", "SL.TLF.CACT.FE.ZS", "SL.UEM.TOTL.ZS"]),
    ({"income", "wage", "earnings", "gdp", "gni", "economic", "wealth", "poverty"}, ["GDP per capita", "GNI per capita", "household income", "NY.GDP.PCAP.KD", "NY.GNP.PCAP.CD", "SI.POV.GINI"]),
    ({"housing", "rent", "cost", "inflation", "price", "living"}, ["consumer prices inflation", "CPI", "GDP per capita", "FP.CPI.TOTL.ZG", "NY.GDP.PCAP.KD"]),
    ({"education", "school", "schooling", "literacy", "tertiary", "university"}, ["school enrollment", "tertiary education", "secondary enrollment", "SE.TER.ENRR", "SE.SEC.ENRR"]),
    ({"health", "mortality", "life", "expectancy", "medical"}, ["life expectancy", "infant mortality", "SP.DYN.LE00.IN", "SP.DYN.IMRT.IN"]),
    ({"energy", "electricity", "emissions", "climate", "carbon", "co2"}, ["CO2 emissions", "electric power consumption", "EN.ATM.CO2E.PC", "EG.USE.ELEC.KH.PC"]),
    ({"internet", "digital", "technology", "broadband"}, ["individuals using internet", "IT.NET.USER.ZS"]),
]


def _expanded_queries_for_label(label: str, claim: dict[str, Any]) -> list[str]:
    low = label.lower()
    queries: list[str] = [label.strip()]
    for kw_set, expanded in _CONCEPT_QUERY_EXPANSIONS:
        if any(k in low for k in kw_set):
            queries.extend(expanded)
    for term in
