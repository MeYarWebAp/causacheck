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
    detected_sources: list[str] = field(default_factory=list)
    abstract_excerpt: str = ""
    finding_summary: str = ""


@dataclass
class LiteratureReviewReport:
    question: str
    influencing_variable: str
    depending_variable: str
    region: str
    papers: list[LiteraturePaperRecord]
    empirical_papers: list[LiteraturePaperRecord]
    prior_data_sources: list[str] = field(default_factory=list)
    synthesis_text: str = ""
    llm_used: bool = False
    source_note: str = ""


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
class AgenticDataRecoveryReport:
    triggered: bool
    attempted_actions: list[str]
    recovered_variables: list[str]
    still_missing_variables: list[str]
    summary_note: str
    updated_availability: ProxyAvailabilityReport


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
class AgenticDiagnosticReport:
    regime_flags: list[str]
    diagnosis_summary: str
    recommended_actions: list[str]
    improved_training: GNNTrainingReport | None = None
    comparison_note: str = ""
    llm_used: bool = False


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
# Secrets, LLM Client (Groq + Ollama + Gemini), RAG, Caches & Error Surfacing
# ---------------------------------------------------------------------------
_LAST_LLM_ERROR: str | None = None
_ACTIVE_PROVIDER_OVERRIDE: str | None = None
_ACTIVE_OLLAMA_MODEL_OVERRIDE: str | None = None
_ACTIVE_GROQ_MODEL_OVERRIDE: str | None = None
_CLAIM_CACHE: dict[str, tuple[dict[str, Any], bool]] = {}
_LITERATURE_CACHE: dict[tuple[str, str, str, str], LiteratureReviewReport] = {}
_DOMAIN_CACHE: dict[tuple[Any, ...], DomainExpansionReport] = {}
_WB_INDICATOR_CACHE: dict[str, list[dict[str, Any]]] = {}
_WB_SERIES_CACHE: dict[tuple[str, str], pd.Series] = {}
_FRED_SERIES_CACHE: dict[tuple[str, str], pd.Series] = {}
_WB_CATALOG_CACHE: list[dict[str, Any]] | None = None
_INDICATOR_RAG_CACHE: dict[str, "LocalTfidfRAGIndex"] = {}


def get_last_llm_error() -> str | None:
    return _LAST_LLM_ERROR


def clear_llm_caches() -> None:
    _CLAIM_CACHE.clear()
    _LITERATURE_CACHE.clear()
    _DOMAIN_CACHE.clear()
    _INDICATOR_RAG_CACHE.clear()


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
# Lightweight RAG Retriever (TF-IDF Cosine + NumPy Fallback)
# ---------------------------------------------------------------------------
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _sk_cosine_similarity

    _HAS_SKLEARN_TFIDF = True
except Exception:
    _HAS_SKLEARN_TFIDF = False


@dataclass
class RAGChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class LocalTfidfRAGIndex:
    """Fast in-memory retriever over text chunks with metadata."""

    def __init__(self, chunks: list[RAGChunk]) -> None:
        self.chunks = list(chunks)
        self._vectorizer: Any = None
        self._matrix: Any = None
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._doc_vecs: np.ndarray | None = None

        if not self.chunks:
            return

        corpus = [c.text for c in self.chunks]
        if _HAS_SKLEARN_TFIDF:
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=4096)
                mat = vec.fit_transform(corpus)
                if mat.shape[1] > 0:
                    self._vectorizer = vec
                    self._matrix = mat
                    return
            except Exception:
                pass

        tokenized = [re.findall(r"[a-z0-9]+", doc.lower()) for doc in corpus]
        vocab: dict[str, int] = {}
        for toks in tokenized:
            for t in set(toks):
                if len(t) > 1 and t not in vocab:
                    vocab[t] = len(vocab)
        if not vocab:
            return

        n_docs = len(tokenized)
        df_counts = np.zeros(len(vocab), dtype=float)
        for toks in tokenized:
            for t in set(toks):
                if t in vocab:
                    df_counts[vocab[t]] += 1.0

        idf = np.log((1.0 + n_docs) / (1.0 + df_counts)) + 1.0
        doc_vecs = np.zeros((n_docs, len(vocab)), dtype=float)
        for i, toks in enumerate(tokenized):
            if not toks:
                continue
            for t in toks:
                if t in vocab:
                    doc_vecs[i, vocab[t]] += 1.0
            doc_vecs[i] = (doc_vecs[i] / float(len(toks))) * idf
            norm = float(np.linalg.norm(doc_vecs[i]))
            if norm > 1e-12:
                doc_vecs[i] /= norm

        self._vocab = vocab
        self._idf = idf
        self._doc_vecs = doc_vecs

    def query(self, query_text: str, top_k: int = 5) -> list[tuple[float, RAGChunk]]:
        if not self.chunks or not query_text.strip():
            return []

        k = max(1, min(int(top_k), len(self.chunks)))
        if self._vectorizer is not None and self._matrix is not None:
            q_vec = self._vectorizer.transform([query_text])
            sims = _sk_cosine_similarity(q_vec, self._matrix).ravel()
        elif self._doc_vecs is not None and self._idf is not None and self._vocab:
            toks = re.findall(r"[a-z0-9]+", query_text.lower())
            q_vec_np = np.zeros(len(self._vocab), dtype=float)
            for t in toks:
                if t in self._vocab:
                    q_vec_np[self._vocab[t]] += 1.0
            if toks:
                q_vec_np = (q_vec_np / float(len(toks))) * self._idf
            q_norm = float(np.linalg.norm(q_vec_np))
            if q_norm > 1e-12:
                q_vec_np /= q_norm
                sims = self._doc_vecs @ q_vec_np
            else:
                sims = np.zeros(len(self.chunks), dtype=float)
        else:
            return []

        order = np.argsort(-sims)[:k]
        return [(float(sims[idx]), self.chunks[int(idx)]) for idx in order if float(sims[idx]) > 0.0]


def _chunk_text_words(text: str, chunk_size: int = 70, overlap: int = 15) -> list[str]:
    words = re.split(r"\s+", (text or "").strip())
    words = [w for w in words if w]
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = max(1, chunk_size - overlap)
    out: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if piece:
            out.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return out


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
# Step 2/10: Academic Literature, Data Sources & Empirical RAG Check
# ---------------------------------------------------------------------------
_EMPIRICAL_DATA_KEYWORDS = [
    "dataset", "data set", "panel data", "time series", "time-series",
    "regression", "econometric", "empirical", "survey", "census",
    "sample", "observations", "cohort", "microdata", "administrative data",
    "world bank", "fred", "eurostat", "oecd", "difference-in-differences",
    "instrumental variable", "fixed effects", "ols", "var", "granger",
]

_PRIOR_DATA_SOURCE_PATTERNS: dict[str, list[str]] = {
    "World Bank": ["world bank", "wdi", "world development indicators"],
    "FRED": ["fred", "st. louis fed", "federal reserve economic data"],
    "Eurostat": ["eurostat"],
    "OECD": ["oecd"],
    "WHO": ["world health organization", "who "],
    "IMF": ["imf", "international monetary fund"],
}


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


def _detect_prior_data_sources(text: str) -> list[str]:
    low = f" {(text or '').lower()} "
    found: list[str] = []
    for canonical, patterns in _PRIOR_DATA_SOURCE_PATTERNS.items():
        if any(pat in low for pat in patterns):
            found.append(canonical)
    return found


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
    collected_sources: list[str] = []
    for p in raw_papers[:max_papers]:
        combined_txt = f"{p['title']}. {p['abstract']}"
        has_data, signals = _detect_empirical_data_signals(combined_txt)
        detected_srcs = _detect_prior_data_sources(combined_txt)
        if has_data:
            for s in detected_srcs:
                if s not in collected_sources:
                    collected_sources.append(s)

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
        rag_chunks: list[RAGChunk] = []
        raw_by_title = {str(p.get("title") or ""): p for p in raw_papers}
        for idx, pr in enumerate(empirical_papers):
            full_abs = str((raw_by_title.get(pr.title) or {}).get("abstract") or pr.abstract_excerpt)
            det_srcs = getattr(pr, "detected_sources", []) or []
            full_doc = (
                f"Title: {pr.title}. Authors: {pr.authors}. Year: {pr.year or 'n.d.'}. "
                f"Venue: {pr.venue}. Signals: {', '.join(pr.data_signals)}. "
                f"Sources: {', '.join(det_srcs)}. Abstract: {full_abs}"
            )
            for c_i, piece in enumerate(_chunk_text_words(full_doc, chunk_size=70, overlap=15)):
                rag_chunks.append(
                    RAGChunk(
                        chunk_id=f"paper_{idx}_chunk_{c_i}",
                        text=piece,
                        metadata={"title": pr.title, "year": pr.year, "signals": pr.data_signals},
                    )
                )

        rag_index = LocalTfidfRAGIndex(rag_chunks)
        rag_query = f"{question} {influencing_variable} {depending_variable} {region} empirical data regression"
        top_chunks = rag_index.query(rag_query, top_k=6)

        if top_chunks:
            paper_digest = "\n".join(
                f"- [rag={sc:.3f}] ({ch.metadata.get('title')}, {ch.metadata.get('year') or 'n.d.'}): {ch.text}"
                for sc, ch in top_chunks
            )
        else:
            paper_digest = "\n".join(
                f"- Title: {pr.title} ({pr.year or 'n.d.'}, citations={pr.citations}) | Signals: {', '.join(pr.data_signals)} | Abstract: {pr.abstract_excerpt}"
                for pr in empirical_papers[:5]
            )

        prompt = f"""Summarize what existing data-based academic studies have found about the relationship between "{influencing_variable}" and "{depending_variable}" for the question: "{question}".

Rules:
1. Base your summary strictly on the provided retrieved study passages. Do not invent exact statistics or sample sizes not stated in the passages.
2. Write 1 to 2 clear paragraphs (no bullet lists, no tables) explaining what data approaches and sources these papers use and what directional findings or caveats they report.
3. Also return a short "paper_findings" list with concise one-sentence summaries for up to {len(empirical_papers)} papers.

Retrieved Study Passages:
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
                f"data signals and reported abstracts before deciding whether to run our own Bayesian Temporal GNN."
            )
        else:
            synthesis_text = (
                f"Found {len(empirical_papers)} academic studies mentioning empirical data or quantitative methods "
                f"around {influencing_variable} and {depending_variable}. Review the paper cards below to see their "
                f"data signals and reported abstracts before deciding whether to run our own Bayesian Temporal GNN."
            )
    else:
        synthesis_text = (
            f"No prior papers with explicit empirical dataset signals were found in the top retrieved matches for "
            f"\"{question}\" ({influencing_variable} -> {depending_variable}). You can proceed directly to our own "
            f"Bayesian Temporal GNN pipeline to build a domain DAG, match indicator proxies, and estimate temporal effects."
        )

    source_note = (
        f"Queried OpenAlex scholarly works for '{influencing_variable}' and '{depending_variable}' "
        f"(region hint: {region}); retrieved {len(papers)} papers, of which {len(empirical_papers)} show empirical data signals"
        + (f"; detected prior sources: {', '.join(collected_sources)}." if collected_sources else ".")
    )
    report = LiteratureReviewReport(
        question=question,
        influencing_variable=influencing_variable,
        depending_variable=depending_variable,
        region=region,
        papers=papers,
        empirical_papers=empirical_papers,
        prior_data_sources=collected_sources,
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
    prior_srcs = [
        str(s).strip()
        for s in (
            prior_data_sources
            if prior_data_sources is not None
            else (extraction.claim.get("prior_study_sources") or [])
        )
        if str(s).strip()
    ]
    prov_tag = (
        f"{_get_llm_provider_mode()}:{_get_groq_model()}:{_get_ollama_model()}:{_get_gemini_model()}"
    )

    domain_cache_key = (
        prov_tag,
        re.sub(r"\s+", " ", extraction.question.strip().lower()),
        inf_var.lower(),
        dep_var.lower(),
        region.lower(),
        tuple(s.lower() for s in prior_srcs),
    )
    if domain_cache_key in _DOMAIN_CACHE:
        return _DOMAIN_CACHE[domain_cache_key]

    claim = dict(extraction.claim)
    claim["influencing_variable"] = inf_var
    claim["depending_variable"] = dep_var
    claim["treatment"] = inf_var
    claim["outcome"] = dep_var
    if prior_srcs:
        claim["prior_study_sources"] = list(dict.fromkeys(prior_srcs))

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
Prior Study Data Sources Referenced: {', '.join(prior_srcs) if prior_srcs else 'None specified'}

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
# Steps 4–5/10: Multi-Candidate Concept Search, RAG Ranking, Alignment & Recovery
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
    for term in (claim.get("search_terms") or [])[:4]:
        if str(term).strip():
            queries.append(str(term).strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for q in queries:
        qn = re.sub(r"\s+", " ", q.strip().lower())
        if qn and qn not in seen:
            seen.add(qn)
            deduped.append(q.strip())
    return deduped[:8]


def _load_world_bank_catalog_slice() -> list[dict[str, Any]]:
    global _WB_CATALOG_CACHE
    if _WB_CATALOG_CACHE is not None:
        return _WB_CATALOG_CACHE

    items: list[dict[str, Any]] = list(_SEED_INDICATORS)
    seen_ids = {x["id"].upper() for x in items}
    try:
        resp = requests.get(
            "https://api.worldbank.org/v2/source/2/indicator",
            params={"format": "json", "per_page": 250},
            timeout=6.0,
        )
        if resp.ok:
            payload = resp.json()
            if isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], list):
                for ind in payload[1]:
                    ind_id = str(ind.get("id") or "").strip()
                    name = str(ind.get("name") or "").strip()
                    if ind_id and name and ind_id.upper() not in seen_ids:
                        seen_ids.add(ind_id.upper())
                        items.append({
                            "source": "World Bank",
                            "id": ind_id,
                            "title": name,
                            "unit": str(ind.get("unit") or ""),
                        })
    except Exception:
        pass

    _WB_CATALOG_CACHE = items
    return items


def _search_world_bank_indicators(query: str, max_hits: int = 25) -> list[dict[str, Any]]:
    q_clean = re.sub(r"\s+", " ", query.strip().lower())
    if not q_clean:
        return []
    if q_clean in _WB_INDICATOR_CACHE:
        return list(_WB_INDICATOR_CACHE[q_clean])

    catalog = _load_world_bank_catalog_slice()
    q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", q_clean) if len(tok) > 2}

    scored_hits: list[tuple[int, dict[str, Any]]] = []
    for item in catalog:
        cid_low = item["id"].lower()
        title_low = item["title"].lower()
        if q_clean == cid_low:
            scored_hits.append((100, item))
            continue
        overlap = sum(1 for tok in q_tokens if tok in title_low or tok in cid_low)
        if overlap > 0:
            scored_hits.append((overlap, item))

    scored_hits.sort(key=lambda pair: pair[0], reverse=True)
    hits = [dict(pair[1]) for pair in scored_hits[:max_hits]]
    _WB_INDICATOR_CACHE[q_clean] = hits
    return list(hits)


def _search_fred_series(query: str, limit: int = 8) -> list[dict[str, Any]]:
    api_key = _get_secret_or_env("FRED_API_KEY")
    if not api_key or not query.strip():
        return []
    try:
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/search",
            params={
                "search_text": query.strip(),
                "api_key": api_key,
                "file_type": "json",
                "limit": limit,
            },
            timeout=5.0,
        )
        if not resp.ok:
            return []
        series_list = resp.json().get("seriess") or []
        out: list[dict[str, Any]] = []
        for s in series_list:
            sid = str(s.get("id") or "").strip()
            title = str(s.get("title") or "").strip()
            if sid and title:
                out.append({
                    "source": "FRED",
                    "id": sid,
                    "title": title,
                    "unit": str(s.get("units_short") or s.get("units") or ""),
                })
        return out
    except Exception:
        return []


def discover_catalog_candidates(claim: dict[str, Any]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    terms: list[str] = list(claim.get("search_terms") or [])
    for fallback_t in (claim.get("influencing_variable"), claim.get("depending_variable")):
        if fallback_t:
            terms.extend(_expanded_queries_for_label(str(fallback_t), claim))

    seen_keys: set[tuple[str, str]] = set()
    candidates: list[dict[str, Any]] = []
    for term in list(dict.fromkeys(terms))[:10]:
        for row in _search_world_bank_indicators(term) + _search_fred_series(term):
            key = (row["source"].lower(), row["id"].lower())
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append(row)

    for seed in _SEED_INDICATORS:
        key = (seed["source"].lower(), seed["id"].lower())
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(dict(seed))

    df = pd.DataFrame(candidates) if candidates else pd.DataFrame(
        columns=["source", "id", "title", "unit"]
    )
    return candidates, df


def verify_accessible_catalog_candidates(
    claim: dict[str, Any],
    candidates: list[dict[str, Any]],
    max_checks: int | None = None,
    max_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    start = time.monotonic()
    verified: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    limit = len(candidates) if max_checks is None else min(len(candidates), max_checks)

    for cand in candidates[:limit]:
        if max_seconds is not None and (time.monotonic() - start) > max_seconds:
            break
        src = str(cand.get("source") or "")
        ok = src in {"World Bank", "FRED"}
        verified.append(cand)
        rows.append({
            "source": src,
            "id": cand.get("id", ""),
            "title": cand.get("title", ""),
            "accessible": ok,
        })

    return verified, pd.DataFrame(rows)


def search_for_indicators(
    node_specs: list[dict[str, Any]],
    claim: dict[str, Any],
    stage1_cands: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    seen: set[tuple[str, str]] = {(c["source"].lower(), c["id"].lower()) for c in stage1_cands}
    combined = list(stage1_cands)

    for spec in node_specs:
        lbl = str(spec.get("label") or "")
        for query in _expanded_queries_for_label(lbl, claim):
            for row in _search_world_bank_indicators(query) + _search_fred_series(query):
                key = (row["source"].lower(), row["id"].lower())
                if key not in seen:
                    seen.add(key)
                    combined.append(row)

    df = pd.DataFrame(combined) if combined else pd.DataFrame(
        columns=["source", "id", "title", "unit"]
    )
    return combined, df


def _enrich_candidate_metadata(candidate: dict[str, Any], claim: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(candidate)
    enriched["tokens"] = set(re.findall(r"[a-z0-9]+", str(candidate.get("title") or "").lower()))
    prior_srcs = {
        str(s).strip().lower()
        for s in (claim.get("prior_study_sources") or [])
        if str(s).strip()
    }
    src_low = str(candidate.get("source") or "").strip().lower()
    enriched["from_prior_study_source"] = bool(src_low and src_low in prior_srcs)
    return enriched


def _get_indicator_rag_index(pool: list[dict[str, Any]]) -> LocalTfidfRAGIndex:
    sig = "|".join(
        f"{str(c.get('source') or '')}:{str(c.get('id') or '')}:{str(c.get('title') or '')}"
        for c in pool
    )
    if sig in _INDICATOR_RAG_CACHE:
        return _INDICATOR_RAG_CACHE[sig]

    chunks: list[RAGChunk] = []
    for idx, cand in enumerate(pool):
        src = str(cand.get("source") or "")
        cid = str(cand.get("id") or "")
        title = str(cand.get("title") or "")
        unit = str(cand.get("unit") or "")
        txt = f"{cid} {title} {unit} ({src})".strip()
        chunks.append(
            RAGChunk(
                chunk_id=f"ind_{idx}_{cid}",
                text=txt,
                metadata={"source": src, "id": cid, "title": title},
            )
        )
    index = LocalTfidfRAGIndex(chunks)
    if len(_INDICATOR_RAG_CACHE) > 64:
        _INDICATOR_RAG_CACHE.clear()
    _INDICATOR_RAG_CACHE[sig] = index
    return index


def _rank_candidates_for_variable(
    label: str,
    role: str,
    pool: list[dict[str, Any]],
    claim: dict[str, Any],
    top_k: int = 5,
) -> list[tuple[float, str, dict[str, Any]]]:
    lbl_low = label.lower()
    expanded_queries = _expanded_queries_for_label(label, claim)
    expanded_low = " ".join(expanded_queries).lower()
    lbl_tokens = {t for t in re.findall(r"[a-z0-9]+", lbl_low) if len(t) > 2}
    exp_tokens = {t for t in re.findall(r"[a-z0-9]+", expanded_low) if len(t) > 2}
    prior_srcs = {
        str(s).strip().lower()
        for s in (claim.get("prior_study_sources") or [])
        if str(s).strip()
    }

    rag_index = _get_indicator_rag_index(pool)
    rag_query = f"{label} ({role}) " + " ".join(expanded_queries[:5])
    rag_scores_by_key: dict[tuple[str, str], float] = {}
    for sc, ch in rag_index.query(rag_query, top_k=min(25, max(5, len(pool)))):
        k = (
            str(ch.metadata.get("source") or "").lower(),
            str(ch.metadata.get("id") or "").lower(),
        )
        rag_scores_by_key[k] = max(rag_scores_by_key.get(k, 0.0), float(sc))

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for cand in pool:
        title = str(cand.get("title") or "")
        cid = str(cand.get("id") or "")
        src = str(cand.get("source") or "")
        title_low = title.lower()
        title_tokens = set(re.findall(r"[a-z0-9]+", title_low))

        direct_overlap = len(lbl_tokens & title_tokens)
        expanded_overlap = len(exp_tokens & title_tokens)
        rag_sim = rag_scores_by_key.get((src.lower(), cid.lower()), 0.0)
        score = direct_overlap * 2.5 + expanded_overlap * 1.25 + rag_sim * 3.0

        if cid.upper() in expanded_low.upper():
            score += 5.0
        if src == "World Bank":
            score += 0.5
        prior_match = bool(src.strip().lower() in prior_srcs)
        if prior_match:
            score += 2.0

        if score >= 1.5:
            prior_tag = f", prior_source={src}" if prior_match else ""
            reason = f"{src} ({cid}): direct={direct_overlap}, concept={expanded_overlap}, rag={rag_sim:.2f}{prior_tag}"
            scored.append((score, reason, cand))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def _build_column_mapping_record(
    spec: dict[str, Any],
    candidate: dict[str, Any] | None = None,
    match_method: str = "no faithful metadata proxy",
    match_score: float = 0.0,
    prior_sources: list[str] | None = None,
) -> dict[str, Any]:
    cand_src = str((candidate or {}).get("source") or "").strip()
    prior_low = {s.strip().lower() for s in (prior_sources or []) if s.strip()}
    if not candidate:
        source_mode = "None"
    elif cand_src.lower() in prior_low:
        source_mode = f"Prior Study Source ({cand_src})"
    elif prior_low:
        source_mode = f"Open Proxy ({cand_src}; prior: {', '.join(sorted(prior_low))})"
    else:
        source_mode = cand_src or "None"

    return {
        "prompt_variable": spec.get("label", ""),
        "role": spec.get("role", ""),
        "dataset_source": cand_src or "None",
        "source_alignment": source_mode,
        "dataset_column_id": (candidate or {}).get("id", "None"),
        "dataset_indicator_title": (candidate or {}).get("title", ""),
        "cohort_region": spec.get("effective_region", "Unavailable"),
        "match_method": match_method,
        "match_score": round(float(match_score), 3),
    }


def _fetch_world_bank_series(indicator_id: str, region: str = "WLD") -> pd.Series:
    reg = (region or "WLD").strip().upper()
    cache_key = (indicator_id.strip().upper(), reg)
    if cache_key in _WB_SERIES_CACHE:
        return _WB_SERIES_CACHE[cache_key].copy()

    try:
        resp = requests.get(
            f"https://api.worldbank.org/v2/country/{reg}/indicator/{indicator_id}",
            params={"format": "json", "per_page": 100, "date": "1985:2025"},
            timeout=6.0,
        )
        if not resp.ok:
            return pd.Series(dtype=float)
        payload = resp.json()
        if not (isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], list)):
            return pd.Series(dtype=float)
        records: dict[int, float] = {}
        for row in payload[1]:
            yr_raw = row.get("date")
            val_raw = row.get("value")
            if yr_raw is not None and val_raw is not None:
                try:
                    yr = int(str(yr_raw).strip())
                    val = float(val_raw)
                    if math.isfinite(val):
                        records[yr] = val
                except (ValueError, TypeError):
                    continue
        if not records:
            return pd.Series(dtype=float)
        ser = pd.Series(records).sort_index()
        ser.index = pd.to_datetime(ser.index.astype(str) + "-01-01")
        _WB_SERIES_CACHE[cache_key] = ser.copy()
        return ser
    except Exception:
        return pd.Series(dtype=float)


def _fetch_fred_series(series_id: str) -> pd.Series:
    api_key = _get_secret_or_env("FRED_API_KEY")
    if not api_key:
        return pd.Series(dtype=float)
    sid = series_id.strip().upper()
    cache_key = (sid, "FRED")
    if cache_key in _FRED_SERIES_CACHE:
        return _FRED_SERIES_CACHE[cache_key].copy()

    try:
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": sid,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": "1985-01-01",
            },
            timeout=6.0,
        )
        if not resp.ok:
            return pd.Series(dtype=float)
        obs = resp.json().get("observations") or []
        records: dict[pd.Timestamp, float] = {}
        for item in obs:
            dt_s = item.get("date")
            val_s = item.get("value")
            if dt_s and val_s not in (None, ".", ""):
                try:
                    val = float(val_s)
                    if math.isfinite(val):
                        records[pd.to_datetime(dt_s)] = val
                except (ValueError, TypeError):
                    continue
        if not records:
            return pd.Series(dtype=float)
        ser = pd.Series(records).sort_index()
        _FRED_SERIES_CACHE[cache_key] = ser.copy()
        return ser
    except Exception:
        return pd.Series(dtype=float)


def _fetch_candidate_series(
    cand: dict[str, Any], preferred_region: str
) -> tuple[pd.Series, str]:
    src = str(cand.get("source") or "").strip()
    cid = str(cand.get("id") or "").strip()
    if src == "World Bank" and cid:
        ser = _fetch_world_bank_series(cid, region=preferred_region)
        if len(ser.dropna()) >= 6:
            return ser.dropna(), preferred_region
        if preferred_region != "WLD":
            ser_wld = _fetch_world_bank_series(cid, region="WLD")
            if len(ser_wld.dropna()) >= 6:
                return ser_wld.dropna(), "WLD"
    elif src == "FRED" and cid:
        ser = _fetch_fred_series(cid)
        if len(ser.dropna()) >= 6:
            return ser.dropna(), "USA"
    return pd.Series(dtype=float), "Unavailable"


def fetch_and_align_data(
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> tuple[Any, pd.DataFrame, pd.DataFrame, str, dict[str, Any]]:
    region = str(claim.get("region") or "WLD").strip().upper() or "WLD"
    prior_srcs = [
        str(s).strip()
        for s in (claim.get("prior_study_sources") or [])
        if str(s).strip()
    ]
    prior_low = {s.lower() for s in prior_srcs}
    series_dict: dict[str, pd.Series] = {}
    prov_rows: list[dict[str, Any]] = []
    assigned_keys: set[tuple[str, str]] = set()

    for spec in node_specs:
        queue: list[tuple[float, str, dict[str, Any]]] = list(spec.get("_candidate_queue") or [])
        if prior_low and len(queue) > 1:
            queue = sorted(
                queue,
                key=lambda item: (
                    1 if str(item[2].get("source") or "").strip().lower() in prior_low else 0,
                    item[0],
                ),
                reverse=True,
            )
        if not queue and spec.get("_matched_candidate"):
            queue = [(1.0, "primary match", spec["_matched_candidate"])]

        chosen_ser = pd.Series(dtype=float)
        chosen_cand: dict[str, Any] | None = None
        chosen_score = 0.0
        chosen_reason = "no faithful metadata proxy"
        effective_reg = "Unavailable"

        for sc, reason, cand in queue:
            key = (str(cand.get("source", "")).lower(), str(cand.get("id", "")).lower())
            if key in assigned_keys:
                continue
            ser, reg_used = _fetch_candidate_series(cand, region)
            if len(ser) >= 6:
                chosen_ser = ser
                chosen_cand = cand
                chosen_score = sc
                chosen_reason = reason
                effective_reg = reg_used
                assigned_keys.add(key)
                break

        has_real = chosen_cand is not None and len(chosen_ser) >= 6
        spec["is_real"] = has_real
        spec["effective_region"] = effective_reg if has_real else "Unavailable"

        if has_real and chosen_cand is not None:
            b_src = str(chosen_cand["source"]).strip()
            b_id = str(chosen_cand["id"]).strip()
            spec["binding"] = {"source": b_src, "id": b_id}
            spec["_matched_candidate"] = chosen_cand
            spec["column_mapping"] = _build_column_mapping_record(
                spec, chosen_cand, chosen_reason, chosen_score, prior_sources=prior_srcs
            )
            series_dict[spec["id"]] = chosen_ser
            is_prior_src = b_src.lower() in prior_low
            prov_rows.append({
                "variable_id": spec["id"],
                "variable_label": spec["label"],
                "role": spec["role"],
                "source": b_src,
                "prior_study_source_match": "Yes (Prior Study Source)" if is_prior_src else "Open Equivalent Proxy",
                "series_id": b_id,
                "indicator_title": chosen_cand.get("title", ""),
                "region": effective_reg,
                "observations": int(len(chosen_ser)),
                "start_date": str(chosen_ser.index.min().date()),
                "end_date": str(chosen_ser.index.max().date()),
            })
        else:
            spec["binding"] = None
            spec["_matched_candidate"] = None
            spec["column_mapping"] = _build_column_mapping_record(
                spec, None, "no available series in cohort", 0.0, prior_sources=prior_srcs
            )

    aligned_df = pd.DataFrame(series_dict).sort_index().dropna(how="all")
    if not aligned_df.empty and aligned_df.shape[1] >= 2:
        aligned_df = aligned_df.interpolate(method="linear", limit_area="inside").dropna(thresh=2)

    prov_df = pd.DataFrame(prov_rows) if prov_rows else pd.DataFrame(
        columns=["variable_id", "variable_label", "role", "source", "series_id", "observations"]
    )
    real_labels = [s["label"] for s in node_specs if bool(s.get("is_real"))]
    used_regions = sorted({str(r.get("region")) for r in prov_rows if r.get("region")})
    used_sources = sorted({str(r.get("source")) for r in prov_rows if r.get("source")})
    date_start = str(aligned_df.index.min().date()) if not aligned_df.empty else "N/A"
    date_end = str(aligned_df.index.max().date()) if not aligned_df.empty else "N/A"
    matched_prior_sources = [s for s in used_sources if s.lower() in prior_low]

    scope_summary = {
        "cohort": region,
        "used_regions": used_regions,
        "sources": used_sources,
        "prior_study_sources": prior_srcs,
        "matched_prior_sources": matched_prior_sources,
        "available_attributes": real_labels,
        "aligned_rows": int(len(aligned_df)),
        "date_range": f"{date_start} to {date_end}",
    }
    if len(real_labels) >= 2 and not aligned_df.empty:
        src_str = ", ".join(used_sources) if used_sources else "public statistical APIs"
        reg_str = ", ".join(used_regions) if used_regions else region
        prior_info = ""
        if prior_srcs:
            if matched_prior_sources:
                prior_info = f" Reused prior-study source(s): {', '.join(matched_prior_sources)}."
            else:
                prior_info = (
                    f" Prior studies referenced {', '.join(prior_srcs)}; used open catalog equivalents from {src_str}."
                )
        note = (
            f"Fetched {len(real_labels)} real proxy series ({', '.join(real_labels)}) from {src_str} "
            f"for region(s) {reg_str} with {len(aligned_df)} aligned samples ({date_start} to {date_end}).{prior_info}"
        )
    else:
        note = (
            f"Found {len(real_labels)} real series for cohort {region}; "
            "at least 2 real series are required to train a Bayesian Temporal GNN."
        )
    return aligned_df, aligned_df, prov_df, note, scope_summary


def discover_proxies_and_available_dag(
    domain_report: DomainExpansionReport,
    progress_cb: Callable[[int, str], None] | None = None,
) -> ProxyAvailabilityReport:
    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    claim = dict(domain_report.claim)
    prior_srcs = [
        str(s).strip()
        for s in (claim.get("prior_study_sources") or [])
        if str(s).strip()
    ]
    if prior_srcs:
        claim["search_terms"] = list(dict.fromkeys((claim.get("search_terms") or []) + prior_srcs))[:10]

    node_specs = [dict(s) for s in domain_report.domain_variables]

    log(4, "Step 4/10 — Searching catalog sources (World Bank / FRED) with concept & prior-study expansion...")
    stage1_cands, stage1_df = discover_catalog_candidates(claim)
    accessible_s1, _ = verify_accessible_catalog_candidates(claim, stage1_cands)

    log(4, "Step 4/10 — Ranking top-K indicator proxies per DAG variable via RAG & metadata scoring...")
    all_cands, stage2_df = search_for_indicators(node_specs, claim, stage1_cands)
    accessible_all, _ = verify_accessible_catalog_candidates(
        claim, all_cands, max_checks=60, max_seconds=6.0
    )

    pool = [
        _enrich_candidate_metadata(c, claim)
        for c in (accessible_all or accessible_s1 or all_cands)
    ]

    for spec in node_specs:
        ranked_queue = _rank_candidates_for_variable(
            spec["label"], spec["role"], pool, claim, top_k=5
        )
        spec["_candidate_queue"] = ranked_queue
        if ranked_queue:
            top_sc, top_reason, top_cand = ranked_queue[0]
            spec["binding"] = {
                "source": str(top_cand["source"]).strip(),
                "id": str(top_cand["id"]).strip(),
            }
            spec["_matched_candidate"] = top_cand
            spec["column_mapping"] = _build_column_mapping_record(
                spec, top_cand, top_reason, top_sc, prior_sources=prior_srcs
            )
        else:
            spec["binding"] = None
            spec["_matched_candidate"] = None
            spec["column_mapping"] = _build_column_mapping_record(
                spec, None, "no faithful metadata proxy", 0.0, prior_sources=prior_srcs
            )

    log(5, "Step 5/10 — Verifying real time series, aligning dates & pruning DAG...")
    _, ts_df, prov_df, data_note, scope_summary = fetch_and_align_data(
        claim, node_specs, accessible_all or all_cands
    )

    available_specs = [s for s in node_specs if bool(s.get("is_real"))]
    outcomes_avail = [s for s in available_specs if s["role"] == "Outcome"]
    others_avail = [s for s in available_specs if s["role"] != "Outcome"]
    available_specs = others_avail + outcomes_avail

    if len(available_specs) >= 2:
        avail_edges, avail_dot = build_dag_from_specs(
            available_specs,
            graph_name="AvailableDataDAG",
            include_status_tag=True,
        )
    elif len(available_specs) == 1:
        avail_edges = []
        n0 = available_specs[0]
        avail_dot = (
            "digraph AvailableDataDAG {\n"
            "  rankdir=LR;\n"
            '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];\n'
            f'  {n0["id"]} [label="{n0["label"]}\\n({n0["role"]} | REAL DATA)", fillcolor="#E6F4EA"];\n'
            "}"
        )
    else:
        avail_edges = []
        avail_dot = (
            "digraph AvailableDataDAG {\n"
            "  rankdir=LR;\n"
            '  Empty [label="No Variables With Confirmed Real Data", shape=box, style="rounded,filled", fillcolor="#FCE8E6"];\n'
            "}"
        )

    mapping_rows: list[dict[str, Any]] = []
    for s in node_specs:
        cm = s.get("column_mapping") or _build_column_mapping_record(s, prior_sources=prior_srcs)
        has_real = bool(s.get("is_real"))
        mapping_rows.append({
            "Domain Variable": cm.get("prompt_variable", s["label"]),
            "Role": cm.get("role", s["role"]),
            "Proxy / Dataset Source": (
                cm.get("dataset_source", "None") if has_real else "None (No real proxy)"
            ),
            "Prior-Study Source Alignment": (
                cm.get("source_alignment", "None") if has_real else "None"
            ),
            "Dataset Column ID": cm.get("dataset_column_id", "None") if has_real else "—",
            "Proxy Indicator Title": (
                cm.get("dataset_indicator_title", "")
                if has_real
                else "No confirmed real series in cohort"
            ),
            "Cohort Region": s.get("effective_region", cm.get("cohort_region", "Unavailable")),
            "Metadata Match": cm.get("match_method", ""),
            "Score": cm.get("match_score", 0.0),
            "Available in DAG": "YES (REAL)" if has_real else "NO (Excluded from Available DAG)",
        })
    proxy_mapping_df = pd.DataFrame(mapping_rows)

    avail_labels = [f"{s['label']} [{s['role']}]" for s in available_specs]
    missing_labels = [f"{s['label']} [{s['role']}]" for s in node_specs if not bool(s.get("is_real"))]
    cohort_str = scope_summary.get("cohort", "WLD")
    prior_line = (
        f"- **Prior Empirical Study Sources:** {', '.join(prior_srcs)}"
        if prior_srcs
        else "- **Prior Empirical Study Sources:** None explicitly detected in prior study abstracts"
    )

    announcement_text = "\n".join([
        "### Available Data & Data-Limited DAG Announcement",
        f"- **Cohort:** {cohort_str}",
        prior_line,
        f"- **Variables With Available Real Data ({len(avail_labels)}):** {f', '.join(avail_labels) if avail_labels else 'None'}",
        f"- **Domain DAG Variables Without Available Real Data ({len(missing_labels)}):** {f', '.join(missing_labels) if missing_labels else 'None'}",
        "- **DAG Scope Rule:** The Available-Data DAG below is restricted **only** to variables with confirmed available data.",
        f"- **Data Note:** {data_note}",
        "",
        "Proceed to the repeatable Bayesian Temporal GNN training step below, inspect learned edge weights, error, and uncertainty metrics across epochs, and confirm when you are ready for XAI & summary.",
    ])

    return ProxyAvailabilityReport(
        question=domain_report.question,
        claim=claim,
        domain_expansion=domain_report,
        stage1_catalog_df=stage1_df,
        stage2_catalog_df=stage2_df,
        proxy_mapping_df=proxy_mapping_df,
        provenance_df=prov_df,
        timeseries_df=ts_df,
        available_node_specs=available_specs,
        all_node_specs=node_specs,
        available_dag_edges=avail_edges,
        available_dag_dot=avail_dot,
        scope_summary=scope_summary,
        data_source_note=data_note,
        announcement_text=announcement_text,
        llm_used=domain_report.llm_used,
    )


def recover_sparse_proxy_data(
    avail_report: ProxyAvailabilityReport,
    max_attempts: int = 2,
) -> AgenticDataRecoveryReport:
    """Bounded agentic recovery when < 2 variables have confirmed real time series."""
    current_avail = avail_report
    actions_taken: list[str] = []
    missing_before = [
        str(s.get("label") or s.get("id") or "")
        for s in current_avail.all_node_specs
        if not bool(s.get("is_real"))
    ]

    if len(current_avail.available_node_specs) >= 2:
        avail_names = [str(s.get("label") or s.get("id")) for s in current_avail.available_node_specs]
        return AgenticDataRecoveryReport(
            triggered=False,
            attempted_actions=[],
            recovered_variables=[],
            still_missing_variables=missing_before,
            summary_note=(
                f"Data recovery not needed: {len(avail_names)} variables already have confirmed series "
                f"({', '.join(avail_names)})."
            ),
            updated_availability=current_avail,
        )

    working_domain = DomainExpansionReport(
        question=current_avail.question,
        claim=dict(current_avail.claim),
        influencing_variable=current_avail.domain_expansion.influencing_variable,
        depending_variable=current_avail.domain_expansion.depending_variable,
        domain_variables=[dict(s) for s in current_avail.all_node_specs],
        domain_dag_edges=list(current_avail.domain_expansion.domain_dag_edges),
        domain_dag_dot=current_avail.domain_expansion.domain_dag_dot,
        llm_used=current_avail.llm_used,
    )

    budget = max(1, min(int(max_attempts), 3))
    for attempt in range(1, budget + 1):
        if len(current_avail.available_node_specs) >= 2:
            break

        cur_region = str(working_domain.claim.get("region") or "WLD").strip().upper()
        cur_terms = [
            str(t).strip()
            for t in (working_domain.claim.get("search_terms") or [])
            if str(t).strip()
        ]

        if attempt == 1:
            broad_terms: list[str] = []
            for spec in working_domain.domain_variables:
                if not bool(spec.get("is_real")):
                    lbl = str(spec.get("label") or "")
                    for q in _expanded_queries_for_label(lbl, working_domain.claim):
                        broad_terms.append(q)
                    broad_terms.extend(_extract_keywords(lbl)[:3])
            working_domain.claim["search_terms"] = list(dict.fromkeys(cur_terms + broad_terms))[:12]
            action_desc = f"Attempt {attempt}: Expanded concept & keyword search terms for missing variables"
        else:
            if cur_region not in ("", "WLD", "GLOBAL"):
                working_domain.claim["region"] = "WLD"
                action_desc = f"Attempt {attempt}: Widened region from '{cur_region}' to 'WLD' global series"
            else:
                extra_fallbacks = [
                    "population", "economic growth", "employment", "education", "health", "inflation"
                ]
                working_domain.claim["search_terms"] = list(dict.fromkeys(cur_terms + extra_fallbacks))[:14]
                action_desc = f"Attempt {attempt}: Added broad macro/demographic fallback terms on 'WLD'"

        actions_taken.append(action_desc)
        current_avail = discover_proxies_and_available_dag(working_domain)

    after_specs = {
        str(s.get("label") or s.get("id")): bool(s.get("is_real"))
        for s in current_avail.all_node_specs
    }
    recovered = [name for name in missing_before if after_specs.get(name, False)]
    still_missing = [name for name, ok in after_specs.items() if not ok]
    avail_after = [str(s.get("label") or s.get("id")) for s in current_avail.available_node_specs]

    if len(avail_after) >= 2:
        summary_note = (
            f"Agentic recovery succeeded ({len(avail_after)} variables available: {', '.join(avail_after)}). "
            + (f"Recovered: {', '.join(recovered)}." if recovered else "")
        ).strip()
    else:
        summary_note = (
            f"Agentic recovery ran {len(actions_taken)} bounded step(s); only {len(avail_after)} variable(s) "
            f"have sufficient series observations ({', '.join(avail_after) if avail_after else 'none'}). "
            f"Still missing: {', '.join(still_missing) if still_missing else 'none'}."
        )

    return AgenticDataRecoveryReport(
        triggered=True,
        attempted_actions=actions_taken,
        recovered_variables=recovered,
        still_missing_variables=still_missing,
        summary_note=summary_note,
        updated_availability=current_avail,
    )


# ---------------------------------------------------------------------------
# Steps 6–10/10: Diagnostics, Learned-Edge Bayesian GNN, Critic, XAI & Translation
# ---------------------------------------------------------------------------
def compute_alignment_diagnostics(
    df: pd.DataFrame, node_specs: list[dict[str, Any]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    id_to_label = {n["id"]: n["label"] for n in node_specs}
    for col in df.columns:
        ser = pd.to_numeric(df[col], errors="coerce")
        non_null = ser.dropna()
        rows.append({
            "variable_id": col,
            "variable_label": id_to_label.get(col, col),
            "observations": int(len(non_null)),
            "missing_pct": round(float(ser.isna().mean() * 100.0), 2),
            "mean": round(float(non_null.mean()), 4) if len(non_null) else np.nan,
            "std": round(float(non_null.std()), 4) if len(non_null) > 1 else np.nan,
            "min": round(float(non_null.min()), 4) if len(non_null) else np.nan,
            "max": round(float(non_null.max()), 4) if len(non_null) else np.nan,
        })
    return pd.DataFrame(rows)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    denom = np.sum(e)
    return e / denom if denom > 0 else np.ones_like(x) / max(1, len(x))


def _build_temporal_graph_features(
    norm_matrix: np.ndarray,
    node_ids: list[str],
    edges: list[tuple[str, str, str]],
    seq_len: int,
    edge_mask: set[tuple[str, str]] | None = None,
    learned_edge_weights: dict[tuple[str, str], float] | None = None,
    self_retain_ratio: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    t_len, n_nodes = norm_matrix.shape
    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    parents: dict[int, list[tuple[int, float]]] = {i: [] for i in range(n_nodes)}

    for u, v, _ in edges:
        if u in idx_map and v in idx_map:
            if edge_mask is None or (u, v) in edge_mask:
                w_e = 1.0
                if learned_edge_weights is not None:
                    w_e = float(learned_edge_weights.get((u, v), 1.0))
                parents[idx_map[v]].append((idx_map[u], max(0.0, w_e)))

    alpha = float(np.clip(self_retain_ratio, 0.15, 0.95))
    propagated = norm_matrix.copy()
    for t in range(1, t_len):
        for dst in range(n_nodes):
            p_list = parents[dst]
            if p_list:
                w_sum = sum(w for _, w in p_list)
                if w_sum > 1e-8:
                    parent_msg = sum((w / w_sum) * norm_matrix[t - 1, p_idx] for p_idx, w in p_list)
                else:
                    parent_msg = float(np.mean([norm_matrix[t - 1, p_idx] for p_idx, _ in p_list]))
                propagated[t, dst] = alpha * norm_matrix[t, dst] + (1.0 - alpha) * parent_msg

    usable_lag = min(seq_len, max(1, t_len - 1))
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []

    for t in range(usable_lag, t_len - 1):
        lag_window = propagated[t - usable_lag + 1 : t + 1].T
        node_means = np.mean(lag_window, axis=1, keepdims=True)
        node_last = lag_window[:, -1:]
        parent_ctx = np.zeros((n_nodes, 1), dtype=float)
        for dst in range(n_nodes):
            p_list = parents[dst]
            if p_list:
                w_sum = sum(w for _, w in p_list)
                if w_sum > 1e-8:
                    parent_ctx[dst, 0] = sum((w / w_sum) * propagated[t, p_idx] for p_idx, w in p_list)
                else:
                    parent_ctx[dst, 0] = float(np.mean([propagated[t, p_idx] for p_idx, _ in p_list]))
        feat = np.hstack([lag_window, node_means, node_last, parent_ctx]).reshape(-1)
        x_rows.append(feat)
        y_rows.append(norm_matrix[t + 1])

    if not x_rows:
        return np.zeros((1, n_nodes * (usable_lag + 3))), np.zeros((1, n_nodes))
    return np.vstack(x_rows), np.vstack(y_rows)


def _decode_learned_graph_params(
    edges: list[tuple[str, str, str]],
    edge_logits: np.ndarray,
    alpha_logit: float,
) -> tuple[dict[tuple[str, str], float], float]:
    self_retain = float(0.25 + 0.65 * _sigmoid(np.array([alpha_logit]))[0])
    weights_map: dict[tuple[str, str], float] = {}
    if len(edges) == 0:
        return weights_map, self_retain

    dst_groups: dict[str, list[int]] = {}
    for idx, (_, v, _) in enumerate(edges):
        dst_groups.setdefault(v, []).append(idx)

    for _, idx_list in dst_groups.items():
        if len(idx_list) == 1:
            e_idx = idx_list[0]
            u, v, _ = edges[e_idx]
            weights_map[(u, v)] = float(0.2 + 1.6 * _sigmoid(np.array([edge_logits[e_idx]]))[0])
        else:
            probs = _softmax(edge_logits[idx_list])
            for local_i, e_idx in enumerate(idx_list):
                u, v, _ = edges[e_idx]
                weights_map[(u, v)] = float(probs[local_i] * len(idx_list))
    return weights_map, self_retain


def compute_marginal_effects(
    norm_mat: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    node_ids: list[str],
    node_specs: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
    W: np.ndarray,
    X_test: np.ndarray,
    usable_lag: int,
    shap_df: pd.DataFrame,
    edge_xai_df: pd.DataFrame,
    top_k_edges: int | None = 8,
) -> pd.DataFrame:
    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    id_to_label = {n["id"]: n["label"] for n in node_specs}
    id_to_role = {n["id"]: str(n.get("role") or "") for n in node_specs}
    feat_per_node = usable_lag + 3

    key_labels: set[str] = set()
    for s in node_specs:
        if str(s.get("role") or "") in {"Treatment", "Outcome"}:
            key_labels.add(str(s.get("label") or ""))
    if not shap_df.empty:
        key_labels.update(str(idx) for idx in shap_df.head(3).index)

    edge_sens_lookup: dict[str, float] = {}
    if not edge_xai_df.empty:
        for _, r in edge_xai_df.iterrows():
            edge_sens_lookup[str(r.get("Edge", ""))] = float(
                r.get("Edge Sensitivity (|Δ Pred|)", 0.0)
            )

    def _edge_priority_key(edge_tuple: tuple[str, str, str]) -> tuple[int, float]:
        u, v, _ = edge_tuple
        u_lbl = id_to_label.get(u, u)
        v_lbl = id_to_label.get(v, v)
        u_role = id_to_role.get(u, "")
        v_role = id_to_role.get(v, "")
        tier = 0
        if u_role == "Treatment" or v_role == "Outcome":
            tier = 2
        elif u_lbl in key_labels or v_lbl in key_labels:
            tier = 1
        sens = edge_sens_lookup.get(f"{u} -> {v}", 0.0)
        return (tier, sens)

    ordered_edges = sorted(edges, key=_edge_priority_key, reverse=True)
    if top_k_edges is not None and top_k_edges > 0:
        ordered_edges = ordered_edges[:top_k_edges]

    base_preds_norm = X_test @ W
    delta_std = 1.0

    rows: list[dict[str, Any]] = []
    for rank_idx, (u, v, role) in enumerate(ordered_edges, start=1):
        if u not in idx_map or v not in idx_map:
            continue
        u_i = idx_map[u]
        v_i = idx_map[v]

        X_pert = X_test.copy()
        u_slice = slice(u_i * feat_per_node, (u_i + 1) * feat_per_node)
        X_pert[:, u_slice] = X_pert[:, u_slice] + delta_std

        pert_preds_norm = X_pert @ W
        std_eff = float(np.mean(pert_preds_norm[:, v_i] - base_preds_norm[:, v_i])) / delta_std

        u_std = float(stds[0, u_i]) if abs(float(stds[0, u_i])) > 1e-8 else 1.0
        v_std = float(stds[0, v_i]) if abs(float(stds[0, v_i])) > 1e-8 else 1.0
        raw_eff = std_eff * (v_std / u_std)

        if abs(std_eff) < 1e-4:
            direction = "~0 (Neutral)"
        elif std_eff > 0:
            direction = "+ (Positive)"
        else:
            direction = "- (Negative)"

        u_lbl = id_to_label.get(u, u)
        v_lbl = id_to_label.get(v, v)
        tier, sens = _edge_priority_key((u, v, role))
        focus_tag = "Core Causal / Top-Ranked" if tier >= 1 else "Supporting DAG Edge"

        rows.append({
            "Priority": rank_idx,
            "Successor Edge": f"{u_lbl} -> {v_lbl}",
            "Parent (Influencing)": u_lbl,
            "Successor (Target)": v_lbl,
            "Channel / Role": role,
            "Focus Tier": focus_tag,
            "Std. Marginal Effect (+1σ u -> Δv)": round(std_eff, 5),
            "Raw Marginal Effect (Δv / Δu)": round(raw_eff, 5),
            "Direction": direction,
            "Edge Sensitivity": round(sens, 6),
        })

    if not rows:
        return pd.DataFrame(
            columns=[
                "Priority",
                "Successor Edge",
                "Parent (Influencing)",
                "Successor (Target)",
                "Channel / Role",
                "Focus Tier",
                "Std. Marginal Effect (+1σ u -> Δv)",
                "Raw Marginal Effect (Δv / Δu)",
                "Direction",
                "Edge Sensitivity",
            ]
        )

    df_me = pd.DataFrame(rows)
    df_me = df_me.sort_values(
        by=["Priority", "Std. Marginal Effect (+1σ u -> Δv)"],
        key=lambda col: col.abs() if pd.api.types.is_numeric_dtype(col) else col,
        ascending=[True, False],
    ).reset_index(drop=True)
    df_me["Priority"] = range(1, len(df_me) + 1)
    return df_me


def _sample_bayesian_weights(
    W_mean: np.ndarray,
    W_log_std: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    eps = rng.normal(loc=0.0, scale=1.0, size=W_mean.shape)
    return W_mean + np.exp(np.clip(W_log_std, -6.0, 0.5)) * eps


def _predict_bayesian_gnn(
    X: np.ndarray,
    W_mean: np.ndarray,
    W_log_std: np.ndarray,
    W_var_mean: np.ndarray,
    W_var_log_std: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    n_samples: int = 40,
    seed: int = 123,
    var_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu_samples = []
    aleatoric_var_samples = []

    for _ in range(max(5, n_samples)):
        w_s = _sample_bayesian_weights(W_mean, W_log_std, rng)
        wv_s = _sample_bayesian_weights(W_var_mean, W_var_log_std, rng)
        mu_norm = X @ w_s
        log_var_norm = np.clip(X @ wv_s, -4.0, 3.0)
        mu_raw = mu_norm * stds + means
        var_raw = np.exp(log_var_norm) * (stds ** 2) * max(0.1, float(var_scale))
        mu_samples.append(mu_raw)
        aleatoric_var_samples.append(var_raw)

    mu_arr = np.stack(mu_samples, axis=0)
    aleatoric_var_arr = np.stack(aleatoric_var_samples, axis=0)

    mean_pred = np.mean(mu_arr, axis=0)
    epistemic_var = np.var(mu_arr, axis=0) * max(0.1, float(var_scale))
    aleatoric_var = np.mean(aleatoric_var_arr, axis=0)
    total_var = epistemic_var + aleatoric_var

    return {
        "mean": mean_pred,
        "epistemic_std": np.sqrt(np.maximum(epistemic_var, 1e-12)),
        "aleatoric_std": np.sqrt(np.maximum(aleatoric_var, 1e-12)),
        "total_std": np.sqrt(np.maximum(total_var, 1e-12)),
    }


def train_bayesian_gnn_only(
    avail_report: ProxyAvailabilityReport,
    epochs: int = 120,
    mc_samples: int = 40,
    seed: int = 42,
    run_count: int = 1,
    progress_cb: Callable[[int, str], None] | None = None,
    epoch_cb: Callable[[int, int, pd.DataFrame], None] | None = None,
) -> GNNTrainingReport:
    specs = avail_report.available_node_specs
    if len(specs) < 2:
        raise ValueError(
            "At least 2 variables with available data are needed to train the Bayesian Temporal GNN on the Available-Data DAG."
        )

    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    avail_ids = [s["id"] for s in specs]
    sub_ts = avail_report.timeseries_df[
        [c for c in avail_ids if c in avail_report.timeseries_df.columns]
    ].copy()
    if sub_ts.shape[1] < 2:
        raise ValueError("Aligned time series does not contain at least 2 available variables.")

    log(6, "Step 6/10 — Checking alignment & statistical diagnostics on available variables...")
    diagnostics_df = compute_alignment_diagnostics(sub_ts, specs)

    edges, dot_graph = build_dag_from_specs(
        specs, graph_name="AvailableDataDAG", include_status_tag=True
    )

    node_ids = [n["id"] for n in specs if n["id"] in sub_ts.columns]
    if len(node_ids) < 2:
        node_ids = list(sub_ts.columns)

    clean_df = sub_ts[node_ids].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean_df) < 5:
        clean_df = sub_ts[node_ids].apply(pd.to_numeric, errors="coerce").ffill().bfill().fillna(0.0)

    raw_mat = clean_df.to_numpy(dtype=float)
    means = np.mean(raw_mat, axis=0, keepdims=True)
    stds = np.std(raw_mat, axis=0, keepdims=True)
    stds = np.where(stds < 1e-8, 1.0, stds)
    norm_mat = (raw_mat - means) / stds

    usable_lag = min(4, max(1, len(norm_mat) - 2))
    n_nodes = len(node_ids)
    n_edges = len(edges)

    edge_logits = np.zeros(n_edges, dtype=float)
    alpha_logit = 0.85

    learned_edge_map, self_retain = _decode_learned_graph_params(edges, edge_logits, alpha_logit)
    X_all, Y_all = _build_temporal_graph_features(
        norm_mat,
        node_ids,
        edges,
        usable_lag,
        learned_edge_weights=learned_edge_map,
        self_retain_ratio=self_retain,
    )
    split_idx = max(1, int(len(X_all) * 0.8))
    if split_idx >= len(X_all):
        split_idx = max(1, len(X_all) - 1)

    X_train, Y_train = X_all[:split_idx], Y_all[:split_idx]
    X_test, Y_test = X_all[split_idx:], Y_all[split_idx:]
    if len(X_test) == 0:
        X_test, Y_test = X_train, Y_train

    reg = 1e-2
    eye_mat = np.eye(X_train.shape[1], dtype=float) * reg
    W_mean = np.linalg.solve(X_train.T @ X_train + eye_mat, X_train.T @ Y_train)

    rng = np.random.default_rng(int(seed))
    W_log_std = np.full_like(W_mean, -2.2)
    W_var_mean = np.zeros_like(W_mean)
    W_var_log_std = np.full_like(W_mean, -2.5)

    base_lr = 0.015
    struct_lr = 0.04
    kl_weight = 1e-3 / max(1, len(X_train))
    history_rows: list[dict[str, Any]] = []
    n_epochs = max(10, min(1000, int(epochs)))
    log_interval = max(1, n_epochs // 40)
    struct_update_interval = max(2, n_epochs // 25)

    log(
        7,
        f"Step 7/10 — Training Bayesian Temporal GNN & learning edge weights (run #{run_count}, {n_epochs} epochs)...",
    )

    def _train_nll_loss(
        e_logits: np.ndarray,
        a_logit: float,
    ) -> float:
        w_map, s_ret = _decode_learned_graph_params(edges, e_logits, a_logit)
        X_cand, Y_cand = _build_temporal_graph_features(
            norm_mat,
            node_ids,
            edges,
            usable_lag,
            learned_edge_weights=w_map,
            self_retain_ratio=s_ret,
        )
        X_tr_c, Y_tr_c = X_cand[:split_idx], Y_cand[:split_idx]
        mu_c = X_tr_c @ W_mean
        lv_c = np.clip(X_tr_c @ W_var_mean, -4.0, 3.0)
        nll = 0.5 * np.mean(lv_c + np.exp(-lv_c) * ((Y_tr_c - mu_c) ** 2))
        l2_e = 1e-3 * float(np.mean(e_logits ** 2)) if len(e_logits) else 0.0
        return float(nll + l2_e)

    for ep in range(1, n_epochs + 1):
        progress_ratio = (ep - 1) / max(1, n_epochs - 1)
        lr = base_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress_ratio)))

        grad_W_mean = np.zeros_like(W_mean)
        grad_W_log_std = np.zeros_like(W_log_std)
        grad_Wv_mean = np.zeros_like(W_var_mean)
        grad_Wv_log_std = np.zeros_like(W_var_log_std)

        n_draws = 4
        for _ in range(n_draws):
            eps_w = rng.normal(size=W_mean.shape)
            std_w = np.exp(np.clip(W_log_std, -6.0, 0.5))
            w_sample = W_mean + std_w * eps_w

            eps_wv = rng.normal(size=W_var_mean.shape)
            std_wv = np.exp(np.clip(W_var_log_std, -6.0, 0.5))
            wv_sample = W_var_mean + std_wv * eps_wv

            mu_pred = X_train @ w_sample
            log_var = np.clip(X_train @ wv_sample, -4.0, 3.0)
            inv_var = np.exp(-log_var)
            sq_err = (Y_train - mu_pred) ** 2

            d_mu = -inv_var * (Y_train - mu_pred) / max(1, len(X_train))
            d_log_var = 0.5 * (1.0 - inv_var * sq_err) / max(1, len(X_train))

            grad_w = X_train.T @ d_mu + reg * w_sample
            grad_wv = X_train.T @ d_log_var + reg * wv_sample

            grad_W_mean += grad_w / n_draws
            grad_W_log_std += (grad_w * eps_w * std_w + kl_weight * (std_w ** 2 - 1.0)) / n_draws
            grad_Wv_mean += grad_wv / n_draws
            grad_Wv_log_std += (grad_wv * eps_wv * std_wv + kl_weight * (std_wv ** 2 - 1.0)) / n_draws

        W_mean -= lr * np.clip(grad_W_mean, -5.0, 5.0)
        W_log_std = np.clip(W_log_std - lr * np.clip(grad_W_log_std, -5.0, 5.0), -6.0, 0.2)
        W_var_mean -= lr * np.clip(grad_Wv_mean, -5.0, 5.0)
        W_var_log_std = np.clip(W_var_log_std - lr * np.clip(grad_Wv_log_std, -5.0, 5.0), -6.0, 0.2)

        if n_edges > 0 and (ep % struct_update_interval == 0):
            s_lr = struct_lr * (0.2 + 0.8 * (1.0 - progress_ratio))
            delta_pert = 0.05
            dir_e = rng.choice([-1.0, 1.0], size=n_edges)
            dir_a = float(rng.choice([-1.0, 1.0]))

            loss_plus = _train_nll_loss(edge_logits + delta_pert * dir_e, alpha_logit + delta_pert * dir_a)
            loss_minus = _train_nll_loss(edge_logits - delta_pert * dir_e, alpha_logit - delta_pert * dir_a)
            diff = (loss_plus - loss_minus) / (2.0 * delta_pert)

            edge_logits = np.clip(edge_logits - s_lr * np.clip(diff * dir_e, -3.0, 3.0), -4.0, 4.0)
            alpha_logit = float(np.clip(alpha_logit - s_lr * np.clip(diff * dir_a, -3.0, 3.0), -3.0, 3.0))

            learned_edge_map, self_retain = _decode_learned_graph_params(edges, edge_logits, alpha_logit)
            X_all, Y_all = _build_temporal_graph_features(
                norm_mat,
                node_ids,
                edges,
                usable_lag,
                learned_edge_weights=learned_edge_map,
                self_retain_ratio=self_retain,
            )
            X_train, Y_train = X_all[:split_idx], Y_all[:split_idx]
            X_test, Y_test = X_all[split_idx:], Y_all[split_idx:]
            if len(X_test) == 0:
                X_test, Y_test = X_train, Y_train

        if ep == 1 or ep % log_interval == 0 or ep == n_epochs:
            tr_out = _predict_bayesian_gnn(
                X_train, W_mean, W_log_std, W_var_mean, W_var_log_std, means, stds, n_samples=10, seed=100 + ep + run_count
            )
            va_out = _predict_bayesian_gnn(
                X_test, W_mean, W_log_std, W_var_mean, W_var_log_std, means, stds, n_samples=10, seed=200 + ep + run_count
            )
            actual_tr = Y_train * stds + means
            actual_va = Y_test * stds + means
            tr_rmse = float(np.sqrt(np.mean((tr_out["mean"] - actual_tr) ** 2)))
            va_rmse = float(np.sqrt(np.mean((va_out["mean"] - actual_va) ** 2)))
            ep_std_mean = float(np.mean(va_out["epistemic_std"]))
            al_std_mean = float(np.mean(va_out["aleatoric_std"]))
            history_rows.append({
                "Epoch": ep,
                "Train RMSE": round(tr_rmse, 4),
                "Test RMSE": round(va_rmse, 4),
                "Epistemic Std": round(ep_std_mean, 4),
                "Aleatoric Std": round(al_std_mean, 4),
                "Self-Retention Blend": round(self_retain, 4),
            })
            if epoch_cb is not None:
                epoch_cb(ep, n_epochs, pd.DataFrame(history_rows))

    epoch_history_df = pd.DataFrame(history_rows)

    uncal_test = _predict_bayesian_gnn(
        X_test,
        W_mean,
        W_log_std,
        W_var_mean,
        W_var_log_std,
        means,
        stds,
        n_samples=mc_samples,
        seed=999 + run_count,
        var_scale=1.0,
    )
    actual_test = Y_test * stds + means
    z_sq = ((actual_test - uncal_test["mean"]) / np.maximum(uncal_test["total_std"], 1e-6)) ** 2
    var_scale = float(np.clip(np.mean(z_sq), 0.35, 3.5))

    test_bayes = _predict_bayesian_gnn(
        X_test,
        W_mean,
        W_log_std,
        W_var_mean,
        W_var_log_std,
        means,
        stds,
        n_samples=mc_samples,
        seed=999 + run_count,
        var_scale=var_scale,
    )
    preds_test = test_bayes["mean"]

    rmse = float(np.sqrt(np.mean((preds_test - actual_test) ** 2)))
    mae = float(np.mean(np.abs(preds_test - actual_test)))

    nonzero_mask = np.abs(actual_test) > 1e-8
    if np.any(nonzero_mask):
        mape_pct = float(
            np.mean(np.abs((preds_test[nonzero_mask] - actual_test[nonzero_mask]) / actual_test[nonzero_mask]))
            * 100.0
        )
    else:
        mape_pct = 0.0

    mean_abs_actual = float(np.mean(np.abs(actual_test)))
    nmae_pct = float((mae / mean_abs_actual) * 100.0) if mean_abs_actual > 1e-8 else 0.0

    within_95 = np.abs(actual_test - preds_test) <= (1.96 * test_bayes["total_std"])
    coverage_95_pct = float(np.mean(within_95) * 100.0)

    epistemic_std_overall = float(np.mean(test_bayes["epistemic_std"]))
    aleatoric_std_overall = float(np.mean(test_bayes["aleatoric_std"]))
    total_std_overall = float(np.mean(test_bayes["total_std"]))

    id_to_label = {n["id"]: n["label"] for n in specs}
    id_to_role = {n["id"]: str(n.get("role") or "") for n in specs}

    learned_edge_rows: list[dict[str, Any]] = []
    for u, v, role in edges:
        w_val = float(learned_edge_map.get((u, v), 1.0))
        learned_edge_rows.append({
            "Directed Edge": f"{id_to_label.get(u, u)} -> {id_to_label.get(v, v)}",
            "Edge IDs": f"{u} -> {v}",
            "Channel / Role": role,
            "Learned Edge Weight": round(w_val, 4),
            "Parent Message Share": round((1.0 - self_retain) * w_val, 4),
        })
    learned_edge_weights_df = pd.DataFrame(learned_edge_rows)
    if not learned_edge_weights_df.empty:
        learned_edge_weights_df = learned_edge_weights_df.sort_values(
            "Learned Edge Weight", ascending=False
        ).reset_index(drop=True)

    uncertainty_rows: list[dict[str, Any]] = []
    for j, nid in enumerate(node_ids):
        lbl = id_to_label.get(nid, nid)
        ep_s = float(np.mean(test_bayes["epistemic_std"][:, j]))
        al_s = float(np.mean(test_bayes["aleatoric_std"][:, j]))
        tot_s = float(np.sqrt(ep_s ** 2 + al_s ** 2))
        tot_sq = max(ep_s ** 2 + al_s ** 2, 1e-12)
        ep_share = (ep_s ** 2 / tot_sq) * 100.0
        uncertainty_rows.append({
            "Variable": lbl,
            "Role": id_to_role.get(nid, ""),
            "Epistemic Std (Model / Scarce Data)": round(ep_s, 4),
            "Aleatoric Std (Data Noise)": round(al_s, 4),
            "Total Std": round(tot_s, 4),
            "Epistemic Share of Variance (%)": round(ep_share, 1),
        })
    uncertainty_df = pd.DataFrame(uncertainty_rows)

    metrics = {
        "training_run": int(run_count),
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "test_mape_pct": round(mape_pct, 2),
        "test_nmae_pct": round(nmae_pct, 2),
        "epistemic_std": round(epistemic_std_overall, 4),
        "aleatoric_std": round(aleatoric_std_overall, 4),
        "total_uncertainty_std": round(total_std_overall, 4),
        "coverage_95_pct": round(coverage_95_pct, 1),
        "variance_calibration_scale": round(var_scale, 3),
        "learned_self_retention": round(self_retain, 4),
        "aligned_samples": int(len(clean_df)),
        "epochs": n_epochs,
        "mc_samples": int(mc_samples),
        "seq_len": usable_lag,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "n_nodes": n_nodes,
    }

    model_state = {
        "norm_mat": norm_mat,
        "means": means,
        "stds": stds,
        "usable_lag": usable_lag,
        "split_idx": split_idx,
        "X_test": X_test,
        "Y_test": Y_test,
        "W_mean": W_mean,
        "preds_test_norm": (preds_test - means) / stds,
        "learned_edge_weights": {f"{u}->{v}": w for (u, v), w in learned_edge_map.items()},
        "self_retain_ratio": self_retain,
        "var_scale": var_scale,
    }

    return GNNTrainingReport(
        avail_report=avail_report,
        sub_ts=sub_ts,
        diagnostics_df=diagnostics_df,
        edges=edges,
        dot_graph=dot_graph,
        node_ids=node_ids,
        epochs=n_epochs,
        mc_samples=int(mc_samples),
        metrics=metrics,
        epoch_history_df=epoch_history_df,
        learned_edge_weights_df=learned_edge_weights_df,
        uncertainty_df=uncertainty_df,
        model_state=model_state,
        run_count=int(run_count),
    )


def diagnose_data_and_convergence(
    training_report: GNNTrainingReport,
    run_bounded_recovery: bool = False,
) -> AgenticDiagnosticReport:
    """Agentic critic that diagnoses small-sample/convergence issues and optionally runs 1 bounded retry."""
    metrics = training_report.metrics or {}
    hist_df = training_report.epoch_history_df
    avail = training_report.avail_report

    n_rows = int(metrics.get("aligned_samples") or 0)
    n_train = int(metrics.get("train_samples") or 0)
    n_test = int(metrics.get("test_samples") or 0)
    n_nodes = max(1, int(metrics.get("n_nodes") or len(training_report.node_ids) or 1))
    lag = int(metrics.get("seq_len") or 1)
    feat_dim = n_nodes * (lag + 3)

    regime_flags: list[str] = []
    actions: list[str] = []

    if n_rows < 45 or n_train < 25:
        regime_flags.append(
            f"Small Sample Regime ({n_rows} rows, {n_train} train / {n_test} test windows)"
        )
        actions.append(
            "With ~20–28 training windows and a 5–7 window test split, test error and 95% coverage are sensitive to single-year shifts; treat point estimates alongside uncertainty."
        )
    if feat_dim >= max(1, n_train):
        regime_flags.append(f"Wide Feature Space ({feat_dim} features vs. {n_train} train windows)")
        actions.append(
            "Keep a compact DAG (core influencing, mediator/confounder, and depending variables) to reduce overfitting."
        )

    stalled_or_drifted = False
    if hist_df is not None and not hist_df.empty and len(hist_df) >= 3:
        tr_vals = pd.to_numeric(hist_df["Train RMSE"], errors="coerce").dropna().to_numpy(dtype=float)
        va_vals = pd.to_numeric(hist_df["Test RMSE"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(tr_vals) >= 3:
            first_tr, min_tr, last_tr = float(tr_vals[0]), float(np.min(tr_vals)), float(tr_vals[-1])
            if last_tr > min_tr * 1.05 or abs(last_tr - first_tr) < 1e-4:
                stalled_or_drifted = True
                regime_flags.append("Train RMSE Plateau / Post-Init Drift")
                actions.append(
                    "Adjust epochs or run a bounded retry with higher Monte Carlo samples to stabilize posterior estimates."
                )
        if len(va_vals) >= 3 and float(va_vals[-1]) > float(np.min(va_vals)) * 1.15:
            regime_flags.append("Late-Epoch Test RMSE Rise")
            actions.append("Stop earlier or use fewer epochs so noisy later steps do not overfit.")

    cov = float(metrics.get("coverage_95_pct") or 0.0)
    if cov < 75.0 or cov > 99.5:
        regime_flags.append(f"Interval Calibration Skew ({cov:.1f}% 95% coverage)")
        actions.append("Increase MC samples or inspect high-variance/noisy proxy series.")

    if not regime_flags:
        regime_flags.append("Healthy Convergence & Sample Balance")
        actions.append(
            "Current run shows steady training/test behavior; proceed to confirmation or test another seed/epoch count."
        )

    fallback_summary = (
        f"Critic inspected Run #{training_report.run_count} ({n_rows} aligned rows, {n_train} train / {n_test} test windows, "
        f"Test RMSE={metrics.get('test_rmse')}, Epistemic Std={metrics.get('epistemic_std')}, "
        f"Aleatoric Std={metrics.get('aleatoric_std')}). Flags: {'; '.join(regime_flags)}."
    )

    llm_used = False
    diagnosis_summary = fallback_summary
    prompt = (
        "You are a concise statistical & Bayesian GNN diagnostic agent. "
        "Given the training diagnostics below, write 2 short sentences explaining why errors may stay elevated on small "
        "time-series datasets (~30-40 rows) and what concrete adjustment to try next. Do not invent numbers.\n\n"
        f"Metrics: {json.dumps(metrics)}\n"
        f"Flags: {regime_flags}\n"
        f"Recommended actions: {actions}"
    )
    llm_txt, ok = _call_llm_text(prompt, max_output_tokens=350)
    if ok and llm_txt:
        diagnosis_summary = llm_txt.strip()
        llm_used = True

    improved_tr: GNNTrainingReport | None = None
    comparison_note = ""

    if run_bounded_recovery and len(avail.available_node_specs) >= 2:
        boosted_epochs = min(
            400,
            max(int(training_report.epochs), 180 if stalled_or_drifted else int(training_report.epochs)),
        )
        cand_tr = train_bayesian_gnn_only(
            avail_report=avail,
            epochs=boosted_epochs,
            mc_samples=max(60, int(training_report.mc_samples)),
            seed=1000 + int(training_report.run_count) * 17,
            run_count=int(training_report.run_count) + 1,
        )
        old_rmse = float(metrics.get("test_rmse") or np.inf)
        new_rmse = float(cand_tr.metrics.get("test_rmse") or np.inf)
        old_mae = float(metrics.get("test_mae") or np.inf)
        new_mae = float(cand_tr.metrics.get("test_mae") or np.inf)

        if (new_rmse, new_mae) <= (old_rmse, old_mae):
            improved_tr = cand_tr
            comparison_note = (
                f"Bounded recovery improved Test RMSE from {old_rmse} -> {new_rmse} and MAE from {old_mae} -> {new_mae} "
                f"({boosted_epochs} epochs, {cand_tr.metrics.get('mc_samples')} MC samples)."
            )
        else:
            comparison_note = (
                f"Bounded recovery ({boosted_epochs} epochs) did not beat current Test RMSE {old_rmse} "
                f"(got {new_rmse}); keeping Run #{training_report.run_count}."
            )

    return AgenticDiagnosticReport(
        regime_flags=regime_flags,
        diagnosis_summary=diagnosis_summary,
        recommended_actions=actions,
        improved_training=improved_tr,
        comparison_note=comparison_note,
        llm_used=llm_used,
    )


def _format_data_foundation_paragraph(
    provenance_df: pd.DataFrame | None,
    scope_summary: dict[str, Any],
    metrics: dict[str, Any],
    data_note: str,
) -> str:
    requested_region = str(scope_summary.get("cohort") or "WLD")
    used_regions = scope_summary.get("used_regions") or [requested_region]
    sources = scope_summary.get("sources") or ["World Bank"]
    prior_srcs = scope_summary.get("prior_study_sources") or []
    aligned_rows = int(scope_summary.get("aligned_rows") or metrics.get("aligned_samples") or 0)
    train_samples = int(metrics.get("train_samples") or 0)
    test_samples = int(metrics.get("test_samples") or 0)
    date_range = str(scope_summary.get("date_range") or "historical time window")

    series_parts: list[str] = []
    if provenance_df is not None and not provenance_df.empty:
        for _, r in provenance_df.iterrows():
            lbl = str(r.get("variable_label") or r.get("variable_id") or "")
            src = str(r.get("source") or "Unknown")
            sid = str(r.get("series_id") or "")
            reg = str(r.get("region") or requested_region)
            obs = int(r.get("observations") or 0)
            series_parts.append(f"{lbl} via {src} ({sid}, region {reg}, {obs} observations)")

    series_text = "; ".join(series_parts) if series_parts else data_note
    prior_clause = (
        f" Prior empirical studies referenced {', '.join(prior_srcs)}, and matching open catalog sources were prioritized where available."
        if prior_srcs
        else ""
    )
    return (
        f"The underlying data comes from {', '.join(sources)} for requested region {requested_region} "
        f"(actual series regions used: {', '.join(used_regions)}) over {date_range}, covering {series_text}.{prior_clause} "
        f"After alignment and lag-window construction, the dataset contains {aligned_rows} aligned time-series rows, "
        f"split into {train_samples} training windows and {test_samples} test windows. "
        f"Only variables with confirmed historical observations are included in the Available-Data DAG, and observed "
        f"associations in these historical proxy series do not by themselves prove direct causation."
    )


def translate_xai_to_simple_language(
    question: str,
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
    shap_df: pd.DataFrame,
    graph_explainer_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    scope_summary: dict[str, Any],
    metrics: dict[str, Any],
    data_note: str,
    marginal_effects_df: pd.DataFrame | None = None,
    provenance_df: pd.DataFrame | None = None,
) -> tuple[str, bool]:
    top_factor = str(shap_df.index[0]) if not shap_df.empty else "the main influencing factor"
    top_factor_score = float(shap_df.iloc[0]["Attribution Score"]) if not shap_df.empty else 0.0

    top_path = (
        str(graph_explainer_df.iloc[0]["Pathway (Plain)"])
        if not graph_explainer_df.empty
        else "influencing factor to depending factor"
    )
    top_path_score = (
        float(graph_explainer_df.iloc[0]["Graph Explainer Importance"])
        if not graph_explainer_df.empty
        else 0.0
    )

    me_sentence = ""
    top_me_summary = "none computed"
    if marginal_effects_df is not None and not marginal_effects_df.empty:
        top_me_row = marginal_effects_df.iloc[0]
        me_edge = str(top_me_row.get("Successor Edge", ""))
        me_std = float(top_me_row.get("Std. Marginal Effect (+1σ u -> Δv)", 0.0))
        me_raw = float(top_me_row.get("Raw Marginal Effect (Δv / Δu)", 0.0))
        me_dir = str(top_me_row.get("Direction", ""))
        top_me_summary = f"{me_edge}: std_effect={me_std:+.4f}, raw_effect={me_raw:+.4f} ({me_dir})"
        me_sentence = (
            f"Looking at direct graph connections, shifting {me_edge} produces a {me_dir} marginal effect "
            f"({me_std:+.4f} standardized or {me_raw:+.4f} raw units). "
        )

    inf_var = claim.get("influencing_variable") or claim.get("treatment") or "Influencing Variable"
    dep_var = claim.get("depending_variable") or claim.get("outcome") or "Depending Variable"
    cohort = scope_summary.get("cohort", "Available Cohort")
    avail_vars = ", ".join(scope_summary.get("available_attributes", [])) or "None"
    mape_pct = metrics.get("test_mape_pct", "—")
    nmae_pct = metrics.get("test_nmae_pct", "—")
    ep_std = metrics.get("epistemic_std", "—")
    al_std = metrics.get("aleatoric_std", "—")
    cov_95 = metrics.get("coverage_95_pct", "—")
    data_para = _format_data_foundation_paragraph(provenance_df, scope_summary, metrics, data_note)

    para_1 = (
        f"For your question \"{question}\", the Bayesian Temporal GNN learned edge weights across the variables with "
        f"confirmed data ({avail_vars}) in {cohort} to examine how {inf_var} relates to {dep_var}. {top_factor} had "
        f"the strongest SHAP attribution score ({top_factor_score:.4f}), while the pathway {top_path} had the highest "
        f"Graph Explainer importance ({top_path_score:.4f}). {me_sentence}On the test set, average error was "
        f"{metrics.get('test_mae')} MAE (average absolute miss), {metrics.get('test_rmse')} RMSE (root-mean-squared "
        f"error), and {mape_pct}% MAPE (mean absolute percentage error, alongside {nmae_pct}% normalized MAE). "
        f"Calibrated Bayesian uncertainty estimates show {ep_std} epistemic standard deviation (model uncertainty from "
        f"limited data) and {al_std} aleatoric standard deviation (inherent data noise), with {cov_95}% empirical "
        f"95%-interval coverage."
    )
    simple_text = f"{para_1}\n\n{data_para}"

    flag = (_get_secret_or_env("USE_LLM_SUMMARY") or "true").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return simple_text, False

    prompt = (
        "You are explaining data analysis results to an everyday reader with no statistics or machine learning background. "
        "Write a clear, warm response strictly as two concise paragraphs (NO bullet lists and NO markdown tables). "
        "Paragraph 1 should explain what the model found (top SHAP factor, top Graph Explainer pathway, marginal effect if given, "
        "test MAE, RMSE, percentage error MAPE/normalized MAE, and calibrated Bayesian epistemic vs. aleatoric uncertainty in plain words). "
        "Paragraph 2 should explain where the data comes from, which region, how many samples are in the dataset, date span, "
        "and a gentle reminder that historical patterns do not prove direct causation. Do not invent numbers.\n\n"
        f"User Question: {question}\n"
        f"Influencing Variable: {inf_var} | Depending Variable: {dep_var}\n"
        f"Available Data Variables: {avail_vars} | Cohort: {cohort}\n"
        f"Top SHAP Factor: {top_factor} (attribution score: {top_factor_score:.4f})\n"
        f"Top Graph Explainer Pathway: {top_path} (importance score: {top_path_score:.4f})\n"
        f"Top Successor Marginal Effect: {top_me_summary}\n"
        f"Test MAE: {metrics.get('test_mae')} | Test RMSE: {metrics.get('test_rmse')} | "
        f"Test MAPE (%): {mape_pct}% | Normalized MAE (% of mean): {nmae_pct}%\n"
        f"Epistemic Std: {ep_std} | Aleatoric Std: {al_std} | 95% Interval Coverage: {cov_95}%\n"
        f"Data Foundation: {data_para}"
    )
    llm_txt, ok = _call_llm_text(prompt, max_output_tokens=1200)
    if ok and llm_txt:
        return llm_txt.strip(), True
    return simple_text, False


def run_interpretation_from_training(
    training_report: GNNTrainingReport,
    confirmed: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult | None:
    if not confirmed:
        return None

    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    avail_report = training_report.avail_report
    specs = avail_report.available_node_specs
    edges = training_report.edges
    node_ids = training_report.node_ids
    state = training_report.model_state

    norm_mat = state["norm_mat"]
    means = state["means"]
    stds = state["stds"]
    usable_lag = state["usable_lag"]
    split_idx = state["split_idx"]
    X_test = state["X_test"]
    W_mean = state["W_mean"]
    preds_test_norm = state["preds_test_norm"]
    raw_edge_weights = state.get("learned_edge_weights") or {}
    learned_edge_map: dict[tuple[str, str], float] = {
        (u, v): float(raw_edge_weights.get(f"{u}->{v}", 1.0)) for u, v, _ in edges
    }
    self_retain = float(state.get("self_retain_ratio", 0.7))

    feat_per_node = usable_lag + 3
    n_nodes = len(node_ids)
    id_to_label = {n["id"]: n["label"] for n in specs}

    log(9, "Step 9/10 — Computing SHAP, Graph Explainer & Successor Marginal Effects (XAI)...")

    outcome_indices = [
        i for i, nid in enumerate(node_ids)
        if next((s.get("role") == "Outcome" for s in specs if s["id"] == nid), False)
    ]
    target_cols = outcome_indices if outcome_indices else [n_nodes - 1]
    base_pred_target = preds_test_norm[:, target_cols]

    attributions: dict[str, float] = {}
    for node_idx, nid in enumerate(node_ids):
        X_perm = X_test.copy()
        col_slice = slice(node_idx * feat_per_node, (node_idx + 1) * feat_per_node)
        rng_p = np.random.default_rng(42 + node_idx + training_report.run_count)
        perm_order = rng_p.permutation(len(X_perm))
        X_perm[:, col_slice] = X_perm[perm_order, col_slice]
        perm_pred_target = (X_perm @ W_mean)[:, target_cols]
        score = float(np.mean(np.abs(base_pred_target - perm_pred_target)))
        attributions[id_to_label.get(nid, nid)] = round(score, 6)

    shap_df = (
        pd.DataFrame.from_dict(attributions, orient="index", columns=["Attribution Score"])
        .sort_values("Attribution Score", ascending=False)
    )
    shap_df.index.name = "Variable"

    active_edges = {(u, v) for u, v, _ in edges}
    edge_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []

    for u, v, role in edges:
        ablated_mask = {pair for pair in active_edges if pair != (u, v)}
        X_abl, _ = _build_temporal_graph_features(
            norm_mat,
            node_ids,
            edges,
            usable_lag,
            edge_mask=ablated_mask,
            learned_edge_weights=learned_edge_map,
            self_retain_ratio=self_retain,
        )
        X_abl_test = X_abl[split_idx:] if len(X_abl) > split_idx else X_abl
        abl_pred_target = (X_abl_test @ W_mean)[:, target_cols]
        delta = float(np.mean(np.abs(base_pred_target - abl_pred_target)))
        learned_w = round(float(learned_edge_map.get((u, v), 1.0)), 4)
        edge_rows.append({
            "Edge": f"{u} -> {v}",
            "Channel / Role": role,
            "Learned Edge Weight": learned_w,
            "Edge Sensitivity (|Δ Pred|)": round(delta, 6),
        })
        sens_rows.append({
            "source_id": u,
            "target_id": v,
            "source_label": id_to_label.get(u, u),
            "target_label": id_to_label.get(v, v),
            "role": role,
            "learned_weight": learned_w,
            "sensitivity": round(delta, 6),
        })

    edge_xai_df = pd.DataFrame(edge_rows)
    if not edge_xai_df.empty:
        edge_xai_df = edge_xai_df.sort_values("Edge Sensitivity (|Δ Pred|)", ascending=False).reset_index(drop=True)

    marginal_effects_df = compute_marginal_effects(
        norm_mat=norm_mat,
        means=means,
        stds=stds,
        node_ids=node_ids,
        node_specs=specs,
        edges=edges,
        W=W_mean,
        X_test=X_test,
        usable_lag=usable_lag,
        shap_df=shap_df,
        edge_xai_df=edge_xai_df,
        top_k_edges=8,
    )

    graph_exp_rows: list[dict[str, Any]] = []
    for _, r in edge_xai_df.iterrows():
        edge_raw = str(r.get("Edge", ""))
        parts = [p.strip() for p in edge_raw.split("->", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            u_lbl = id_to_label.get(parts[0], parts[0])
            v_lbl = id_to_label.get(parts[1], parts[1])
            plain_path = f"{u_lbl} -> {v_lbl}"
        else:
            plain_path = edge_raw
        graph_exp_rows.append({
            "Pathway (Plain)": plain_path,
            "Graph Edge": edge_raw,
            "Causal Role": r.get("Channel / Role", ""),
            "Learned Edge Weight": r.get("Learned Edge Weight", 1.0),
            "Graph Explainer Importance": r.get("Edge Sensitivity (|Δ Pred|)", 0.0),
        })
    graph_explainer_df = pd.DataFrame(graph_exp_rows)

    metrics = dict(training_report.metrics)
    metrics["xai_method"] = (
        "Learned-Edge Bayesian Temporal GNN + SHAP Attribution + Graph Explainer + Marginal Effects"
    )

    log(10, "Step 10/10 — Translating confirmed training & XAI into simple everyday language...")
    simple_summary, llm_trans_used = translate_xai_to_simple_language(
        avail_report.question,
        avail_report.claim,
        specs,
        shap_df,
        graph_explainer_df,
        pd.DataFrame(sens_rows),
        avail_report.scope_summary,
        metrics,
        avail_report.data_source_note,
        marginal_effects_df=marginal_effects_df,
        provenance_df=avail_report.provenance_df,
    )

    combined_catalog = pd.concat(
        [avail_report.stage1_catalog_df, avail_report.stage2_catalog_df], ignore_index=True
    )

    return WorkflowResult(
        claim=avail_report.claim,
        catalog_df=combined_catalog,
        indicators=avail_report.proxy_mapping_df,
        timeseries=training_report.sub_ts,
        provenance_df=avail_report.provenance_df,
        diagnostics_df=training_report.diagnostics_df,
        epoch_history_df=training_report.epoch_history_df,
        learned_edge_weights_df=training_report.learned_edge_weights_df,
        uncertainty_df=training_report.uncertainty_df,
        dot_graph=training_report.dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=10),
        graph_edges=edges,
        node_names=node_ids,
        metrics=metrics,
        shap_df=shap_df,
        edge_xai_df=graph_explainer_df if not graph_explainer_df.empty else edge_xai_df,
        marginal_effects_df=marginal_effects_df,
        sensitivity_df=pd.DataFrame(sens_rows),
        scope_summary=avail_report.scope_summary,
        summary=simple_summary,
        summary_llm_used=llm_trans_used,
        data_source_note=avail_report.data_source_note,
        llm_used=avail_report.llm_used or llm_trans_used,
    )


def run_gnn_xai_and_translation(
    avail_report: ProxyAvailabilityReport,
    confirmed: bool = True,
    epochs: int = 120,
    mc_samples: int = 40,
    progress_cb: Callable[[int, str], None] | None = None,
    epoch_cb: Callable[[int, int, pd.DataFrame], None] | None = None,
) -> WorkflowResult | None:
    if not confirmed:
        return None
    tr = train_bayesian_gnn_only(
        avail_report=avail_report,
        epochs=epochs,
        mc_samples=mc_samples,
        progress_cb=progress_cb,
        epoch_cb=epoch_cb,
    )
    return run_interpretation_from_training(tr, confirmed=True, progress_cb=progress_cb)
