from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from io import StringIO
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn


STEP_DEFINITIONS: list[tuple[int, str, str]] = [
    (1, "Claim Parsing", "Extract treatment, outcome, region, horizon & search terms"),
    (2, "Catalog Discovery", "Search FRED, Eurostat, World Bank & OWID catalogs for real series"),
    (3, "Grounded Variables", "Select roles & indicators anchored in discovered data/proxies"),
    (4, "Data & Provenance", "Fetch live series on a single consistent cohort & flag mismatches/synthetic"),
    (5, "Alignment Diagnostics", "Check sample overlap, stationarity & linear lead-lag baselines"),
    (6, "Causal DAG", "Build directed graph & validate acyclicity"),
    (7, "Temporal GNN", "Train time-aware PyTorch GNN on N nodes"),
    (8, "XAI & Sensitivity", "Compute node/edge attribution & real-vs-synthetic sensitivity"),
    (9, "Synthesis", "Scope verdict to available cohort region/attributes & causal caveats"),
]

_WB_INDICATOR_CACHE: list[tuple[str, str]] | None = None

_CACHE_TTL_SECONDS = 3600.0
_FRED_SEARCH_CACHE: dict[tuple[str, int], tuple[float, list[dict[str, str]]]] = {}
_WB_CACHE_TS: float = 0.0


_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "has", "have", "how", "in", "into", "is",
    "it", "its", "lead", "leads", "led", "of", "on", "or", "rate", "rates",
    "the", "their", "there", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would",
}

_EU_COUNTRIES: dict[str, str] = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "HR": "Croatia",
    "CY": "Cyprus", "CZ": "Czechia", "DK": "Denmark", "EE": "Estonia",
    "FI": "Finland", "FR": "France", "DE": "Germany", "EL": "Greece",
    "GR": "Greece", "HU": "Hungary", "IE": "Ireland", "IT": "Italy",
    "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "MT": "Malta",
    "NL": "Netherlands", "PL": "Poland", "PT": "Portugal", "RO": "Romania",
    "SK": "Slovakia", "SI": "Slovenia", "ES": "Spain", "SE": "Sweden",
    "EU": "European Union", "EU27": "European Union", "EURO": "Euro area",
}

_OWID_CATALOG: list[tuple[str, str, set[str]]] = [
    ("life-expectancy", "Life expectancy at birth (Our World in Data)", {"life", "expectancy", "mortality", "longevity", "health"}),
    ("child-mortality-igme", "Child mortality rate (Our World in Data)", {"child", "mortality", "infant", "death", "health"}),
    ("fertility-rate", "Fertility rate — children per woman (Our World in Data)", {"fertility", "birth", "births", "population", "demography"}),
    ("population-growth-rates", "Population growth rate (Our World in Data)", {"population", "growth", "demography", "demographic"}),
    ("share-of-population-urban", "Urban population share (Our World in Data)", {"urban", "urbanization", "city", "cities", "population"}),
    ("gdp-per-capita-worldbank", "GDP per capita (Our World in Data)", {"gdp", "income", "economy", "economic", "growth"}),
    ("unemployment-rate", "Unemployment rate (Our World in Data)", {"unemployment", "employment", "labor", "labour", "jobs"}),
    ("co2-per-capita", "CO2 emissions per capita (Our World in Data)", {"co2", "carbon", "emissions", "climate", "energy"}),
    ("share-of-electricity-renewables", "Share of electricity from renewables (Our World in Data)", {"renewable", "renewables", "electricity", "energy", "power"}),
    ("human-rights-index-vdem", "Human rights / democratic index (Our World in Data)", {"rights", "democracy", "governance", "institutions", "freedom"}),
]


@dataclass
class WorkflowResult:
    claim: dict[str, Any]
    catalog_df: pd.DataFrame
    indicators: pd.DataFrame
    timeseries: pd.DataFrame
    provenance_df: pd.DataFrame
    diagnostics_df: pd.DataFrame
    dot_graph: str
    step_graph_dot: str
    graph_edges: list[tuple[str, str, str]]
    node_names: list[str]
    metrics: dict[str, Any]
    shap_df: pd.DataFrame
    edge_xai_df: pd.DataFrame
    sensitivity_df: pd.DataFrame
    scope_summary: dict[str, Any]
    summary: str
    data_source_note: str
    llm_used: bool


def _get_secret_or_env(key: str, default: str = "") -> str:
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        val = str(st.secrets.get(key, "")).strip()
        if val:
            return val
    except Exception:
        pass
    return default


def _get_gemini_api_key() -> str:
    return (
        _get_secret_or_env("GEMINI_API_KEY", "")
        or _get_secret_or_env("GOOGLE_API_KEY", "")
    )


def _get_fred_api_key() -> str:
    return _get_secret_or_env("FRED_API_KEY", "")


def _redact_secret(text: str, api_key: str) -> str:
    cleaned = re.sub(r"([?&]key=)[^&\s]+", r"\1REDACTED", text)
    cleaned = re.sub(r"([?&]api_key=)[^&\s]+", r"\1REDACTED", cleaned)
    if api_key:
        cleaned = cleaned.replace(api_key, "REDACTED")
    return cleaned


_BLOCKED_OR_LEGACY_GEMINI_SUBSTRINGS: tuple[str, ...] = (
    "2.5",
    "1.5",
    "1.0",
    "vision",
    "embedding",
    "imagen",
    "veo",
    "lyria",
    "aqa",
)


def _is_supported_gemini_model_name(name: str) -> bool:
    low = name.strip().lower()
    if not low or "gemini" not in low:
        return False
    return not any(bad in low for bad in _BLOCKED_OR_LEGACY_GEMINI_SUBSTRINGS)


def _discover_gemini_models(api_key: str) -> list[str]:
    try:
        r = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=10,
        )
        r.raise_for_status()
        models = r.json().get("models", [])
        usable: list[str] = []
        for m in models:
            methods = m.get("supportedGenerationMethods", [])
            name = str(m.get("name", "")).removeprefix("models/")
            if "generateContent" in methods and _is_supported_gemini_model_name(name):
                usable.append(name)
        preferred = [
            n for n in usable if "flash" in n.lower() or "hydrogen" in n.lower() or "neon" in n.lower()
        ] + [
            n for n in usable if n not in [x for x in usable if "flash" in x.lower() or "hydrogen" in x.lower() or "neon" in x.lower()]
        ]
        return preferred[:5]
    except Exception:
        return []


def _get_gemini_models(api_key: str = "") -> list[str]:
    configured = _get_secret_or_env("GEMINI_MODEL", "")
    candidates = [
        m.strip()
        for m in [
            configured,
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-3.5-flash-lite",
        ]
        if m.strip() and _is_supported_gemini_model_name(m.strip())
    ]
    if api_key:
        candidates.extend(_discover_gemini_models(api_key))
    seen: list[str] = []
    for m in candidates:
        if m not in seen and _is_supported_gemini_model_name(m):
            seen.append(m)
    return seen


def _call_gemini(prompt: str, json_mode: bool = False) -> tuple[str | None, str | None]:
    api_key = _get_gemini_api_key()
    if not api_key:
        return None, "GEMINI_API_KEY not found in environment or Streamlit secrets."

    last_error: str | None = None
    for model_name in _get_gemini_models(api_key):
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            gen_cfg: dict[str, Any] = {"temperature": 0.1 if json_mode else 0.2}
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            r = requests.post(url, json=payload, timeout=10)
            r.raise_for_status()
            data = r.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            ).strip()
            if text:
                return text, None
            last_error = f"{model_name}: empty response from Gemini"
        except Exception as exc:
            last_error = f"{model_name}: {_redact_secret(str(exc), api_key)}"

    return None, last_error or "Unknown Gemini error"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    for candidate in (text, cleaned):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def _call_gemini_json(prompt: str) -> tuple[dict[str, Any] | None, str | None]:
    raw, err = _call_gemini(prompt, json_mode=True)
    if not raw:
        return None, err
    parsed = _extract_json_object(raw)
    if parsed is not None:
        return parsed, None
    preview = re.sub(r"\s+", " ", raw)[:120]
    return None, f"JSON parse error on response: {preview}"


def _call_gemini_text(prompt: str) -> tuple[str | None, str | None]:
    return _call_gemini(prompt, json_mode=False)


def build_pipeline_stepper_dot(active_step: int = 9) -> str:
    lines = [
        "digraph PipelineSteps {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=8];',
    ]
    for step_num, title, _ in STEP_DEFINITIONS:
        if step_num < active_step:
            fill, border = "#E6F4EA", "#1E8E3E"
        elif step_num == active_step:
            fill, border = "#E8F0FE", "#1A73E8"
        else:
            fill, border = "#F1F3F4", "#9AA0A6"
        lines.append(
            f'  s{step_num} [label="{step_num}. {title}", fillcolor="{fill}", color="{border}"];'
        )
    for i in range(1, len(STEP_DEFINITIONS)):
        lines.append(f"  s{i} -> s{i+1};")
    lines.append("}")
    return "\n".join(lines)


def _slug_node(label: str, fallback: str, used: set[str]) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", label.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = fallback
    base = cleaned[:14]
    cand = base
    idx = 2
    while cand in used:
        cand = f"{base[:11]}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def _extract_keywords(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[A-Za-z0-9]+", text.lower())
        if len(w) >= 3 and w not in _STOPWORDS
    ]


# ---------------------------------------------------------------------------
# Step 1: Generic Claim Parsing (Gemini + Rule Fallback)
# ---------------------------------------------------------------------------
def parse_claim(question: str) -> tuple[dict[str, Any], bool]:
    prompt = (
        "Parse this causal claim or research question and return strictly valid JSON with:\n"
        "- 'question': string\n"
        "- 'treatment': concise label for the proposed cause or intervention\n"
        "- 'outcome': concise label for the target outcome\n"
        "- 'region': concise region/country/ISO code mentioned or implied, else 'WLD'\n"
        "- 'horizon': concise time scope or 'Monthly'\n"
        "- 'search_terms': list of 3 to 6 concise empirical search keywords/phrases covering treatment, outcome, context & confounders\n"
        f"Input:\n{question}"
    )
    data, err = _call_gemini_json(prompt)
    if data and data.get("treatment") and data.get("outcome"):
        data.setdefault("question", question)
        data.setdefault("region", "WLD")
        data.setdefault("horizon", "Monthly")
        terms = data.get("search_terms")
        if not isinstance(terms, list) or not terms:
            data["search_terms"] = _extract_keywords(f"{data['treatment']} {data['outcome']} {question}")[:6]
        return data, True

    stripped = re.sub(
        r"^(does|do|did|is|are|was|were|can|could|will|would|should)\s+",
        "",
        question.strip(),
        flags=re.I,
    )
    parts = re.split(
        r"\b(?:necessarily\s+)?(?:lead|leads|led|cause|causes|caused|affect|affects|affected|impact|impacts|impacted|drive|drives|drove|increase|increases|decrease|decreases|führt\s+zu|bewirkt)\b",
        stripped,
        maxsplit=1,
        flags=re.I,
    )
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        treatment = re.sub(r"^(to|a|an|the)\s+", "", parts[0].strip(" ?.,"), flags=re.I)[:50]
        outcome = re.sub(r"^(to|a|an|the)\s+", "", parts[1].strip(" ?.,"), flags=re.I)[:50]
    else:
        treatment = re.sub(r"^(to|a|an|the)\s+", "", stripped.strip(" ?.,"), flags=re.I)[:50] or "Treatment"
        outcome = "Outcome"

    fallback: dict[str, Any] = {
        "question": question,
        "treatment": treatment,
        "outcome": outcome,
        "region": "WLD",
        "horizon": "Monthly",
        "search_terms": _extract_keywords(f"{treatment} {outcome} {question}")[:6],
    }
    if err:
        fallback["llm_error"] = err
    elif data is not None:
        fallback["llm_error"] = "Gemini JSON missing 'treatment' or 'outcome'."
    return fallback, False


# ---------------------------------------------------------------------------
# Step 2: Catalog Discovery (FRED, Eurostat, World Bank & OWID)
# ---------------------------------------------------------------------------
def _load_world_bank_indicators() -> list[tuple[str, str]]:
    global _WB_INDICATOR_CACHE, _WB_CACHE_TS
    now = time.monotonic()
    if _WB_INDICATOR_CACHE is not None and (now - _WB_CACHE_TS) < _CACHE_TTL_SECONDS:
        return _WB_INDICATOR_CACHE
    try:
        r = requests.get(
            "https://api.worldbank.org/v2/indicator",
            params={"format": "json", "per_page": 10000},
            timeout=5,
        )
        r.raise_for_status()
        payload = r.json()
        if isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], list):
            items: list[tuple[str, str]] = []
            for row in payload[1]:
                code = str(row.get("id", "")).strip()
                name = str(row.get("name", "")).strip()
                if code and name:
                    items.append((code, name))
            _WB_INDICATOR_CACHE = items
            _WB_CACHE_TS = now
            return items
    except Exception:
        pass
    if _WB_INDICATOR_CACHE is not None:
        return _WB_INDICATOR_CACHE
    _WB_INDICATOR_CACHE = []
    _WB_CACHE_TS = now
    return []


def _resolve_wb_country(region: str) -> str:
    reg = (region or "").strip().upper()
    mapping = {
        "US": "USA", "USA": "USA", "UNITED STATES": "USA",
        "DE": "DEU", "GERMANY": "DEU", "DEUTSCHLAND": "DEU",
        "UK": "GBR", "UNITED KINGDOM": "GBR",
        "FR": "FRA", "FRANCE": "FRA",
        "JP": "JPN", "JAPAN": "JPN",
        "IN": "IND", "INDIA": "IND",
        "CN": "CHN", "CHINA": "CHN",
        "WORLD": "WLD", "GLOBAL": "WLD", "UNSPECIFIED": "WLD",
    }
    if reg in mapping:
        return mapping[reg]
    if len(reg) == 3 and reg.isalpha():
        return reg
    return "WLD"


def _resolve_eurostat_geo(region: str) -> str:
    reg = (region or "").strip().upper()
    if reg in _EU_COUNTRIES:
        return reg
    for code, name in _EU_COUNTRIES.items():
        if name.lower() in reg.lower():
            return code
    return "EU27_2020"


def _search_fred_catalog(query: str, limit: int = 4) -> list[dict[str, str]]:
    cleaned = " ".join(_extract_keywords(query)[:4])
    if not cleaned:
        return []
    cache_key = (cleaned, limit)
    now = time.monotonic()
    cached = _FRED_SEARCH_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
        return list(cached[1])

    found: list[dict[str, str]] = []
    fred_key = _get_fred_api_key()
    if fred_key:
        try:
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/search",
                params={"search_text": cleaned, "api_key": fred_key, "file_type": "json", "limit": limit},
                timeout=4,
            )
            r.raise_for_status()
            for item in r.json().get("seriess", []):
                sid = str(item.get("id", "")).strip()
                title = str(item.get("title", "")).strip()
                if sid:
                    found.append({"source": "FRED", "id": sid, "name": title or sid})
        except Exception:
            pass
    if not found:
        try:
            r = requests.get(
                "https://fred.stlouisfed.org/tags/series",
                params={"t": cleaned},
                timeout=3.5,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            r.raise_for_status()
            seen: set[str] = set()
            for sid in re.findall(r"/series/([A-Z0-9_]{3,25})", r.text):
                if not sid.startswith("CATEGORY") and sid not in seen:
                    seen.add(sid)
                    found.append({"source": "FRED", "id": sid, "name": f"FRED series {sid}"})
                    if len(found) >= limit:
                        break
        except Exception:
            pass
    _FRED_SEARCH_CACHE[cache_key] = (now, list(found))
    return found


def _search_wb_catalog(query: str, limit: int = 4) -> list[dict[str, str]]:
    tokens = _extract_keywords(query)
    catalog = _load_world_bank_indicators()
    if not tokens or not catalog:
        return []
    scored: list[tuple[int, str, str]] = []
    for code, name in catalog:
        low = name.lower()
        hits = sum(1 for tok in tokens if tok in low)
        if hits > 0:
            score = hits * 10 - len(code)
            scored.append((score, code, name))
    scored.sort(reverse=True)
    return [
        {"source": "World Bank", "id": code, "name": name}
        for _, code, name in scored[:limit]
    ]


def _search_eurostat_catalog(query: str) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    matches: list[tuple[str, str]] = []
    if tokens & {"divorce", "divorces"}:
        matches.append(("demo_ndivind", "Crude divorce rate and divorce indicators (Eurostat)"))
    if tokens & {"marriage", "marriages", "marrying", "union"}:
        matches.append(("demo_nsinagec", "Mean age at first marriage by sex (Eurostat)"))
        matches.append(("demo_nind", "Demographic balance and marriage indicators (Eurostat)"))
    if tokens & {"fertility", "birth", "births"}:
        matches.append(("demo_fer", "Fertility rates and live births (Eurostat)"))
    if tokens & {"mortality", "death", "deaths"}:
        matches.append(("demo_mor", "Mortality indicators (Eurostat)"))
    if tokens & {"population", "demography", "demographic"}:
        matches.append(("demo_ind", "Demographic indicators (Eurostat)"))
    dedup: list[dict[str, str]] = []
    seen: set[str] = set()
    for code, desc in matches:
        if code not in seen:
            seen.add(code)
            dedup.append({"source": "Eurostat", "id": code, "name": desc})
    return dedup[:3]


def _search_owid_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored: list[tuple[int, str, str]] = []
    for slug, title, kw in _OWID_CATALOG:
        slug_tokens = set(slug.split("-"))
        hits = len(tokens & kw) + len(tokens & slug_tokens)
        if hits > 0:
            scored.append((hits, slug, title))
    scored.sort(reverse=True)
    return [
        {"source": "OWID", "id": slug, "name": title}
        for _, slug, title in scored[:limit]
    ]


def discover_catalog_candidates(
    claim: dict[str, Any],
    max_seconds: float = 8.0,
) -> tuple[list[dict[str, str]], pd.DataFrame]:
    deadline = time.monotonic() + max_seconds
    terms_raw = claim.get("search_terms", [])
    seed_queries: list[str] = [
        str(claim.get("treatment", "")).strip(),
        str(claim.get("outcome", "")).strip(),
    ]
    if isinstance(terms_raw, list):
        seed_queries.extend(str(t).strip() for t in terms_raw if str(t).strip())

    clean_queries: list[str] = []
    for q in seed_queries:
        if q and q.lower() not in {x.lower() for x in clean_queries}:
            clean_queries.append(q)
    clean_queries = clean_queries[:5]

    candidates: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    rows: list[dict[str, str]] = []

    for q in clean_queries:
        if time.monotonic() > deadline:
            break
        q_hits: list[dict[str, str]] = []
        q_hits.extend(_search_eurostat_catalog(q))
        if time.monotonic() <= deadline:
            q_hits.extend(_search_wb_catalog(q, limit=3))
        if time.monotonic() <= deadline:
            q_hits.extend(_search_owid_catalog(q, limit=2))
        if time.monotonic() <= deadline and (not q_hits or _get_fred_api_key()):
            q_hits.extend(_search_fred_catalog(q, limit=3))

        for item in q_hits:
            key = (item["source"], item["id"])
            if key not in seen_keys:
                seen_keys.add(key)
                enriched = {**item, "query": q}
                candidates.append(enriched)
                rows.append({
                    "Search Term": q,
                    "Database": item["source"],
                    "Series / Dataset ID": item["id"],
                    "Catalog Indicator": item["name"],
                })

    if not rows:
        rows.append({
            "Search Term": ", ".join(clean_queries) or "General",
            "Database": "None Matched",
            "Series / Dataset ID": "—",
            "Catalog Indicator": "No catalog series matched; downstream variables may use synthetic series",
        })

    return candidates, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 3: Data-Grounded Variable & Role Selection (Claim + Discovered Catalog)
# ---------------------------------------------------------------------------
def select_grounded_variables(
    claim: dict[str, Any],
    catalog_candidates: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], pd.DataFrame, bool]:
    catalog_summary = [
        {
            "source": c["source"],
            "id": c["id"],
            "name": c["name"],
            "matched_term": c.get("query", ""),
        }
        for c in catalog_candidates[:18]
    ]

    prompt = (
        "Given the user's causal question and the real catalog series discovered across FRED, "
        "Eurostat, World Bank, and OWID, select a causal variable set grounded in real catalog "
        "series whenever relevant, while preserving the user's intended treatment and outcome.\n"
        "Return strictly valid JSON with:\n"
        "- 'treatment_label': concise label for treatment\n"
        "- 'outcome_label': concise label for outcome\n"
        "- 'confounders': list of 1 to 2 concise labels (prefer real catalog indicators if applicable)\n"
        "- 'mediators': list of 1 to 2 concise labels\n"
        "- 'bindings': dict mapping any selected label to an object {'source': 'FRED'|'Eurostat'|'World Bank'|'OWID', 'id': '<series_or_dataset_id_or_slug>'} ONLY when it matches that concept\n"
        f"Question: {claim.get('question')}\n"
        f"Treatment: {claim.get('treatment')} | Outcome: {claim.get('outcome')} | Region: {claim.get('region')}\n"
        f"Discovered Catalog Series: {json.dumps(catalog_summary)}"
    )

    llm_data, err = _call_gemini_json(prompt)
    used_llm = False

    if llm_data and llm_data.get("treatment_label") and llm_data.get("outcome_label"):
        used_llm = True
        treatment_label = str(llm_data["treatment_label"]).strip()
        outcome_label = str(llm_data["outcome_label"]).strip()
        confounders = [str(x).strip() for x in llm_data.get("confounders", []) if str(x).strip()][:2] or ["Demographic & Economic Context"]
        mediators = [str(x).strip() for x in llm_data.get("mediators", []) if str(x).strip()][:2] or ["Family & Household Structure"]
        raw_bindings = llm_data.get("bindings", {}) if isinstance(llm_data.get("bindings"), dict) else {}
    else:
        treatment_label = str(claim.get("treatment", "Treatment")).strip()
        outcome_label = str(claim.get("outcome", "Outcome")).strip()
        confounders = ["Macro & Demographic Context"]
        mediators = ["Household & Social Channel"]
        raw_bindings = {}
        if err:
            claim["grounding_note"] = f"Fallback variable grounding used ({err})"

    def _auto_bind(label: str) -> dict[str, str] | None:
        toks = set(_extract_keywords(label))
        if not toks:
            return None
        best_score = 0
        best_item: dict[str, str] | None = None
        for cand in catalog_candidates:
            hay = f"{cand.get('name', '')} {cand.get('query', '')}".lower()
            score = sum(1 for t in toks if t in hay)
            if score > best_score:
                best_score = score
                best_item = cand
        if best_item and best_score >= 1:
            return {"source": best_item["source"], "id": best_item["id"]}
        return None

    used_ids: set[str] = set()
    node_specs: list[dict[str, Any]] = []

    ordered_items: list[tuple[str, str]] = (
        [(c, "Confounder") for c in confounders]
        + [(treatment_label, "Treatment")]
        + [(m, "Mediator") for m in mediators]
        + [(outcome_label, "Outcome")]
    )

    for idx, (lbl, role) in enumerate(ordered_items):
        binding = raw_bindings.get(lbl)
        if not (isinstance(binding, dict) and binding.get("source") and binding.get("id")):
            binding = _auto_bind(lbl)

        fallback_prefix = {"Confounder": f"Conf_{idx+1}", "Treatment": "Treat", "Mediator": f"Med_{idx+1}", "Outcome": "Outcome"}[role]
        node_specs.append({
            "id": _slug_node(lbl, fallback_prefix, used_ids),
            "label": lbl,
            "role": role,
            "binding": binding if isinstance(binding, dict) else None,
        })

    claim["grounded_variables"] = {
        "treatment": treatment_label,
        "outcome": outcome_label,
        "confounders": confounders,
        "mediators": mediators,
    }

    ind_df = pd.DataFrame([
        {
            "Node": s["id"],
            "Role": s["role"],
            "Grounded Indicator": s["label"],
            "Catalog Binding": (
                f"{s['binding']['source']}: {s['binding']['id']}"
                if s.get("binding")
                else "Unbound (Will synthesize if no live match)"
            ),
            "Lags": "t-1..t-4",
        }
        for s in node_specs
    ])
    return node_specs, ind_df, used_llm


# ---------------------------------------------------------------------------
# Step 4: Cohort-Consistent Data Retrieval & Provenance Tracking
# ---------------------------------------------------------------------------
def _to_monthly_stationary(s: pd.Series, series_tag: str = "", start_date: str = "2000-01-01") -> pd.Series | None:
    s = s.dropna().sort_index()
    s = s[s.index >= pd.to_datetime(start_date)]
    if len(s) < 5:
        return None

    median_days = s.index.to_series().diff().dt.days.median()
    if pd.notna(median_days) and median_days > 45:
        monthly = s.resample("ME").interpolate(method="time").dropna()
    else:
        monthly = s.resample("ME").mean().interpolate(limit=2).dropna()

    if len(monthly) < 24:
        return None

    upper_tag = series_tag.upper()
    if any(k in upper_tag for k in ["RATE", "FEDFUNDS", "GS10", "TB3MS", "UNRATE", "AGE", "INDEX", "RATIO"]):
        out = monthly.diff().dropna()
    else:
        out = monthly.pct_change().dropna() * 100.0
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out if len(out) >= 20 else None


def _fetch_fred_series(series_id: str, start_date: str = "2000-01-01") -> pd.Series | None:
    sid = re.sub(r"[^A-Za-z0-9_]", "", series_id.upper())
    if not sid:
        return None
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        lines = [line.strip() for line in r.text.splitlines() if line.strip()]
        if len(lines) < 6:
            return None
        rows: list[tuple[str, float]] = []
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 2:
                continue
            dt, val = parts[0], parts[1]
            if val in (".", "NaN", ""):
                continue
            rows.append((dt, float(val)))
        if len(rows) < 5:
            return None
        s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows]))
        return _to_monthly_stationary(s, series_tag=sid, start_date=start_date)
    except Exception:
        return None


def _candidate_eurostat_geos(region: str) -> list[str]:
    primary = _resolve_eurostat_geo(region)
    ordered = [primary, "EU27_2020", "DE", "FR", "IT", "ES"]
    out: list[str] = []
    for g in ordered:
        if g and g not in out:
            out.append(g)
    return out


def _fetch_eurostat_series_with_geo(
    dataset_code: str,
    region: str,
    start_date: str = "2000-01-01",
) -> tuple[str, pd.Series] | None:
    for geo in _candidate_eurostat_geos(region):
        try:
            r = requests.get(
                f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset_code}",
                params={"geo": geo, "sinceTimePeriod": "2000"},
                timeout=10,
            )
            r.raise_for_status()
            payload = r.json()
            values: dict[str, Any] = payload.get("value", {})
            time_idx: dict[str, int] = (
                payload.get("dimension", {}).get("time", {}).get("category", {}).get("index", {})
            )
            if not values or not time_idx:
                continue
            inv_time = {idx: period for period, idx in time_idx.items()}
            pairs: list[tuple[pd.Timestamp, float]] = []
            for k, v in values.items():
                if v is None:
                    continue
                try:
                    pos = int(k)
                except ValueError:
                    continue
                period = inv_time.get(pos, "")
                m = re.match(r"^(\d{4})(?:-(\d{2}))?", period)
                if m:
                    yr = int(m.group(1))
                    mo = int(m.group(2)) if m.group(2) else 12
                    end_day = pd.Timestamp(yr, mo, 1) + pd.offsets.MonthEnd(0)
                    pairs.append((end_day, float(v)))
            if len(pairs) < 6:
                continue
            s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
            aligned = _to_monthly_stationary(s, series_tag=dataset_code, start_date=start_date)
            if aligned is not None:
                return geo, aligned
        except Exception:
            continue
    return None


def _candidate_wb_countries(region: str) -> list[str]:
    primary = _resolve_wb_country(region)
    ordered = [primary, "WLD", "DEU", "USA", "GBR", "FRA"]
    out: list[str] = []
    for c in ordered:
        if c and c not in out:
            out.append(c)
    return out


def _fetch_wb_series_with_country(
    code: str,
    region: str,
    start_date: str = "2000-01-01",
) -> tuple[str, pd.Series] | None:
    for country in _candidate_wb_countries(region):
        try:
            r = requests.get(
                f"https://api.worldbank.org/v2/country/{country}/indicator/{code}",
                params={"format": "json", "per_page": 100},
                timeout=8,
            )
            r.raise_for_status()
            data = r.json()
            if not (isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list)):
                continue
            pairs: list[tuple[pd.Timestamp, float]] = []
            for obs in data[1]:
                val = obs.get("value")
                yr = str(obs.get("date", "")).strip()
                if val is not None and yr.isdigit():
                    pairs.append((pd.Timestamp(f"{yr}-12-31"), float(val)))
            if len(pairs) < 6:
                continue
            s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
            aligned = _to_monthly_stationary(s, series_tag=code, start_date=start_date)
            if aligned is not None:
                return country, aligned
        except Exception:
            continue
    return None


def _resolve_owid_entities(region: str) -> list[str]:
    reg = (region or "").strip().upper()
    mapping = {
        "US": ["United States", "World"],
        "USA": ["United States", "World"],
        "UNITED STATES": ["United States", "World"],
        "DE": ["Germany", "World"],
        "DEU": ["Germany", "World"],
        "GERMANY": ["Germany", "World"],
        "UK": ["United Kingdom", "World"],
        "GBR": ["United Kingdom", "World"],
        "FR": ["France", "World"],
        "FRA": ["France", "World"],
        "EU": ["European Union (27)", "Germany", "World"],
        "EU27": ["European Union (27)", "Germany", "World"],
        "EU27_2020": ["European Union (27)", "Germany", "World"],
        "WLD": ["World", "United States", "Germany"],
        "WORLD": ["World", "United States", "Germany"],
    }
    if reg in mapping:
        return mapping[reg]
    return [region.strip() or "World", "World"]


def _fetch_owid_series_with_entity(
    slug: str,
    region: str,
    start_date: str = "2000-01-01",
) -> tuple[str, pd.Series] | None:
    clean_slug = re.sub(r"[^a-z0-9\-_]", "", slug.lower().strip())
    if not clean_slug:
        return None
    url = f"https://ourworldindata.org/grapher/{clean_slug}.csv?v=1&csvType=full&useColumnShortNames=true"
    try:
        r = requests.get(
            url,
            timeout=10,
            headers={"User-Agent": "causacheck/1.0"},
        )
        r.raise_for_status()
        df_csv = pd.read_csv(StringIO(r.text))
        if df_csv.empty or "Year" not in df_csv.columns or "Entity" not in df_csv.columns:
            return None
        num_cols = [c for c in df_csv.columns if c not in {"Entity", "Code", "Year"}]
        if not num_cols:
            return None
        val_col = num_cols[0]
        for ent in _resolve_owid_entities(region):
            sub = df_csv[df_csv["Entity"].astype(str).str.lower() == ent.lower()].copy()
            if sub.empty:
                continue
            sub["Year"] = pd.to_numeric(sub["Year"], errors="coerce")
            sub[val_col] = pd.to_numeric(sub[val_col], errors="coerce")
            sub = sub.dropna(subset=["Year", val_col])
            if len(sub) < 6:
                continue
            idx = pd.to_datetime(sub["Year"].astype(int).astype(str) + "-12-31")
            s = pd.Series(sub[val_col].to_numpy(dtype=np.float64), index=idx)
            aligned = _to_monthly_stationary(s, series_tag=f"{clean_slug}_{val_col}", start_date=start_date)
            if aligned is not None:
                return ent, aligned
    except Exception:
        return None
    return None


def _fetch_for_binding(
    source: str,
    series_id: str,
    region: str,
) -> tuple[str, str, str, pd.Series] | None:
    """
    Returns: (source_key, region_used, source_label, series)
    """
    src = (source or "").strip().lower()
    if "fred" in src:
        s = _fetch_fred_series(series_id)
        if s is not None:
            return "FRED", "FRED_SERIES", f"FRED ({series_id.upper()})", s
        return None
    if "eurostat" in src:
        res = _fetch_eurostat_series_with_geo(series_id, region)
        if res is not None:
            geo_used, s = res
            return "Eurostat", geo_used, f"Eurostat ({series_id}, {geo_used})", s
        return None
    if "world bank" in src or src == "wb":
        res = _fetch_wb_series_with_country(series_id, region)
        if res is not None:
            ctry_used, s = res
            return "World Bank", ctry_used, f"World Bank ({series_id}, {ctry_used})", s
        return None
    if "owid" in src or "our world in data" in src:
        res = _fetch_owid_series_with_entity(series_id, region)
        if res is not None:
            ent_used, s = res
            return "OWID", ent_used, f"OWID ({series_id}, {ent_used})", s
        return None
    return None


def _proactive_same_cohort_candidates(
    missing_specs: list[dict[str, Any]],
    cohort_source: str,
    cohort_region: str,
    catalog_candidates: list[dict[str, str]],
) -> dict[str, tuple[str, str, str, pd.Series]]:
    """
    When default bindings miss indicators, proactively probes additional series
    ONLY within the same (cohort_source, cohort_region) so columns are never
    stitched across incompatible databases or mismatched regions.
    """
    recovered: dict[str, tuple[str, str, str, pd.Series]] = {}
    if not cohort_source or cohort_source == "None":
        return recovered

    for spec in missing_specs:
        nid = spec["id"]
        toks = set(_extract_keywords(spec.get("label", "")))
        if not toks:
            continue

        # Score catalog candidates that match the established cohort_source
        scored: list[tuple[int, dict[str, str]]] = []
        for cand in catalog_candidates:
            if cand.get("source") != cohort_source:
                continue
            hay = f"{cand.get('name', '')} {cand.get('query', '')}".lower()
            score = sum(1 for t in toks if t in hay)
            if score > 0:
                scored.append((score, cand))
        scored.sort(key=lambda x: x[0], reverse=True)

        for _, cand in scored[:2]:
            pack = _fetch_for_binding(cand["source"], cand["id"], cohort_region)
            if pack is not None:
                src_k, reg_u, src_lbl, s_val = pack
                if (src_k, reg_u) == (cohort_source, cohort_region):
                    recovered[nid] = (src_k, reg_u, f"Proactive {src_lbl}", s_val)
                    break

    return recovered


def _enforce_single_cohort(
    node_specs: list[dict[str, Any]],
    fetched_map: dict[str, tuple[str, str, str, pd.Series]],
    preferred_region: str,
) -> tuple[dict[str, pd.Series], str, str, list[str]]:
    """
    Selects a single dominant (source_key, region_used) empirical cohort so columns
    aren't blended across different databases or mismatched regions/entities.
    """
    if not fetched_map:
        return {}, "None", "None", []

    counts: dict[tuple[str, str], int] = {}
    for src_k, reg_u, _, _ in fetched_map.values():
        counts[(src_k, reg_u)] = counts.get((src_k, reg_u), 0) + 1

    pref_low = (preferred_region or "").strip().lower()
    best_cohort = max(
        counts.keys(),
        key=lambda k: (
            1 if (pref_low and (pref_low in k[1].lower() or k[1].lower() in pref_low)) else 0,
            counts[k],
        ),
    )
    dom_src, dom_reg = best_cohort
    cohort_label = f"{dom_src} ({dom_reg})"

    accepted: dict[str, pd.Series] = {}
    excluded_notes: list[str] = []

    for spec in node_specs:
        nid = spec["id"]
        if nid not in fetched_map:
            continue
        src_k, reg_u, src_lbl, s_val = fetched_map[nid]
        if (src_k, reg_u) == best_cohort:
            accepted[nid] = s_val
            spec["is_real"] = True
            spec["effective_region"] = reg_u
            spec["cohort_note"] = f"In cohort: {src_lbl}"
        else:
            spec["is_real"] = False
            spec["effective_region"] = f"ExcludedMismatch({src_k}:{reg_u})"
            spec["cohort_note"] = (
                f"Excluded cross-cohort series {src_lbl} to preserve single cohort {cohort_label}"
            )
            excluded_notes.append(f"{spec['label']} [{src_lbl}]")

    return accepted, dom_src, dom_reg, excluded_notes


def fetch_and_align_data(
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
    catalog_candidates: list[dict[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, dict[str, Any]]:
    region_str = str(claim.get("region", "WLD")).strip()
    fetched_map: dict[str, tuple[str, str, str, pd.Series]] = {}

    for spec in node_specs:
        lbl = spec["label"]
        binding = spec.get("binding")
        pack: tuple[str, str, str, pd.Series] | None = None

        if isinstance(binding, dict) and binding.get("source") and binding.get("id"):
            pack = _fetch_for_binding(str(binding["source"]), str(binding["id"]), region_str)

        if pack is None:
            toks = set(_extract_keywords(lbl))
            for cand in catalog_candidates:
                hay = f"{cand.get('name', '')} {cand.get('query', '')}".lower()
                if any(t in hay for t in toks):
                    pack = _fetch_for_binding(cand["source"], cand["id"], region_str)
                    if pack is not None:
                        break

        if pack is not None:
            fetched_map[spec["id"]] = pack

    # Lock onto a single consistent (database, region) cohort first
    accepted_series, cohort_src, cohort_reg, excluded_notes = _enforce_single_cohort(
        node_specs, fetched_map, region_str
    )

    # Proactive connector pass: only for still-missing specs, and strictly inside the same cohort
    missing_specs = [s for s in node_specs if s["id"] not in accepted_series]
    if missing_specs and cohort_src != "None":
        proactive_hits = _proactive_same_cohort_candidates(
            missing_specs, cohort_src, cohort_reg, catalog_candidates
        )
        for nid, (src_k, reg_u, src_lbl, s_val) in proactive_hits.items():
            accepted_series[nid] = s_val
            for s in node_specs:
                if s["id"] == nid:
                    s["is_real"] = True
                    s["effective_region"] = reg_u
                    s["cohort_note"] = f"Proactive same-cohort match: {src_lbl}"

    provenance_rows: list[dict[str, str]] = []
    indicator_rows: list[dict[str, str]] = []
    available_attributes: list[str] = []
    synthetic_attributes: list[str] = []

    for spec in node_specs:
        nid = spec["id"]
        lbl = spec["label"]
        if nid in accepted_series:
            s_val = accepted_series[nid]
            src_info = spec.get("cohort_note", f"{cohort_src} ({cohort_reg})")
            status = f"REAL ({cohort_src} | {cohort_reg})"
            available_attributes.append(f"{lbl} [{spec['role']}]")
            provenance_rows.append({
                "Node": nid,
                "Concept": lbl,
                "Role": spec["role"],
                "Cohort Region": cohort_reg,
                "Data Status": status,
                "Provenance": f"{len(s_val)} monthly-aligned obs; {src_info}",
            })
            indicator_rows.append({
                "Node": nid,
                "Role": spec["role"],
                "Indicator": lbl,
                "Region": cohort_reg,
                "Source": src_info,
                "Data Type": status,
                "Lags": "t-1..t-4",
            })
        else:
            spec["is_real"] = False
            spec["effective_region"] = "Modeled"
            reason = spec.get("cohort_note") or f"No same-cohort live series for '{lbl}'; modeled synthetically"
            synthetic_attributes.append(f"{lbl} [{spec['role']}]")
            provenance_rows.append({
                "Node": nid,
                "Concept": lbl,
                "Role": spec["role"],
                "Cohort Region": "Modeled",
                "Data Status": "SYNTHETIC / MODELED",
                "Provenance": reason,
            })
            indicator_rows.append({
                "Node": nid,
                "Role": spec["role"],
                "Indicator": lbl,
                "Region": "Modeled",
                "Source": "Synthetic Generator",
                "Data Type": "SYNTHETIC / MODELED",
                "Lags": "t-1..t-4",
            })

    if accepted_series:
        base_df = pd.DataFrame(accepted_series).dropna(how="all").sort_index()
        if len(base_df) < 36:
            base_df = base_df.reindex(pd.date_range("2000-01-31", periods=240, freq="ME"))
    else:
        base_df = pd.DataFrame(index=pd.date_range("2000-01-31", periods=240, freq="ME"))

    rng = np.random.default_rng(42)
    n = len(base_df)
    cols_data: dict[str, np.ndarray] = {}

    for spec in node_specs:
        nid = spec["id"]
        if nid in accepted_series:
            s_aligned = accepted_series[nid].reindex(base_df.index)
            if s_aligned.notna().sum() >= 20:
                cols_data[nid] = s_aligned.interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
                continue
            spec["is_real"] = False
            attr_tag = f"{spec['label']} [{spec['role']}]"
            if attr_tag in available_attributes:
                available_attributes.remove(attr_tag)
            if attr_tag not in synthetic_attributes:
                synthetic_attributes.append(attr_tag)
            for row in provenance_rows:
                if row["Node"] == nid:
                    row["Data Status"] = "SYNTHETIC / MODELED"
                    row["Cohort Region"] = "Modeled"
                    row["Provenance"] = "Insufficient overlapping cohort observations; modeled synthetically"
            for row in indicator_rows:
                if row["Node"] == nid:
                    row["Data Type"] = "SYNTHETIC / MODELED"
                    row["Region"] = "Modeled"

        if spec["role"] == "Confounder":
            cols_data[nid] = rng.normal(0.0, 1.0, n)
        elif spec["role"] == "Treatment":
            conf_vals = [v for k, v in cols_data.items() if any(c["id"] == k and c["role"] == "Confounder" for c in node_specs)]
            conf_mix = np.mean(conf_vals, axis=0) if conf_vals else np.zeros(n)
            cols_data[nid] = 0.35 * np.roll(conf_mix, 1) + rng.normal(0.0, 1.0, n)
        elif spec["role"] == "Mediator":
            src_vals = [v for k, v in cols_data.items() if any(c["id"] == k and c["role"] in ("Confounder", "Treatment") for c in node_specs)]
            src_mix = np.mean(src_vals, axis=0) if src_vals else np.zeros(n)
            cols_data[nid] = 0.40 * np.roll(src_mix, 1) + rng.normal(0.0, 0.8, n)
        else:
            upstream = [v for k, v in cols_data.items() if k != nid]
            up_mix = np.mean(upstream, axis=0) if upstream else np.zeros(n)
            cols_data[nid] = 0.25 + 0.45 * np.roll(up_mix, 1) + rng.normal(0.0, 0.5, n)

    ts_df = pd.DataFrame(cols_data, index=base_df.index).iloc[2:]
    prov_df = pd.DataFrame(provenance_rows)
    ind_df = pd.DataFrame(indicator_rows)

    real_count = sum(1 for r in provenance_rows if r["Data Status"].startswith("REAL"))
    syn_count = len(provenance_rows) - real_count
    cohort_str = f"{cohort_src} ({cohort_reg})" if cohort_src != "None" else "None (Modeled Only)"
    excl_suffix = f" Excluded cross-cohort series: {', '.join(excluded_notes)}." if excluded_notes else ""
    note = (
        f"Cohort: {cohort_str}. {real_count} of {len(provenance_rows)} series use REAL same-cohort data; "
        f"{syn_count} series are SYNTHETIC / MODELED.{excl_suffix}"
    )
    scope_summary = {
        "requested_region": region_str or "WLD",
        "cohort": cohort_str,
        "available_regions": [cohort_reg] if cohort_src != "None" else ["None (Modeled Only)"],
        "available_attributes": available_attributes,
        "synthetic_attributes": synthetic_attributes,
        "excluded_cross_cohort": excluded_notes,
    }
    return ind_df, ts_df, prov_df, note, scope_summary


# ---------------------------------------------------------------------------
# Step 5: Alignment & Statistical Diagnostics (Overlap, Stationarity, Lead-Lag)
# ---------------------------------------------------------------------------
def compute_alignment_diagnostics(
    ts_df: pd.DataFrame,
    node_specs: list[dict[str, Any]],
) -> pd.DataFrame:
    outcome_id = node_specs[-1]["id"] if node_specs else ts_df.columns[-1]
    y = ts_df[outcome_id].to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []

    for spec in node_specs:
        nid = spec["id"]
        x = ts_df[nid].to_numpy(dtype=np.float64)
        mean_val = float(np.mean(x))
        std_val = float(np.std(x))
        if len(x) > 2 and std_val > 1e-8:
            ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        else:
            ac1 = 0.0
        if len(x) > 2 and std_val > 1e-8 and float(np.std(y)) > 1e-8:
            lag1_corr = float(np.corrcoef(x[:-1], y[1:])[0, 1])
        else:
            lag1_corr = 0.0

        rows.append({
            "Node": nid,
            "Role": spec["role"],
            "Cohort Region": spec.get("effective_region", "Modeled"),
            "Provenance": "REAL" if spec.get("is_real") else "SYNTHETIC / MODELED",
            "Obs (T)": int(len(x)),
            "Std Dev": round(std_val, 4),
            "Lag-1 Autocorrelation": round(ac1 if np.isfinite(ac1) else 0.0, 4),
            "Lag-1 Corr w/ Outcome": round(lag1_corr if np.isfinite(lag1_corr) else 0.0, 4),
            "Mean": round(mean_val, 4),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 6: Dynamic DAG Construction + Acyclicity Verification
# ---------------------------------------------------------------------------
def build_causal_graph(node_specs: list[dict[str, Any]]) -> tuple[list[tuple[str, str, str]], str]:
    confounders = [n["id"] for n in node_specs if n["role"] == "Confounder"]
    treatments = [n["id"] for n in node_specs if n["role"] == "Treatment"]
    mediators = [n["id"] for n in node_specs if n["role"] == "Mediator"]
    outcomes = [n["id"] for n in node_specs if n["role"] == "Outcome"]

    edges: list[tuple[str, str, str]] = []
    for c in confounders:
        for t in treatments:
            edges.append((c, t, "Confounder -> Treatment"))
        for m in mediators:
            edges.append((c, m, "Confounder -> Mediator"))
        for o in outcomes:
            edges.append((c, o, "Confounder -> Outcome"))

    for t in treatments:
        for m in mediators:
            edges.append((t, m, "Mediator Path"))
        for o in outcomes:
            edges.append((t, o, "Direct / Net Path"))

    for m in mediators:
        for o in outcomes:
            edges.append((m, o, "Mediator -> Outcome"))

    nodes = [n["id"] for n in node_specs]
    adj = {u: [] for u in nodes}
    for u, v, _ in edges:
        adj[u].append(v)

    state: dict[str, int] = {}

    def has_cycle(node: str) -> bool:
        state[node] = 1
        for nxt in adj.get(node, []):
            st = state.get(nxt, 0)
            if st == 1 or (st == 0 and has_cycle(nxt)):
                return True
        state[node] = 2
        return False

    if any(has_cycle(n) for n in nodes):
        raise ValueError("Generated causal graph contains a cycle and is not a valid DAG.")

    role_colors = {
        "Confounder": "#FFF4E5",
        "Treatment": "#E8F0FE",
        "Mediator": "#F3E8FD",
        "Outcome": "#E6F4EA",
    }
    dot_lines = [
        "digraph CausalGraph {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
    ]
    for n in node_specs:
        fill = role_colors.get(n["role"], "#F8F9FA")
        src_tag = "REAL" if n.get("is_real") else "SYNTHETIC"
        lbl = f'{n["label"]}\n({n["role"]} | {src_tag})'
        dot_lines.append(f'  {n["id"]} [label="{lbl}", fillcolor="{fill}"];')

    for u, v, role in edges:
        style = f' [label="{role}"]'
        if "Mediator" in role:
            style = f' [label="{role}", penwidth=2.0]'
        elif "Direct" in role:
            style = f' [label="{role}", style=dashed]'
        dot_lines.append(f"  {u} -> {v}{style};")
    dot_lines.append("}")
    return edges, "\n".join(dot_lines)


# ---------------------------------------------------------------------------
# Steps 7 & 8: General Temporal GNN (N Nodes) + XAI & Provenance Sensitivity
# ---------------------------------------------------------------------------
class TemporalCausalGNN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        seq_len: int,
        adj_matrix: torch.Tensor,
        hidden_dim: int = 24,
    ):
        super().__init__()
        self.register_buffer("adj", adj_matrix)
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.gnn_linear = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(num_nodes * hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        b, n, t = x_seq.shape
        h_in = x_seq.reshape(b * n, t, 1)
        _, h_last = self.gru(h_in)
        node_emb = h_last.squeeze(0).reshape(b, n, -1)
        agg = torch.matmul(self.adj.transpose(0, 1), node_emb)
        h_graph = torch.relu(self.gnn_linear(node_emb + agg))
        out = self.head(h_graph.reshape(b, -1))
        return out.squeeze(-1)


def _make_lag_windows(df: pd.DataFrame, cols: list[str], seq_len: int = 4) -> tuple[np.ndarray, np.ndarray]:
    arr = df[cols].to_numpy(dtype=np.float32)
    target_idx = len(cols) - 1
    X_list, y_list = [], []
    for idx in range(seq_len, len(arr)):
        window = arr[idx - seq_len : idx, :].T
        X_list.append(window)
        y_list.append(arr[idx, target_idx])
    return np.stack(X_list), np.array(y_list, dtype=np.float32)


def train_gnn_and_explain(
    df: pd.DataFrame,
    node_specs: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
    seq_len: int = 4,
    epochs: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    torch.manual_seed(42)
    np.random.seed(42)

    node_names = [n["id"] for n in node_specs]
    label_map = {n["id"]: f'{n["label"]} ({n["role"]}, lags t-1..t-{seq_len})' for n in node_specs}

    X_np, y_np = _make_lag_windows(df, node_names, seq_len=seq_len)
    split = max(1, int(len(X_np) * 0.8))
    X_train, y_train = torch.tensor(X_np[:split]), torch.tensor(y_np[:split])
    X_test, y_test = torch.tensor(X_np[split:]), torch.tensor(y_np[split:])
    if len(X_test) == 0:
        X_test, y_test = X_train, y_train

    mean = X_train.mean(dim=(0, 2), keepdim=True)
    std = X_train.std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
    X_train_n = (X_train - mean) / std
    X_test_n = (X_test - mean) / std

    y_mean = y_train.mean()
    y_std = y_train.std().clamp_min(1e-5)
    y_train_n = (y_train - y_mean) / y_std

    idx_map = {name: i for i, name in enumerate(node_names)}
    adj = torch.eye(len(node_names), dtype=torch.float32)
    for u, v, _ in edges:
        if u in idx_map and v in idx_map:
            adj[idx_map[u], idx_map[v]] = 1.0

    model = TemporalCausalGNN(
        num_nodes=len(node_names),
        seq_len=seq_len,
        adj_matrix=adj,
        hidden_dim=24,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train_n)
        loss = loss_fn(pred, y_train_n)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        base_pred = model(X_test_n) * y_std + y_mean
        rmse = float(torch.sqrt(torch.mean((base_pred - y_test) ** 2)).item())
        mae = float(torch.mean(torch.abs(base_pred - y_test)).item())

    x_grad = X_test_n.clone().detach().requires_grad_(True)
    out_grad = (model(x_grad) * y_std + y_mean).sum()
    out_grad.backward()
    sv_nodes = (x_grad.grad * x_grad).abs().mean(dim=(0, 2)).detach().numpy()

    attr_rows = [
        {
            "Node": node_names[i],
            "Factor": label_map[node_names[i]],
            "Attribution Score": round(float(sv_nodes[i]), 4),
        }
        for i in range(len(node_names))
    ]
    attr_df = (
        pd.DataFrame(attr_rows)
        .sort_values("Attribution Score", ascending=False)
        .set_index("Factor")
    )

    edge_records = []
    for u, v, role in edges:
        masked_adj = adj.clone()
        masked_adj[idx_map[u], idx_map[v]] = 0.0
        model.adj = masked_adj
        with torch.no_grad():
            ablated_pred = model(X_test_n) * y_std + y_mean
        delta = float(torch.mean(torch.abs(base_pred - ablated_pred)).item())
        edge_records.append({
            "Edge": f"{u} -> {v}",
            "Channel / Role": role,
            "Edge Sensitivity (|Δ Pred|)": round(delta, 4),
        })
    model.adj = adj
    edge_xai_df = pd.DataFrame(edge_records).sort_values(
        "Edge Sensitivity (|Δ Pred|)", ascending=False
    )

    synth_indices = [
        i for i, spec in enumerate(node_specs)
        if not spec.get("is_real") and spec["role"] != "Outcome"
    ]
    if synth_indices:
        x_no_synth = X_test_n.clone()
        x_no_synth[:, synth_indices, :] = 0.0
        with torch.no_grad():
            pred_no_synth = model(x_no_synth) * y_std + y_mean
        synth_shift = float(torch.mean(torch.abs(base_pred - pred_no_synth)).item())
        synth_note = f"Zeroing {len(synth_indices)} synthetic non-target node(s) shifts test predictions by |Δ|={synth_shift:.4f}"
    else:
        synth_shift = 0.0
        synth_note = "All non-target nodes are REAL same-cohort series (0 synthetic upstream perturbations)"

    t_indices = [i for i, spec in enumerate(node_specs) if spec["role"] == "Treatment"]
    if t_indices:
        x_t_shock = X_test_n.clone()
        x_t_shock[:, t_indices, :] += 0.25
        with torch.no_grad():
            pred_t_shock = model(x_t_shock) * y_std + y_mean
        t_shift = float(torch.mean(torch.abs(base_pred - pred_t_shock)).item())
    else:
        t_shift = 0.0

    sensitivity_df = pd.DataFrame([
        {
            "Check": "Synthetic Upstream Reliance",
            "Metric": round(synth_shift, 4),
            "Interpretation": synth_note,
        },
        {
            "Check": "Treatment +0.25σ Perturbation",
            "Metric": round(t_shift, 4),
            "Interpretation": "Mean absolute shift in outcome prediction under a +0.25 SD treatment shock",
        },
    ])

    metrics = {
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "synthetic_reliance": round(synth_shift, 4),
        "attribution_method": "Gradient x Input, Edge Ablation & Provenance Sensitivity",
    }
    return metrics, attr_df, edge_xai_df, sensitivity_df


# ---------------------------------------------------------------------------
# Step 9: Scope-Bounded Natural-Language Synthesis
# ---------------------------------------------------------------------------
def _readable_edge_label(edge_str: str, node_specs: list[dict[str, Any]]) -> str:
    id_to_label = {n["id"]: n["label"] for n in node_specs}
    parts = [p.strip() for p in edge_str.split("->")]
    if len(parts) == 2:
        src = id_to_label.get(parts[0], parts[0])
        dst = id_to_label.get(parts[1], parts[1])
        return f"{src} to {dst}"
    return edge_str


def synthesize_explanation(
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
    attr_df: pd.DataFrame,
    edge_xai_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    scope_summary: dict[str, Any],
    metrics: dict[str, Any],
    data_note: str,
) -> tuple[str, bool]:
    top_edge_raw = edge_xai_df.iloc[0]["Edge"] if not edge_xai_df.empty else "Treatment -> Outcome"
    top_edge_human = _readable_edge_label(top_edge_raw, node_specs)

    t_spec = next((n for n in node_specs if n["role"] == "Treatment"), None)
    t_score = 0.0
    if t_spec:
        match_rows = [idx for idx in attr_df.index if idx.startswith(t_spec["label"])]
        if match_rows:
            t_score = float(attr_df.loc[match_rows[0], "Attribution Score"])

    cohort_str = scope_summary.get("cohort", "None")
    avail_regions = ", ".join(scope_summary.get("available_regions", []))
    avail_attrs = ", ".join(scope_summary.get("available_attributes", [])) or "None"
    synth_attrs = ", ".join(scope_summary.get("synthetic_attributes", [])) or "None"
    excl_list = scope_summary.get("excluded_cross_cohort", [])
    excl_str = ", ".join(excl_list) if excl_list else "None"

    sens_summary = "; ".join(
        f"{r['Check']}: {r['Metric']} ({r['Interpretation']})"
        for _, r in sensitivity_df.iterrows()
    )

    prompt = (
        "Write an explanation for an everyday public reader with no statistics or data-science background. "
        "Use plain, everyday language in the main sentences so anyone can follow easily. "
        "Whenever you mention a statistical, modeling, or technical term or number (such as cohort, "
        "synthetic or modeled data, attribution score, prediction error, RMSE, sensitivity, or lag), "
        "put that technical term or metric inside parentheses (...). "
        "Do not mix columns from different databases or regions as if they were one group, and clearly "
        "separate what was actually observed from what had to be estimated or excluded.\n"
        f"Question: {claim.get('question')}\n"
        f"Requested Region: {scope_summary.get('requested_region')} | Group (cohort): {cohort_str} | Available Regions: {avail_regions}\n"
        f"Observed Facts (real data): {avail_attrs}\n"
        f"Estimated Fill-Ins (synthetic or modeled data): {synth_attrs}\n"
        f"Excluded Mismatched Series: {excl_str}\n"
        f"Main Connection: {top_edge_human} | Cause Influence (attribution score): {t_score} | Typical Prediction Error (RMSE): {metrics.get('test_rmse')}\n"
        f"Extra Checks: {sens_summary}\n"
        f"Data Note: {data_note}"
    )
    txt, _ = _call_gemini_text(prompt)
    if txt:
        return txt, True

    summary = (
        f"### Plain-Language Summary\n"
        f"For the question **{claim.get('question')}**, the check only uses records from one matching group "
        f"(cohort: **{cohort_str}**, covering **{avail_regions}**, while you asked about *{scope_summary.get('requested_region')}*). "
        f"Real figures were found for **{avail_attrs}**, while **{synth_attrs}** had to be filled in with computer-generated "
        f"stand-ins (synthetic or modeled data). Any mismatched figures from other groups or places were left out (**{excl_str}**).\n\n"
        f"### What the Pattern Shows\n"
        f"The strongest link in the pattern runs from **{top_edge_human}** (edge sensitivity: **{top_edge_raw}**), and the starting "
        f"factor shows a moderate-to-noticeable link with later changes (attribution score: **{t_score:.4f}**, typical forecast "
        f"error / test RMSE: **{metrics['test_rmse']}**). {data_note} "
        f"Even when two things move together over time, that does not prove one directly causes the other (no causal identification)."
    )
    return summary, False


# ---------------------------------------------------------------------------
# End-to-End Orchestrator (Steps 1-9)
# ---------------------------------------------------------------------------
def run_full_causal_workflow(
    question: str,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult:
    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    log(1, "Step 1/9 — Parsing claim, treatment, outcome, region, and search terms...")
    claim, llm_parse_used = parse_claim(question)

    log(2, "Step 2/9 — Searching FRED, Eurostat, World Bank, and OWID catalogs for real series...")
    catalog_candidates, catalog_df = discover_catalog_candidates(claim)

    log(3, "Step 3/9 — Selecting variables and roles grounded in discovered catalog series...")
    node_specs, indicators_df, llm_var_used = select_grounded_variables(claim, catalog_candidates)

    log(4, "Step 4/9 — Locking single cohort, probing same-cohort gaps, and flagging synthetic series...")
    _, ts_df, prov_df, data_note, scope_summary = fetch_and_align_data(
        claim, node_specs, catalog_candidates
    )

    log(5, "Step 5/9 — Running alignment diagnostics (persistence and lag-1 correlation)...")
    diagnostics_df = compute_alignment_diagnostics(ts_df, node_specs)

    log(6, "Step 6/9 — Constructing causal DAG and validating acyclicity...")
    edges, dot_graph = build_causal_graph(node_specs)

    log(7, "Step 7/9 — Training Temporal Causal GNN across all graph nodes...")
    log(8, "Step 8/9 — Computing XAI attribution, edge ablation, and provenance sensitivity...")
    metrics, attr_df, edge_xai_df, sensitivity_df = train_gnn_and_explain(ts_df, node_specs, edges)

    log(9, "Step 9/9 — Synthesizing scope-bounded verdict, provenance note, and causal caveats...")
    summary, llm_sum_used = synthesize_explanation(
        claim, node_specs, attr_df, edge_xai_df, sensitivity_df, scope_summary, metrics, data_note
    )

    return WorkflowResult(
        claim=claim,
        catalog_df=catalog_df,
        indicators=indicators_df,
        timeseries=ts_df,
        provenance_df=prov_df,
        diagnostics_df=diagnostics_df,
        dot_graph=dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=9),
        graph_edges=edges,
        node_names=[n["id"] for n in node_specs],
        metrics=metrics,
        shap_df=attr_df,
        edge_xai_df=edge_xai_df,
        sensitivity_df=sensitivity_df,
        scope_summary=scope_summary,
        summary=summary,
        data_source_note=data_note,
        llm_used=llm_parse_used or llm_var_used or llm_sum_used,
    )
