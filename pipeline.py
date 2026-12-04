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



_DESTATIS_CATALOG: list[tuple[str, str, set[str]]] = [
    ("12411-0001", "Population by sex, age, and region — Destatis (Germany)", {"population", "demography", "demographic", "age", "germany", "deutschland"}),
    ("12613-0001", "Live births, deaths, and natural balance — Destatis (Germany)", {"birth", "births", "fertility", "death", "deaths", "mortality", "germany"}),
    ("13231-0001", "Registered unemployment and labor market — Destatis (Germany)", {"unemployment", "employment", "labor", "labour", "jobs", "germany"}),
    ("81000-0001", "Gross domestic product and national accounts — Destatis (Germany)", {"gdp", "economy", "economic", "growth", "income", "germany"}),
]



_OECD_CATALOG: list[tuple[str, str, set[str]]] = [
    ("OECD.SDD.STS,DSD_STES@DF_CLI,1.0", "Composite leading indicator & business cycle (OECD)", {"economy", "economic", "growth", "gdp", "cycle", "oecd"}),
    ("OECD.ELS.SAE,DSD_LFS@DF_IALFS_UNE_M,1.0", "Monthly unemployment rate (OECD)", {"unemployment", "employment", "labor", "labour", "jobs", "oecd"}),
    ("OECD.SDD.TPS,DSD_PDB@DF_PDB_LV,1.0", "GDP per capita and productivity levels (OECD)", {"gdp", "income", "productivity", "economy", "oecd"}),
]

_IMF_CATALOG: list[tuple[str, str, set[str]]] = [
    ("NGDP_RPCH", "Real GDP growth, annual % change — IMF WEO", {"gdp", "growth", "economy", "economic", "imf"}),
    ("PCPIPCH", "Inflation rate, average consumer prices — IMF WEO", {"inflation", "prices", "cpi", "economy", "imf"}),
    ("LUR", "Unemployment rate — IMF WEO", {"unemployment", "employment", "labor", "labour", "imf"}),
    ("GGXWDG_NGDP", "General government gross debt (% of GDP) — IMF WEO", {"debt", "fiscal", "government", "deficit", "imf"}),
]

_UN_WHO_ILO_CATALOG: list[tuple[str, str, set[str]]] = [
    ("WHOSIS_000001", "Life expectancy at birth (years) — WHO GHO", {"life", "expectancy", "mortality", "longevity", "health", "who"}),
    ("MDG_0000000001", "Under-five mortality rate — WHO GHO", {"child", "mortality", "infant", "death", "health", "who"}),
    ("UNE_2EAP_SEX_AGE_RT_A", "Unemployment rate by sex and age — ILOSTAT", {"unemployment", "employment", "labor", "labour", "wages", "ilo"}),
    ("POP_2POP_SEX_AGE_GEO_NB", "Total population estimates — UN / ILO", {"population", "demography", "demographic", "un"}),
]

_ONS_CATALOG: list[tuple[str, str, set[str]]] = [
    ("LMS", "Labour market statistics & employment — ONS (UK)", {"unemployment", "employment", "labor", "labour", "jobs", "uk", "britain", "ons"}),
    ("UKEA", "UK economic accounts & national output — ONS (UK)", {"gdp", "economy", "economic", "growth", "uk", "britain", "ons"}),
]

_DOMAIN_CLIMATE_CATALOG: list[tuple[str, str, set[str]]] = [
    ("temperature_2m", "Near-surface air temperature (Open-Meteo Climate API)", {"climate", "temperature", "weather", "heat", "warming", "environment"}),
    ("precipitation_sum", "Precipitation volume (Open-Meteo Climate API)", {"rainfall", "precipitation", "drought", "climate", "weather", "environment"}),
]


def _search_oecd_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored = [(len(tokens & kw), code, title) for code, title, kw in _OECD_CATALOG if tokens & kw]
    scored.sort(reverse=True)
    return [{"source": "OECD", "id": code, "name": title} for _, code, title in scored[:limit]]


def _search_imf_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored = [(len(tokens & kw), code, title) for code, title, kw in _IMF_CATALOG if tokens & kw]
    scored.sort(reverse=True)
    return [{"source": "IMF", "id": code, "name": title} for _, code, title in scored[:limit]]


def _search_un_who_ilo_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored = [(len(tokens & kw), code, title) for code, title, kw in _UN_WHO_ILO_CATALOG if tokens & kw]
    scored.sort(reverse=True)
    return [{"source": "UN/WHO/ILO", "id": code, "name": title} for _, code, title in scored[:limit]]


def _search_ons_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored = [(len(tokens & kw), code, title) for code, title, kw in _ONS_CATALOG if tokens & kw]
    scored.sort(reverse=True)
    return [{"source": "ONS", "id": code, "name": title} for _, code, title in scored[:limit]]


def _search_domain_climate_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored = [(len(tokens & kw), code, title) for code, title, kw in _DOMAIN_CLIMATE_CATALOG if tokens & kw]
    scored.sort(reverse=True)
    return [{"source": "Open-Meteo", "id": code, "name": title} for _, code, title in scored[:limit]]


def _fetch_oecd_series(flow_id: str, region: str, start_date: str = "2000-01-01") -> tuple[str, pd.Series] | None:
    country = _resolve_wb_country(region)
    clean_flow = re.sub(r"[^A-Za-z0-9_.,@\-]", "", str(flow_id).strip())
    if not clean_flow:
        return None
    url = f"https://sdmx.oecd.org/public/rest/data/{clean_flow}/{country}...?startPeriod=2000&format=csvfilewithlabels"
    try:
        r = requests.get(url, timeout=5, headers={"User-Agent": "causacheck/1.0"})
        r.raise_for_status()
        df_csv = pd.read_csv(StringIO(r.text))
        if df_csv.empty:
            return None
        time_col = next((c for c in df_csv.columns if "TIME_PERIOD" in c.upper() or "PERIOD" in c.upper() or "DATE" in c.upper()), None)
        val_col = next((c for c in df_csv.columns if "OBS_VALUE" in c.upper() or "VALUE" in c.upper()), None)
        if not time_col or not val_col:
            return None
        pairs: list[tuple[pd.Timestamp, float]] = []
        for _, row in df_csv.iterrows():
            t_str = str(row[time_col]).strip()
            try:
                val = float(row[val_col])
            except Exception:
                continue
            m = re.match(r"^(\d{4})(?:-(\d{2}))?", t_str)
            if m and np.isfinite(val):
                yr = int(m.group(1))
                mo = int(m.group(2)) if m.group(2) else 12
                pairs.append((pd.Timestamp(yr, mo, 1) + pd.offsets.MonthEnd(0), val))
        if len(pairs) < 6:
            return None
        s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
        aligned = _to_monthly_stationary(s, series_tag=clean_flow, start_date=start_date)
        return (country, aligned) if aligned is not None else None
    except Exception:
        return None


def _fetch_imf_series(indicator: str, region: str, start_date: str = "2000-01-01") -> tuple[str, pd.Series] | None:
    country = _resolve_wb_country(region)
    clean_ind = re.sub(r"[^A-Za-z0-9_]", "", str(indicator).strip().upper())
    if not clean_ind:
        return None
    url = f"https://www.imf.org/external/datamapper/api/v1/{clean_ind}/{country}"
    try:
        r = requests.get(url, timeout=5, headers={"User-Agent": "causacheck/1.0"})
        r.raise_for_status()
        payload = r.json()
        yr_map = payload.get("values", {}).get(clean_ind, {}).get(country, {})
        if not isinstance(yr_map, dict) or not yr_map:
            return None
        pairs: list[tuple[pd.Timestamp, float]] = []
        for yr_str, v in yr_map.items():
            if str(yr_str).isdigit() and v is not None:
                try:
                    val = float(v)
                except Exception:
                    continue
                if np.isfinite(val):
                    pairs.append((pd.Timestamp(f"{yr_str}-12-31"), val))
        if len(pairs) < 6:
            return None
        s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
        aligned = _to_monthly_stationary(s, series_tag=clean_ind, start_date=start_date)
        return (country, aligned) if aligned is not None else None
    except Exception:
        return None


def _fetch_who_series(indicator: str, region: str, start_date: str = "2000-01-01") -> tuple[str, pd.Series] | None:
    country = _resolve_wb_country(region)
    clean_ind = re.sub(r"[^A-Za-z0-9_]", "", str(indicator).strip().upper())
    if not clean_ind:
        return None
    try:
        r = requests.get(f"https://ghoapi.azureedge.net/api/{clean_ind}", timeout=5)
        r.raise_for_status()
        rows = r.json().get("value", [])
        if not isinstance(rows, list):
            return None
        pairs: list[tuple[pd.Timestamp, float]] = []
        for row in rows:
            spatial = str(row.get("SpatialDim", "")).strip().upper()
            if country != "WLD" and spatial != country:
                continue
            yr = str(row.get("TimeDim", "")).strip()
            val_raw = row.get("NumericValue")
            if yr.isdigit() and val_raw is not None:
                try:
                    val = float(val_raw)
                except Exception:
                    continue
                if np.isfinite(val):
                    pairs.append((pd.Timestamp(f"{yr}-12-31"), val))
        if len(pairs) < 6:
            return None
        s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
        aligned = _to_monthly_stationary(s, series_tag=clean_ind, start_date=start_date)
        return (country if country != "WLD" else "GLOBAL", aligned) if aligned is not None else None
    except Exception:
        return None


def _fetch_ons_series(dataset_id: str, start_date: str = "2000-01-01") -> tuple[str, pd.Series] | None:
    clean_id = re.sub(r"[^A-Za-z0-9_\-]", "", str(dataset_id).strip().lower())
    if not clean_id:
        return None
    try:
        r = requests.get(f"https://api.beta.ons.gov.uk/v1/datasets/{clean_id}/editions", timeout=5)
        r.raise_for_status()
        items = r.json().get("items", [])
        if not items:
            return None
        latest_links = items[0].get("links", {}).get("latest_version", {})
        ver_href = str(latest_links.get("href", "")).strip()
        if not ver_href:
            return None
        vr = requests.get(f"{ver_href}/observations", params={"geography": "K02000001"}, timeout=5)
        vr.raise_for_status()
        obs = vr.json().get("observations", [])
        pairs: list[tuple[pd.Timestamp, float]] = []
        for row in obs:
            t_raw = str(row.get("dimensions", {}).get("time", {}).get("id", "")).strip()
            v_raw = row.get("observation")
            if v_raw is None:
                continue
            try:
                val = float(v_raw)
            except Exception:
                continue
            m = re.match(r"^(\d{4})(?:-([A-Z0-9]+))?", t_raw)
            if m and np.isfinite(val):
                yr = int(m.group(1))
                mo = 12
                if m.group(2) and m.group(2).isdigit():
                    mo = max(1, min(12, int(m.group(2))))
                pairs.append((pd.Timestamp(yr, mo, 1) + pd.offsets.MonthEnd(0), val))
        if len(pairs) < 6:
            return None
        s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
        aligned = _to_monthly_stationary(s, series_tag=clean_id, start_date=start_date)
        return ("GBR", aligned) if aligned is not None else None
    except Exception:
        return None


def _fetch_open_meteo_climate(variable: str, region: str, start_date: str = "2000-01-01") -> tuple[str, pd.Series] | None:
    coords_map = {
        "DE": (51.1657, 10.4515, "DEU"),
        "DEU": (51.1657, 10.4515, "DEU"),
        "GERMANY": (51.1657, 10.4515, "DEU"),
        "US": (39.8283, -98.5795, "USA"),
        "USA": (39.8283, -98.5795, "USA"),
        "UK": (54.0, -2.0, "GBR"),
        "GBR": (54.0, -2.0, "GBR"),
    }
    lat, lon, reg_tag = coords_map.get((region or "").strip().upper(), (50.1109, 8.6821, "WLD"))
    var_clean = re.sub(r"[^a-z0-9_]", "", str(variable).strip().lower())
    if not var_clean:
        return None
    try:
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": "2000-01-01",
                "end_date": "2024-12-31",
                "daily": var_clean,
            },
            timeout=6,
        )
        r.raise_for_status()
        daily = r.json().get("daily", {})
        times = daily.get("time", [])
        vals = daily.get(var_clean, [])
        if not times or not vals or len(times) != len(vals):
            return None
        s = pd.Series(vals, index=pd.to_datetime(times))
        aligned = _to_monthly_stationary(s, series_tag=var_clean, start_date=start_date)
        return (reg_tag, aligned) if aligned is not None else None
    except Exception:
        return None


def _wants_extra_sources(query: str, region: str) -> tuple[bool, bool, bool, bool]:
    """
    Returns (enable_de, enable_uk, enable_intl_orgs, enable_climate).
    """
    reg = (region or "").strip().upper()
    toks = set(_extract_keywords(query))
    enable_de = reg in {"DE", "DEU", "GERMANY", "DEUTSCHLAND"} or bool(toks & {"germany", "deutschland", "destatis"})
    enable_uk = reg in {"UK", "GBR", "UNITED KINGDOM", "BRITAIN"} or bool(toks & {"uk", "britain", "ons"})
    enable_intl = bool(
        toks & {
            "oecd", "imf", "who", "ilo", "health", "life", "mortality", "fertility",
            "inflation", "debt", "fiscal", "productivity", "wages", "trade", "unemployment", "gdp",
        }
    )
    enable_climate = bool(toks & {"climate", "temperature", "weather", "heat", "warming", "rainfall", "precipitation", "drought"})
    return enable_de, enable_uk, enable_intl, enable_climate


def _search_destatis_catalog(query: str, limit: int = 2) -> list[dict[str, str]]:
    tokens = set(_extract_keywords(query))
    if not tokens:
        return []
    scored: list[tuple[int, str, str]] = []
    for code, title, kw in _DESTATIS_CATALOG:
        hits = len(tokens & kw)
        if hits > 0:
            scored.append((hits, code, title))
    scored.sort(reverse=True)
    return [
        {"source": "Destatis", "id": code, "name": title}
        for _, code, title in scored[:limit]
    ]


def _fetch_destatis_series(table_code: str, start_date: str = "2000-01-01") -> tuple[str, pd.Series] | None:
    """
    Queries Destatis Genesis public CSV table endpoint when reachable; returns None
    gracefully if blocked, unauthenticated, or unavailable so fallback/other cohorts proceed.
    """
    clean_code = re.sub(r"[^0-9\-]", "", str(table_code).strip())
    if not clean_code:
        return None
    urls = [
        f"https://www-genesis.destatis.de/genesis/online/data?operation=table&code={clean_code}&format=csv&language=en",
        f"https://www-genesis.destatis.de/genesis/online/data?operation=table&code={clean_code}&format=csv&language=de",
    ]
    for url in urls:
        try:
            r = requests.get(url, timeout=6, headers={"User-Agent": "causacheck/1.0"})
            r.raise_for_status()
            txt = r.text.strip()
            if not txt or "<html" in txt.lower():
                continue
            df_csv = pd.read_csv(StringIO(txt), sep=";", engine="python")
            if df_csv.shape[1] < 2:
                df_csv = pd.read_csv(StringIO(txt), sep=",", engine="python")
            if df_csv.shape[1] < 2:
                continue
            time_col = df_csv.columns[0]
            val_col = df_csv.columns[-1]
            pairs: list[tuple[pd.Timestamp, float]] = []
            for _, row in df_csv.iterrows():
                t_raw = str(row[time_col]).strip()
                v_raw = str(row[val_col]).strip().replace(",", ".")
                m = re.match(r"^(\d{4})(?:[-.](\d{2}))?", t_raw)
                try:
                    val = float(v_raw)
                except ValueError:
                    continue
                if m and np.isfinite(val):
                    yr = int(m.group(1))
                    mo = int(m.group(2)) if m.group(2) else 12
                    end_day = pd.Timestamp(yr, mo, 1) + pd.offsets.MonthEnd(0)
                    pairs.append((end_day, val))
            if len(pairs) >= 6:
                s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
                aligned = _to_monthly_stationary(s, series_tag=clean_code, start_date=start_date)
                if aligned is not None:
                    return "DEU", aligned
        except Exception:
            continue
    return None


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

    region_for_search = str(claim.get("region", "WLD")).strip()
    relevant_sources = _select_relevant_sources(claim)
    for q in clean_queries:
        if time.monotonic() > deadline:
            break
        q_hits: list[dict[str, str]] = []
        if "Eurostat" in relevant_sources:
            q_hits.extend(_search_eurostat_catalog(q))
        if time.monotonic() <= deadline and "World Bank" in relevant_sources:
            q_hits.extend(_search_wb_catalog(q, limit=3))
        if time.monotonic() <= deadline and "OWID" in relevant_sources:
            q_hits.extend(_search_owid_catalog(q, limit=2))
        if time.monotonic() <= deadline and "Destatis" in relevant_sources:
            q_hits.extend(_search_destatis_catalog(q, limit=2))
        if time.monotonic() <= deadline and "ONS" in relevant_sources:
            q_hits.extend(_search_ons_catalog(q, limit=2))
        if time.monotonic() <= deadline and "OECD" in relevant_sources:
            q_hits.extend(_search_oecd_catalog(q, limit=1))
        if time.monotonic() <= deadline and "IMF" in relevant_sources:
            q_hits.extend(_search_imf_catalog(q, limit=1))
        if time.monotonic() <= deadline and "UN/WHO/ILO" in relevant_sources:
            q_hits.extend(_search_un_who_ilo_catalog(q, limit=1))
        if time.monotonic() <= deadline and "Open-Meteo" in relevant_sources:
            q_hits.extend(_search_domain_climate_catalog(q, limit=2))
        if time.monotonic() <= deadline and "FRED" in relevant_sources:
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




from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed

_SERIES_FETCH_CACHE: dict[tuple[str, str, str], tuple[float, tuple[str, str, str, pd.Series] | None]] = {}

_SOURCE_DOMAIN_KEYWORDS: dict[str, set[str]] = {
    "FRED": {"us", "usa", "united", "states", "fed", "federal", "treasury", "cpi", "inflation", "unemployment", "payroll", "yield", "interest", "economy", "economic", "gdp"},
    "Eurostat": {"eu", "europe", "european", "euro", "eurostat", "divorce", "marriage", "fertility", "birth", "births", "mortality", "death", "population", "demography"},
    "World Bank": {"world", "global", "country", "countries", "development", "income", "poverty", "gdp", "population", "health", "education", "trade", "emissions"},
    "OWID": {"owid", "life", "expectancy", "mortality", "fertility", "urban", "co2", "carbon", "renewable", "renewables", "democracy", "rights", "population"},
    "Destatis": {"germany", "deutschland", "german", "destatis", "genesis", "berlin", "munich", "bavaria", "population", "birth", "births", "unemployment", "gdp"},
    "ONS": {"uk", "britain", "british", "england", "wales", "scotland", "ons", "labour", "labor", "unemployment", "employment", "gdp"},
    "OECD": {"oecd", "productivity", "leading", "cycle", "unemployment", "gdp", "economy", "economic"},
    "IMF": {"imf", "weo", "inflation", "debt", "fiscal", "deficit", "gdp", "growth", "unemployment"},
    "UN/WHO/ILO": {"who", "ilo", "un", "health", "life", "expectancy", "mortality", "child", "infant", "wages", "labor", "labour", "unemployment", "population"},
    "Open-Meteo": {"climate", "temperature", "weather", "heat", "warming", "rainfall", "precipitation", "drought", "environment"},
}


def _score_candidate_relevance(cand: dict[str, str], claim: dict[str, Any]) -> int:
    """
    Scores how relevant a catalog candidate is to the claim's treatment, outcome,
    search terms, and region so low-value or off-domain probes are skipped first.
    """
    claim_text = " ".join([
        str(claim.get("question", "")),
        str(claim.get("treatment", "")),
        str(claim.get("outcome", "")),
        str(claim.get("region", "")),
        " ".join(str(x) for x in (claim.get("search_terms") or [])),
    ])
    claim_tokens = set(_extract_keywords(claim_text))
    cand_tokens = set(_extract_keywords(f"{cand.get('name', '')} {cand.get('id', '')} {cand.get('query', '')}"))

    overlap = len(claim_tokens & cand_tokens)
    src = str(cand.get("source", "")).strip()
    src_kw = _SOURCE_DOMAIN_KEYWORDS.get(src, set())
    domain_hits = len(claim_tokens & src_kw)

    region_up = str(claim.get("region", "")).strip().upper()
    region_bonus = 0
    if region_up in {"DE", "DEU", "GERMANY", "DEUTSCHLAND"} and src in {"Destatis", "Eurostat"}:
        region_bonus = 3
    elif region_up in {"UK", "GBR", "UNITED KINGDOM", "BRITAIN"} and src == "ONS":
        region_bonus = 3
    elif region_up in {"US", "USA", "UNITED STATES"} and src == "FRED":
        region_bonus = 3
    elif region_up in {"EU", "EU27", "EURO AREA"} and src == "Eurostat":
        region_bonus = 3

    return overlap * 4 + domain_hits * 2 + region_bonus


def _select_relevant_sources(claim: dict[str, Any]) -> set[str]:
    """
    Selects only the data sources that are genuinely relevant to the claim's
    domain tokens and region, keeping default probes lean and targeted.
    """
    text = " ".join([
        str(claim.get("question", "")),
        str(claim.get("treatment", "")),
        str(claim.get("outcome", "")),
        str(claim.get("region", "")),
        " ".join(str(x) for x in (claim.get("search_terms") or [])),
    ])
    toks = set(_extract_keywords(text))
    reg = str(claim.get("region", "WLD")).strip().upper()

    selected: set[str] = {"World Bank", "OWID"}
    if toks & {"divorce", "marriage", "fertility", "birth", "births", "mortality", "death", "population", "demography", "eu", "europe", "european"}:
        selected.add("Eurostat")
    if reg in {"US", "USA", "UNITED STATES"} or bool(_get_fred_api_key()) or bool(toks & {"fed", "federal", "treasury", "cpi", "inflation", "yield", "interest", "payroll", "unemployment", "gdp"}):
        selected.add("FRED")
    if reg in {"DE", "DEU", "GERMANY", "DEUTSCHLAND"} or "destatis" in toks:
        selected.add("Destatis")
    if reg in {"UK", "GBR", "UNITED KINGDOM", "BRITAIN"} or "ons" in toks:
        selected.add("ONS")
    if toks & {"oecd", "productivity", "leading", "cycle"}:
        selected.add("OECD")
    if toks & {"imf", "weo", "debt", "fiscal", "deficit", "inflation"}:
        selected.add("IMF")
    if toks & {"who", "ilo", "health", "life", "expectancy", "mortality", "child", "infant", "wages"}:
        selected.add("UN/WHO/ILO")
    if toks & {"climate", "temperature", "weather", "heat", "warming", "rainfall", "precipitation", "drought", "environment"}:
        selected.add("Open-Meteo")
    return selected


def _cached_fetch_for_binding(
    source: str,
    series_id: str,
    region: str,
) -> tuple[str, str, str, pd.Series] | None:
    key = (
        (source or "").strip().lower(),
        (series_id or "").strip().lower(),
        (region or "").strip().upper(),
    )
    now = time.monotonic()
    hit = _SERIES_FETCH_CACHE.get(key)
    if hit and (now - hit[0]) < _CACHE_TTL_SECONDS:
        return hit[1]
    res = _fetch_for_binding(source, series_id, region)
    _SERIES_FETCH_CACHE[key] = (now, res)
    return res


def verify_accessible_catalog_candidates(
    claim: dict[str, Any],
    catalog_candidates: list[dict[str, str]],
    max_checks: int = 10,
    max_seconds: float = 6.0,
) -> tuple[list[dict[str, str]], pd.DataFrame]:
    """
    Ranks candidates by relevance to the claim, then probes top candidates
    concurrently using cached series fetches and a strict time budget.
    """
    region_str = str(claim.get("region", "WLD")).strip()
    ranked = sorted(
        catalog_candidates,
        key=lambda c: _score_candidate_relevance(c, claim),
        reverse=True,
    )
    selected = ranked[:max_checks]
    skipped = ranked[max_checks:]

    accessible: list[dict[str, str]] = []
    audit_rows: list[dict[str, Any]] = []
    completed_indices: set[int] = set()

    if selected:
        workers = min(4, len(selected))
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            future_map = {
                pool.submit(
                    _cached_fetch_for_binding,
                    str(cand.get("source", "")),
                    str(cand.get("id", "")),
                    region_str,
                ): (idx, cand)
                for idx, cand in enumerate(selected)
            }
            try:
                for fut in as_completed(future_map, timeout=max_seconds):
                    idx, cand = future_map[fut]
                    completed_indices.add(idx)
                    try:
                        pack = fut.result(timeout=0.2)
                    except Exception:
                        pack = None
                    if pack is not None:
                        src_k, reg_u, src_lbl, s_val = pack
                        enriched = {
                            **cand,
                            "accessible": True,
                            "cohort_source": src_k,
                            "cohort_region": reg_u,
                            "source_label": src_lbl,
                            "usable_obs": int(len(s_val)),
                            "_series": s_val,
                        }
                        accessible.append(enriched)
                        audit_rows.append({
                            "Search Term": cand.get("query", ""),
                            "Database": cand.get("source", ""),
                            "Series / Dataset ID": cand.get("id", ""),
                            "Catalog Indicator": cand.get("name", ""),
                            "Access Check": "ACCESSIBLE",
                            "Cohort / Region": f"{src_k} ({reg_u})",
                            "Usable Obs": int(len(s_val)),
                        })
                    else:
                        audit_rows.append({
                            "Search Term": cand.get("query", ""),
                            "Database": cand.get("source", ""),
                            "Series / Dataset ID": cand.get("id", ""),
                            "Catalog Indicator": cand.get("name", ""),
                            "Access Check": "UNAVAILABLE / INACCESSIBLE",
                            "Cohort / Region": "—",
                            "Usable Obs": 0,
                        })
            except FuturesTimeoutError:
                for idx, cand in enumerate(selected):
                    if idx not in completed_indices:
                        audit_rows.append({
                            "Search Term": cand.get("query", ""),
                            "Database": cand.get("source", ""),
                            "Series / Dataset ID": cand.get("id", ""),
                            "Catalog Indicator": cand.get("name", ""),
                            "Access Check": "TIMEOUT (Skipped slow source)",
                            "Cohort / Region": "—",
                            "Usable Obs": 0,
                        })
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    for cand in skipped:
        audit_rows.append({
            "Search Term": cand.get("query", ""),
            "Database": cand.get("source", ""),
            "Series / Dataset ID": cand.get("id", ""),
            "Catalog Indicator": cand.get("name", ""),
            "Access Check": "SKIPPED (Low relevance / Cap)",
            "Cohort / Region": "—",
            "Usable Obs": 0,
        })

    if not audit_rows:
        audit_rows.append({
            "Search Term": "None",
            "Database": "None",
            "Series / Dataset ID": "—",
            "Catalog Indicator": "No candidate catalog series to verify",
            "Access Check": "NO CANDIDATES",
            "Cohort / Region": "—",
            "Usable Obs": 0,
        })

    return accessible, pd.DataFrame(audit_rows)


# ---------------------------------------------------------------------------
# Metadata-Driven Variable-to-Column Association Helpers
# ---------------------------------------------------------------------------
def _enrich_candidate_metadata(
    cand: dict[str, str],
    claim: dict[str, Any],
) -> dict[str, Any]:
    src = str(cand.get("source", "")).strip()
    sid = str(cand.get("id", "")).strip()
    title = str(cand.get("name", "")).strip()
    query = str(cand.get("query", "")).strip()
    region = str(cand.get("cohort_region") or claim.get("region", "WLD")).strip()
    cohort_src = str(cand.get("cohort_source") or src).strip()
    obs = int(cand.get("usable_obs", 0) or 0)

    low_title = title.lower()
    if any(k in low_title for k in ("per capita", "share", "rate", "%", "index", "ratio")):
        unit_hint = "rate/share/index"
    elif any(k in low_title for k in ("$", "usd", "euro", "gdp", "gni", "income")):
        unit_hint = "monetary/economic"
    elif any(k in low_title for k in ("temperature", "precipitation", "co2", "emissions")):
        unit_hint = "physical/environmental"
    else:
        unit_hint = "general/demographic"

    freq_hint = "monthly/high-freq" if src in {"FRED", "Open-Meteo", "ONS"} else "annual/periodic"

    enriched = dict(cand)
    enriched["meta"] = {
        "source": src,
        "series_id": sid,
        "title": title,
        "query": query,
        "cohort_source": cohort_src,
        "cohort_region": region,
        "unit_hint": unit_hint,
        "freq_hint": freq_hint,
        "usable_obs": obs,
        "relevance_score": _score_candidate_relevance(cand, claim),
    }
    return enriched


def _score_metadata_association(
    label: str,
    role: str,
    cand: dict[str, Any],
    claim: dict[str, Any],
    used_series_keys: set[tuple[str, str]],
) -> tuple[float, str]:
    meta = cand.get("meta") or _enrich_candidate_metadata(cand, claim).get("meta", {})
    src = str(meta.get("source", cand.get("source", ""))).strip()
    sid = str(meta.get("series_id", cand.get("id", ""))).strip()
    title = str(meta.get("title", cand.get("name", ""))).strip()
    query = str(meta.get("query", cand.get("query", ""))).strip()

    var_tokens = set(_extract_keywords(f"{label} {claim.get('question', '') if role in ('Treatment', 'Outcome') else ''}"))
    core_var_tokens = set(_extract_keywords(label))
    meta_tokens = set(_extract_keywords(f"{title} {sid} {query} {src}"))

    direct_overlap = len(core_var_tokens & meta_tokens)
    broad_overlap = len(var_tokens & meta_tokens)
    score = float(direct_overlap) * 6.0 + float(max(0, broad_overlap - direct_overlap)) * 2.0

    # Reward confirmed accessible series with usable observations
    if cand.get("accessible") and int(cand.get("usable_obs", 0) or 0) >= 20:
        score += 4.0
    elif cand.get("accessible"):
        score += 1.5

    # Role-aware metadata alignment
    low_title = title.lower()
    if role == "Confounder" and any(k in low_title for k in ("gdp", "gni", "population", "unemployment", "inflation", "index", "rate")):
        score += 1.5
    elif role == "Mediator" and any(k in low_title for k in ("rate", "share", "ratio", "index", "growth", "unemployment", "fertility")):
        score += 1.0

    # Penalize reusing a series already bound to another prompt variable
    series_key = (src.lower(), sid.lower())
    if series_key in used_series_keys:
        score -= 12.0
        method = "duplicate-penalized metadata match"
    elif direct_overlap >= 1:
        method = f"metadata token match ({direct_overlap} exact term(s))"
    else:
        method = "contextual metadata match"

    return score, method


def _build_column_mapping_record(
    spec: dict[str, Any],
    cand: dict[str, Any] | None = None,
    match_method: str = "unbound",
    match_score: float = 0.0,
) -> dict[str, Any]:
    meta = (cand or {}).get("meta") or {}
    src = str(meta.get("source") or (spec.get("binding") or {}).get("source") or "None").strip()
    sid = str(meta.get("series_id") or (spec.get("binding") or {}).get("id") or "None").strip()
    title = str(meta.get("title") or (cand or {}).get("name") or "No matching catalog column").strip()
    cohort_reg = str(meta.get("cohort_region") or spec.get("effective_region") or "Unresolved").strip()
    obs = int(meta.get("usable_obs") or (cand or {}).get("usable_obs") or 0)
    is_real = bool(spec.get("is_real"))

    return {
        "node_id": spec["id"],
        "prompt_variable": spec["label"],
        "role": spec["role"],
        "dataset_source": src,
        "dataset_column_id": sid,
        "dataset_indicator_title": title,
        "cohort_region": cohort_reg,
        "unit_hint": str(meta.get("unit_hint", "unclassified")),
        "frequency_hint": str(meta.get("freq_hint", "aligned-monthly")),
        "match_method": match_method,
        "match_score": round(float(match_score), 2),
        "usable_obs": obs,
        "data_status": "REAL" if is_real else ("CANDIDATE_ONLY" if cand else "SYNTHETIC / MODELED"),
    }



# ---------------------------------------------------------------------------
# Step 3: Data-Grounded Variable & Role Selection (Claim + Discovered Catalog)
# ---------------------------------------------------------------------------
def select_grounded_variables(
    claim: dict[str, Any],
    accessible_candidates: list[dict[str, str]],
    all_candidates: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame, bool]:
    raw_pool = accessible_candidates if accessible_candidates else (all_candidates or [])
    verified_pool = [_enrich_candidate_metadata(c, claim) for c in raw_pool]
    catalog_summary = [
        {
            "source": c["source"],
            "id": c["id"],
            "name": c["name"],
            "cohort": f"{c.get('cohort_source', c['source'])} ({c.get('cohort_region', claim.get('region', 'WLD'))})",
            "unit_hint": c.get("meta", {}).get("unit_hint", ""),
            "usable_obs": c.get("usable_obs", 0),
            "matched_term": c.get("query", ""),
        }
        for c in verified_pool[:18]
    ]
    claim["accessible_series_count"] = len(accessible_candidates)

    prompt = (
        "Given the user's causal question and ONLY the data-verified, accessible catalog series "
        "confirmed reachable across FRED, Eurostat, World Bank, OWID, and targeted national/international sources (such as Destatis), select a causal variable set "
        "grounded in accessible series whenever possible, while preserving the user's intended treatment and outcome.\n"
        "Return strictly valid JSON with:\n"
        "- 'treatment_label': concise label for treatment\n"
        "- 'outcome_label': concise label for outcome\n"
        "- 'confounders': list of 1 to 2 concise labels (prefer verified accessible indicators if applicable)\n"
        "- 'mediators': list of 1 to 2 concise labels\n"
        "- 'bindings': dict mapping any selected label to an object {'source': 'FRED'|'Eurostat'|'World Bank'|'OWID'|'Destatis', 'id': '<series_or_dataset_id_or_slug>'} ONLY using series present in Verified Accessible Series\n"
        f"Question: {claim.get('question')}\n"
        f"Treatment: {claim.get('treatment')} | Outcome: {claim.get('outcome')} | Region: {claim.get('region')}\n"
        f"Verified Accessible Series ({len(accessible_candidates)} confirmed): {json.dumps(catalog_summary)}"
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

    used_series_keys: set[tuple[str, str]] = set()

    def _find_best_metadata_match(
        label: str,
        role: str,
        preferred_binding: Any = None,
    ) -> tuple[dict[str, str] | None, dict[str, Any] | None, str, float]:
        if isinstance(preferred_binding, dict) and preferred_binding.get("source") and preferred_binding.get("id"):
            p_src = str(preferred_binding["source"]).strip()
            p_id = str(preferred_binding["id"]).strip()
            matched_cand = next(
                (
                    c for c in verified_pool
                    if str(c.get("source", "")).strip().lower() == p_src.lower()
                    and str(c.get("id", "")).strip().lower() == p_id.lower()
                ),
                None,
            )
            key = (p_src.lower(), p_id.lower())
            if key not in used_series_keys:
                used_series_keys.add(key)
                sc, _ = _score_metadata_association(label, role, matched_cand or {"source": p_src, "id": p_id, "name": p_id}, claim, set())
                return {"source": p_src, "id": p_id}, matched_cand, "explicit LLM metadata binding", max(sc, 5.0)

        best_score = -999.0
        best_cand: dict[str, Any] | None = None
        best_method = "unbound"
        for cand in verified_pool:
            sc, meth = _score_metadata_association(label, role, cand, claim, used_series_keys)
            if sc > best_score:
                best_score = sc
                best_cand = cand
                best_method = meth

        if best_cand is not None and best_score >= 2.0:
            b_src = str(best_cand["source"]).strip()
            b_id = str(best_cand["id"]).strip()
            used_series_keys.add((b_src.lower(), b_id.lower()))
            return {"source": b_src, "id": b_id}, best_cand, best_method, best_score
        return None, None, "no faithful metadata match", 0.0

    used_ids: set[str] = set()
    node_specs: list[dict[str, Any]] = []

    ordered_items: list[tuple[str, str]] = (
        [(c, "Confounder") for c in confounders]
        + [(treatment_label, "Treatment")]
        + [(m, "Mediator") for m in mediators]
        + [(outcome_label, "Outcome")]
    )

    for idx, (lbl, role) in enumerate(ordered_items):
        binding, matched_cand, m_method, m_score = _find_best_metadata_match(
            lbl, role, raw_bindings.get(lbl)
        )

        fallback_prefix = {"Confounder": f"Conf_{idx+1}", "Treatment": "Treat", "Mediator": f"Med_{idx+1}", "Outcome": "Outcome"}[role]
        spec: dict[str, Any] = {
            "id": _slug_node(lbl, fallback_prefix, used_ids),
            "label": lbl,
            "role": role,
            "binding": binding,
            "_matched_candidate": matched_cand,
        }
        spec["column_mapping"] = _build_column_mapping_record(spec, matched_cand, m_method, m_score)
        node_specs.append(spec)

    claim["grounded_variables"] = {
        "treatment": treatment_label,
        "outcome": outcome_label,
        "confounders": confounders,
        "mediators": mediators,
        "column_mappings": [s["column_mapping"] for s in node_specs],
    }

    ind_df = pd.DataFrame([
        {
            "Node": s["id"],
            "Role": s["role"],
            "Prompt Variable": s["label"],
            "Matched Dataset Column": (
                f"{s['binding']['source']}: {s['binding']['id']}"
                if s.get("binding")
                else "Unbound (Pending real check / synthetic suggestion)"
            ),
            "Dataset Indicator Title": s["column_mapping"]["dataset_indicator_title"],
            "Match Method": s["column_mapping"]["match_method"],
            "Score": s["column_mapping"]["match_score"],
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
    if "destatis" in src:
        res = _fetch_destatis_series(series_id)
        if res is not None:
            geo_used, s = res
            return "Destatis", geo_used, f"Destatis ({series_id}, {geo_used})", s
        return None
    if "oecd" in src:
        res = _fetch_oecd_series(series_id, region)
        if res is not None:
            reg_u, s = res
            return "OECD", reg_u, f"OECD ({series_id}, {reg_u})", s
        return None
    if "imf" in src:
        res = _fetch_imf_series(series_id, region)
        if res is not None:
            reg_u, s = res
            return "IMF", reg_u, f"IMF ({series_id}, {reg_u})", s
        return None
    if "who" in src or "un/" in src or "ilo" in src:
        res = _fetch_who_series(series_id, region)
        if res is not None:
            reg_u, s = res
            return "UN/WHO/ILO", reg_u, f"WHO/UN/ILO ({series_id}, {reg_u})", s
        return None
    if "ons" in src:
        res = _fetch_ons_series(series_id)
        if res is not None:
            reg_u, s = res
            return "ONS", reg_u, f"ONS ({series_id}, {reg_u})", s
        return None
    if "open-meteo" in src or "climate" in src:
        res = _fetch_open_meteo_climate(series_id, region)
        if res is not None:
            reg_u, s = res
            return "Open-Meteo", reg_u, f"Open-Meteo ({series_id}, {reg_u})", s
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
            pack = _cached_fetch_for_binding(cand["source"], cand["id"], cohort_region)
            if pack is not None:
                src_k, reg_u, src_lbl, s_val = pack
                if (src_k, reg_u) == (cohort_source, cohort_region):
                    recovered[nid] = (src_k, reg_u, f"Proactive {src_lbl}", s_val)
                    break

    return recovered



def _build_region_fallback_order(region: str) -> list[str]:
    """
    Builds a deterministic region/cohort priority ladder, e.g.:
    specific region/country -> EU -> US -> China -> World/Global.
    """
    reg = (region or "WLD").strip().upper()
    ladder: list[str] = []

    def _add(code: str) -> None:
        c = code.strip().upper()
        if c and c not in ladder:
            ladder.append(c)

    if reg in {"DE", "DEU", "GERMANY", "DEUTSCHLAND"}:
        _add("DEU")
        _add("EU27_2020")
        _add("USA")
        _add("CHN")
        _add("WLD")
    elif reg in {"EU", "EU27", "EU27_2020", "EURO", "EURO AREA", "EUROPEAN UNION"}:
        _add("EU27_2020")
        _add("DEU")
        _add("USA")
        _add("CHN")
        _add("WLD")
    elif reg in {"US", "USA", "UNITED STATES"}:
        _add("USA")
        _add("EU27_2020")
        _add("CHN")
        _add("WLD")
    elif reg in {"CN", "CHN", "CHINA"}:
        _add("CHN")
        _add("USA")
        _add("EU27_2020")
        _add("WLD")
    elif reg in {"UK", "GBR", "UNITED KINGDOM", "BRITAIN"}:
        _add("GBR")
        _add("EU27_2020")
        _add("USA")
        _add("CHN")
        _add("WLD")
    else:
        _add(reg if reg not in {"WLD", "WORLD", "GLOBAL", "UNSPECIFIED"} else "")
        _add("EU27_2020")
        _add("USA")
        _add("CHN")
        _add("WLD")

    return ladder


def _sources_for_region_tier(tier_code: str, toks: set[str]) -> list[str]:
    """
    Returns ordered database sources suited for a given region tier.
    """
    t = tier_code.upper()
    if t in {"DEU", "GERMANY"}:
        srcs = ["Destatis", "Eurostat", "World Bank", "OWID", "OECD", "IMF"]
    elif t in {"EU27_2020", "EU"}:
        srcs = ["Eurostat", "World Bank", "OWID", "OECD", "IMF"]
    elif t in {"USA", "US"}:
        srcs = ["FRED", "World Bank", "OWID", "OECD", "IMF"]
    elif t in {"CHN", "CN"}:
        srcs = ["World Bank", "OWID", "IMF", "OECD", "UN/WHO/ILO"]
    elif t in {"GBR", "UK"}:
        srcs = ["ONS", "World Bank", "OWID", "OECD", "IMF"]
    else:
        srcs = ["World Bank", "OWID", "IMF", "UN/WHO/ILO", "OECD", "FRED", "Eurostat"]

    if toks & {"climate", "temperature", "weather", "heat", "warming", "rainfall", "precipitation", "drought"}:
        srcs.append("Open-Meteo")
    return srcs


def _region_variants_for_tier(tier_code: str) -> list[str]:
    t = tier_code.upper()
    if t == "DEU":
        return ["DEU", "DE", "Germany"]
    if t == "EU27_2020":
        return ["EU27_2020", "EU27", "EU"]
    if t == "USA":
        return ["USA", "US", "United States"]
    if t == "CHN":
        return ["CHN", "CN", "China"]
    if t == "GBR":
        return ["GBR", "UK", "United Kingdom"]
    return [t or "WLD", "WLD", "World"]


def _fetch_along_region_ladder(
    source: str,
    series_id: str,
    requested_region: str,
    toks: set[str] | None = None,
) -> tuple[str, str, str, pd.Series] | None:
    """
    Tries fetching a series following the region priority ladder
    (specific country/region -> EU -> US -> China -> World), while keeping
    each attempted series/region pair cached.
    """
    ladder = _build_region_fallback_order(requested_region)
    for tier in ladder:
        for reg_variant in _region_variants_for_tier(tier):
            pack = _cached_fetch_for_binding(source, series_id, reg_variant)
            if pack is not None:
                src_k, reg_u, src_lbl, s_val = pack
                if tier == ladder[0]:
                    lbl = src_lbl
                else:
                    lbl = f"{src_lbl} [Fallback tier: {tier}]"
                return src_k, reg_u, lbl, s_val
    return None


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

    ladder = _build_region_fallback_order(preferred_region)
    ladder_rank = {code.lower(): idx for idx, code in enumerate(ladder)}

    def _cohort_priority(k: tuple[str, str]) -> tuple[int, int]:
        src_k, reg_u = k[0].lower(), k[1].lower()
        best_pos = len(ladder) + 1
        for code, pos in ladder_rank.items():
            if code and (code in reg_u or reg_u in code):
                best_pos = min(best_pos, pos)
        # Prefer cohorts with more matched series, then earlier region tier
        return (counts[k], -best_pos)

    best_cohort = max(counts.keys(), key=_cohort_priority)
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

    pre_probed: dict[tuple[str, str], tuple[str, str, str, pd.Series]] = {}
    for cand in catalog_candidates:
        if "_series" in cand and cand.get("cohort_source") and cand.get("cohort_region"):
            pre_probed[(str(cand.get("source", "")), str(cand.get("id", "")))] = (
                str(cand["cohort_source"]),
                str(cand["cohort_region"]),
                str(cand.get("source_label") or f"{cand['cohort_source']} ({cand['id']})"),
                cand["_series"],
            )

    for spec in node_specs:
        lbl = spec["label"]
        binding = spec.get("binding")
        pack: tuple[str, str, str, pd.Series] | None = None

        toks = set(_extract_keywords(lbl))
        if isinstance(binding, dict) and binding.get("source") and binding.get("id"):
            b_key = (str(binding["source"]), str(binding["id"]))
            pack = pre_probed.get(b_key) or _fetch_along_region_ladder(
                str(binding["source"]), str(binding["id"]), region_str, toks=toks
            )

        if pack is None:
            ranked_cands = sorted(
                catalog_candidates,
                key=lambda c: _score_candidate_relevance(c, claim),
                reverse=True,
            )
            for cand in ranked_cands[:8]:
                hay = f"{cand.get('name', '')} {cand.get('query', '')}".lower()
                if not toks or any(t in hay for t in toks):
                    c_key = (str(cand.get("source", "")), str(cand.get("id", "")))
                    pack = pre_probed.get(c_key) or _fetch_along_region_ladder(
                        cand["source"], cand["id"], region_str, toks=toks
                    )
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
@dataclass
class DataAvailabilityReport:
    claim: dict[str, Any]
    stage1_catalog_df: pd.DataFrame
    stage2_catalog_df: pd.DataFrame
    node_specs: list[dict[str, Any]]
    indicators_df: pd.DataFrame
    provenance_df: pd.DataFrame
    timeseries_df: pd.DataFrame
    scope_summary: dict[str, Any]
    data_source_note: str
    announcement_text: str
    llm_used: bool
    dag_dot_graph: str = ""
    dag_edges: list[tuple[str, str, str]] = None  # type: ignore[assignment]
    mapping_df: pd.DataFrame = None  # type: ignore[assignment]
    synthetic_suggestions: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.dag_edges is None:
            self.dag_edges = []
        if self.mapping_df is None:
            self.mapping_df = pd.DataFrame()
        if self.synthetic_suggestions is None:
            self.synthetic_suggestions = []


def search_for_indicators(
    node_specs: list[dict[str, Any]],
    claim: dict[str, Any],
    existing_candidates: list[dict[str, str]],
) -> tuple[list[dict[str, str]], pd.DataFrame]:
    """
    Stage 2 search: runs targeted catalog lookups for each grounded variable
    indicator so specific confounders/mediators/outcomes get their own hits.
    """
    seen = {(c.get("source"), c.get("id")) for c in existing_candidates}
    extra_candidates: list[dict[str, str]] = []
    rows: list[dict[str, str]] = []

    relevant_sources = _select_relevant_sources(claim)

    for spec in node_specs:
        ind_query = str(spec.get("label", "")).strip()
        if not ind_query:
            continue

        hits: list[dict[str, str]] = []
        if "Eurostat" in relevant_sources:
            hits.extend(_search_eurostat_catalog(ind_query))
        if "World Bank" in relevant_sources:
            hits.extend(_search_wb_catalog(ind_query, limit=3))
        if "OWID" in relevant_sources:
            hits.extend(_search_owid_catalog(ind_query, limit=2))
        if "Destatis" in relevant_sources:
            hits.extend(_search_destatis_catalog(ind_query, limit=2))
        if "ONS" in relevant_sources:
            hits.extend(_search_ons_catalog(ind_query, limit=2))
        if "OECD" in relevant_sources:
            hits.extend(_search_oecd_catalog(ind_query, limit=2))
        if "IMF" in relevant_sources:
            hits.extend(_search_imf_catalog(ind_query, limit=2))
        if "UN/WHO/ILO" in relevant_sources:
            hits.extend(_search_un_who_ilo_catalog(ind_query, limit=2))
        if "Open-Meteo" in relevant_sources:
            hits.extend(_search_domain_climate_catalog(ind_query, limit=2))
        if "FRED" in relevant_sources:
            hits.extend(_search_fred_catalog(ind_query, limit=3))

        for item in hits:
            key = (item["source"], item["id"])
            if key not in seen:
                seen.add(key)
                enriched = {**item, "query": ind_query, "target_node": spec["id"]}
                extra_candidates.append(enriched)
                rows.append({
                    "Indicator": ind_query,
                    "Role": spec["role"],
                    "Database": item["source"],
                    "Series / Dataset ID": item["id"],
                    "Catalog Indicator": item["name"],
                })

        if not spec.get("binding") and hits:
            spec["binding"] = {"source": hits[0]["source"], "id": hits[0]["id"]}

    combined = existing_candidates + extra_candidates
    stage2_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        [{"Indicator": "—", "Role": "—", "Database": "None", "Series / Dataset ID": "—", "Catalog Indicator": "No additional Stage 2 series found"}]
    )
    return combined, stage2_df


def _build_mapping_dataframe(node_specs: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for s in node_specs:
        cm = s.get("column_mapping") or _build_column_mapping_record(s)
        rows.append({
            "Prompt Variable": cm.get("prompt_variable", s["label"]),
            "Role": cm.get("role", s["role"]),
            "Dataset Source": cm.get("dataset_source", "None"),
            "Dataset Column ID": cm.get("dataset_column_id", "None"),
            "Dataset Indicator Title": cm.get("dataset_indicator_title", ""),
            "Cohort Region": cm.get("cohort_region", "Unresolved"),
            "Match Method": cm.get("match_method", ""),
            "Score": cm.get("match_score", 0.0),
            "Obs": cm.get("usable_obs", 0),
            "Status": "REAL" if s.get("is_real") else cm.get("data_status", "PENDING"),
        })
    return pd.DataFrame(rows)


def format_data_announcement(
    scope_summary: dict[str, Any],
    provenance_df: pd.DataFrame,
    data_note: str,
    synthetic_suggestions: list[str] | None = None,
    dag_ready: bool = True,
) -> str:
    real_items = scope_summary.get("available_attributes", [])
    missing_items = synthetic_suggestions if synthetic_suggestions is not None else scope_summary.get("synthetic_attributes", [])
    cohort = scope_summary.get("cohort", "None (Real Cohort Not Found)")
    regions = ", ".join(scope_summary.get("available_regions", []))

    lines = [
        "### 1. Real Data & Metadata Association Summary (Before Synthetic Fallback)",
        f"- **Selected Real Cohort:** {cohort} (Regions: {regions})",
        f"- **Confirmed Real Data ({len(real_items)}):** {', '.join(real_items) if real_items else 'None'}",
        f"- **Variables Without Confirmed Real Data ({len(missing_items)}):** {', '.join(missing_items) if missing_items else 'None'}",
        f"- **Status Note:** {data_note}",
    ]
    if dag_ready:
        lines.append("- **Causal DAG Preview:** Constructed from the parsed roles & metadata mappings below for your review before running downstream modeling.")
    if missing_items:
        lines.append("")
        lines.append("### 2. Proposed Synthetic Fallback (Suggested Only After Reviewing Real Data & DAG)")
        lines.append(
            f"- For variables lacking confirmed real same-cohort series ({', '.join(missing_items)}), "
            "synthetic/modeled series can be generated *only if you confirm*."
        )
    if not real_items:
        lines.append(
            "- **Notice:** Zero real same-cohort variables were confirmed. Proceeding without real data requires explicitly allowing a synthetic-only run."
        )
    lines.append("")
    lines.append("Review the real data, metadata mappings, and causal DAG above, then confirm to apply synthetic fallback (if needed) and run the remaining analysis steps.")
    return "\n".join(lines)


def discover_and_announce_data(
    question: str,
    progress_cb: Callable[[int, str], None] | None = None,
) -> DataAvailabilityReport:
    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    log(1, "Step 1/4 — Parsing claim, variables & search terms...")
    claim, llm_parse_used = parse_claim(question)

    log(2, "Step 2/4 — Stage 1 catalog search & metadata candidate enrichment...")
    stage1_candidates, stage1_df = discover_catalog_candidates(claim)
    accessible_s1, _ = verify_accessible_catalog_candidates(claim, stage1_candidates)
    node_specs, _, llm_var_used = select_grounded_variables(
        claim, accessible_s1, all_candidates=stage1_candidates
    )

    log(3, "Step 3/4 — Stage 2 indicator-targeted search & metadata column association...")
    all_candidates, stage2_df = search_for_indicators(node_specs, claim, stage1_candidates)
    accessible_all, _ = verify_accessible_catalog_candidates(claim, all_candidates, max_checks=16, max_seconds=8.0)

    # Re-run metadata matching across all verified candidates to pick cleanest non-overlapping bindings
    enriched_pool = [_enrich_candidate_metadata(c, claim) for c in (accessible_all or all_candidates)]
    used_keys: set[tuple[str, str]] = set()
    for spec in node_specs:
        best_sc = -999.0
        best_c: dict[str, Any] | None = None
        best_m = "unbound"
        for c in enriched_pool:
            sc, m = _score_metadata_association(spec["label"], spec["role"], c, claim, used_keys)
            if sc > best_sc:
                best_sc = sc
                best_c = c
                best_m = m
        if best_c is not None and best_sc >= 2.0:
            b_src = str(best_c["source"]).strip()
            b_id = str(best_c["id"]).strip()
            used_keys.add((b_src.lower(), b_id.lower()))
            spec["binding"] = {"source": b_src, "id": b_id}
            spec["_matched_candidate"] = best_c
            spec["column_mapping"] = _build_column_mapping_record(spec, best_c, best_m, best_sc)

    log(4, "Step 4/4 — Inspecting real same-cohort data & drawing causal DAG before synthetic fallback...")
    indicators_df, ts_df, prov_df, data_note, scope_summary = fetch_and_align_data(
        claim, node_specs, accessible_all or all_candidates
    )
    synthetic_suggestions = list(scope_summary.get("synthetic_attributes", []))
    dag_edges, dag_dot_graph = build_causal_graph(node_specs)
    mapping_df = _build_mapping_dataframe(node_specs)
    announcement = format_data_announcement(
        scope_summary,
        prov_df,
        data_note,
        synthetic_suggestions=synthetic_suggestions,
        dag_ready=True,
    )

    return DataAvailabilityReport(
        claim=claim,
        stage1_catalog_df=stage1_df,
        stage2_catalog_df=stage2_df,
        node_specs=node_specs,
        indicators_df=indicators_df,
        provenance_df=prov_df,
        timeseries_df=ts_df,
        scope_summary=scope_summary,
        data_source_note=data_note,
        announcement_text=announcement,
        llm_used=llm_parse_used or llm_var_used,
        dag_dot_graph=dag_dot_graph,
        dag_edges=dag_edges,
        mapping_df=mapping_df,
        synthetic_suggestions=synthetic_suggestions,
    )


def run_analysis_after_confirmation(
    report: DataAvailabilityReport,
    confirmed: bool = True,
    allow_all_synthetic: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult | None:
    if not confirmed:
        return None

    real_count = len(report.scope_summary.get("available_attributes", []))
    if real_count == 0 and not allow_all_synthetic:
        raise ValueError(
            "No real same-cohort data was found (0 real variables). "
            "Set allow_all_synthetic=True only if you explicitly want a synthetic-only run."
        )

    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    log(5, "Step 5/9 — Running alignment diagnostics...")
    diagnostics_df = compute_alignment_diagnostics(report.timeseries_df, report.node_specs)

    log(6, "Step 6/9 — Building causal DAG and verifying acyclicity...")
    edges, dot_graph = build_causal_graph(report.node_specs)

    log(7, "Step 7/9 — Training Temporal Causal GNN...")
    log(8, "Step 8/9 — Computing XAI attribution & sensitivity...")
    metrics, attr_df, edge_xai_df, sensitivity_df = train_gnn_and_explain(
        report.timeseries_df, report.node_specs, edges
    )

    log(9, "Step 9/9 — Synthesizing final scope-bounded explanation...")
    summary, llm_sum_used = synthesize_explanation(
        report.claim,
        report.node_specs,
        attr_df,
        edge_xai_df,
        sensitivity_df,
        report.scope_summary,
        metrics,
        report.data_source_note,
    )

    combined_catalog = pd.concat([report.stage1_catalog_df, report.stage2_catalog_df], ignore_index=True)

    return WorkflowResult(
        claim=report.claim,
        catalog_df=combined_catalog,
        indicators=report.indicators_df,
        timeseries=report.timeseries_df,
        provenance_df=report.provenance_df,
        diagnostics_df=diagnostics_df,
        dot_graph=dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=9),
        graph_edges=edges,
        node_names=[n["id"] for n in report.node_specs],
        metrics=metrics,
        shap_df=attr_df,
        edge_xai_df=edge_xai_df,
        sensitivity_df=sensitivity_df,
        scope_summary=report.scope_summary,
        summary=summary,
        data_source_note=report.data_source_note,
        llm_used=report.llm_used or llm_sum_used,
    )


def run_full_causal_workflow(
    question: str,
    progress_cb: Callable[[int, str], None] | None = None,
    *,
    user_confirmed: bool = False,
    allow_all_synthetic: bool = False,
    pending_report: DataAvailabilityReport | None = None,
) -> DataAvailabilityReport | WorkflowResult | None:
    """
    Two-stage workflow with explicit user confirmation gate:
    1. If `pending_report` is not provided, runs Stage 1 + variable selection +
       Stage 2 indicator search and returns `DataAvailabilityReport` (announcing
       available real vs. synthetic data) without running the analysis.
    2. Once `user_confirmed=True` (passing `pending_report`), runs Steps 5-9
       and returns `WorkflowResult`.
    """
    report = pending_report if pending_report is not None else discover_and_announce_data(question, progress_cb=progress_cb)
    if not user_confirmed:
        return report
    return run_analysis_after_confirmation(
        report,
        confirmed=True,
        allow_all_synthetic=allow_all_synthetic,
        progress_cb=progress_cb,
    )
