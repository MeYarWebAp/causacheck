from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn


STEP_DEFINITIONS: list[tuple[int, str, str]] = [
    (1, "Claim Parsing", "Extract treatment, outcome, region & horizon"),
    (2, "Variables", "Identify confounders, treatment, mediators & outcome"),
    (3, "Proxies & Roles", "Map concepts to empirical indicators or proxies"),
    (4, "Database Discovery", "Route each indicator to relevant databases & series"),
    (5, "Data & Provenance", "Fetch live series & flag synthetic/modeled series"),
    (6, "Causal DAG", "Build directed graph & validate acyclicity"),
    (7, "Temporal GNN", "Train time-aware PyTorch GNN on N nodes"),
    (8, "XAI Attribution", "Compute feature & edge sensitivity"),
    (9, "Synthesis", "Generate calibrated natural-language verdict"),
]

_WB_INDICATOR_CACHE: list[tuple[str, str]] | None = None

_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "has", "have", "how", "in", "into", "is",
    "it", "its", "lead", "leads", "led", "of", "on", "or", "rate", "rates",
    "the", "their", "there", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would",
}

_DEMOGRAPHIC_KEYWORDS: set[str] = {
    "marriage", "marriages", "marrying", "divorce", "divorces", "fertility",
    "birth", "births", "mortality", "death", "deaths", "population", "age",
    "household", "family", "demography", "demographic", "union", "cohabitation",
}

_MACRO_KEYWORDS: set[str] = {
    "inflation", "cpi", "gdp", "interest", "rate", "fedfunds", "unemployment",
    "employment", "wage", "wages", "income", "debt", "yield", "treasury",
    "production", "trade", "exports", "imports", "money", "credit",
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


@dataclass
class WorkflowResult:
    claim: dict[str, Any]
    indicators: pd.DataFrame
    discovery_df: pd.DataFrame
    timeseries: pd.DataFrame
    provenance_df: pd.DataFrame
    dot_graph: str
    step_graph_dot: str
    graph_edges: list[tuple[str, str, str]]
    node_names: list[str]
    metrics: dict[str, Any]
    shap_df: pd.DataFrame
    edge_xai_df: pd.DataFrame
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
            if "generateContent" in methods and "gemini" in name.lower():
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
        if m.strip()
    ]
    if api_key:
        candidates.extend(_discover_gemini_models(api_key))
    seen: list[str] = []
    for m in candidates:
        if m not in seen:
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
            r = requests.post(url, json=payload, timeout=20)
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


def _call_gemini_json(prompt: str) -> tuple[dict[str, Any] | None, str | None]:
    raw, err = _call_gemini(prompt, json_mode=True)
    if not raw:
        return None, err
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "Gemini JSON root is not an object"
    except Exception as exc:
        return None, f"JSON parse error: {exc}"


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
# Steps 1 & 2: Generic Claim & Role Extraction (Gemini + Rule Fallback)
# ---------------------------------------------------------------------------
def extract_claim_and_variables(question: str) -> tuple[dict[str, Any], bool]:
    prompt = (
        "Analyze this causal claim or research question and return strictly valid JSON with:\n"
        "- 'question': string\n"
        "- 'treatment': concise label for the proposed cause or intervention\n"
        "- 'outcome': concise label for the target outcome\n"
        "- 'confounders': list of 1 to 2 concise labels for common causes\n"
        "- 'mediators': list of 1 to 2 concise labels for intermediate channels\n"
        "- 'region': concise scope (country/region name or ISO code if mentioned or implied, else 'WLD' or 'USA')\n"
        "- 'horizon': concise time scope or 'Monthly'\n"
        "- 'fred_candidates': optional dict mapping any label above to a FRED series ID ONLY if confident\n"
        f"Input:\n{question}"
    )
    data, err = _call_gemini_json(prompt)
    if data and data.get("treatment") and data.get("outcome"):
        data.setdefault("question", question)
        data.setdefault("confounders", ["Common Cause"])
        data.setdefault("mediators", ["Intermediate Channel"])
        data.setdefault("region", "WLD")
        data.setdefault("horizon", "Monthly")
        data.setdefault("fred_candidates", {})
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
        "confounders": ["Common Cause"],
        "mediators": ["Intermediate Channel"],
        "region": "WLD",
        "horizon": "Monthly",
        "fred_candidates": {},
    }
    if err:
        fallback["llm_error"] = err
    elif data is not None:
        fallback["llm_error"] = "Gemini JSON missing 'treatment' or 'outcome'."
    return fallback, False


# ---------------------------------------------------------------------------
# Step 3: Node Schema & Indicator Mapping
# ---------------------------------------------------------------------------
def build_node_schema(claim: dict[str, Any]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    used_ids: set[str] = set()
    node_specs: list[dict[str, Any]] = []

    confounders = [str(c) for c in claim.get("confounders", []) if str(c).strip()][:2] or ["Common Cause"]
    mediators = [str(m) for m in claim.get("mediators", []) if str(m).strip()][:2] or ["Intermediate Channel"]
    treatment_label = str(claim.get("treatment", "Treatment")).strip()
    outcome_label = str(claim.get("outcome", "Outcome")).strip()
    fred_map: dict[str, str] = claim.get("fred_candidates", {}) or {}

    for i, lbl in enumerate(confounders):
        node_specs.append({
            "id": _slug_node(lbl, f"Conf_{i+1}", used_ids),
            "label": lbl,
            "role": "Confounder",
            "series_id": str(fred_map.get(lbl, "")).strip(),
        })

    node_specs.append({
        "id": _slug_node(treatment_label, "Treatment", used_ids),
        "label": treatment_label,
        "role": "Treatment",
        "series_id": str(fred_map.get(treatment_label, "")).strip(),
    })

    for i, lbl in enumerate(mediators):
        node_specs.append({
            "id": _slug_node(lbl, f"Med_{i+1}", used_ids),
            "label": lbl,
            "role": "Mediator",
            "series_id": str(fred_map.get(lbl, "")).strip(),
        })

    node_specs.append({
        "id": _slug_node(outcome_label, "Outcome", used_ids),
        "label": outcome_label,
        "role": "Outcome",
        "series_id": str(fred_map.get(outcome_label, "")).strip(),
    })

    ind_df = pd.DataFrame([
        {
            "Node": s["id"],
            "Role": s["role"],
            "Indicator": s["label"],
            "Initial Candidate": s["series_id"] or "Pending Database Discovery",
            "Lags": "t-1..t-4",
        }
        for s in node_specs
    ])
    return node_specs, ind_df


# ---------------------------------------------------------------------------
# Step 4: Database Discovery (Route Indicators to Relevant Databases & Series)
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


def _search_fred_candidates(label: str) -> list[str]:
    keywords = _extract_keywords(label)
    if not keywords:
        return []
    query = " ".join(keywords[:4])
    candidates: list[str] = []

    fred_key = _get_fred_api_key()
    if fred_key:
        try:
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/search",
                params={"search_text": query, "api_key": fred_key, "file_type": "json", "limit": 6},
                timeout=8,
            )
            r.raise_for_status()
            for item in r.json().get("seriess", []):
                sid = str(item.get("id", "")).strip()
                if sid and sid not in candidates:
                    candidates.append(sid)
        except Exception:
            pass

    if not candidates:
        try:
            r = requests.get(
                "https://fred.stlouisfed.org/tags/series",
                params={"t": query},
                timeout=8,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            r.raise_for_status()
            for sid in re.findall(r"/series/([A-Z0-9_]{3,25})", r.text):
                if not sid.startswith("CATEGORY") and sid not in candidates:
                    candidates.append(sid)
        except Exception:
            pass

    return candidates[:5]


def _load_world_bank_indicators() -> list[tuple[str, str]]:
    global _WB_INDICATOR_CACHE
    if _WB_INDICATOR_CACHE is not None:
        return _WB_INDICATOR_CACHE
    try:
        r = requests.get(
            "https://api.worldbank.org/v2/indicator",
            params={"format": "json", "per_page": 20000},
            timeout=12,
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
            return items
    except Exception:
        pass
    _WB_INDICATOR_CACHE = []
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


def _discover_wb_candidates(label: str, limit: int = 4) -> list[tuple[str, str]]:
    tokens = _extract_keywords(label)
    if not tokens:
        return []
    catalog = _load_world_bank_indicators()
    if not catalog:
        return []
    scored: list[tuple[int, str, str]] = []
    for code, name in catalog:
        low = name.lower()
        hits = sum(1 for tok in tokens if tok in low)
        if hits > 0:
            score = hits * 10 - len(code)
            scored.append((score, code, name))
    scored.sort(reverse=True)
    return [(code, name) for _, code, name in scored[:limit]]


def _fetch_wb_indicator_series(code: str, country: str, start_date: str = "2000-01-01") -> pd.Series | None:
    try:
        r = requests.get(
            f"https://api.worldbank.org/v2/country/{country}/indicator/{code}",
            params={"format": "json", "per_page": 100},
            timeout=8,
        )
        r.raise_for_status()
        data = r.json()
        if not (isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list)):
            return None
        pairs: list[tuple[pd.Timestamp, float]] = []
        for obs in data[1]:
            val = obs.get("value")
            yr = str(obs.get("date", "")).strip()
            if val is not None and yr.isdigit():
                pairs.append((pd.Timestamp(f"{yr}-12-31"), float(val)))
        if len(pairs) < 6:
            return None
        s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
        return _to_monthly_stationary(s, series_tag=code, start_date=start_date)
    except Exception:
        return None


def _discover_eurostat_dataset(label: str) -> str | None:
    tokens = set(_extract_keywords(label))
    if not tokens:
        return None
    if tokens & {"divorce", "divorces"}:
        return "demo_ndivind"
    if tokens & {"marriage", "marriages", "marrying", "union"}:
        if "age" in tokens:
            return "demo_nsinagec"
        return "demo_nind"
    if tokens & {"fertility", "birth", "births"}:
        return "demo_fer"
    if tokens & {"mortality", "death", "deaths"}:
        return "demo_mor"
    if tokens & {"population", "demography", "demographic"}:
        return "demo_ind"
    return None


def _resolve_eurostat_geo(region: str) -> str:
    reg = (region or "").strip().upper()
    if reg in _EU_COUNTRIES:
        return reg
    for code, name in _EU_COUNTRIES.items():
        if name.lower() in reg.lower():
            return code
    return "EU27_2020"


def _fetch_eurostat_series(dataset_code: str, region: str, start_date: str = "2000-01-01") -> pd.Series | None:
    geo = _resolve_eurostat_geo(region)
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
            return None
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
            return None
        s = pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([d for d, _ in pairs]))
        return _to_monthly_stationary(s, series_tag=dataset_code, start_date=start_date)
    except Exception:
        return None


def discover_databases_for_nodes(
    node_specs: list[dict[str, Any]],
    region: str,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    wb_country = _resolve_wb_country(region)
    discovery_rows: list[dict[str, str]] = []

    for spec in node_specs:
        lbl = spec["label"]
        tokens = set(_extract_keywords(lbl))
        explicit_fred = str(spec.get("series_id", "")).strip()
        euro_ds = _discover_eurostat_dataset(lbl)
        wb_cands = _discover_wb_candidates(lbl, limit=3)
        fred_cands = [explicit_fred] if explicit_fred else _search_fred_candidates(lbl)

        is_demo = bool(tokens & _DEMOGRAPHIC_KEYWORDS) or bool(euro_ds)
        is_macro = bool(tokens & _MACRO_KEYWORDS) or bool(explicit_fred)

        ranked_sources: list[str] = []
        if is_demo:
            if euro_ds:
                ranked_sources.append(f"Eurostat ({euro_ds})")
            if wb_cands:
                ranked_sources.append(f"World Bank ({wb_cands[0][0]})")
            if fred_cands:
                ranked_sources.append(f"FRED ({fred_cands[0]})")
            ranked_sources.append("OECD Family/Social (Reference)")
        elif is_macro:
            if fred_cands:
                ranked_sources.append(f"FRED ({fred_cands[0]})")
            if wb_cands:
                ranked_sources.append(f"World Bank ({wb_cands[0][0]})")
        else:
            if wb_cands:
                ranked_sources.append(f"World Bank ({wb_cands[0][0]})")
            if fred_cands:
                ranked_sources.append(f"FRED ({fred_cands[0]})")
            if euro_ds:
                ranked_sources.append(f"Eurostat ({euro_ds})")

        if not ranked_sources:
            ranked_sources.append("None Matched -> Synthetic Modeled")

        spec["discovery"] = {
            "fred_candidates": fred_cands,
            "wb_candidates": [c for c, _ in wb_cands],
            "wb_country": wb_country,
            "eurostat_dataset": euro_ds,
            "selected_databases": ranked_sources,
        }

        discovery_rows.append({
            "Node": spec["id"],
            "Indicator": lbl,
            "Domain Route": "Demographic / Social" if is_demo else ("Macro / Financial" if is_macro else "General Empirical"),
            "Selected Databases": " -> ".join(ranked_sources),
            "Candidate IDs": ", ".join(
                ([f"FRED:{x}" for x in fred_cands[:2]] + [f"WB:{c}" for c, _ in wb_cands[:2]] + ([f"ESTAT:{euro_ds}"] if euro_ds else []))
            ) or "None",
        })

    return node_specs, pd.DataFrame(discovery_rows)


# ---------------------------------------------------------------------------
# Step 5: Data Retrieval & Provenance Tracking
# ---------------------------------------------------------------------------
def fetch_and_align_data(
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    region_str = str(claim.get("region", "WLD")).strip()
    real_series: dict[str, pd.Series] = {}
    provenance_rows: list[dict[str, str]] = []
    indicator_rows: list[dict[str, str]] = []

    for spec in node_specs:
        lbl = spec["label"]
        disc = spec.get("discovery", {})
        fred_cands: list[str] = disc.get("fred_candidates", [])
        wb_cands: list[str] = disc.get("wb_candidates", [])
        wb_country: str = disc.get("wb_country", _resolve_wb_country(region_str))
        euro_ds: str | None = disc.get("eurostat_dataset")

        fetched: pd.Series | None = None
        matched_source = ""
        matched_status = ""

        for sid in fred_cands:
            fetched = _fetch_fred_series(sid)
            if fetched is not None:
                matched_status = "REAL (Live FRED)"
                matched_source = f"FRED ({sid.upper()})"
                break

        if fetched is None and euro_ds:
            fetched = _fetch_eurostat_series(euro_ds, region_str)
            if fetched is not None:
                matched_status = "REAL (Live Eurostat)"
                matched_source = f"Eurostat ({euro_ds}, {_resolve_eurostat_geo(region_str)})"

        if fetched is None and wb_cands:
            for wb_code in wb_cands:
                fetched = _fetch_wb_indicator_series(wb_code, wb_country)
                if fetched is not None:
                    matched_status = "REAL (Live World Bank)"
                    matched_source = f"World Bank ({wb_code}, {wb_country})"
                    break

        if fetched is not None:
            real_series[spec["id"]] = fetched
            provenance_rows.append({
                "Node": spec["id"],
                "Concept": lbl,
                "Role": spec["role"],
                "Data Status": matched_status,
                "Provenance": f"Fetched {len(fetched)} monthly-aligned observations from {matched_source}",
            })
            indicator_rows.append({
                "Node": spec["id"],
                "Role": spec["role"],
                "Indicator": lbl,
                "Source": matched_source,
                "Data Type": matched_status,
                "Lags": "t-1..t-4",
            })
        else:
            status = "SYNTHETIC / MODELED"
            tried = ", ".join(disc.get("selected_databases", [])) or "FRED / Eurostat / World Bank"
            provenance_rows.append({
                "Node": spec["id"],
                "Concept": lbl,
                "Role": spec["role"],
                "Data Status": status,
                "Provenance": f"No live series returned from [{tried}]; modeled synthetically",
            })
            indicator_rows.append({
                "Node": spec["id"],
                "Role": spec["role"],
                "Indicator": lbl,
                "Source": "Synthetic Generator",
                "Data Type": status,
                "Lags": "t-1..t-4",
            })

    if real_series:
        base_df = pd.DataFrame(real_series).dropna(how="all").sort_index()
        if len(base_df) < 36:
            base_df = base_df.reindex(pd.date_range("2000-01-31", periods=240, freq="ME"))
    else:
        base_df = pd.DataFrame(index=pd.date_range("2000-01-31", periods=240, freq="ME"))

    rng = np.random.default_rng(42)
    n = len(base_df)
    cols_data: dict[str, np.ndarray] = {}

    for spec in node_specs:
        nid = spec["id"]
        if nid in real_series:
            s_aligned = real_series[nid].reindex(base_df.index)
            if s_aligned.notna().sum() >= 20:
                cols_data[nid] = s_aligned.interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
                continue
            for row in provenance_rows:
                if row["Node"] == nid:
                    row["Data Status"] = "SYNTHETIC / MODELED"
                    row["Provenance"] = "Insufficient overlapping live observations; modeled synthetically"
            for row in indicator_rows:
                if row["Node"] == nid:
                    row["Data Type"] = "SYNTHETIC / MODELED"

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
    note = (
        f"{real_count} of {len(provenance_rows)} series use REAL live data; "
        f"{syn_count} series are explicitly SYNTHETIC / MODELED."
    )
    return ind_df, ts_df, prov_df, note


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
        lbl = f'{n["label"]}\\n({n["role"]})'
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
# Steps 7 & 8: General Temporal GNN (N Nodes) + Feature & Edge XAI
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
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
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
        test_pred = model(X_test_n) * y_std + y_mean
        rmse = float(torch.sqrt(torch.mean((test_pred - y_test) ** 2)).item())
        mae = float(torch.mean(torch.abs(test_pred - y_test)).item())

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

    with torch.no_grad():
        base_pred = model(X_test_n) * y_std + y_mean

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

    metrics = {
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "attribution_method": "Gradient x Input & Edge Ablation",
    }
    return metrics, attr_df, edge_xai_df


# ---------------------------------------------------------------------------
# Step 9: Generic Natural-Language Synthesis
# ---------------------------------------------------------------------------
def synthesize_explanation(
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
    attr_df: pd.DataFrame,
    edge_xai_df: pd.DataFrame,
    metrics: dict[str, Any],
    data_note: str,
) -> tuple[str, bool]:
    top_edge = edge_xai_df.iloc[0]["Edge"] if not edge_xai_df.empty else "Treatment -> Outcome"
    t_spec = next((n for n in node_specs if n["role"] == "Treatment"), None)
    t_score = 0.0
    if t_spec:
        match_rows = [idx for idx in attr_df.index if idx.startswith(t_spec["label"])]
        if match_rows:
            t_score = float(attr_df.loc[match_rows[0], "Attribution Score"])

    prompt = (
        "Summarize these temporal-GNN and XAI findings for the user's question in "
        "clear, cautious English. Explicitly report data provenance (real vs. synthetic) "
        "and distinguish graph/predictive sensitivity from causal identification:\n"
        f"Question: {claim.get('question')}\n"
        f"Treatment: {claim.get('treatment')} | Outcome: {claim.get('outcome')}\n"
        f"Treatment Attribution Score: {t_score}\n"
        f"Most Sensitive Edge: {top_edge}\n"
        f"Test RMSE: {metrics.get('test_rmse')}\n"
        f"Data Provenance: {data_note}"
    )
    txt, _ = _call_gemini_text(prompt)
    if txt:
        return txt, True

    summary = (
        f"For **{claim.get('question')}** (*Treatment:* {claim.get('treatment')} -> "
        f"*Outcome:* {claim.get('outcome')}), the Temporal GNN reaches a test RMSE of "
        f"**{metrics['test_rmse']}** (*{metrics['attribution_method']}*). The treatment node "
        f"has an attribution score of **{t_score:.4f}**, with highest edge sensitivity along "
        f"**{top_edge}**.\n\n"
        f"**Provenance & Causal Caveat:** {data_note} Model attribution reflects predictive "
        f"and graph-path sensitivity rather than exogenous causal identification."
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

    log(1, "Step 1/9 — Parsing claim, treatment, outcome, region, and horizon...")
    claim, llm_used = extract_claim_and_variables(question)

    log(2, "Step 2/9 — Identifying confounders, treatment, mediators, and outcome...")
    _ = (claim.get("confounders"), claim.get("mediators"))

    log(3, "Step 3/9 — Mapping roles to empirical indicators and proxies...")
    node_specs, base_indicators_df = build_node_schema(claim)

    log(4, "Step 4/9 — Discovering relevant databases and candidate series per indicator...")
    node_specs, discovery_df = discover_databases_for_nodes(
        node_specs, str(claim.get("region", "WLD"))
    )

    log(5, "Step 5/9 — Fetching live series and recording data provenance...")
    indicators_df, ts_df, prov_df, data_note = fetch_and_align_data(claim, node_specs)
    if indicators_df.empty:
        indicators_df = base_indicators_df

    log(6, "Step 6/9 — Constructing causal DAG and validating acyclicity...")
    edges, dot_graph = build_causal_graph(node_specs)

    log(7, "Step 7/9 — Training Temporal Causal GNN across graph nodes...")
    log(8, "Step 8/9 — Computing feature attribution and edge-ablation sensitivity...")
    metrics, attr_df, edge_xai_df = train_gnn_and_explain(ts_df, node_specs, edges)

    log(9, "Step 9/9 — Synthesizing verdict, provenance note, and causal caveats...")
    summary, llm_sum = synthesize_explanation(
        claim, node_specs, attr_df, edge_xai_df, metrics, data_note
    )

    return WorkflowResult(
        claim=claim,
        indicators=indicators_df,
        discovery_df=discovery_df,
        timeseries=ts_df,
        provenance_df=prov_df,
        dot_graph=dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=9),
        graph_edges=edges,
        node_names=[n["id"] for n in node_specs],
        metrics=metrics,
        shap_df=attr_df,
        edge_xai_df=edge_xai_df,
        summary=summary,
        data_source_note=data_note,
        llm_used=llm_used or llm_sum,
    )
