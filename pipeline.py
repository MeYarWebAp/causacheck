from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable

import pandas as pd


# ---------------------------------------------------------------------------
# Data Structures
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
class WorkflowResult:
    claim: dict[str, Any] = field(default_factory=dict)
    catalog_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    indicators: pd.DataFrame = field(default_factory=pd.DataFrame)
    timeseries: pd.DataFrame = field(default_factory=pd.DataFrame)
    provenance_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    dot_graph: str = ""
    step_graph_dot: str = ""
    graph_edges: list[tuple[str, str, str]] = field(default_factory=list)
    node_names: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    shap_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    edge_xai_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    scope_summary: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    data_source_note: str = ""
    llm_used: bool = False


# ---------------------------------------------------------------------------
# Gemini Client, Caches & Text Helpers
# ---------------------------------------------------------------------------
_LAST_LLM_ERROR: str | None = None
_CLAIM_CACHE: dict[str, tuple[dict[str, Any], bool]] = {}
_DOMAIN_CACHE: dict[tuple[str, str, str, str], DomainExpansionReport] = {}


def get_last_llm_error() -> str | None:
    return _LAST_LLM_ERROR


def clear_llm_caches() -> None:
    _CLAIM_CACHE.clear()
    _DOMAIN_CACHE.clear()


def _get_secret_or_env(name: str) -> str | None:
    try:
        import streamlit as st

        if name in st.secrets and str(st.secrets[name]).strip():
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    env_val = os.getenv(name, "").strip()
    return env_val or None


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
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL
    ).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        return None, f"Parsed JSON from '{model_name}' was not a dict."
    return parsed, None


def _call_gemini_json(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 8192,
) -> tuple[dict[str, Any] | None, bool]:
    global _LAST_LLM_ERROR
    _LAST_LLM_ERROR = None

    api_key = _get_gemini_api_key()
    if not api_key:
        _LAST_LLM_ERROR = (
            "No GEMINI_API_KEY or GOOGLE_API_KEY found in Streamlit secrets or environment."
        )
        return None, False

    primary_model = (model or "").strip() or _get_gemini_model()
    try:
        parsed, err = _invoke_gemini_json_once(prompt, primary_model, api_key, max_output_tokens)
        if parsed is not None:
            return parsed, True
        _LAST_LLM_ERROR = err
        return None, False
    except Exception as exc:
        primary_err = f"{type(exc).__name__}: {exc}"
        fallback_model = _get_gemini_fallback_model()
        if _is_quota_error(exc) and fallback_model:
            try:
                parsed, fb_err = _invoke_gemini_json_once(
                    prompt, fallback_model, api_key, max_output_tokens
                )
                if parsed is not None:
                    return parsed, True
                _LAST_LLM_ERROR = f"Primary ({primary_model}) hit quota; fallback ({fallback_model}) failed: {fb_err}"
                return None, False
            except Exception as fb_exc:
                _LAST_LLM_ERROR = (
                    f"Primary ({primary_model}) hit quota; fallback ({fallback_model}) raised "
                    f"{type(fb_exc).__name__}: {fb_exc}"
                )
                return None, False
        _LAST_LLM_ERROR = primary_err
        return None, False


def _call_gemini_text(
    prompt: str,
    model: str | None = None,
    max_output_tokens: int = 4096,
) -> tuple[str | None, bool]:
    global _LAST_LLM_ERROR
    _LAST_LLM_ERROR = None

    api_key = _get_gemini_api_key()
    if not api_key:
        _LAST_LLM_ERROR = (
            "No GEMINI_API_KEY or GOOGLE_API_KEY found in Streamlit secrets or environment."
        )
        return None, False

    resolved_model = (model or "").strip() or _get_gemini_model()
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=max_output_tokens),
        )
        txt = (getattr(response, "text", None) or "").strip()
        if not txt:
            _LAST_LLM_ERROR = f"Empty text response from model '{resolved_model}'."
            return None, False
        return txt, True
    except Exception as exc:
        _LAST_LLM_ERROR = f"{type(exc).__name__}: {exc}"
        return None, False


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


# ---------------------------------------------------------------------------
# Step 1: Variable Extraction
# ---------------------------------------------------------------------------
def parse_claim(question: str) -> tuple[dict[str, Any], bool]:
    cache_key = re.sub(r"\s+", " ", question.strip().lower())
    if cache_key in _CLAIM_CACHE:
        cached_claim, cached_llm = _CLAIM_CACHE[cache_key]
        return dict(cached_claim), cached_llm

    fallback = _heuristic_claim_from_question(question)

    prompt = f"""Extract the causal influencing variable and depending variable from the user's question as complete, clear noun phrases.

Rules:
1. NEVER return a bare quantifier, comparative, or truncated word (NEVER return "more", "higher", "lower", "less", "family", "incomes", "increase", "decrease").
2. Keep full substantive noun phrases. For example, for "does more family members lead to higher incomes?", use:
   - "influencing_variable": "Number of Family Members" (or "Household Size")
   - "depending_variable": "Household Income" (or "Income Level")
3. Return "region" as an ISO-3 code if a specific country/region is mentioned (e.g., "DEU", "USA"), otherwise "WLD".
4. Return "horizon" as "Monthly", "Quarterly", or "Annual" (default "Annual").
5. Return "search_terms" as 3 to 6 concise noun phrases for dataset lookup.

Question: {question}

Respond strictly as JSON with keys:
- "influencing_variable": string
- "depending_variable": string
- "region": string
- "horizon": string
- "search_terms": list of strings
"""
    data, ok = _call_gemini_json(prompt)
    if ok and isinstance(data, dict):
        inf_var = _clean_noun_phrase(
            data.get("influencing_variable") or data.get("treatment"),
            fallback["influencing_variable"],
        )
        dep_var = _clean_noun_phrase(
            data.get("depending_variable") or data.get("outcome"),
            fallback["depending_variable"],
        )
        region = str(data.get("region") or "WLD").strip() or "WLD"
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
# DAG Builder & Cycle Guard
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Step 2: Domain Knowledge Expansion & Domain DAG
# ---------------------------------------------------------------------------
def expand_domain_variables(
    extraction: VariableExtractionReport,
    confirmed_influencing: str | None = None,
    confirmed_depending: str | None = None,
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

    domain_cache_key = (
        re.sub(r"\s+", " ", extraction.question.strip().lower()),
        inf_var.lower(),
        dep_var.lower(),
        region.lower(),
    )
    if domain_cache_key in _DOMAIN_CACHE:
        return _DOMAIN_CACHE[domain_cache_key]

    claim = dict(extraction.claim)
    claim["influencing_variable"] = inf_var
    claim["depending_variable"] = dep_var
    claim["treatment"] = inf_var
    claim["outcome"] = dep_var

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

Respond strictly as JSON:
{{
  "variables": [
    {{"label": "string", "role": "Confounder" | "Mediator", "relation": "string"}}
  ],
  "edges": [
    {{"from": "string", "to": "string", "relation": "string"}}
  ],
  "extra_search_terms": ["string"]
}}
"""
    llm_data, ok = _call_gemini_json(prompt)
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
# Stepper & Downstream Placeholders (Wire to your existing implementations)
# ---------------------------------------------------------------------------
def build_pipeline_stepper_dot(active_step: int = 1) -> str:
    steps = [
        (1, "1. Extract"),
        (2, "2. Domain DAG"),
        (3, "3. Proxies"),
        (4, "4. Data Check"),
        (5, "5. Diagnostics"),
        (6, "6. DAG Validate"),
        (7, "7. GNN Train"),
        (8, "8. XAI"),
        (9, "9. Plain Summary"),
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


def discover_proxies_and_available_dag(
    domain_report: DomainExpansionReport,
    progress_cb: Callable[[int, str], None] | None = None,
) -> ProxyAvailabilityReport:
    for spec in domain_report.domain_variables:
        spec.setdefault("is_real", False)
    empty_df = pd.DataFrame()
    return ProxyAvailabilityReport(
        question=domain_report.question,
        claim=dict(domain_report.claim),
        domain_expansion=domain_report,
        stage1_catalog_df=empty_df,
        stage2_catalog_df=empty_df,
        proxy_mapping_df=empty_df,
        provenance_df=empty_df,
        timeseries_df=empty_df,
        available_node_specs=[],
        all_node_specs=list(domain_report.domain_variables),
        available_dag_edges=[],
        available_dag_dot=(
            "digraph AvailableDataDAG {\n"
            '  Empty [label="Connect fetch_and_align_data() to check real series", shape=box];\n'
            "}"
        ),
        scope_summary={"cohort": domain_report.claim.get("region", "WLD"), "available_attributes": []},
        data_source_note="Connect your indicator/data fetching implementation in discover_proxies_and_available_dag().",
        announcement_text="### Available Data Check\nConnect your data fetching implementation to inspect available real series.",
        llm_used=domain_report.llm_used,
    )


def run_gnn_xai_and_translation(
    avail_report: ProxyAvailabilityReport,
    confirmed: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult | None:
    if not confirmed:
        return None
    raise NotImplementedError("Connect your Temporal GNN + SHAP + Graph Explainer implementation.")
