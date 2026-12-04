from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd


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
# Helper & Upstream Functions (Replace placeholders with your implementations)
# ---------------------------------------------------------------------------
def _extract_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "what", "when",
        "where", "which", "does", "into", "about", "how", "are", "is", "of",
        "to", "in", "on", "by", "an", "a",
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
    idx = 2
    while candidate in used_ids:
        candidate = f"{base}_{idx}"
        idx += 1
    used_ids.add(candidate)
    return candidate


def _call_gemini_json(prompt: str) -> tuple[dict[str, Any] | None, bool]:
    # TODO: Wire to your Gemini client if desired
    return None, False


def _call_gemini_text(prompt: str) -> tuple[str | None, bool]:
    # TODO: Wire to your Gemini client if desired
    return None, False


def parse_claim(question: str) -> tuple[dict[str, Any], bool]:
    # TODO: Replace with your claim parser
    kws = _extract_keywords(question)
    treatment = kws[0].title() if kws else "Influencing Factor"
    outcome = kws[1].title() if len(kws) > 1 else "Depending Outcome"
    return (
        {
            "treatment": treatment,
            "outcome": outcome,
            "influencing_variable": treatment,
            "depending_variable": outcome,
            "region": "WLD",
            "horizon": "Monthly",
            "search_terms": kws[:6],
        },
        False,
    )


def discover_catalog_candidates(claim: dict[str, Any]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    # TODO: Replace with real catalog discovery
    return [], pd.DataFrame()


def verify_accessible_catalog_candidates(
    claim: dict[str, Any],
    candidates: list[dict[str, Any]],
    max_checks: int | None = None,
    max_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    # TODO: Replace with real accessibility checks
    return candidates, pd.DataFrame()


def search_for_indicators(
    node_specs: list[dict[str, Any]],
    claim: dict[str, Any],
    stage1_cands: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    # TODO: Replace with real indicator search
    return list(stage1_cands), pd.DataFrame()


def _enrich_candidate_metadata(candidate: dict[str, Any], claim: dict[str, Any]) -> dict[str, Any]:
    return dict(candidate)


def _score_metadata_association(
    label: str,
    role: str,
    candidate: dict[str, Any],
    claim: dict[str, Any],
    used_keys: set[tuple[str, str]],
) -> tuple[float, str]:
    return 0.0, "no metadata proxy match"


def _build_column_mapping_record(
    spec: dict[str, Any],
    candidate: dict[str, Any] | None = None,
    match_method: str = "no faithful metadata proxy",
    match_score: float = 0.0,
) -> dict[str, Any]:
    return {
        "prompt_variable": spec.get("label", ""),
        "role": spec.get("role", ""),
        "dataset_source": (candidate or {}).get("source", "None"),
        "dataset_column_id": (candidate or {}).get("id", "None"),
        "dataset_indicator_title": (candidate or {}).get("title", ""),
        "cohort_region": spec.get("effective_region", "Unavailable"),
        "match_method": match_method,
        "match_score": match_score,
    }


def fetch_and_align_data(
    claim: dict[str, Any],
    node_specs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> tuple[Any, pd.DataFrame, pd.DataFrame, str, dict[str, Any]]:
    # TODO: Replace with real data fetching & alignment; set spec["is_real"] = True for available series
    for s in node_specs:
        s.setdefault("is_real", False)
    scope_summary = {
        "cohort": str(claim.get("region", "WLD")),
        "available_attributes": [s["label"] for s in node_specs if s.get("is_real")],
    }
    return None, pd.DataFrame(), pd.DataFrame(), "No real series fetched yet.", scope_summary


def compute_alignment_diagnostics(
    df: pd.DataFrame, node_specs: list[dict[str, Any]]
) -> pd.DataFrame:
    # TODO: Replace with real alignment diagnostics
    return pd.DataFrame({"rows": [len(df)], "columns": [df.shape[1]]})


def build_pipeline_stepper_dot(active_step: int = 9) -> str:
    return (
        "digraph PipelineStepper {\n"
        "  rankdir=LR;\n"
        f'  Step{active_step} [label="Step {active_step}/9", shape=box, style="rounded,filled", fillcolor="#E8F0FE"];\n'
        "}"
    )


def train_gnn_and_explain(
    df: pd.DataFrame,
    node_specs: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
    seq_len: int = 4,
    epochs: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # TODO: Replace with your Temporal GNN + SHAP + Edge sensitivity implementation
    metrics = {"test_rmse": None, "epochs": epochs, "seq_len": seq_len}
    shap_df = pd.DataFrame(
        {"Attribution Score": [0.0] * len(node_specs)},
        index=[n["label"] for n in node_specs],
    )
    edge_xai_df = pd.DataFrame(
        [
            {
                "Edge": f"{u} -> {v}",
                "Channel / Role": role,
                "Edge Sensitivity (|Δ Pred|)": 0.0,
            }
            for u, v, role in edges
        ]
    )
    sensitivity_df = pd.DataFrame()
    return metrics, shap_df, edge_xai_df, sensitivity_df


# ---------------------------------------------------------------------------
# Revised Human-in-the-Loop Multi-Gate Causal & Temporal GNN Pipeline
# ---------------------------------------------------------------------------
def extract_initial_variables(question: str) -> VariableExtractionReport:
    claim, llm_used = parse_claim(question)
    influencing = str(
        claim.get("treatment") or claim.get("influencing_variable") or "Influencing Factor"
    ).strip()
    depending = str(
        claim.get("outcome") or claim.get("depending_variable") or "Depending Outcome"
    ).strip()
    region = str(claim.get("region") or "WLD").strip()
    horizon = str(claim.get("horizon") or "Monthly").strip()
    terms_raw = claim.get("search_terms") or []
    search_terms = [str(t).strip() for t in terms_raw if str(t).strip()] or _extract_keywords(
        f"{influencing} {depending} {question}"
    )[:6]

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


def build_dag_from_specs(
    node_specs: list[dict[str, Any]],
    graph_name: str = "CausalGraph",
    include_status_tag: bool = True,
) -> tuple[list[tuple[str, str, str]], str]:
    confounders = [n["id"] for n in node_specs if n["role"] == "Confounder"]
    treatments = [n["id"] for n in node_specs if n["role"] == "Treatment"]
    mediators = [n["id"] for n in node_specs if n["role"] == "Mediator"]
    outcomes = [n["id"] for n in node_specs if n["role"] == "Outcome"]

    edges: list[tuple[str, str, str]] = []
    for c in confounders:
        for t in treatments:
            edges.append((c, t, "Confounder -> Influencing"))
        for m in mediators:
            edges.append((c, m, "Confounder -> Related"))
        for o in outcomes:
            edges.append((c, o, "Confounder -> Depending"))

    for t in treatments:
        for m in mediators:
            edges.append((t, m, "Influencing -> Related"))
        for o in outcomes:
            edges.append((t, o, "Influencing -> Depending"))

    for m in mediators:
        for o in outcomes:
            edges.append((m, o, "Related -> Depending"))

    nodes = [n["id"] for n in node_specs]
    adj: dict[str, list[str]] = {u: [] for u in nodes}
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
        raise ValueError("Generated domain/causal graph contains a cycle and is not a valid DAG.")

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
        if "Related" in role:
            style = f' [label="{role}", penwidth=2.0]'
        elif "Influencing -> Depending" in role:
            style = f' [label="{role}", style=dashed]'
        dot_lines.append(f"  {u} -> {v}{style};")
    dot_lines.append("}")
    return edges, "\n".join(dot_lines)


def expand_domain_variables(
    extraction: VariableExtractionReport,
    confirmed_influencing: str | None = None,
    confirmed_depending: str | None = None,
) -> DomainExpansionReport:
    inf_var = (
        confirmed_influencing or extraction.influencing_variable
    ).strip() or extraction.influencing_variable
    dep_var = (
        confirmed_depending or extraction.depending_variable
    ).strip() or extraction.depending_variable

    claim = dict(extraction.claim)
    claim["influencing_variable"] = inf_var
    claim["depending_variable"] = dep_var
    claim["treatment"] = inf_var
    claim["outcome"] = dep_var

    prompt = (
        "Given a confirmed influencing variable and a confirmed depending variable in a causal question, "
        "use domain knowledge to identify additional variables that affect or are affected by them "
        "(such as upstream confounders affecting the influencing/depending variables and intermediate/related "
        "factors affected by the influencing variable or affecting the depending variable). Stay variable-agnostic.\n"
        "Return strictly valid JSON with:\n"
        "- 'affecting_variables': list of 1 to 2 concise variable names that affect the influencing or depending variable\n"
        "- 'affected_or_mediating_variables': list of 1 to 2 concise variable names affected by the influencing variable or shaping the depending variable\n"
        "- 'extra_search_terms': list of 2 to 5 concise search phrases covering these domain variables\n"
        f"Question: {extraction.question}\n"
        f"Confirmed Influencing Variable: {inf_var}\n"
        f"Confirmed Depending Variable: {dep_var}\n"
        f"Region: {claim.get('region', 'WLD')}"
    )
    llm_data, _ = _call_gemini_json(prompt)
    llm_used = False

    if llm_data and (
        isinstance(llm_data.get("affecting_variables"), list)
        or isinstance(llm_data.get("affected_or_mediating_variables"), list)
    ):
        llm_used = True
        affecting = [
            str(x).strip() for x in llm_data.get("affecting_variables", []) if str(x).strip()
        ][:2] or ["Macroeconomic & Demographic Context"]
        affected = [
            str(x).strip()
            for x in llm_data.get("affected_or_mediating_variables", [])
            if str(x).strip()
        ][:2] or ["Intermediate Structural Channel"]
        extra_terms = [
            str(x).strip() for x in llm_data.get("extra_search_terms", []) if str(x).strip()
        ][:5]
    else:
        affecting = ["Macro & Structural Context"]
        affected = ["Intermediate Channel"]
        extra_terms = _extract_keywords(f"{inf_var} {dep_var} context mechanism")[:4]

    merged_terms = list(dict.fromkeys((claim.get("search_terms") or []) + extra_terms))[:8]
    claim["search_terms"] = merged_terms
    claim["domain_expansion"] = {
        "influencing_variable": inf_var,
        "depending_variable": dep_var,
        "affecting_variables": affecting,
        "affected_or_mediating_variables": affected,
    }

    used_ids: set[str] = set()
    domain_vars: list[dict[str, Any]] = []

    for idx, lbl in enumerate(affecting):
        domain_vars.append({
            "id": _slug_node(lbl, f"Affecting_{idx + 1}", used_ids),
            "label": lbl,
            "role": "Confounder",
            "relation": "Affects influencing / depending variable",
            "binding": None,
        })

    domain_vars.append({
        "id": _slug_node(inf_var, "Influencing", used_ids),
        "label": inf_var,
        "role": "Treatment",
        "relation": "Confirmed influencing variable",
        "binding": None,
    })

    for idx, lbl in enumerate(affected):
        domain_vars.append({
            "id": _slug_node(lbl, f"Affected_{idx + 1}", used_ids),
            "label": lbl,
            "role": "Mediator",
            "relation": "Affected by influencing / shapes depending variable",
            "binding": None,
        })

    domain_vars.append({
        "id": _slug_node(dep_var, "Depending", used_ids),
        "label": dep_var,
        "role": "Outcome",
        "relation": "Confirmed depending variable",
        "binding": None,
    })

    domain_edges, domain_dot = build_dag_from_specs(
        domain_vars,
        graph_name="DomainKnowledgeDAG",
        include_status_tag=False,
    )

    return DomainExpansionReport(
        question=extraction.question,
        claim=claim,
        influencing_variable=inf_var,
        depending_variable=dep_var,
        domain_variables=domain_vars,
        domain_dag_edges=domain_edges,
        domain_dag_dot=domain_dot,
        llm_used=llm_used,
    )


def discover_proxies_and_available_dag(
    domain_report: DomainExpansionReport,
    progress_cb: Callable[[int, str], None] | None = None,
) -> ProxyAvailabilityReport:
    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    claim = dict(domain_report.claim)
    node_specs = [dict(s) for s in domain_report.domain_variables]

    log(2, "Step 2/9 — Searching catalog sources for direct series & empirical proxies...")
    stage1_cands, stage1_df = discover_catalog_candidates(claim)
    accessible_s1, _ = verify_accessible_catalog_candidates(claim, stage1_cands)

    log(3, "Step 3/9 — Matching DAG variables to dataset columns & proxies via metadata...")
    all_cands, stage2_df = search_for_indicators(node_specs, claim, stage1_cands)
    accessible_all, _ = verify_accessible_catalog_candidates(
        claim, all_cands, max_checks=16, max_seconds=8.0
    )

    pool = [
        _enrich_candidate_metadata(c, claim)
        for c in (accessible_all or accessible_s1 or all_cands)
    ]
    used_keys: set[tuple[str, str]] = set()
    for spec in node_specs:
        best_sc = -999.0
        best_c: dict[str, Any] | None = None
        best_m = "no metadata proxy match"
        for c in pool:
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
        else:
            spec["binding"] = None
            spec["_matched_candidate"] = None
            spec["column_mapping"] = _build_column_mapping_record(
                spec, None, "no faithful metadata proxy", 0.0
            )

    log(4, "Step 4/9 — Verifying real data availability & pruning DAG to available data...")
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
        n0_id = n0["id"]
        n0_lbl = n0["label"]
        n0_role = n0["role"]
        avail_dot = (
            "digraph AvailableDataDAG {\n"
            "  rankdir=LR;\n"
            '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];\n'
            f'  {n0_id} [label="{n0_lbl}\\n({n0_role} | REAL DATA)", fillcolor="#E6F4EA"];\n'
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
        cm = s.get("column_mapping") or _build_column_mapping_record(s)
        has_real = bool(s.get("is_real"))
        mapping_rows.append({
            "Domain Variable": cm.get("prompt_variable", s["label"]),
            "Role": cm.get("role", s["role"]),
            "Proxy / Dataset Source": (
                cm.get("dataset_source", "None") if has_real else "None (No real proxy)"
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
    cohort_str = scope_summary.get("cohort", "None")

    ann_lines = [
        "### Available Data & Data-Limited DAG Announcement",
        f"- **Cohort:** {cohort_str}",
        f"- **Variables With Available Real Data ({len(avail_labels)}):** {', '.join(avail_labels) if avail_labels else 'None'}",
        f"- **Domain DAG Variables Without Available Real Data ({len(missing_labels)}):** {', '.join(missing_labels) if missing_labels else 'None'}",
        "- **DAG Scope Rule:** The Available-Data DAG below is restricted **only** to variables with confirmed available data.",
        f"- **Data Note:** {data_note}",
        "",
        "Do you agree to train the Temporal GNN on this **Available-Data DAG**, run **SHAP & Graph Explainer (XAI)**, and translate the results into plain language?",
    ]
    announcement_text = "\n".join(ann_lines)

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


def compute_shap_and_graph_explainer(
    df: pd.DataFrame,
    node_specs: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
    seq_len: int = 4,
    epochs: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics, shap_df, edge_xai_df, sensitivity_df = train_gnn_and_explain(
        df, node_specs, edges, seq_len=seq_len, epochs=epochs
    )

    id_to_label = {n["id"]: n["label"] for n in node_specs}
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
            "Graph Explainer Importance": r.get("Edge Sensitivity (|Δ Pred|)", 0.0),
        })
    graph_explainer_df = pd.DataFrame(graph_exp_rows)
    metrics["xai_method"] = "SHAP / Gradient-Input Attribution + Graph Explainer Edge Attribution"
    return metrics, shap_df, graph_explainer_df, edge_xai_df, sensitivity_df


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

    inf_var = claim.get("influencing_variable") or claim.get("treatment") or "Influencing Variable"
    dep_var = claim.get("depending_variable") or claim.get("outcome") or "Depending Variable"
    cohort = scope_summary.get("cohort", "Available Cohort")
    avail_vars = ", ".join(scope_summary.get("available_attributes", [])) or "None"

    prompt = (
        "Translate these Temporal GNN, SHAP (feature importance), and Graph Explainer (pathway importance) "
        "results into clear, simple, everyday language for a general reader with no technical background. "
        "Explain what the results mean in plain words first, then put any technical terms or numbers "
        "(such as SHAP, Graph Explainer, attribution score, edge importance, RMSE, or cohort) in parentheses (...). "
        "Be clear about what the data shows, what pathways stand out most, and why time-series patterns do not "
        "automatically prove direct cause and effect.\n"
        f"User Question: {question}\n"
        f"Influencing Variable: {inf_var} | Depending Variable: {dep_var}\n"
        f"Available Data Variables: {avail_vars} | Cohort: {cohort}\n"
        f"Top SHAP Factor: {top_factor} (score: {top_factor_score:.4f})\n"
        f"Top Graph Explainer Pathway: {top_path} (importance: {top_path_score:.4f})\n"
        f"Forecast Error (RMSE): {metrics.get('test_rmse')}\n"
        f"Data Note: {data_note}"
    )
    llm_txt, _ = _call_gemini_text(prompt)
    if llm_txt:
        return llm_txt, True

    simple_text = (
        f"### Simple-Language Takeaway\n"
        f"Looking at your question (**{question}**), we checked how **{inf_var}** relates to **{dep_var}** using the "
        f"variables that actually had real data available (**{avail_vars}** in **{cohort}**).\n\n"
        f"- **Strongest Factor (SHAP):** **{top_factor}** had the largest influence on changes in the outcome in our model "
        f"(SHAP attribution score: **{top_factor_score:.4f}**).\n"
        f"- **Strongest Connection Path (Graph Explainer):** The pathway **{top_path}** mattered most when testing how "
        f"links in the graph affect predictions (graph explainer importance: **{top_path_score:.4f}**).\n"
        f"- **How Reliable & Careful We Should Be:** Typical prediction error was **{metrics.get('test_rmse')}** (test RMSE). "
        f"{data_note} Remember: moving together over time in historical data shows a strong pattern, not guaranteed proof of direct causation."
    )
    return simple_text, False


def run_gnn_xai_and_translation(
    avail_report: ProxyAvailabilityReport,
    confirmed: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult | None:
    if not confirmed:
        return None

    specs = avail_report.available_node_specs
    edges = avail_report.available_dag_edges
    if len(specs) < 2:
        raise ValueError(
            "At least 2 variables with available data are needed to train the Temporal GNN on the Available-Data DAG."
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

    log(5, "Step 5/9 — Checking alignment & statistical diagnostics on available variables...")
    diagnostics_df = compute_alignment_diagnostics(sub_ts, specs)

    log(6, "Step 6/9 — Validating Available-Data DAG...")
    edges, dot_graph = build_dag_from_specs(
        specs, graph_name="AvailableDataDAG", include_status_tag=True
    )

    log(7, "Step 7/9 — Training Temporal GNN on the Available-Data DAG...")
    log(8, "Step 8/9 — Computing SHAP & Graph Explainer (XAI)...")
    metrics, shap_df, graph_explainer_df, edge_xai_df, sensitivity_df = compute_shap_and_graph_explainer(
        sub_ts, specs, edges
    )

    log(9, "Step 9/9 — Translating XAI results into simple everyday language...")
    simple_summary, llm_trans_used = translate_xai_to_simple_language(
        avail_report.question,
        avail_report.claim,
        specs,
        shap_df,
        graph_explainer_df,
        sensitivity_df,
        avail_report.scope_summary,
        metrics,
        avail_report.data_source_note,
    )

    combined_catalog = pd.concat(
        [avail_report.stage1_catalog_df, avail_report.stage2_catalog_df], ignore_index=True
    )

    return WorkflowResult(
        claim=avail_report.claim,
        catalog_df=combined_catalog,
        indicators=avail_report.proxy_mapping_df,
        timeseries=sub_ts,
        provenance_df=avail_report.provenance_df,
        diagnostics_df=diagnostics_df,
        dot_graph=dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=9),
        graph_edges=edges,
        node_names=avail_ids,
        metrics=metrics,
        shap_df=shap_df,
        edge_xai_df=graph_explainer_df if not graph_explainer_df.empty else edge_xai_df,
        sensitivity_df=sensitivity_df,
        scope_summary=avail_report.scope_summary,
        summary=simple_summary,
        data_source_note=avail_report.data_source_note,
        llm_used=avail_report.llm_used or llm_trans_used,
    )
