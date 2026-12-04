from dataclasses import dataclass
from typing import Any, Callable
import pandas as pd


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


def search_for_indicators(
    node_specs: list[dict[str, Any]],
    claim: dict[str, Any],
    existing_candidates: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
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

        # If the node had no binding yet, attach the best Stage 2 match for this indicator
        if not spec.get("binding") and hits:
            spec["binding"] = {"source": hits[0]["source"], "id": hits[0]["id"]}

    combined = existing_candidates + extra_candidates
    stage2_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        [{"Indicator": "—", "Role": "—", "Database": "None", "Series / Dataset ID": "—", "Catalog Indicator": "No additional Stage 2 series found"}]
    )
    return combined, stage2_df


def format_data_announcement(
    scope_summary: dict[str, Any],
    provenance_df: pd.DataFrame,
    data_note: str,
) -> str:
    real_items = scope_summary.get("available_attributes", [])
    synth_items = scope_summary.get("synthetic_attributes", [])
    cohort = scope_summary.get("cohort", "None (Modeled Only)")
    regions = ", ".join(scope_summary.get("available_regions", []))

    lines = [
        "### Available Data Summary (Before Analysis)",
        f"- **Selected Cohort:** {cohort} (Regions: {regions})",
        f"- **Real Data Found ({len(real_items)}):** {', '.join(real_items) if real_items else 'None'}",
        f"- **Synthetic / Modeled Fallback ({len(synth_items)}):** {', '.join(synth_items) if synth_items else 'None'}",
        f"- **Status Note:** {data_note}",
        "",
        "Please confirm if you want to proceed with the causal DAG and Temporal GNN analysis using this data.",
    ]
    return "\n".join(lines)


def discover_and_announce_data(
    question: str,
    progress_cb: Callable[[int, str], None] | None = None,
) -> DataAvailabilityReport:
    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    log(1, "Step 1/4 — Parsing claim and search terms...")
    claim, llm_parse_used = parse_claim(question)

    log(2, "Step 2/4 — Stage 1 catalog search & initial variable grounding...")
    stage1_candidates, stage1_df = discover_catalog_candidates(claim)
    accessible_s1, _ = verify_accessible_catalog_candidates(claim, stage1_candidates)
    node_specs, _, llm_var_used = select_grounded_variables(
        claim, accessible_s1, all_candidates=stage1_candidates
    )

    log(3, "Step 3/4 — Stage 2 indicator-targeted database search...")
    all_candidates, stage2_df = search_for_indicators(node_specs, claim, stage1_candidates)
    accessible_all, _ = verify_accessible_catalog_candidates(claim, all_candidates, max_checks=16)

    log(4, "Step 4/4 — Aligning cohort data & preparing user announcement...")
    indicators_df, ts_df, prov_df, data_note, scope_summary = fetch_and_align_data(
        claim, node_specs, accessible_all or all_candidates
    )
    announcement = format_data_announcement(scope_summary, prov_df, data_note)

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
    )


def run_analysis_after_confirmation(
    report: DataAvailabilityReport,
    confirmed: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult | None:
    if not confirmed:
        return None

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
