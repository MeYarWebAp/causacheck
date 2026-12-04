from __future__ import annotations

import streamlit as st

from pipeline import STEP_DEFINITIONS, build_pipeline_stepper_dot, run_full_causal_workflow


st.set_page_config(
    page_title="causacheck — Cohort-Consistent Causal & Temporal GNN Engine",
    layout="wide",
)

st.title("causacheck")
st.caption(
    "Variable-agnostic 9-step causal workflow: claim parsing, catalog discovery, grounded variable selection, "
    "single-cohort retrieval & provenance, alignment diagnostics, Temporal GNN, XAI & scope-bounded synthesis."
)

question = st.text_input(
    "Enter a causal claim or research question",
    placeholder="e.g., Does late marriage lead to increasing divorce rates?",
)

run_clicked = st.button("Run Causal Workflow", type="primary")

stepper_placeholder = st.empty()
stepper_placeholder.graphviz_chart(build_pipeline_stepper_dot(active_step=0))

if run_clicked:
    if not question.strip():
        st.warning("Please enter a causal claim or research question first.")
        st.stop()

    progress_bar = st.progress(0.0)
    status_box = st.status("Running 9-step causal workflow...", expanded=True)
    step_slots = {step_num: st.empty() for step_num, _, _ in STEP_DEFINITIONS}

    for step_num, title, desc in STEP_DEFINITIONS:
        step_slots[step_num].info(f"**Step {step_num}: {title}** — {desc} *(Pending)*")

    import time as _time
    _run_start = _time.monotonic()

    def on_progress(step_num: int, msg: str) -> None:
        elapsed = _time.monotonic() - _run_start
        progress_bar.progress(min(max(step_num / len(STEP_DEFINITIONS), 0.0), 1.0))
        status_box.write(f"[{elapsed:.1f}s] {msg}")
        stepper_placeholder.graphviz_chart(build_pipeline_stepper_dot(active_step=step_num))
        for s_num, s_title, s_desc in STEP_DEFINITIONS:
            if s_num < step_num:
                step_slots[s_num].success(f"**Step {s_num}: {s_title}** — {s_desc} *(Done)*")
            elif s_num == step_num:
                step_slots[s_num].info(f"**Step {s_num}: {s_title}** — {msg}")

    try:
        result = run_full_causal_workflow(question.strip(), progress_cb=on_progress)
    except Exception as exc:
        status_box.update(label="Workflow failed", state="error")
        st.error(f"Pipeline error: {exc}")
        st.stop()

    progress_bar.progress(1.0)
    status_box.update(label="Completed all 9 steps", state="complete", expanded=False)
    for s_num, s_title, s_desc in STEP_DEFINITIONS:
        step_slots[s_num].success(f"**Step {s_num}: {s_title}** — {s_desc} *(Complete)*")

    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test RMSE", result.metrics.get("test_rmse"))
    col2.metric("Test MAE", result.metrics.get("test_mae"))
    col3.metric(
        "Train / Test Windows",
        f"{result.metrics.get('train_samples')} / {result.metrics.get('test_samples')}",
    )
    col4.metric("LLM Active", "Yes" if result.llm_used else "Fallback")

    st.info(result.data_source_note)

    cohort_str = result.scope_summary.get("cohort", "None")
    avail_reg_str = ", ".join(result.scope_summary.get("available_regions", []))
    avail_attr_str = ", ".join(result.scope_summary.get("available_attributes", [])) or "None"
    synth_attr_str = ", ".join(result.scope_summary.get("synthetic_attributes", [])) or "None"
    excl_str = ", ".join(result.scope_summary.get("excluded_cross_cohort", [])) or "None"
    st.caption(
        f"Cohort & Scope — Locked Cohort: {cohort_str} | "
        f"Requested Region: {result.scope_summary.get('requested_region')} | "
        f"Available Regions: {avail_reg_str} | "
        f"Observed Attributes: {avail_attr_str} | "
        f"Synthetic Attributes: {synth_attr_str} | "
        f"Excluded Cross-Cohort: {excl_str}"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Verdict & Caveats",
        "Causal DAG & XAI",
        "Catalog & Grounding",
        "Provenance & Diagnostics",
    ])

    with tab1:
        st.subheader("Scope-Bounded Synthesis & Causal Caveats")
        st.markdown(result.summary)
        st.caption(f"Attribution method: {result.metrics.get('attribution_method')}")

    with tab2:
        st.subheader("Causal DAG")
        st.graphviz_chart(result.dot_graph)

        st.subheader("Node / Lag Feature Attribution")
        st.bar_chart(result.shap_df["Attribution Score"])
        st.dataframe(result.shap_df, use_container_width=True)

        st.subheader("Edge-Ablation Sensitivity")
        st.dataframe(result.edge_xai_df, use_container_width=True)

        st.subheader("Provenance & Treatment Sensitivity Checks")
        st.dataframe(result.sensitivity_df, use_container_width=True)

    with tab3:
        st.subheader("Parsed Claim & Cohort Scope")
        st.json({"claim": result.claim, "scope": result.scope_summary})

        st.subheader("Step 2 — Discovered Catalog Candidates")
        st.dataframe(result.catalog_df, use_container_width=True)

        st.subheader("Step 3 — Data-Grounded Variables & Bindings")
        st.dataframe(result.indicators, use_container_width=True)

    with tab4:
        st.subheader("Step 4 — Series Provenance & Cohort Lock")
        st.dataframe(result.provenance_df, use_container_width=True)

        st.subheader("Step 5 — Alignment & Statistical Diagnostics")
        st.dataframe(result.diagnostics_df, use_container_width=True)

        st.subheader("Aligned Time Series")
        st.line_chart(result.timeseries)
        st.dataframe(result.timeseries.tail(24), use_container_width=True)
