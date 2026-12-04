from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time as _time
import streamlit as st


def _load_pipeline_module():
    for candidate in ("pipeline-v13-clean.py", "pipeline.py", "pipeline-v13.py"):
        p = Path(__file__).resolve().with_name(candidate)
        if p.exists():
            module_name = "causacheck_pipeline"
            spec = importlib.util.spec_from_file_location(module_name, p)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = mod
                spec.loader.exec_module(mod)
                return mod
    import pipeline as mod  # type: ignore[no-redef]
    return mod


_pipe = _load_pipeline_module()
STEP_DEFINITIONS = _pipe.STEP_DEFINITIONS
DataAvailabilityReport = _pipe.DataAvailabilityReport
WorkflowResult = _pipe.WorkflowResult
build_pipeline_stepper_dot = _pipe.build_pipeline_stepper_dot
discover_and_announce_data = _pipe.discover_and_announce_data
run_analysis_after_confirmation = _pipe.run_analysis_after_confirmation


st.set_page_config(
    page_title="causacheck — Cohort-Consistent Causal & Temporal GNN Engine",
    layout="wide",
)

st.title("causacheck")
st.caption(
    "Variable-agnostic 9-step causal workflow: claim parsing, metadata-driven catalog grounding, "
    "real-data & DAG review before synthetic fallback, Temporal GNN, XAI & scope-bounded synthesis."
)

if "pending_report" not in st.session_state:
    st.session_state.pending_report = None
if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None
if "active_question" not in st.session_state:
    st.session_state.active_question = ""

question = st.text_input(
    "Enter a causal claim or research question",
    placeholder="e.g., Does late marriage lead to increasing divorce rates?",
)

run_clicked = st.button("Discover Data, Map Columns & Preview DAG", type="primary")

stepper_placeholder = st.empty()
stepper_placeholder.graphviz_chart(build_pipeline_stepper_dot(active_step=0))

if run_clicked:
    if not question.strip():
        st.warning("Please enter a causal claim or research question first.")
        st.stop()

    st.session_state.workflow_result = None
    st.session_state.pending_report = None
    st.session_state.active_question = question.strip()

    progress_bar = st.progress(0.0)
    status_box = st.status(
        "Inspecting real data, metadata mappings & causal DAG before synthetic fallback (Steps 1–4)...",
        expanded=True,
    )
    step_slots = {step_num: st.empty() for step_num, _, _ in STEP_DEFINITIONS}

    for step_num, title, desc in STEP_DEFINITIONS:
        step_slots[step_num].info(f"**Step {step_num}: {title}** — {desc} *(Pending)*")

    _run_start = _time.monotonic()

    def on_discovery_progress(step_num: int, msg: str) -> None:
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
        report = discover_and_announce_data(
            st.session_state.active_question,
            progress_cb=on_discovery_progress,
        )
        st.session_state.pending_report = report
        status_box.update(
            label="Steps 1–4 complete — review real data, metadata mappings & DAG before synthetic fallback",
            state="complete",
            expanded=False,
        )
    except Exception as exc:
        status_box.update(label="Discovery failed", state="error")
        st.error(f"Pipeline error: {exc}")
        st.stop()

pending_report: DataAvailabilityReport | None = st.session_state.pending_report
if pending_report is not None and st.session_state.workflow_result is None:
    st.divider()
    st.markdown(pending_report.announcement_text)

    st.subheader("Prompt Variable ↔ Dataset Column Metadata Mapping")
    if pending_report.mapping_df is not None and not pending_report.mapping_df.empty:
        st.dataframe(pending_report.mapping_df, use_container_width=True)

    st.subheader("Causal DAG Preview (Before Synthetic Fallback & Modeling)")
    if pending_report.dag_dot_graph:
        st.graphviz_chart(pending_report.dag_dot_graph)

    st.subheader("Cohort Provenance Details")
    st.dataframe(pending_report.provenance_df, use_container_width=True)

    real_vars_count = len(pending_report.scope_summary.get("available_attributes", []))
    missing_vars = (
        pending_report.synthetic_suggestions
        or pending_report.scope_summary.get("synthetic_attributes", [])
    )

    allow_synth = True
    if missing_vars:
        if real_vars_count == 0:
            allow_synth = st.checkbox(
                "Allow 100% synthetic / modeled fallback (0 real same-cohort variables found)",
                value=False,
            )
        else:
            allow_synth = st.checkbox(
                f"Apply synthetic / modeled fallback for unconfirmed variable(s): {', '.join(missing_vars)}",
                value=True,
            )

    confirm_disabled = bool(missing_vars and real_vars_count == 0 and not allow_synth)
    if st.button(
        "Confirm & Run Remaining Steps (Steps 5–9)",
        type="primary",
        disabled=confirm_disabled,
    ):
        progress_bar = st.progress(4 / len(STEP_DEFINITIONS))
        status_box = st.status(
            "Running alignment diagnostics, Temporal GNN, XAI & synthesis (Steps 5–9)...",
            expanded=True,
        )
        step_slots = {step_num: st.empty() for step_num, _, _ in STEP_DEFINITIONS}
        for s_num, s_title, s_desc in STEP_DEFINITIONS:
            if s_num <= 4:
                step_slots[s_num].success(f"**Step {s_num}: {s_title}** — {s_desc} *(Done)*")
            else:
                step_slots[s_num].info(f"**Step {s_num}: {s_title}** — {s_desc} *(Pending)*")

        _run_start = _time.monotonic()

        def on_analysis_progress(step_num: int, msg: str) -> None:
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
            res = run_analysis_after_confirmation(
                pending_report,
                confirmed=True,
                allow_all_synthetic=allow_synth,
                progress_cb=on_analysis_progress,
            )
            st.session_state.workflow_result = res
            progress_bar.progress(1.0)
            status_box.update(label="Completed all 9 steps", state="complete", expanded=False)
            for s_num, s_title, s_desc in STEP_DEFINITIONS:
                step_slots[s_num].success(f"**Step {s_num}: {s_title}** — {s_desc} *(Complete)*")
        except Exception as exc:
            status_box.update(label="Analysis failed", state="error")
            st.error(f"Pipeline error: {exc}")
            st.stop()

result = st.session_state.workflow_result
if isinstance(result, WorkflowResult):
    stepper_placeholder.graphviz_chart(build_pipeline_stepper_dot(active_step=9))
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
