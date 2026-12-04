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
WorkflowResult = _pipe.WorkflowResult
build_pipeline_stepper_dot = _pipe.build_pipeline_stepper_dot
extract_initial_variables = _pipe.extract_initial_variables
expand_domain_variables = _pipe.expand_domain_variables
discover_proxies_and_available_dag = _pipe.discover_proxies_and_available_dag
run_gnn_xai_and_translation = _pipe.run_gnn_xai_and_translation

st.set_page_config(
    page_title="causacheck — Interactive Domain-to-GNN Causal Engine",
    layout="wide",
)

st.title("causacheck")
st.caption(
    "Interactive flow: (1) Extract & confirm influencing/depending variables -> "
    "(2) Expand domain variables & draw domain DAG -> (3) Match metadata proxies & announce available-data DAG -> "
    "(4) Train Temporal GNN, run SHAP & Graph Explainer (XAI), and translate to simple language."
)

for key, default in {
    "extraction_report": None,
    "domain_report": None,
    "availability_report": None,
    "workflow_result": None,
    "active_question": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

question = st.text_input(
    "Enter your causal question",
    placeholder="e.g., Does late marriage lead to increasing divorce rates?",
)

if st.button("1. Extract Influencing & Depending Variables", type="primary"):
    if not question.strip():
        st.warning("Please enter a question first.")
        st.stop()
    st.session_state.extraction_report = extract_initial_variables(question.strip())
    st.session_state.domain_report = None
    st.session_state.availability_report = None
    st.session_state.workflow_result = None
    st.session_state.active_question = question.strip()

stepper = st.empty()
stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=1))

ext = st.session_state.extraction_report
if ext is not None and st.session_state.domain_report is None:
    st.divider()
    st.subheader("Step 1 — Confirm Your Extracted Variables")
    st.write(
        "Please confirm whether we have truly understood your "
        "**influencing variable** and **depending variable**:"
    )
    col_a, col_b = st.columns(2)
    inf_input = col_a.text_input(
        "Influencing Variable (Cause / Treatment)", value=ext.influencing_variable
    )
    dep_input = col_b.text_input(
        "Depending Variable (Effect / Outcome)", value=ext.depending_variable
    )
    if st.button("Yes, Confirmed — Find Domain Variables & Draw Domain DAG", type="primary"):
        st.session_state.domain_report = expand_domain_variables(
            ext,
            confirmed_influencing=inf_input,
            confirmed_depending=dep_input,
        )
        st.session_state.availability_report = None
        st.session_state.workflow_result = None
        st.rerun()

dom = st.session_state.domain_report
if dom is not None and st.session_state.availability_report is None:
    st.divider()
    st.subheader("Step 2 — Domain Knowledge Expansion & Domain DAG")
    st.write(
        f"**Confirmed Influencing Variable:** {dom.influencing_variable} | "
        f"**Confirmed Depending Variable:** {dom.depending_variable}"
    )
    st.graphviz_chart(dom.domain_dag_dot)
    if st.button("Check Metadata Proxies & Available Data for This DAG", type="primary"):
        prog = st.progress(0.25)
        status = st.status("Searching data sources & matching metadata proxies...", expanded=True)

        def _on_proxy_prog(step_num: int, msg: str) -> None:
            prog.progress(min(max(step_num / 9.0, 0.0), 1.0))
            status.write(msg)

        avail = discover_proxies_and_available_dag(dom, progress_cb=_on_proxy_prog)
        st.session_state.availability_report = avail
        status.update(label="Data & proxy check complete", state="complete", expanded=False)
        st.rerun()

avail = st.session_state.availability_report
if avail is not None and st.session_state.workflow_result is None:
    st.divider()
    st.markdown(avail.announcement_text)

    st.subheader("Metadata Proxy Matching per Domain DAG Variable")
    st.dataframe(avail.proxy_mapping_df, use_container_width=True)

    st.subheader("Available-Data DAG (Limited Only to Variables With Available Data)")
    st.graphviz_chart(avail.available_dag_dot)

    can_train = len(avail.available_node_specs) >= 2
    if not can_train:
        st.warning(
            "Fewer than 2 variables have confirmed available real data, so the Temporal GNN "
            "cannot be trained on an available-data DAG."
        )
    elif st.button(
        "Yes, I Agree — Train Temporal GNN, Run SHAP & Graph Explainer, and Translate",
        type="primary",
    ):
        prog = st.progress(4 / 9.0)
        status = st.status("Training Temporal GNN & running XAI...", expanded=True)
        t0 = _time.monotonic()

        def _on_gnn_prog(step_num: int, msg: str) -> None:
            prog.progress(min(max(step_num / 9.0, 0.0), 1.0))
            status.write(f"[{_time.monotonic() - t0:.1f}s] {msg}")
            stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=step_num))

        res = run_gnn_xai_and_translation(avail, confirmed=True, progress_cb=_on_gnn_prog)
        st.session_state.workflow_result = res
        prog.progress(1.0)
        status.update(
            label="Completed Temporal GNN, SHAP & Graph Explainer, and simple-language translation",
            state="complete",
            expanded=False,
        )
        st.rerun()

res = st.session_state.workflow_result
if isinstance(res, WorkflowResult):
    stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=9))
    st.divider()
    st.subheader("Simple-Language Explanation of SHAP & Graph Explainer (XAI)")
    st.markdown(res.summary)

    st.subheader("Available-Data DAG Used in Temporal GNN")
    st.graphviz_chart(res.dot_graph)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("SHAP / Feature Importance")
        st.bar_chart(res.shap_df["Attribution Score"])
        st.dataframe(res.shap_df, use_container_width=True)
    with col2:
        st.subheader("Graph Explainer / Pathway Importance")
        st.dataframe(res.edge_xai_df, use_container_width=True)

    with st.expander("Diagnostics, Provenance & Aligned Data"):
        st.dataframe(res.provenance_df, use_container_width=True)
        st.dataframe(res.diagnostics_df, use_container_width=True)
        st.line_chart(res.timeseries)
