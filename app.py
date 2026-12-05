from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time as _time
import streamlit as st


def _load_pipeline_module():
    try:
        import pipeline as mod  # type: ignore[no-redef]

        return mod
    except ImportError:
        for candidate in ("pipeline-v13-clean.py", "pipeline-v13.py"):
            p = Path(__file__).resolve().with_name(candidate)
            if p.exists():
                module_name = "causacheck_pipeline"
                spec = importlib.util.spec_from_file_location(module_name, p)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[module_name] = mod
                    spec.loader.exec_module(mod)
                    return mod
        raise


_pipe = _load_pipeline_module()
WorkflowResult = _pipe.WorkflowResult
build_pipeline_stepper_dot = _pipe.build_pipeline_stepper_dot
extract_initial_variables = _pipe.extract_initial_variables
search_prior_empirical_studies = _pipe.search_prior_empirical_studies
expand_domain_variables = _pipe.expand_domain_variables
discover_proxies_and_available_dag = _pipe.discover_proxies_and_available_dag
run_gnn_xai_and_translation = _pipe.run_gnn_xai_and_translation
get_last_llm_error = getattr(_pipe, "get_last_llm_error", lambda: None)
set_runtime_llm_config = getattr(_pipe, "set_runtime_llm_config", lambda **_: None)
clear_llm_caches = getattr(_pipe, "clear_llm_caches", lambda: None)
_get_secret_or_env = getattr(_pipe, "_get_secret_or_env", lambda _k: None)


@st.cache_resource(show_spinner=False)
def _cached_gnn_xai_run(
    question: str,
    inf_var: str,
    dep_var: str,
    region: str,
    node_ids_tuple: tuple[str, ...],
    edges_tuple: tuple[tuple[str, str, str], ...],
    ts_signature: tuple[tuple[str, float, float], ...],
    epochs: int,
    avail_report_obj: object,
) -> WorkflowResult | None:
    return run_gnn_xai_and_translation(avail_report_obj, confirmed=True, epochs=epochs)  # type: ignore[arg-type]


st.set_page_config(
    page_title="causacheck — Interactive Domain-to-GNN Causal Engine",
    layout="wide",
)

default_groq_model = _get_secret_or_env("GROQ_MODEL") or "openai/gpt-oss-20b"

with st.sidebar:
    st.header("LLM Engine Settings")
    provider_choice = st.selectbox(
        "Provider",
        options=["groq", "auto", "ollama", "gemini", "fallback"],
        format_func=lambda x: {
            "groq": "Groq API",
            "auto": "Auto (Ollama -> Groq -> Gemini -> Fallback)",
            "ollama": "Ollama (Local — Free)",
            "gemini": "Gemini API",
            "fallback": "Heuristic / Offline Only",
        }.get(x, x),
        index=0,
        key="llm_provider_select",
    )
    groq_model_input = st.text_input(
        "Groq Model",
        value=default_groq_model,
        help="Groq chat model ID (e.g., openai/gpt-oss-20b, openai/gpt-oss-120b, llama-3.3-70b-versatile)",
        key="groq_model_input",
    )
    ollama_model_input = st.text_input(
        "Ollama Model",
        value="llama3.2",
        help="Must be pulled in Ollama (e.g., llama3.2, gemma3:4b, qwen3.5:9b)",
        key="ollama_model_input",
    )
    gnn_epochs_input = st.slider(
        "Bayesian GNN Epochs",
        min_value=20,
        max_value=1000,
        value=120,
        step=20,
        key="gnn_epochs_slider",
    )
    if st.button("Clear LLM Cache", key="btn_clear_llm_cache"):
        clear_llm_caches()
        st.success("Cleared cached LLM outputs.")

set_runtime_llm_config(
    provider=provider_choice,
    ollama_model=ollama_model_input,
    groq_model=groq_model_input,
)

st.title("causacheck")
st.caption(
    "Flow: (1) Extract variables -> (2) Check prior data-based academic studies -> "
    "(3) Expand domain DAG -> (4) Match proxies & available-data DAG -> "
    "(5) Train Bayesian Temporal GNN, run SHAP & Graph Explainer, and translate results."
)

_SESSION_DEFAULTS = {
    "extraction_report": None,
    "literature_report": None,
    "show_prior_results": False,
    "domain_report": None,
    "availability_report": None,
    "workflow_result": None,
    "active_question": "",
    "last_error": None,
}
for key, default in _SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _reset_all_workflow_state() -> None:
    st.session_state["extraction_report"] = None
    st.session_state["literature_report"] = None
    st.session_state["show_prior_results"] = False
    st.session_state["domain_report"] = None
    st.session_state["availability_report"] = None
    st.session_state["workflow_result"] = None
    st.session_state["active_question"] = ""
    st.session_state["last_error"] = None


if st.session_state["last_error"]:
    st.error(st.session_state["last_error"])

top_q_col, top_reset_col = st.columns([5, 1])
with top_q_col:
    question = st.text_input(
        "Enter your causal question",
        value=st.session_state["active_question"],
        placeholder="e.g., Does urbanization lead to lower fertility?",
        key="question_text_input",
    )
with top_reset_col:
    st.write("")
    st.write("")
    if st.button("Reset", key="btn_reset_all"):
        _reset_all_workflow_state()
        st.rerun()

if st.button("1. Extract Influencing & Depending Variables", type="primary", key="btn_step1_extract"):
    q_clean = question.strip()
    if not q_clean:
        st.warning("Please enter a question first.")
        st.stop()
    st.session_state["last_error"] = None
    try:
        with st.spinner("Extracting influencing and depending variables..."):
            ext_res = extract_initial_variables(q_clean)
        st.session_state["extraction_report"] = ext_res
        st.session_state["literature_report"] = None
        st.session_state["show_prior_results"] = False
        st.session_state["domain_report"] = None
        st.session_state["availability_report"] = None
        st.session_state["workflow_result"] = None
        st.session_state["active_question"] = q_clean
        st.rerun()
    except Exception as exc:
        st.session_state["last_error"] = f"Step 1 failed: {type(exc).__name__}: {exc}"
        st.exception(exc)

current_step = 1
if isinstance(st.session_state["workflow_result"], WorkflowResult):
    current_step = 9
elif st.session_state["availability_report"] is not None:
    current_step = 5
elif st.session_state["domain_report"] is not None:
    current_step = 3
elif st.session_state["literature_report"] is not None:
    current_step = 2
elif st.session_state["extraction_report"] is not None:
    current_step = 1

stepper = st.empty()
stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=current_step))

ext = st.session_state["extraction_report"]
lit = st.session_state["literature_report"]

if ext is not None and lit is None and st.session_state["domain_report"] is None:
    st.divider()
    st.subheader("Step 1 — Confirm Your Extracted Variables")
    st.caption(
        f"Extraction source: {'LLM' if ext.llm_used else 'Fallback rule parser'} | "
        f"Region: `{ext.region}` | Horizon: `{ext.horizon}`"
    )
    if not ext.llm_used and get_last_llm_error():
        st.warning(f"LLM fallback reason: `{get_last_llm_error()}`")
    st.write(
        "Confirm or edit your **influencing variable** and **depending variable**, then check "
        "existing data-based academic papers addressing this question:"
    )
    col_a, col_b = st.columns(2)
    inf_input = col_a.text_input(
        "Influencing Variable (Cause / Treatment)",
        value=ext.influencing_variable,
        key="step1_inf_input",
    )
    dep_input = col_b.text_input(
        "Depending Variable (Effect / Outcome)",
        value=ext.depending_variable,
        key="step1_dep_input",
    )
    if st.button(
        "Confirm Variables & Check Data-Based Academic Studies",
        type="primary",
        key="btn_step1_confirm_lit",
    ):
        st.session_state["last_error"] = None
        try:
            updated_ext = extract_initial_variables(ext.question)
            updated_ext.influencing_variable = inf_input.strip() or ext.influencing_variable
            updated_ext.depending_variable = dep_input.strip() or ext.depending_variable
            updated_ext.claim["influencing_variable"] = updated_ext.influencing_variable
            updated_ext.claim["depending_variable"] = updated_ext.depending_variable
            updated_ext.claim["treatment"] = updated_ext.influencing_variable
            updated_ext.claim["outcome"] = updated_ext.depending_variable
            st.session_state["extraction_report"] = updated_ext

            with st.spinner("Searching academic literature for empirical studies on this question..."):
                lit_res = search_prior_empirical_studies(
                    question=ext.question,
                    influencing_variable=updated_ext.influencing_variable,
                    depending_variable=updated_ext.depending_variable,
                    region=updated_ext.region,
                )
            st.session_state["literature_report"] = lit_res
            st.session_state["show_prior_results"] = len(lit_res.empirical_papers) > 0
            st.rerun()
        except Exception as exc:
            st.session_state["last_error"] = f"Literature check failed: {type(exc).__name__}: {exc}"
            st.exception(exc)

if lit is not None and st.session_state["domain_report"] is None:
    st.divider()
    st.subheader("Step 2 — Prior Data-Based Academic Studies")
    st.caption(lit.source_note)

    emp_count = len(lit.empirical_papers)
    if emp_count > 0:
        st.info(
            f"Found **{emp_count}** academic study/studies with empirical data signals for "
            f"**{lit.influencing_variable}** -> **{lit.depending_variable}**."
        )
        view_prior = st.checkbox(
            "Yes, show the results and findings from existing data-based studies",
            value=bool(st.session_state["show_prior_results"]),
            key="chk_show_prior_results",
        )
        st.session_state["show_prior_results"] = view_prior

        if view_prior:
            st.markdown("### Existing Empirical Findings Summary")
            st.markdown(lit.synthesis_text)
            for idx, p in enumerate(lit.empirical_papers, start=1):
                yr_str = str(p.year) if p.year else "n.d."
                sig_str = ", ".join(p.data_signals) if p.data_signals else "empirical study"
                with st.expander(f"{idx}. {p.title} ({yr_str}) — Citations: {p.citations}"):
                    st.write(f"**Authors:** {p.authors} | **Venue:** {p.venue}")
                    st.write(f"**Empirical Data Signals:** `{sig_str}`")
                    st.write(f"**Takeaway:** {p.finding_summary}")
                    st.write(f"**Abstract Excerpt:** {p.abstract_excerpt}")
                    if p.url:
                        st.markdown(f"[Open Study Link]({p.url})")
    else:
        st.info(lit.synthesis_text)

    st.markdown("### Proceed With Our Own Empirical Research?")
    st.write(
        "Would you like to run **our own research** starting from domain variable expansion, "
        "metadata proxy matching, and Bayesian Temporal GNN training?"
    )
    col_l_back, col_l_own = st.columns([1, 3])
    with col_l_back:
        if st.button("Back to Step 1", key="btn_back_from_lit"):
            st.session_state["literature_report"] = None
            st.session_state["show_prior_results"] = False
            st.rerun()
    with col_l_own:
        if st.button(
            "Yes, Run Our Own Research — Expand Domain DAG & Check Data Proxies",
            type="primary",
            key="btn_proceed_own_research",
        ):
            st.session_state["last_error"] = None
            try:
                active_ext = st.session_state["extraction_report"] or extract_initial_variables(lit.question)
                with st.spinner("Expanding domain variables and building domain DAG..."):
                    dom_res = expand_domain_variables(
                        active_ext,
                        confirmed_influencing=lit.influencing_variable,
                        confirmed_depending=lit.depending_variable,
                    )
                st.session_state["domain_report"] = dom_res
                st.session_state["availability_report"] = None
                st.session_state["workflow_result"] = None
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"Domain expansion failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

dom = st.session_state["domain_report"]
if dom is not None and st.session_state["availability_report"] is None:
    st.divider()
    st.subheader("Step 3 — Domain Knowledge Expansion & Domain DAG")
    st.caption(
        f"Domain expansion source: {'LLM Domain Knowledge' if dom.llm_used else 'Fallback domain heuristic'}"
    )
    if not dom.llm_used and get_last_llm_error():
        st.warning(f"LLM fallback reason: `{get_last_llm_error()}`")
    st.write(
        f"**Confirmed Influencing Variable:** {dom.influencing_variable} | "
        f"**Confirmed Depending Variable:** {dom.depending_variable}"
    )

    if dom.domain_variables:
        st.markdown("**Domain Variables Identified for This Relationship:**")
        st.dataframe(
            [
                {
                    "Variable": v.get("label", ""),
                    "Role": v.get("role", ""),
                    "Domain Relationship": v.get("relation", ""),
                }
                for v in dom.domain_variables
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("**Domain Knowledge DAG:**")
    st.graphviz_chart(dom.domain_dag_dot)

    col_back, col_next = st.columns([1, 3])
    with col_back:
        if st.button("Back to Prior Studies", key="btn_back_to_lit"):
            st.session_state["domain_report"] = None
            st.session_state["availability_report"] = None
            st.session_state["workflow_result"] = None
            st.session_state["last_error"] = None
            st.rerun()
    with col_next:
        if st.button(
            "Check Metadata Proxies & Available Data for This DAG",
            type="primary",
            key="btn_step3_check_proxies",
        ):
            st.session_state["last_error"] = None
            try:
                prog = st.progress(0.35)
                status = st.status("Searching data sources & matching metadata proxies...", expanded=True)

                def _on_proxy_prog(step_num: int, msg: str) -> None:
                    prog.progress(min(max(step_num / 9.0, 0.0), 1.0))
                    status.write(msg)

                avail = discover_proxies_and_available_dag(dom, progress_cb=_on_proxy_prog)
                st.session_state["availability_report"] = avail
                st.session_state["workflow_result"] = None
                status.update(label="Data & proxy check complete", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"Proxy check failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

avail = st.session_state["availability_report"]
if avail is not None and st.session_state["workflow_result"] is None:
    st.divider()
    st.markdown(avail.announcement_text)

    if not avail.proxy_mapping_df.empty:
        st.subheader("Metadata Proxy Matching per Domain DAG Variable")
        st.dataframe(avail.proxy_mapping_df, use_container_width=True)

    st.subheader("Available-Data DAG (Limited Only to Variables With Available Data)")
    st.graphviz_chart(avail.available_dag_dot)

    can_train = len(avail.available_node_specs) >= 2
    col_back2, col_train = st.columns([1, 3])
    with col_back2:
        if st.button("Back to Domain DAG", key="btn_back_to_dom"):
            st.session_state["availability_report"] = None
            st.session_state["workflow_result"] = None
            st.session_state["last_error"] = None
            st.rerun()
    with col_train:
        if not can_train:
            st.warning(
                "Fewer than 2 variables have confirmed available real data, so the Bayesian Temporal GNN "
                "cannot be trained on an available-data DAG."
            )
        elif st.button(
            "Yes, I Agree — Train Bayesian Temporal GNN, Run SHAP & Graph Explainer, and Translate",
            type="primary",
            key="btn_run_gnn_xai",
        ):
            st.session_state["last_error"] = None
            try:
                prog = st.progress(5 / 9.0)
                status = st.status("Training Bayesian Temporal GNN & running XAI...", expanded=True)
                live_c1, live_c2 = st.columns(2)
                live_rmse_spot = live_c1.empty()
                live_unc_spot = live_c2.empty()
                live_state = {"last_render": 0.0}
                t0 = _time.monotonic()

                def _on_gnn_prog(step_num: int, msg: str) -> None:
                    prog.progress(min(max(step_num / 9.0, 0.0), 1.0))
                    status.write(f"[{_time.monotonic() - t0:.1f}s] {msg}")
                    stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=step_num))

                def _on_epoch_step(ep: int, total_ep: int, hist_df) -> None:
                    frac = 6.5 / 9.0 + (ep / max(1, total_ep)) * (1.5 / 9.0)
                    prog.progress(min(max(frac, 0.0), 1.0))
                    now = _time.monotonic()
                    if (now - live_state["last_render"]) >= 0.25 or ep == total_ep:
                        live_state["last_render"] = now
                        if hist_df is not None and not hist_df.empty and "Epoch" in hist_df.columns:
                            idx_df = hist_df.set_index("Epoch")
                            live_rmse_spot.line_chart(idx_df[["Train RMSE", "Test RMSE"]])
                            live_unc_spot.line_chart(idx_df[["Epistemic Std", "Aleatoric Std"]])

                ts_df = avail.timeseries_df
                ts_sig = tuple(
                    (
                        str(col),
                        float(ts_df[col].dropna().iloc[-1]) if not ts_df.empty and col in ts_df and not ts_df[col].dropna().empty else 0.0,
                        float(len(ts_df[col].dropna())) if not ts_df.empty and col in ts_df else 0.0,
                    )
                    for col in sorted(ts_df.columns)
                ) if hasattr(ts_df, "columns") else ()

                res = _cached_gnn_xai_run(
                    question=avail.question,
                    inf_var=str(avail.claim.get("influencing_variable") or ""),
                    dep_var=str(avail.claim.get("depending_variable") or ""),
                    region=str(avail.claim.get("region") or "WLD"),
                    node_ids_tuple=tuple(s["id"] for s in avail.available_node_specs),
                    edges_tuple=tuple(avail.available_dag_edges),
                    ts_signature=ts_sig,
                    epochs=int(gnn_epochs_input),
                    avail_report_obj=avail,
                )
                if res is None:
                    res = run_gnn_xai_and_translation(
                        avail,
                        confirmed=True,
                        epochs=int(gnn_epochs_input),
                        progress_cb=_on_gnn_prog,
                        epoch_cb=_on_epoch_step,
                    )

                st.session_state["workflow_result"] = res
                prog.progress(1.0)
                status.update(
                    label="Completed Bayesian Temporal GNN, SHAP & Graph Explainer, and simple-language translation",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"GNN / XAI run failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

res = st.session_state["workflow_result"]
if isinstance(res, WorkflowResult):
    stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=9))
    st.divider()

    if st.button("Back to Data Check", key="btn_back_to_data_check"):
        st.session_state["workflow_result"] = None
        st.rerun()

    st.subheader("Overall Summary")
    st.caption(
        f"Summary source: {'LLM Plain-Language Translation' if getattr(res, 'summary_llm_used', False) else 'Local Structured Summary (Fallback)'}"
    )
    st.markdown(res.summary)

    if res.metrics:
        m_cols = st.columns(5)
        m_cols[0].metric("Test RMSE", str(res.metrics.get("test_rmse", "—")))
        m_cols[1].metric("Test MAE", str(res.metrics.get("test_mae", "—")))
        mape_val = res.metrics.get("test_mape_pct")
        m_cols[2].metric("Test MAPE (%)", f"{mape_val}%" if mape_val is not None else "—")
        m_cols[3].metric("Epistemic Std", str(res.metrics.get("epistemic_std", "—")))
        m_cols[4].metric("Aleatoric Std", str(res.metrics.get("aleatoric_std", "—")))

    tab_overview, tab_dag, tab_shap, tab_data = st.tabs([
        "Training Epochs & Uncertainty",
        "DAG & Causal Pathways",
        "SHAP Attribution",
        "Data & Diagnostics",
    ])

    with tab_overview:
        if not res.epoch_history_df.empty:
            st.markdown("### Error & Uncertainty Across Epochs")
            st.caption(
                "Simultaneous view of training/test error (RMSE) and Bayesian uncertainty "
                "(Epistemic Std for scarce-data model uncertainty; Aleatoric Std for data noise)."
            )
            ep_c1, ep_c2 = st.columns(2)
            with ep_c1:
                st.markdown("**RMSE Across Epochs**")
                st.line_chart(res.epoch_history_df.set_index("Epoch")[["Train RMSE", "Test RMSE"]])
            with ep_c2:
                st.markdown("**Epistemic vs. Aleatoric Std Across Epochs**")
                st.line_chart(
                    res.epoch_history_df.set_index("Epoch")[["Epistemic Std", "Aleatoric Std"]]
                )
            st.dataframe(res.epoch_history_df, use_container_width=True, hide_index=True)

        if not res.uncertainty_df.empty:
            st.markdown("### Uncertainty Decomposition by Variable")
            st.dataframe(res.uncertainty_df, use_container_width=True, hide_index=True)

    with tab_dag:
        st.markdown("### Available-Data DAG Used in Bayesian Temporal GNN")
        st.graphviz_chart(res.dot_graph)

        st.markdown("### Graph Explainer / Pathway Importance")
        st.dataframe(res.edge_xai_df, use_container_width=True)

        st.markdown("### Marginal Effects on Successor Variables (Prioritized Edges)")
        st.caption(
            "Model-implied marginal effect of shifting a parent variable u on its direct successor v "
            "(+1 standard deviation in standardized units and Δv/Δu in original indicator units)."
        )
        if not res.marginal_effects_df.empty:
            if (
                "Successor Edge" in res.marginal_effects_df.columns
                and "Std. Marginal Effect (+1σ u -> Δv)" in res.marginal_effects_df.columns
            ):
                st.bar_chart(
                    res.marginal_effects_df.set_index("Successor Edge")[
                        "Std. Marginal Effect (+1σ u -> Δv)"
                    ]
                )
            st.dataframe(res.marginal_effects_df, use_container_width=True, hide_index=True)
        else:
            st.info("No directed successor edges available to compute marginal effects.")

    with tab_shap:
        st.markdown("### SHAP / Feature Importance")
        if not res.shap_df.empty and "Attribution Score" in res.shap_df.columns:
            st.bar_chart(res.shap_df["Attribution Score"])
        st.dataframe(res.shap_df, use_container_width=True)

    with tab_data:
        st.markdown("### Data Provenance, Region & Sample Counts")
        st.dataframe(res.provenance_df, use_container_width=True)
        st.markdown("### Alignment & Statistical Diagnostics")
        st.dataframe(res.diagnostics_df, use_container_width=True)
        if not res.timeseries.empty:
            st.markdown("### Aligned Time Series")
            st.line_chart(res.timeseries)
