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
WorkflowResult = getattr(_pipe, "WorkflowResult", dict)
GNNTrainingReport = getattr(_pipe, "GNNTrainingReport", dict)
build_pipeline_stepper_dot = getattr(
    _pipe, "build_pipeline_stepper_dot", lambda active_step=1: "digraph G { A -> B; }"
)
extract_initial_variables = getattr(_pipe, "extract_initial_variables", None)
search_prior_empirical_studies = getattr(_pipe, "search_prior_empirical_studies", None)
expand_domain_variables = getattr(_pipe, "expand_domain_variables", None)
discover_proxies_and_available_dag = getattr(_pipe, "discover_proxies_and_available_dag", None)
recover_sparse_proxy_data = getattr(_pipe, "recover_sparse_proxy_data", None)
train_bayesian_gnn_only = getattr(_pipe, "train_bayesian_gnn_only", None)
diagnose_data_and_convergence = getattr(_pipe, "diagnose_data_and_convergence", None)
run_interpretation_from_training = getattr(_pipe, "run_interpretation_from_training", None)
get_last_llm_error = getattr(_pipe, "get_last_llm_error", lambda: None)
set_runtime_llm_config = getattr(_pipe, "set_runtime_llm_config", lambda **_: None)
clear_llm_caches = getattr(_pipe, "clear_llm_caches", lambda: None)
_get_secret_or_env = getattr(_pipe, "_get_secret_or_env", lambda _k: None)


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
    if st.button("Clear LLM & RAG Cache", key="btn_clear_llm_cache"):
        clear_llm_caches()
        st.success("Cleared cached LLM outputs and RAG indexes.")

set_runtime_llm_config(
    provider=provider_choice,
    ollama_model=ollama_model_input,
    groq_model=groq_model_input,
)

st.title("causacheck")

_SESSION_DEFAULTS = {
    "extraction_report": None,
    "literature_report": None,
    "show_prior_results": False,
    "domain_report": None,
    "availability_report": None,
    "data_recovery_report": None,
    "training_report": None,
    "training_run_count": 0,
    "critic_report": None,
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
    st.session_state["data_recovery_report"] = None
    st.session_state["training_report"] = None
    st.session_state["training_run_count"] = 0
    st.session_state["critic_report"] = None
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
    if not callable(extract_initial_variables):
        st.error("`extract_initial_variables` is unavailable in `pipeline.py`.")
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
        st.session_state["data_recovery_report"] = None
        st.session_state["training_report"] = None
        st.session_state["training_run_count"] = 0
        st.session_state["critic_report"] = None
        st.session_state["workflow_result"] = None
        st.session_state["active_question"] = q_clean
        st.rerun()
    except Exception as exc:
        st.session_state["last_error"] = f"Step 1 failed: {type(exc).__name__}: {exc}"
        st.exception(exc)

current_step = 1
if isinstance(st.session_state["workflow_result"], WorkflowResult):
    current_step = 10
elif isinstance(st.session_state["training_report"], GNNTrainingReport):
    current_step = 8
elif st.session_state["availability_report"] is not None:
    current_step = 6
elif st.session_state["domain_report"] is not None:
    current_step = 3
elif st.session_state["literature_report"] is not None:
    current_step = 2
elif st.session_state["extraction_report"] is not None:
    current_step = 1

stepper = st.empty()
stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=current_step))

# ---------------------------------------------------------------------------
# Step 1/10: Confirm Extracted Variables
# ---------------------------------------------------------------------------
ext = st.session_state["extraction_report"]
lit = st.session_state["literature_report"]

if ext is not None and lit is None and st.session_state["domain_report"] is None:
    st.divider()
    st.subheader("Step 1/10 — Confirm Your Extracted Variables")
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

# ---------------------------------------------------------------------------
# Step 2/10: Prior Data-Based Studies Gate
# ---------------------------------------------------------------------------
if lit is not None and st.session_state["domain_report"] is None:
    st.divider()
    st.subheader("Step 2/10 — Prior Data-Based Academic Studies")
    st.caption(getattr(lit, "source_note", ""))

    emp_count = len(getattr(lit, "empirical_papers", []) or [])
    if emp_count > 0:
        st.info(
            f"Found **{emp_count}** academic study/studies with empirical data signals for "
            f"**{lit.influencing_variable}** -> **{lit.depending_variable}**."
        )
        prior_srcs = getattr(lit, "prior_data_sources", []) or []
        if prior_srcs:
            st.write(
                "**Data Sources Referenced in Prior Empirical Studies:** "
                + ", ".join(f"`{src}`" for src in prior_srcs)
            )
        view_prior = st.checkbox(
            "Yes, show the results and findings from existing data-based studies",
            value=bool(st.session_state["show_prior_results"]),
            key="chk_show_prior_results",
        )
        st.session_state["show_prior_results"] = view_prior

        if view_prior:
            st.markdown("### Existing Empirical Findings Summary (RAG-Grounded)")
            st.markdown(getattr(lit, "synthesis_text", ""))
            for idx, p in enumerate(lit.empirical_papers, start=1):
                yr_str = str(p.year) if p.year else "n.d."
                sig_str = ", ".join(p.data_signals) if p.data_signals else "empirical study"
                det_srcs = getattr(p, "detected_sources", []) or []
                src_str = ", ".join(det_srcs) if det_srcs else "None explicitly named"
                with st.expander(f"{idx}. {p.title} ({yr_str}) — Citations: {p.citations}"):
                    st.write(f"**Authors:** {p.authors} | **Venue:** {p.venue}")
                    st.write(f"**Empirical Data Signals:** `{sig_str}`")
                    st.write(f"**Detected Data Sources:** `{src_str}`")
                    st.write(f"**Takeaway:** {p.finding_summary}")
                    st.write(f"**Abstract Excerpt:** {p.abstract_excerpt}")
                    if p.url:
                        st.markdown(f"[Open Study Link]({p.url})")
    else:
        st.info(getattr(lit, "synthesis_text", ""))

    st.markdown("### Proceed With Our Own Empirical Research?")
    st.write(
        "Would you like to run **our own research** starting from domain variable expansion, "
        "RAG + metadata proxy matching (prioritizing sources from prior studies when available), "
        "and learned-edge Bayesian Temporal GNN training?"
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
                prior_srcs = getattr(lit, "prior_data_sources", []) or []
                if prior_srcs:
                    active_ext.claim["prior_study_sources"] = list(prior_srcs)
                with st.spinner("Expanding domain variables and building domain DAG..."):
                    dom_res = expand_domain_variables(
                        active_ext,
                        confirmed_influencing=lit.influencing_variable,
                        confirmed_depending=lit.depending_variable,
                        prior_data_sources=prior_srcs,
                    )
                st.session_state["domain_report"] = dom_res
                st.session_state["availability_report"] = None
                st.session_state["data_recovery_report"] = None
                st.session_state["training_report"] = None
                st.session_state["critic_report"] = None
                st.session_state["workflow_result"] = None
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"Domain expansion failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

# ---------------------------------------------------------------------------
# Step 3/10: Domain Knowledge Expansion & Domain DAG
# ---------------------------------------------------------------------------
dom = st.session_state["domain_report"]
if dom is not None and st.session_state["availability_report"] is None:
    st.divider()
    st.subheader("Step 3/10 — Domain Knowledge Expansion & Domain DAG")
    st.caption(
        f"Domain expansion source: {'LLM Domain Knowledge' if dom.llm_used else 'Fallback domain heuristic'}"
    )
    if not dom.llm_used and get_last_llm_error():
        st.warning(f"LLM fallback reason: `{get_last_llm_error()}`")
    st.write(
        f"**Confirmed Influencing Variable:** {dom.influencing_variable} | "
        f"**Confirmed Depending Variable:** {dom.depending_variable}"
    )
    prior_claim_srcs = dom.claim.get("prior_study_sources") or []
    if prior_claim_srcs:
        st.caption(
            "Prior-study data sources carried forward for proxy prioritization: "
            + ", ".join(f"`{s}`" for s in prior_claim_srcs)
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
            st.session_state["data_recovery_report"] = None
            st.session_state["training_report"] = None
            st.session_state["critic_report"] = None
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
                status = st.status("Searching data sources & matching metadata proxies via RAG...", expanded=True)

                def _on_proxy_prog(step_num: int, msg: str) -> None:
                    prog.progress(min(max(step_num / 10.0, 0.0), 1.0))
                    status.write(msg)

                avail = discover_proxies_and_available_dag(dom, progress_cb=_on_proxy_prog)
                st.session_state["availability_report"] = avail
                st.session_state["data_recovery_report"] = None
                st.session_state["training_report"] = None
                st.session_state["critic_report"] = None
                st.session_state["workflow_result"] = None
                status.update(label="Data & proxy check complete", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"Proxy check failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

# ---------------------------------------------------------------------------
# Steps 4–8/10: Proxy Check, Agentic Data Recovery, Repeatable Training & Critic
# ---------------------------------------------------------------------------
avail = st.session_state["availability_report"]
if avail is not None and not isinstance(st.session_state["workflow_result"], WorkflowResult):
    st.divider()
    st.markdown(avail.announcement_text)

    if not avail.proxy_mapping_df.empty:
        st.subheader("Step 4/10 — Metadata Proxy Matching per Domain DAG Variable")
        st.dataframe(avail.proxy_mapping_df, use_container_width=True)

    st.subheader("Step 5/10 — Available-Data DAG (Limited Only to Variables With Available Data)")
    st.graphviz_chart(avail.available_dag_dot)

    can_train = len(avail.available_node_specs) >= 2
    st.divider()
    st.subheader("Steps 6–7/10 — Diagnostics & Repeatable Bayesian Temporal GNN Training")
    st.caption(
        "Learns directed DAG edge weights, self-vs-parent temporal blend, cosine LR decay, and variance calibration. "
        "Adjust **Bayesian GNN Epochs** (up to 1,000) in the sidebar and click **Train / Re-Train Bayesian GNN** "
        "as many times as needed before confirming."
    )

    col_back2, col_train = st.columns([1, 3])
    with col_back2:
        if st.button("Back to Domain DAG", key="btn_back_to_dom"):
            st.session_state["availability_report"] = None
            st.session_state["data_recovery_report"] = None
            st.session_state["training_report"] = None
            st.session_state["critic_report"] = None
            st.session_state["workflow_result"] = None
            st.session_state["last_error"] = None
            st.rerun()

    train_label = (
        "Re-Train Bayesian Temporal GNN"
        if isinstance(st.session_state["training_report"], GNNTrainingReport)
        else "Train Bayesian Temporal GNN"
    )
    with col_train:
        if not can_train:
            st.warning(
                "Fewer than 2 variables have confirmed available real data, so the Bayesian Temporal GNN "
                "cannot be trained on an available-data DAG."
            )
            if st.button("Run Agentic Data Recovery (Widen Queries & Region)", key="btn_agentic_data_recovery"):
                st.session_state["last_error"] = None
                if callable(recover_sparse_proxy_data):
                    try:
                        with st.spinner("Running bounded agentic data recovery across broader queries and regions..."):
                            rec_rep = recover_sparse_proxy_data(avail, max_attempts=2)
                        st.session_state["data_recovery_report"] = rec_rep
                        st.session_state["availability_report"] = rec_rep.updated_availability
                        st.session_state["training_report"] = None
                        st.session_state["critic_report"] = None
                        st.session_state["workflow_result"] = None
                        st.rerun()
                    except Exception as exc:
                        st.session_state["last_error"] = f"Data recovery failed: {type(exc).__name__}: {exc}"
                        st.exception(exc)
                else:
                    st.error("`recover_sparse_proxy_data` is missing from `pipeline.py`. Update `pipeline.py` and redeploy.")

            rec_rep = st.session_state.get("data_recovery_report")
            if rec_rep is not None:
                st.info(getattr(rec_rep, "summary_note", str(rec_rep)))
                for act in getattr(rec_rep, "attempted_actions", []) or []:
                    st.write(f"- {act}")
        elif st.button(train_label, type="primary", key="btn_train_gnn_loop"):
            st.session_state["last_error"] = None
            if not callable(train_bayesian_gnn_only):
                st.error("`train_bayesian_gnn_only` is missing from `pipeline.py`.")
                st.stop()
            try:
                next_run = int(st.session_state["training_run_count"]) + 1
                prog = st.progress(6 / 10.0)
                status = st.status(
                    f"Training Bayesian Temporal GNN & learning edge weights (Run #{next_run}, {int(gnn_epochs_input)} epochs)...",
                    expanded=True,
                )
                live_c1, live_c2 = st.columns(2)
                live_rmse_spot = live_c1.empty()
                live_unc_spot = live_c2.empty()
                live_state = {"last_render": 0.0}
                t0 = _time.monotonic()

                def _on_train_prog(step_num: int, msg: str) -> None:
                    prog.progress(min(max(step_num / 10.0, 0.0), 1.0))
                    status.write(f"[{_time.monotonic() - t0:.1f}s] {msg}")
                    stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=step_num))

                def _on_epoch_step(ep: int, total_ep: int, hist_df) -> None:
                    frac = 6.5 / 10.0 + (ep / max(1, total_ep)) * (1.5 / 10.0)
                    prog.progress(min(max(frac, 0.0), 1.0))
                    now = _time.monotonic()
                    if (now - live_state["last_render"]) >= 0.25 or ep == total_ep:
                        live_state["last_render"] = now
                        if hist_df is not None and not hist_df.empty and "Epoch" in hist_df.columns:
                            idx_df = hist_df.set_index("Epoch")
                            live_rmse_spot.line_chart(idx_df[["Train RMSE", "Test RMSE"]])
                            live_unc_spot.line_chart(idx_df[["Epistemic Std", "Aleatoric Std"]])

                tr_report = train_bayesian_gnn_only(
                    avail_report=avail,
                    epochs=int(gnn_epochs_input),
                    mc_samples=40,
                    seed=42 + next_run,
                    run_count=next_run,
                    progress_cb=_on_train_prog,
                    epoch_cb=_on_epoch_step,
                )
                st.session_state["training_report"] = tr_report
                st.session_state["training_run_count"] = next_run
                st.session_state["critic_report"] = None
                prog.progress(0.8)
                status.update(
                    label=f"Training Run #{next_run} complete ({tr_report.epochs} epochs) — review learned weights & errors",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"Training failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

    rec_rep_done = st.session_state.get("data_recovery_report")
    if can_train and rec_rep_done is not None:
        st.success(getattr(rec_rep_done, "summary_note", str(rec_rep_done)))

    tr = st.session_state["training_report"]
    if isinstance(tr, GNNTrainingReport):
        st.divider()
        st.subheader(
            f"Step 8/10 — Training Run #{tr.run_count} Error, Calibration & Learned Weights ({tr.epochs} Epochs)"
        )
        m_cols = st.columns(6)
        m_cols[0].metric("Test RMSE", str(tr.metrics.get("test_rmse", "—")))
        m_cols[1].metric("Test MAE", str(tr.metrics.get("test_mae", "—")))
        mape_val = tr.metrics.get("test_mape_pct")
        m_cols[2].metric("Test MAPE (%)", f"{mape_val}%" if mape_val is not None else "—")
        m_cols[3].metric("Epistemic Std", str(tr.metrics.get("epistemic_std", "—")))
        m_cols[4].metric("Aleatoric Std", str(tr.metrics.get("aleatoric_std", "—")))
        cov_val = tr.metrics.get("coverage_95_pct")
        m_cols[5].metric("95% Coverage", f"{cov_val}%" if cov_val is not None else "—")

        if not tr.learned_edge_weights_df.empty:
            st.markdown(
                f"**Learned Directed Edge Weights** (Learned Self-Retention Blend: `{tr.metrics.get('learned_self_retention', 0.7)}` | "
                f"Variance Calibration Scale: `{tr.metrics.get('variance_calibration_scale', 1.0)}`)"
            )
            st.dataframe(tr.learned_edge_weights_df, use_container_width=True, hide_index=True)

        if not tr.epoch_history_df.empty:
            ep_c1, ep_c2 = st.columns(2)
            with ep_c1:
                st.markdown("**RMSE Across Epochs**")
                st.line_chart(tr.epoch_history_df.set_index("Epoch")[["Train RMSE", "Test RMSE"]])
            with ep_c2:
                st.markdown("**Epistemic vs. Aleatoric Std Across Epochs**")
                st.line_chart(
                    tr.epoch_history_df.set_index("Epoch")[["Epistemic Std", "Aleatoric Std"]]
                )

        st.markdown("### Agentic Data & Convergence Critic")
        critic_col1, critic_col2 = st.columns([1, 2])
        with critic_col1:
            run_critic_btn = st.button(
                "Diagnose Convergence & Sample Regime",
                key=f"btn_critic_diag_{tr.run_count}",
            )
            run_recover_btn = st.button(
                "Run Bounded Recovery Retry",
                key=f"btn_critic_recover_{tr.run_count}",
            )

        if run_critic_btn or run_recover_btn:
            st.session_state["last_error"] = None
            if callable(diagnose_data_and_convergence):
                try:
                    with st.spinner("Running agentic convergence & sample-regime check..."):
                        diag_rep = diagnose_data_and_convergence(
                            tr, run_bounded_recovery=bool(run_recover_btn)
                        )
                    st.session_state["critic_report"] = diag_rep
                    if diag_rep.improved_training is not None:
                        st.session_state["training_report"] = diag_rep.improved_training
                        st.session_state["training_run_count"] = diag_rep.improved_training.run_count
                        st.rerun()
                except Exception as exc:
                    st.session_state["last_error"] = f"Critic diagnostic failed: {type(exc).__name__}: {exc}"
                    st.exception(exc)
            else:
                st.error("`diagnose_data_and_convergence` is missing from `pipeline.py`.")

        critic_rep = st.session_state.get("critic_report")
        if critic_rep is not None:
            with critic_col2:
                st.info(critic_rep.diagnosis_summary)
                if critic_rep.regime_flags:
                    st.write("**Detected Regimes:** " + ", ".join(f"`{f}`" for f in critic_rep.regime_flags))
                for act in critic_rep.recommended_actions:
                    st.write(f"- {act}")
                if critic_rep.comparison_note:
                    st.caption(critic_rep.comparison_note)

        if st.button(
            f"Confirm Training Run #{tr.run_count} & Run Interpretation (Steps 9–10: SHAP, Graph Explainer & Summary)",
            type="primary",
            key="btn_confirm_training_interpret",
        ):
            st.session_state["last_error"] = None
            if not callable(run_interpretation_from_training):
                st.error("`run_interpretation_from_training` is missing from `pipeline.py`.")
                st.stop()
            try:
                prog = st.progress(0.85)
                status = st.status("Running XAI attribution & plain-language interpretation...", expanded=True)

                def _on_interp_prog(step_num: int, msg: str) -> None:
                    prog.progress(min(max(step_num / 10.0, 0.0), 1.0))
                    status.write(msg)
                    stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=step_num))

                final_res = run_interpretation_from_training(
                    training_report=tr,
                    confirmed=True,
                    progress_cb=_on_interp_prog,
                )
                st.session_state["workflow_result"] = final_res
                prog.progress(1.0)
                status.update(label="Interpretation complete", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                st.session_state["last_error"] = f"Interpretation failed: {type(exc).__name__}: {exc}"
                st.exception(exc)

# ---------------------------------------------------------------------------
# Steps 9–10/10: Confirmed Interpretation (Paragraph Summary + Clickable Detail Tabs)
# ---------------------------------------------------------------------------
res = st.session_state["workflow_result"]
if isinstance(res, WorkflowResult):
    stepper.graphviz_chart(build_pipeline_stepper_dot(active_step=10))
    st.divider()

    col_back_tr, _ = st.columns([1, 1])
    with col_back_tr:
        if st.button("Re-Open Training Loop (Change Epochs / Re-Train)", key="btn_back_to_training_loop"):
            st.session_state["workflow_result"] = None
            st.rerun()

    st.subheader("Step 10/10 — Overall Summary")
    st.caption(
        f"Summary source: {'LLM Plain-Language Translation' if getattr(res, 'summary_llm_used', False) else 'Local Structured Summary (Fallback)'}"
    )
    st.markdown(res.summary)

    if res.metrics:
        m_cols = st.columns(6)
        m_cols[0].metric("Test RMSE", str(res.metrics.get("test_rmse", "—")))
        m_cols[1].metric("Test MAE", str(res.metrics.get("test_mae", "—")))
        mape_val = res.metrics.get("test_mape_pct")
        m_cols[2].metric("Test MAPE (%)", f"{mape_val}%" if mape_val is not None else "—")
        m_cols[3].metric("Epistemic Std", str(res.metrics.get("epistemic_std", "—")))
        m_cols[4].metric("Aleatoric Std", str(res.metrics.get("aleatoric_std", "—")))
        cov_val = res.metrics.get("coverage_95_pct")
        m_cols[5].metric("95% Coverage", f"{cov_val}%" if cov_val is not None else "—")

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
                "Simultaneous view of training/test error (RMSE) and calibrated Bayesian uncertainty "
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

        if not res.learned_edge_weights_df.empty:
            st.markdown("### Learned Graph Edge Weights & Message-Passing Blend")
            st.dataframe(res.learned_edge_weights_df, use_container_width=True, hide_index=True)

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
