import streamlit as st

from pipeline import (
    STEP_DEFINITIONS,
    build_pipeline_stepper_dot,
    run_full_causal_workflow,
)

st.set_page_config(
    page_title="causacheck — Quantitative Causal Fact-Checker",
    page_icon="📉",
    layout="wide",
)

st.title("causacheck — Quantitative Causal Fact-Checker")
st.caption(
    "8-Step Pipeline: Claim & Variables -> Proxies & Provenance -> Causal DAG -> Temporal GNN & XAI -> Synthesis"
)

question = st.text_area(
    "Claim / Research Question:",
    value="",
    placeholder="Enter any causal claim or research question...",
    height=75,
)
run_clicked = st.button("Run Full 8-Step Workflow", type="primary")

if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None

stepper_placeholder = st.empty()
stepper_placeholder.graphviz_chart(build_pipeline_stepper_dot(active_step=1))

if run_clicked and question.strip():
    progress_bar = st.progress(0, text="Initializing workflow...")
    step_cards = st.container()
    with step_cards:
        cols = st.columns(4)
        card_slots = [cols[i % 4].empty() for i in range(len(STEP_DEFINITIONS))]
        for idx, (s_num, s_title, _) in enumerate(STEP_DEFINITIONS):
            card_slots[idx].info(f"**{s_num}. {s_title}**\nQueued")

    def on_step(step_num: int, message: str) -> None:
        progress_bar.progress(
            int((step_num / len(STEP_DEFINITIONS)) * 100),
            text=message,
        )
        stepper_placeholder.graphviz_chart(
            build_pipeline_stepper_dot(active_step=step_num)
        )
        for idx, (s_num, s_title, _) in enumerate(STEP_DEFINITIONS):
            if s_num < step_num:
                card_slots[idx].success(f"**{s_num}. {s_title}**\nDone")
            elif s_num == step_num:
                card_slots[idx].warning(f"**{s_num}. {s_title}**\nRunning...")
            else:
                card_slots[idx].info(f"**{s_num}. {s_title}**\nQueued")

    with st.status(
        "Executing causal verification pipeline (Steps 1-8)...", expanded=True
    ) as status:
        res = run_full_causal_workflow(question.strip(), progress_cb=on_step)
        for idx, (s_num, s_title, _) in enumerate(STEP_DEFINITIONS):
            card_slots[idx].success(f"**{s_num}. {s_title}**\nCompleted")
        progress_bar.progress(100, text="All 8 workflow steps completed.")
        status.update(label="Workflow completed!", state="complete", expanded=False)

    st.session_state.workflow_result = res
elif run_clicked and not question.strip():
    st.warning("Please enter a causal claim or research question before running the workflow.")

res = st.session_state.workflow_result

if res is not None:
    stepper_placeholder.graphviz_chart(res.step_graph_dot)
    st.info(f"**Data Provenance:** {res.data_source_note}")

    tab1, tab2, tab3 = st.tabs(
        [
            "Verdict & Caveats (Step 8)",
            "Causal DAG & XAI (Steps 5-7)",
            "Data & Provenance (Steps 1-4)",
        ]
    )

    with tab1:
        st.subheader("Natural-Language Verdict & Causal Scope")
        st.markdown(res.summary)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test RMSE (Outcome)", res.metrics["test_rmse"])
        c2.metric("Test MAE (Outcome)", res.metrics["test_mae"])
        c3.metric(
            "Train / Test Windows",
            f"{res.metrics['train_samples']} / {res.metrics['test_samples']}",
        )
        c4.metric("LLM Active", "Yes" if res.llm_used else "Fallback")

    with tab2:
        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            st.subheader("Causal Graph / DAG (Step 5)")
            st.graphviz_chart(res.dot_graph)
        with col_right:
            st.subheader("Feature Attribution (Step 7)")
            st.bar_chart(res.shap_df["Attribution Score"])

        st.subheader("Edge Ablation Sensitivity (Step 7)")
        st.dataframe(res.edge_xai_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Parsed Claim & Variables (Steps 1-2)")
        st.json(res.claim)

        st.subheader("Real vs. Synthetic Series Provenance (Step 4)")
        st.dataframe(res.provenance_df, use_container_width=True, hide_index=True)

        st.subheader("Proxies & Indicators (Steps 3-4)")
        st.dataframe(res.indicators, use_container_width=True, hide_index=True)

        st.subheader("Harmonized Time Series — Last 12 Months (Step 4)")
        st.dataframe(res.timeseries.tail(12), use_container_width=True)
        st.line_chart(res.timeseries.tail(36))
else:
    st.write("Enter a question above and click **Run Full 8-Step Workflow** to execute Steps 1 through 8.")
