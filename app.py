import pandas as pd
import streamlit as st

from pipeline import (
    get_indicators_table,
    load_and_harmonize_timeseries,
    run_full_causal_workflow,
)

st.set_page_config(
    page_title="causacheck — Causal Fact-Checker",
    page_icon="📉",
    layout="wide",
)


@st.cache_data(ttl=3600)
def cached_data_bundle() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    ind = get_indicators_table()
    ts, note = load_and_harmonize_timeseries()
    return ind, ts, note


st.title("causacheck — Quantitativer Kausal-Fact-Checker")
st.caption(
    "Schritte 1–8: Claim & Variablen → Proxies/Indikatoren & Daten → DAG → Temporal GNN + SHAP/Graph-XAI → Fazit"
)

default_q = (
    "Führt eine Abwertung des Euro gegenüber dem US-Dollar "
    "zu höherer Inflation im Euroraum?"
)
question = st.text_area("Behauptung / Fragestellung:", value=default_q, height=75)
run_clicked = st.button("Vollständigen Workflow ausführen", type="primary")

if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None

if run_clicked and question.strip():
    with st.status("Führe kausalen Prüf-Workflow (Schritte 1–8) aus...", expanded=True) as status:
        res = run_full_causal_workflow(
            question.strip(),
            progress_cb=lambda msg: st.write(msg),
        )
        status.update(
            label="Workflow erfolgreich abgeschlossen!",
            state="complete",
            expanded=False,
        )
    st.session_state.workflow_result = res

res = st.session_state.workflow_result

if res is not None:
    st.info(f"**Datengrundlage:** {res.data_source_note}")

    tab1, tab2, tab3 = st.tabs(
        [
            "📌 Ergebnis & Einordnung (Schritt 8)",
            "🕸️ Kausaler Graph & XAI (Schritte 5–7)",
            "📊 Variablen, Indikatoren & Daten (Schritte 1–4)",
        ]
    )

    with tab1:
        st.subheader("Sprachliche Auswertung & Kausal-Einordnung")
        st.markdown(res.summary)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test-RMSE (HICP)", res.metrics["test_rmse"])
        c2.metric("Test-MAE (HICP)", res.metrics["test_mae"])
        c3.metric(
            "Train / Test Fenster",
            f"{res.metrics['train_samples']} / {res.metrics['test_samples']}",
        )
        c4.metric(
            "XAI-Verfahren",
            res.metrics["attribution_method"].split(" ")[0],
        )

    with tab2:
        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            st.subheader("Kausaler Graph / DAG (Schritt 5)")
            st.graphviz_chart(res.dot_graph)
        with col_right:
            st.subheader("Feature-Attribution (Schritt 7)")
            st.bar_chart(res.shap_df["Einflussstärke"])

        st.subheader("Kanten-Sensitivität / Graph-XAI durch Kanten-Ablation (Schritt 7)")
        st.dataframe(res.edge_xai_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Extrahierter Claim & Variablen (Schritte 1–2)")
        st.json(res.claim)

        ind_cached, ts_cached, _ = cached_data_bundle()
        st.subheader("Proxies & Indikatoren-Zuordnung (Schritte 3–4a)")
        st.dataframe(ind_cached, use_container_width=True, hide_index=True)

        st.subheader("Harmonisierte Zeitreihen (Schritt 4b – letzte 12 Monate)")
        st.dataframe(ts_cached.tail(12), use_container_width=True)
        st.line_chart(ts_cached[["FX_deprec", "Import_chg", "HICP_infl"]].tail(36))
else:
    st.write(
        "Klicke auf **„Vollständigen Workflow ausführen“**, um alle Schritte 1 bis 8 zu starten."
    )
