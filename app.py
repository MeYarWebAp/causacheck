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
    st
