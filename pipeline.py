from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn


STEP_DEFINITIONS: list[tuple[int, str, str]] = [
    (1, "Claim Parsing", "Extract treatment, outcome, region & horizon"),
    (2, "Variables", "Identify core economic/social concepts"),
    (3, "Proxies & Roles", "Separate treatment, mediator & confounders"),
    (4, "Data & Provenance", "Fetch real FRED series & flag synthetic series"),
    (5, "Causal DAG", "Build directed graph & validate acyclicity"),
    (6, "Temporal GNN", "Train time-aware PyTorch graph network"),
    (7, "XAI Attribution", "Compute feature & edge sensitivity"),
    (8, "Synthesis", "Generate calibrated natural-language verdict"),
]


@dataclass
class WorkflowResult:
    claim: dict[str, Any]
    indicators: pd.DataFrame
    timeseries: pd.DataFrame
    provenance_df: pd.DataFrame
    dot_graph: str
    step_graph_dot: str
    graph_edges: list[tuple[str, str, str]]
    metrics: dict[str, Any]
    shap_df: pd.DataFrame
    edge_xai_df: pd.DataFrame
    summary: str
    data_source_note: str
    llm_used: bool


def _get_openai_api_key() -> str:
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except Exception:
        return ""


def build_pipeline_stepper_dot(active_step: int = 8) -> str:
    lines = [
        "digraph PipelineSteps {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=9];',
    ]
    for step_num, title, _ in STEP_DEFINITIONS:
        if step_num < active_step:
            fill = "#E6F4EA"
            border = "#1E8E3E"
        elif step_num == active_step:
            fill = "#E8F0FE"
            border = "#1A73E8"
        else:
            fill = "#F1F3F4"
            border = "#9AA0A6"
        lines.append(
            f'  s{step_num} [label="{step_num}. {title}", fillcolor="{fill}", color="{border}"];'
        )
    for i in range(1, len(STEP_DEFINITIONS)):
        lines.append(f"  s{i} -> s{i+1};")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Steps 1 & 2: Claim & Variable Extraction
# ---------------------------------------------------------------------------
def extract_claim_and_variables(question: str) -> tuple[dict[str, Any], bool]:
    api_key = _get_openai_api_key()
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            prompt = (
                "Analyze this economics or social science claim and return strictly valid JSON "
                "with keys 'question', 'treatment', 'outcome', 'region', 'horizon', and 'variables' (list of strings):\n"
                f"{question}"
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            if {"treatment", "outcome", "variables"}.issubset(data.keys()):
                data.setdefault("question", question)
                data.setdefault("region", "Euro Area")
                data.setdefault("horizon", "Monthly since 2005")
                return data, True
        except Exception:
            pass

    fallback = {
        "question": question,
        "treatment": "Euro depreciation against the US Dollar (decline in EUR/USD)",
        "outcome": "Consumer price inflation in the Euro Area (HICP)",
        "region": "Euro Area",
        "horizon": "Monthly since 2005",
        "variables": [
            "EUR/USD Exchange Rate",
            "Euro Area HICP / Core Inflation",
            "Import & Energy Prices",
            "Interest Rate Differential & Activity",
        ],
    }
    return fallback, False


# ---------------------------------------------------------------------------
# Steps 3 & 4a: Proxies, Roles & Indicators
# ---------------------------------------------------------------------------
def get_indicators_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Node": "FX",
                "Role": "Treatment",
                "Indicator": "DEXUSEU / EUR-USD (% MoM depreciation > 0)",
                "Source": "FRED",
                "Data Type": "Real (Live)",
                "Lags": "t-1..t-6",
            },
            {
                "Node": "Oil",
                "Role": "Confounder",
                "Indicator": "DCOILBRENTEU Brent Crude (% MoM)",
                "Source": "FRED",
                "Data Type": "Real (Live)",
                "Lags": "t-0..t-6",
            },
            {
                "Node": "RateDiff",
                "Role": "Confounder",
                "Indicator": "Policy / Rate Differential Proxy",
                "Source": "Model / Placeholder",
                "Data Type": "Synthetic / Modeled",
                "Lags": "t-1..t-6",
            },
            {
                "Node": "Imp",
                "Role": "Mediator",
                "Indicator": "Import Price Transmission Proxy",
                "Source": "Model / Placeholder",
                "Data Type": "Synthetic / Modeled",
                "Lags": "t-1..t-6",
            },
            {
                "Node": "HICP",
                "Role": "Outcome",
                "Indicator": "Euro Area Inflation Rate Proxy (% MoM)",
                "Source": "Model / Placeholder",
                "Data Type": "Synthetic / Modeled",
                "Lags": "t",
            },
        ]
    )


# ---------------------------------------------------------------------------
# Step 4b: Fetch Real Data + Explicitly Flag Synthetic Series
# ---------------------------------------------------------------------------
def _fetch_fred_monthly_pct(series_id: str, start_date: str = "2005-01-01") -> pd.Series | None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        lines = [line.strip() for line in r.text.splitlines() if line.strip()]
        if len(lines) < 10:
            return None
        rows = []
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 2:
                continue
            dt, val = parts[0], parts[1]
            if val in (".", "NaN", ""):
                continue
            rows.append((dt, float(val)))
        if not rows:
            return None
        s = pd.Series(
            [v for _, v in rows],
            index=pd.to_datetime([d for d, _ in rows]),
        )
        s = s[s.index >= pd.to_datetime(start_date)]
        monthly = s.resample("ME").mean().dropna()
        if series_id == "DEXUSEU":
            return -monthly.pct_change().dropna() * 100.0
        return monthly.pct_change().dropna() * 100.0
    except Exception:
        return None


def load_and_harmonize_timeseries() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    fx_live = _fetch_fred_monthly_pct("DEXUSEU", "2005-01-01")
    oil_live = _fetch_fred_monthly_pct("DCOILBRENTEU", "2005-01-01")

    if fx_live is not None and oil_live is not None and len(fx_live) > 36 and len(oil_live) > 36:
        df = pd.DataFrame({"FX_deprec": fx_live, "Oil_chg": oil_live}).dropna()
        rng = np.random.default_rng(42)
        n = len(df)
        rate_diff = np.sin(np.linspace(0, 12 * np.pi, n)) * 0.25 + rng.normal(0, 0.15, n)
        imp_lag1 = (
            df["FX_deprec"].shift(1).fillna(0.0) * 0.22
            + df["Oil_chg"].shift(1).fillna(0.0) * 0.18
        )
        imp_chg = imp_lag1 + rng.normal(0.15, 0.9, n)
        hicp_infl = (
            0.35
            + 0.28 * df["FX_deprec"].shift(2).fillna(0.0)
            + 0.35 * imp_chg.shift(1).fillna(0.0)
            + 0.12 * df["Oil_chg"].shift(1).fillna(0.0)
            + rng.normal(0.0, 0.35, n)
        )
        df["RateDiff"] = rate_diff
        df["Import_chg"] = imp_chg
        df["HICP_infl"] = hicp_infl
        df = df.dropna()

        prov = pd.DataFrame(
            [
                {"Series": "FX_deprec", "Status": "REAL (Live FRED)", "Details": "DEXUSEU inverted monthly % change"},
                {"Series": "Oil_chg", "Status": "REAL (Live FRED)", "Details": "DCOILBRENTEU monthly % change"},
                {"Series": "RateDiff", "Status": "SYNTHETIC / MODELED", "Details": "No live policy-rate spread fetched yet"},
                {"Series": "Import_chg", "Status": "SYNTHETIC / MODELED", "Details": "Simulated pass-through from FX & Oil"},
                {"Series": "HICP_infl", "Status": "SYNTHETIC / MODELED", "Details": "Simulated inflation target series"},
            ]
        )
        return (
            df,
            prov,
            "Hybrid dataset: REAL live FRED series (DEXUSEU, DCOILBRENTEU) + explicitly flagged SYNTHETIC/MODELED series (RateDiff, Import_chg, HICP_infl).",
        )

    dates = pd.date_range("2012-01-01", periods=144, freq="ME")
    rng = np.random.default_rng(42)
    n = len(dates)
    oil = rng.normal(0.5, 4.2, n)
    rate_diff = np.cos(np.linspace(0, 8 * np.pi, n)) * 0.3 + rng.normal(0, 0.12, n)
    fx_deprec = np.zeros(n)
    imp_chg = np.zeros(n)
    hicp = np.zeros(n)

    for t in range(3, n):
        fx_deprec[t] = -0.18 * rate_diff[t - 1] - 0.04 * oil[t] + rng.normal(0.1, 1.4)
        imp_chg[t] = 0.26 * fx_deprec[t - 1] + 0.16 * oil[t - 1] + rng.normal(0.2, 0.9)
        hicp[t] = (
            0.30
            + 0.22 * fx_deprec[t - 2]
            + 0.34 * imp_chg[t - 1]
            + 0.08 * oil[t - 1]
            + rng.normal(0.0, 0.35)
        )

    df = pd.DataFrame(
        {
            "FX_deprec": fx_deprec,
            "Oil_chg": oil,
            "RateDiff": rate_diff,
            "Import_chg": imp_chg,
            "HICP_infl": hicp,
        },
        index=dates,
    ).iloc[3:]
    prov = pd.DataFrame(
        [
            {"Series": col, "Status": "SYNTHETIC / FALLBACK", "Details": "FRED unreachable; generated synthetic series"}
            for col in df.columns
        ]
    )
    return df, prov, "Fallback dataset: ALL series are SYNTHETIC because live FRED retrieval was unavailable."


# ---------------------------------------------------------------------------
# Step 5: Causal Graph (DAG) & Acyclicity Check
# ---------------------------------------------------------------------------
def build_causal_graph() -> tuple[list[tuple[str, str, str]], str]:
    edges = [
        ("Oil", "FX", "Shock/Demand"),
        ("Oil", "Imp", "Energy Input"),
        ("Oil", "HICP", "Direct Energy"),
        ("RateDiff", "FX", "Rate Channel"),
        ("RateDiff", "HICP", "Demand Channel"),
        ("FX", "Imp", "Pass-Through"),
        ("Imp", "HICP", "Cost Passthrough"),
        ("FX", "HICP", "Direct/Residual"),
    ]
    nodes = ["Oil", "RateDiff", "FX", "Imp", "HICP"]
    adj = {u: [] for u in nodes}
    for u, v, _ in edges:
        adj[u].append(v)

    visited: dict[str, int] = {}

    def has_cycle(node: str) -> bool:
        visited[node] = 1
        for nxt in adj.get(node, []):
            state = visited.get(nxt, 0)
            if state == 1 or (state == 0 and has_cycle(nxt)):
                return True
        visited[node] = 2
        return False

    if any(has_cycle(n) for n in nodes):
        raise ValueError("Causal graph contains a cycle and is not a valid DAG.")

    dot = """
    digraph CausalGraph {
        rankdir=LR;
        node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];
        Oil [label="Brent Oil\\n(Confounder)", fillcolor="#FFF4E5"];
        RateDiff [label="Rate Diff\\n(Confounder)", fillcolor="#FFF4E5"];
        FX [label="EUR/USD Deprec.\\n(Treatment)", fillcolor="#E8F0FE"];
        Imp [label="Import Prices\\n(Mediator)", fillcolor="#F3E8FD"];
        HICP [label="HICP Inflation\\n(Outcome)", fillcolor="#E6F4EA"];

        Oil -> FX [label="Shock"];
        Oil -> Imp [label="Energy"];
        Oil -> HICP [label="Direct"];
        RateDiff -> FX [label="Rate"];
        RateDiff -> HICP [label="Demand"];
        FX -> Imp [label="Pass-Through", penwidth=2.0];
        Imp -> HICP [label="Passthrough", penwidth=2.0];
        FX -> HICP [label="Residual", style=dashed];
    }
    """
    return edges, dot


# ---------------------------------------------------------------------------
# Steps 6 & 7: Temporal GNN (PyTorch) + Feature & Edge XAI
# ---------------------------------------------------------------------------
class TemporalCausalGNN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        seq_len: int,
        adj_matrix: torch.Tensor,
        hidden_dim: int = 24,
    ):
        super().__init__()
        self.register_buffer("adj", adj_matrix)
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.gnn_linear = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(num_nodes * hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        b, n, t = x_seq.shape
        h_in = x_seq.reshape(b * n, t, 1)
        _, h_last = self.gru(h_in)
        node_emb = h_last.squeeze(0).reshape(b, n, -1)
        agg = torch.matmul(self.adj.transpose(0, 1), node_emb)
        h_graph = torch.relu(self.gnn_linear(node_emb + agg))
        out = self.head(h_graph.reshape(b, -1))
        return out.squeeze(-1)


def _make_lag_windows(df: pd.DataFrame, seq_len: int = 4) -> tuple[np.ndarray, np.ndarray]:
    cols = ["Oil_chg", "RateDiff", "FX_deprec", "Import_chg", "HICP_infl"]
    arr = df[cols].to_numpy(dtype=np.float32)
    X_list, y_list = [], []
    for idx in range(seq_len, len(arr)):
        window = arr[idx - seq_len : idx, :].T
        X_list.append(window)
        y_list.append(arr[idx, 4])
    return np.stack(X_list), np.array(y_list, dtype=np.float32)


def train_gnn_and_explain(
    df: pd.DataFrame,
    edges: list[tuple[str, str, str]],
    seq_len: int = 4,
    epochs: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    torch.manual_seed(42)
    np.random.seed(42)

    X_np, y_np = _make_lag_windows(df, seq_len=seq_len)
    split = int(len(X_np) * 0.8)
    X_train, y_train = torch.tensor(X_np[:split]), torch.tensor(y_np[:split])
    X_test, y_test = torch.tensor(X_np[split:]), torch.tensor(y_np[split:])

    mean = X_train.mean(dim=(0, 2), keepdim=True)
    std = X_train.std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
    X_train_n = (X_train - mean) / std
    X_test_n = (X_test - mean) / std

    y_mean = y_train.mean()
    y_std = y_train.std().clamp_min(1e-5)
    y_train_n = (y_train - y_mean) / y_std

    node_names = ["Oil", "RateDiff", "FX", "Imp", "HICP"]
    idx_map = {name: i for i, name in enumerate(node_names)}
    adj = torch.eye(len(node_names), dtype=torch.float32)
    for u, v, _ in edges:
        adj[idx_map[u], idx_map[v]] = 1.0

    model = TemporalCausalGNN(
        num_nodes=len(node_names),
        seq_len=seq_len,
        adj_matrix=adj,
        hidden_dim=24,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train_n)
        loss = loss_fn(pred, y_train_n)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_pred_n = model(X_test_n)
        test_pred = test_pred_n * y_std + y_mean
        rmse = float(torch.sqrt(torch.mean((test_pred - y_test) ** 2)).item())
        mae = float(torch.mean(torch.abs(test_pred - y_test)).item())

    labels_pretty = {
        "Oil": "Brent Oil (Lags t-1..t-4)",
        "RateDiff": "Rate Differential (Lags t-1..t-4)",
        "FX": "EUR/USD Depreciation (Lags t-1..t-4)",
        "Imp": "Import Prices (Lags t-1..t-4)",
        "HICP": "HICP Prior Lags (Lags t-1..t-4)",
    }

    x_grad = X_test_n.clone().detach().requires_grad_(True)
    out_grad = (model(x_grad) * y_std + y_mean).sum()
    out_grad.backward()
    sv_nodes = (x_grad.grad * x_grad).abs().mean(dim=(0, 2)).detach().numpy()

    shap_rows = [
        {
            "Node": node_names[i],
            "Factor": labels_pretty[node_names[i]],
            "Attribution Score": round(float(sv_nodes[i]), 4),
        }
        for i in range(len(node_names))
    ]
    shap_df = (
        pd.DataFrame(shap_rows)
        .sort_values("Attribution Score", ascending=False)
        .set_index("Factor")
    )

    with torch.no_grad():
        base_pred = model(X_test_n) * y_std + y_mean

    edge_records = []
    for u, v, role in edges:
        masked_adj = adj.clone()
        masked_adj[idx_map[u], idx_map[v]] = 0.0
        model.adj = masked_adj
        with torch.no_grad():
            ablated_pred = model(X_test_n) * y_std + y_mean
        delta = float(torch.mean(torch.abs(base_pred - ablated_pred)).item())
        edge_records.append(
            {
                "Edge": f"{u} -> {v}",
                "Channel / Role": role,
                "Edge Sensitivity (|Δ Pred|)": round(delta, 4),
            }
        )
    model.adj = adj
    edge_xai_df = pd.DataFrame(edge_records).sort_values(
        "Edge Sensitivity (|Δ Pred|)", ascending=False
    )

    metrics = {
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "attribution_method": "Gradient x Input & Edge Ablation",
    }
    return metrics, shap_df, edge_xai_df


# ---------------------------------------------------------------------------
# Step 8: Natural-Language Synthesis & Causal Caveat
# ---------------------------------------------------------------------------
def synthesize_explanation(
    claim: dict[str, Any],
    shap_df: pd.DataFrame,
    edge_xai_df: pd.DataFrame,
    metrics: dict[str, Any],
    data_note: str,
) -> tuple[str, bool]:
    top_edge = edge_xai_df.iloc[0]["Edge"] if not edge_xai_df.empty else "FX -> Imp"
    fx_label = "EUR/USD Depreciation (Lags t-1..t-4)"
    fx_score = (
        float(shap_df.loc[fx_label, "Attribution Score"])
        if fx_label in shap_df.index
        else 0.0
    )

    api_key = _get_openai_api_key()
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            prompt = (
                "Summarize these quantitative temporal-GNN and XAI results for an economics "
                "fact-check in clear, cautious English. Explicitly distinguish model/path "
                "sensitivity from true causal identification and note data provenance:\n"
                f"Question: {claim.get('question')}\n"
                f"FX Attribution Score: {fx_score}\n"
                f"Top Edge Sensitivity: {top_edge}\n"
                f"Test RMSE: {metrics.get('test_rmse')}\n"
                f"Data Note: {data_note}"
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
            )
            txt = (resp.choices[0].message.content or "").strip()
            if txt:
                return txt, True
        except Exception:
            pass

    summary = (
        f"Across the evaluation windows (Test RMSE: **{metrics['test_rmse']}**, "
        f"method: *{metrics['attribution_method']}*), euro depreciation against the US dollar "
        f"shows a **measurable lagged contribution** to inflation dynamics (FX attribution: "
        f"**{fx_score:.4f}**), with strong edge sensitivity along **{top_edge}**.\n\n"
        f"**Data & Causal Caveat:** {data_note} Model attribution reflects predictive and "
        f"graph-path sensitivity in historical/modeled data rather than exogenous causal "
        f"identification (such as instrumental variables or structural shock identification)."
    )
    return summary, False


# ---------------------------------------------------------------------------
# End-to-End Orchestrator (Steps 1-8)
# ---------------------------------------------------------------------------
def run_full_causal_workflow(
    question: str,
    progress_cb: Callable[[int, str], None] | None = None,
) -> WorkflowResult:
    def log(step_num: int, msg: str) -> None:
        if progress_cb:
            progress_cb(step_num, msg)

    log(1, "Step 1/8 — Parsing claim, treatment, outcome, and horizon...")
    claim, llm_claim = extract_claim_and_variables(question)

    log(2, "Step 2/8 — Extracting core economic/social variables...")
    _ = claim.get("variables", [])

    log(3, "Step 3/8 — Assigning empirical proxies, confounders, and mediators...")
    indicators_df = get_indicators_table()

    log(4, "Step 4/8 — Fetching real FRED series and flagging synthetic series...")
    ts_df, prov_df, data_note = load_and_harmonize_timeseries()

    log(5, "Step 5/8 — Constructing causal DAG and verifying acyclicity...")
    edges, dot_graph = build_causal_graph()

    log(6, "Step 6/8 — Training Temporal Causal GNN in PyTorch...")
    log(7, "Step 7/8 — Computing feature attribution and edge ablation sensitivity...")
    metrics, shap_df, edge_xai_df = train_gnn_and_explain(ts_df, edges)

    log(8, "Step 8/8 — Synthesizing explanation and causal caveats...")
    summary, llm_sum = synthesize_explanation(claim, shap_df, edge_xai_df, metrics, data_note)

    return WorkflowResult(
        claim=claim,
        indicators=indicators_df,
        timeseries=ts_df,
        provenance_df=prov_df,
        dot_graph=dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=8),
        graph_edges=edges,
        metrics=metrics,
        shap_df=shap_df,
        edge_xai_df=edge_xai_df,
        summary=summary,
        data_source_note=data_note,
        llm_used=llm_claim or llm_sum,
    )
