from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn


STEP_DEFINITIONS: list[tuple[int, str, str]] = [
    (1, "Claim Parsing", "Extract treatment, outcome, region & horizon"),
    (2, "Variables", "Identify treatment, confounders, mediators & outcome"),
    (3, "Proxies & Roles", "Map concepts to empirical series or proxies"),
    (4, "Data & Provenance", "Fetch real FRED series & flag synthetic series"),
    (5, "Causal DAG", "Build question-specific DAG & validate acyclicity"),
    (6, "Temporal GNN", "Train time-aware PyTorch GNN on N nodes"),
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
    node_names: list[str]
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
            fill, border = "#E6F4EA", "#1E8E3E"
        elif step_num == active_step:
            fill, border = "#E8F0FE", "#1A73E8"
        else:
            fill, border = "#F1F3F4", "#9AA0A6"
        lines.append(
            f'  s{step_num} [label="{step_num}. {title}", fillcolor="{fill}", color="{border}"];'
        )
    for i in range(1, len(STEP_DEFINITIONS)):
        lines.append(f"  s{i} -> s{i+1};")
    lines.append("}")
    return "\n".join(lines)


def _slug_node(label: str, fallback: str, used: set[str]) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", label.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = fallback
    base = cleaned[:14]
    cand = base
    idx = 2
    while cand in used:
        cand = f"{base[:11]}_{idx}"
        idx += 1
    used.add(cand)
    return cand


# ---------------------------------------------------------------------------
# Steps 1 & 2: General Claim & Causal Role Extraction (LLM + Rule Fallback)
# ---------------------------------------------------------------------------
def extract_claim_and_variables(question: str) -> tuple[dict[str, Any], bool]:
    api_key = _get_openai_api_key()
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            prompt = (
                "You are an econometrician and causal inference assistant. "
                "Analyze ANY causal research question or claim and return strictly valid JSON with:\n"
                "- 'question': string\n"
                "- 'treatment': short label of the causal intervention/exposure\n"
                "- 'outcome': short label of the target outcome\n"
                "- 'confounders': list of 1 to 2 short labels (common causes of treatment and outcome)\n"
                "- 'mediators': list of 1 to 2 short labels (intermediate transmission mechanisms)\n"
                "- 'region': string (e.g. 'Euro Area', 'United States', 'Germany', 'Global')\n"
                "- 'horizon': string (e.g. 'Monthly since 2005')\n"
                "- 'fred_candidates': dict mapping short concept labels to likely FRED series IDs (e.g. 'DEXUSEU', 'CPIAUCSL', 'FEDFUNDS', 'DCOILBRENTEU', 'UNRATE')\n"
                f"Question:\n{question}"
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            if data.get("treatment") and data.get("outcome"):
                data.setdefault("question", question)
                data.setdefault("confounders", ["Macro Regime"])
                data.setdefault("mediators", ["Transmission Channel"])
                data.setdefault("region", "Global / Macro")
                data.setdefault("horizon", "Monthly since 2005")
                data.setdefault("fred_candidates", {})
                return data, True
        except Exception:
            pass

    q_low = question.lower()
    if any(k in q_low for k in ["minimum wage", "mindestlohn"]):
        treatment = "Minimum Wage Increase"
        outcome = "Employment Rate"
        confounders = ["GDP Growth"]
        mediators = ["Labor Cost"]
        fred_map = {treatment: "UNRATE", confounders[0]: "INDPRO", mediators[0]: "CES0500000003"}
    elif any(k in q_low for k in ["interest rate", "zins", "fed", "ecb", "ezb"]):
        treatment = "Interest Rate Hike"
        outcome = "Inflation / Prices"
        confounders = ["Oil Price"]
        mediators = ["Credit / Demand"]
        fred_map = {treatment: "FEDFUNDS", outcome: "CPIAUCSL", confounders[0]: "DCOILBRENTEU"}
    elif any(k in q_low for k in ["euro", "eur/usd", "exchange rate", "wechselkurs", "abwertung", "depreciation"]):
        treatment = "EUR/USD Depreciation"
        outcome = "Inflation (HICP/CPI)"
        confounders = ["Brent Oil"]
        mediators = ["Import Prices"]
        fred_map = {treatment: "DEXUSEU", outcome: "CPIAUCSL", confounders[0]: "DCOILBRENTEU"}
    else:
        parts = re.split(r"\b(?:cause|causes|affect|affects|impact|impacts|lead to|leads to|führt zu|bewirkt)\b", question, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            treatment = parts[0].strip(" ?.,")[:45] or "Proposed Cause"
            outcome = parts[1].strip(" ?.,")[:45] or "Observed Outcome"
        else:
            treatment = "Intervention / Exposure"
            outcome = "Target Outcome"
        confounders = ["Macro Cycle"]
        mediators = ["Direct Mechanism"]
        fred_map = {}

    fallback = {
        "question": question,
        "treatment": treatment,
        "outcome": outcome,
        "confounders": confounders,
        "mediators": mediators,
        "region": "Euro Area" if any(w in q_low for w in ["euro", "euroraum", "germany", "deutschland"]) else "United States / Global",
        "horizon": "Monthly since 2005",
        "fred_candidates": fred_map,
    }
    return fallback, False


# ---------------------------------------------------------------------------
# Steps 3 & 4: Dynamic Node Schema, FRED Retrieval & Provenance Tracking
# ---------------------------------------------------------------------------
def _fetch_fred_monthly_series(series_id: str, start_date: str = "2005-01-01") -> pd.Series | None:
    sid = re.sub(r"[^A-Za-z0-9_]", "", series_id.upper())
    if not sid:
        return None
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        lines = [line.strip() for line in r.text.splitlines() if line.strip()]
        if len(lines) < 12:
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
        s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows]))
        s = s[s.index >= pd.to_datetime(start_date)]
        monthly = s.resample("ME").mean().dropna()
        if len(monthly) < 24:
            return None
        # Growth rate for price/level series; level difference for rates
        if any(tag in sid for tag in ["RATE", "FEDFUNDS", "GS10", "TB3MS", "UNRATE"]):
            out = monthly.diff().dropna()
        else:
            out = monthly.pct_change().dropna() * 100.0
        if sid == "DEXUSEU":
            out = -out
        return out
    except Exception:
        return None


def build_nodes_and_data(claim: dict[str, Any]) -> tuple[
    list[dict[str, str]],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    str,
]:
    used_ids: set[str] = set()
    node_specs: list[dict[str, str]] = []

    confounders = [str(c) for c in claim.get("confounders", []) if str(c).strip()][:2] or ["Macro Cycle"]
    mediators = [str(m) for m in claim.get("mediators", []) if str(m).strip()][:2] or ["Transmission"]
    treatment_label = str(claim.get("treatment", "Treatment")).strip()
    outcome_label = str(claim.get("outcome", "Outcome")).strip()
    fred_map: dict[str, str] = claim.get("fred_candidates", {}) or {}

    for i, lbl in enumerate(confounders):
        node_specs.append({
            "id": _slug_node(lbl, f"Conf_{i+1}", used_ids),
            "label": lbl,
            "role": "Confounder",
            "series_id": str(fred_map.get(lbl, "")).strip(),
        })

    node_specs.append({
        "id": _slug_node(treatment_label, "Treatment", used_ids),
        "label": treatment_label,
        "role": "Treatment",
        "series_id": str(fred_map.get(treatment_label, "")).strip(),
    })

    for i, lbl in enumerate(mediators):
        node_specs.append({
            "id": _slug_node(lbl, f"Med_{i+1}", used_ids),
            "label": lbl,
            "role": "Mediator",
            "series_id": str(fred_map.get(lbl, "")).strip(),
        })

    # Outcome must be last so column/node index -1 is always the target outcome
    node_specs.append({
        "id": _slug_node(outcome_label, "Outcome", used_ids),
        "label": outcome_label,
        "role": "Outcome",
        "series_id": str(fred_map.get(outcome_label, "")).strip(),
    })

    real_series: dict[str, pd.Series] = {}
    provenance_rows: list[dict[str, str]] = []
    indicator_rows: list[dict[str, str]] = []

    for spec in node_specs:
        sid = spec["series_id"]
        fetched = _fetch_fred_monthly_series(sid) if sid else None
        if fetched is not None:
            real_series[spec["id"]] = fetched
            status = "REAL (Live FRED)"
            source = f"FRED ({sid.upper()})"
            details = f"Fetched {len(fetched)} monthly observations from FRED"
        else:
            status = "SYNTHETIC / MODELED"
            source = "Synthetic Generator"
            details = (
                f"FRED series '{sid}' unavailable/not mapped; generated synthetic series"
                if sid
                else "No FRED series mapped; generated synthetic series"
            )
        provenance_rows.append({
            "Node": spec["id"],
            "Concept": spec["label"],
            "Role": spec["role"],
            "Data Status": status,
            "Provenance": details,
        })
        indicator_rows.append({
            "Node": spec["id"],
            "Role": spec["role"],
            "Indicator": spec["label"],
            "Source": source,
            "Data Type": status,
            "Lags": "t-1..t-4",
        })

    # Harmonize time index across any real series, or create standard monthly index
    if real_series:
        base_df = pd.DataFrame(real_series).dropna(how="all").sort_index()
        if len(base_df) < 36:
            base_df = base_df.reindex(pd.date_range("2005-01-31", periods=180, freq="ME"))
    else:
        base_df = pd.DataFrame(index=pd.date_range("2005-01-31", periods=180, freq="ME"))

    rng = np.random.default_rng(42)
    n = len(base_df)
    cols_data: dict[str, np.ndarray] = {}

    for spec in node_specs:
        nid = spec["id"]
        if nid in real_series:
            s_aligned = real_series[nid].reindex(base_df.index)
            if s_aligned.notna().sum() >= 24:
                cols_data[nid] = s_aligned.interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
                continue
            # Mark as synthetic if too sparse after alignment
            for row in provenance_rows:
                if row["Node"] == nid:
                    row["Data Status"] = "SYNTHETIC / MODELED"
                    row["Provenance"] = "Insufficient overlapping live observations; modeled synthetically"
            for row in indicator_rows:
                if row["Node"] == nid:
                    row["Data Type"] = "SYNTHETIC / MODELED"

        # Generate structured synthetic series consistent with DAG roles
        if spec["role"] == "Confounder":
            cols_data[nid] = rng.normal(0.0, 1.0, n)
        elif spec["role"] == "Treatment":
            conf_vals = [v for k, v in cols_data.items() if any(c["id"] == k and c["role"] == "Confounder" for c in node_specs)]
            conf_mix = np.mean(conf_vals, axis=0) if conf_vals else np.zeros(n)
            cols_data[nid] = 0.35 * np.roll(conf_mix, 1) + rng.normal(0.0, 1.0, n)
        elif spec["role"] == "Mediator":
            src_vals = [v for k, v in cols_data.items() if any(c["id"] == k and c["role"] in ("Confounder", "Treatment") for c in node_specs)]
            src_mix = np.mean(src_vals, axis=0) if src_vals else np.zeros(n)
            cols_data[nid] = 0.40 * np.roll(src_mix, 1) + rng.normal(0.0, 0.8, n)
        else:  # Outcome
            upstream = [v for k, v in cols_data.items() if k != nid]
            up_mix = np.mean(upstream, axis=0) if upstream else np.zeros(n)
            cols_data[nid] = 0.25 + 0.45 * np.roll(up_mix, 1) + rng.normal(0.0, 0.5, n)

    ts_df = pd.DataFrame(cols_data, index=base_df.index).iloc[2:]
    prov_df = pd.DataFrame(provenance_rows)
    ind_df = pd.DataFrame(indicator_rows)

    real_count = sum(1 for r in provenance_rows if r["Data Status"].startswith("REAL"))
    syn_count = len(provenance_rows) - real_count
    note = (
        f"{real_count} of {len(provenance_rows)} series use REAL live FRED data; "
        f"{syn_count} series are explicitly SYNTHETIC / MODELED where live data was unavailable or unmapped."
    )
    return node_specs, ind_df, ts_df, prov_df, note


# ---------------------------------------------------------------------------
# Step 5: Dynamic DAG Construction + Acyclicity Verification
# ---------------------------------------------------------------------------
def build_causal_graph(node_specs: list[dict[str, str]]) -> tuple[list[tuple[str, str, str]], str]:
    confounders = [n["id"] for n in node_specs if n["role"] == "Confounder"]
    treatments = [n["id"] for n in node_specs if n["role"] == "Treatment"]
    mediators = [n["id"] for n in node_specs if n["role"] == "Mediator"]
    outcomes = [n["id"] for n in node_specs if n["role"] == "Outcome"]

    edges: list[tuple[str, str, str]] = []
    for c in confounders:
        for t in treatments:
            edges.append((c, t, "Confounder -> Treatment"))
        for m in mediators:
            edges.append((c, m, "Confounder -> Mediator"))
        for o in outcomes:
            edges.append((c, o, "Confounder -> Outcome"))

    for t in treatments:
        for m in mediators:
            edges.append((t, m, "Mediator Path"))
        for o in outcomes:
            edges.append((t, o, "Direct / Net Path"))

    for m in mediators:
        for o in outcomes:
            edges.append((m, o, "Mediator -> Outcome"))

    nodes = [n["id"] for n in node_specs]
    adj = {u: [] for u in nodes}
    for u, v, _ in edges:
        adj[u].append(v)

    state: dict[str, int] = {}

    def has_cycle(node: str) -> bool:
        state[node] = 1
        for nxt in adj.get(node, []):
            st = state.get(nxt, 0)
            if st == 1 or (st == 0 and has_cycle(nxt)):
                return True
        state[node] = 2
        return False

    if any(has_cycle(n) for n in nodes):
        raise ValueError("Generated causal graph contains a cycle and is not a valid DAG.")

    role_colors = {
        "Confounder": "#FFF4E5",
        "Treatment": "#E8F0FE",
        "Mediator": "#F3E8FD",
        "Outcome": "#E6F4EA",
    }
    dot_lines = [
        "digraph CausalGraph {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
    ]
    for n in node_specs:
        fill = role_colors.get(n["role"], "#F8F9FA")
        lbl = f'{n["label"]}\\n({n["role"]})'
        dot_lines.append(f'  {n["id"]} [label="{lbl}", fillcolor="{fill}"];')

    for u, v, role in edges:
        style = ' [label="' + role + '"]'
        if "Mediator" in role:
            style = f' [label="{role}", penwidth=2.0]'
        elif "Direct" in role:
            style = f' [label="{role}", style=dashed]'
        dot_lines.append(f"  {u} -> {v}{style};")
    dot_lines.append("}")
    return edges, "\n".join(dot_lines)


# ---------------------------------------------------------------------------
# Steps 6 & 7: General Temporal GNN (N Nodes) + Feature & Edge XAI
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


def _make_lag_windows(df: pd.DataFrame, cols: list[str], seq_len: int = 4) -> tuple[np.ndarray, np.ndarray]:
    arr = df[cols].to_numpy(dtype=np.float32)
    target_idx = len(cols) - 1
    X_list, y_list = [], []
    for idx in range(seq_len, len(arr)):
        window = arr[idx - seq_len : idx, :].T
        X_list.append(window)
        y_list.append(arr[idx, target_idx])
    return np.stack(X_list), np.array(y_list, dtype=np.float32)


def train_gnn_and_explain(
    df: pd.DataFrame,
    node_specs: list[dict[str, str]],
    edges: list[tuple[str, str, str]],
    seq_len: int = 4,
    epochs: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    torch.manual_seed(42)
    np.random.seed(42)

    node_names = [n["id"] for n in node_specs]
    label_map = {n["id"]: f'{n["label"]} ({n["role"]}, lags t-1..t-{seq_len})' for n in node_specs}

    X_np, y_np = _make_lag_windows(df, node_names, seq_len=seq_len)
    split = max(1, int(len(X_np) * 0.8))
    X_train, y_train = torch.tensor(X_np[:split]), torch.tensor(y_np[:split])
    X_test, y_test = torch.tensor(X_np[split:]), torch.tensor(y_np[split:])
    if len(X_test) == 0:
        X_test, y_test = X_train, y_train

    mean = X_train.mean(dim=(0, 2), keepdim=True)
    std = X_train.std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
    X_train_n = (X_train - mean) / std
    X_test_n = (X_test - mean) / std

    y_mean = y_train.mean()
    y_std = y_train.std().clamp_min(1e-5)
    y_train_n = (y_train - y_mean) / y_std

    idx_map = {name: i for i, name in enumerate(node_names)}
    adj = torch.eye(len(node_names), dtype=torch.float32)
    for u, v, _ in edges:
        if u in idx_map and v in idx_map:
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
        test_pred = model(X_test_n) * y_std + y_mean
        rmse = float(torch.sqrt(torch.mean((test_pred - y_test) ** 2)).item())
        mae = float(torch.mean(torch.abs(test_pred - y_test)).item())

    x_grad = X_test_n.clone().detach().requires_grad_(True)
    out_grad = (model(x_grad) * y_std + y_mean).sum()
    out_grad.backward()
    sv_nodes = (x_grad.grad * x_grad).abs().mean(dim=(0, 2)).detach().numpy()

    attr_rows = [
        {
            "Node": node_names[i],
            "Factor": label_map[node_names[i]],
            "Attribution Score": round(float(sv_nodes[i]), 4),
        }
        for i in range(len(node_names))
    ]
    attr_df = (
        pd.DataFrame(attr_rows)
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
        edge_records.append({
            "Edge": f"{u} -> {v}",
            "Channel / Role": role,
            "Edge Sensitivity (|Δ Pred|)": round(delta, 4),
        })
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
    return metrics, attr_df, edge_xai_df


# ---------------------------------------------------------------------------
# Step 8: Question-Specific Natural-Language Synthesis
# ---------------------------------------------------------------------------
def synthesize_explanation(
    claim: dict[str, Any],
    node_specs: list[dict[str, str]],
    attr_df: pd.DataFrame,
    edge_xai_df: pd.DataFrame,
    metrics: dict[str, Any],
    data_note: str,
) -> tuple[str, bool]:
    top_edge = edge_xai_df.iloc[0]["Edge"] if not edge_xai_df.empty else "Treatment -> Outcome"
    t_spec = next((n for n in node_specs if n["role"] == "Treatment"), None)
    t_score = 0.0
    if t_spec:
        match_rows = [idx for idx in attr_df.index if idx.startswith(t_spec["label"])]
        if match_rows:
            t_score = float(attr_df.loc[match_rows[0], "Attribution Score"])

    api_key = _get_openai_api_key()
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            prompt = (
                "Summarize these temporal-GNN and XAI causal-check findings for the user's "
                "specific question in clear, cautious English. Explicitly mention data provenance "
                "(real vs. synthetic series) and distinguish model/path sensitivity from true "
                "causal identification:\n"
                f"Question: {claim.get('question')}\n"
                f"Treatment: {claim.get('treatment')} | Outcome: {claim.get('outcome')}\n"
                f"Treatment Attribution Score: {t_score}\n"
                f"Most Sensitive Edge: {top_edge}\n"
                f"Test RMSE: {metrics.get('test_rmse')}\n"
                f"Data Provenance: {data_note}"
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
        f"For **{claim.get('question')}** (*Treatment:* {claim.get('treatment')} -> "
        f"*Outcome:* {claim.get('outcome')}), the Temporal GNN achieves a test RMSE of "
        f"**{metrics['test_rmse']}** (*{metrics['attribution_method']}*). The treatment node "
        f"shows a lagged attribution score of **{t_score:.4f}**, with the highest edge-ablation "
        f"sensitivity along **{top_edge}**.\n\n"
        f"**Provenance & Causal Caveat:** {data_note} Predictive and edge-ablation sensitivity "
        f"captures dynamic patterns in the underlying series, not exogenous causal identification."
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

    log(1, "Step 1/8 — Parsing claim, treatment, outcome, region, and horizon...")
    claim, llm_used = extract_claim_and_variables(question)

    log(2, "Step 2/8 — Identifying confounders, treatment, mediators, and outcome...")
    _ = (claim.get("confounders"), claim.get("mediators"))

    log(3, "Step 3/8 — Mapping roles to empirical indicators and candidate series...")
    log(4, "Step 4/8 — Fetching real FRED data and flagging synthetic series...")
    node_specs, indicators_df, ts_df, prov_df, data_note = build_nodes_and_data(claim)

    log(5, "Step 5/8 — Constructing question-specific DAG and validating acyclicity...")
    edges, dot_graph = build_causal_graph(node_specs)

    log(6, "Step 6/8 — Training Temporal Causal GNN across all graph nodes...")
    log(7, "Step 7/8 — Computing feature attribution and edge-ablation sensitivity...")
    metrics, attr_df, edge_xai_df = train_gnn_and_explain(ts_df, node_specs, edges)

    log(8, "Step 8/8 — Synthesizing verdict, provenance note, and causal caveats...")
    summary, llm_sum = synthesize_explanation(
        claim, node_specs, attr_df, edge_xai_df, metrics, data_note
    )

    return WorkflowResult(
        claim=claim,
        indicators=indicators_df,
        timeseries=ts_df,
        provenance_df=prov_df,
        dot_graph=dot_graph,
        step_graph_dot=build_pipeline_stepper_dot(active_step=8),
        graph_edges=edges,
        node_names=[n["id"] for n in node_specs],
        metrics=metrics,
        shap_df=attr_df,
        edge_xai_df=edge_xai_df,
        summary=summary,
        data_source_note=data_note,
        llm_used=llm_used or llm_sum,
    )
