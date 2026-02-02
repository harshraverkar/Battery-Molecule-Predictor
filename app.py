# app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -------------------------
# Page config & CSS theme
# -------------------------
st.set_page_config(page_title="Battery Molecular Memory Predictor", layout="wide")
st.markdown("""
<style>
    .reportview-container {background: linear-gradient(180deg, #f9fbfd 0%, #eef4fa 100%);}
    .big-font {font-size:22px !important; font-weight:700;}
    .card {background:linear-gradient(90deg,#ffffff,#f5f9ff); padding:14px; border-radius:12px; 
           box-shadow: 0 3px 10px rgba(16,24,40,0.08);}
</style>
""", unsafe_allow_html=True)

# -------------------------
# Files / paths
# -------------------------
DATA_CSV = "synthetic_battery_safe/cycles_summary.csv"
ARTIFACT_DIR = "model_artifacts"
SCALER_PKL = os.path.join(ARTIFACT_DIR, "scaler.pkl")
Y_SCALER_PKL = os.path.join(ARTIFACT_DIR, "y_scaler.pkl")
BEST_MODEL = os.path.join(ARTIFACT_DIR, "best_model.pth")     # state_dict
FINAL_MODEL = os.path.join(ARTIFACT_DIR, "final_model.pth")
META_PKL = os.path.join(ARTIFACT_DIR, "meta.pkl")
HISTORY_JSON = os.path.join(ARTIFACT_DIR, "training_history.json")
EVAL_JSON = os.path.join(ARTIFACT_DIR, "eval_metrics.json")

# -------------------------
# Safe model loader (deferred torch import)
# -------------------------
@st.cache_resource
def load_model_and_torch():
    """
    Loads torch, model class and state_dict safely and returns (torch, model) or (None, None) if not available.
    This defers torch import to runtime so Streamlit watcher doesn't inspect torch._classes at import time.
    """
    if not os.path.exists(BEST_MODEL) and not os.path.exists(FINAL_MODEL):
        return None, None

    try:
        import torch
        import torch.nn as nn
    except Exception as e:
        st.error(f"Failed to import torch: {e}")
        return None, None

    # define model class locally to avoid referencing any external pickled classes
    class LSTMRegressor(nn.Module):
        def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                                batch_first=True, dropout=dropout)
            self.head = nn.Sequential(
                nn.Linear(hidden_size, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
        def forward(self, x):
            out, _ = self.lstm(x)
            last = out[:, -1, :]
            return self.head(last).squeeze(-1)

    # load meta to obtain input size
    if not os.path.exists(META_PKL):
        st.warning("meta.pkl not found in model_artifacts. Model cannot be loaded without meta.")
        return None, None

    meta = joblib.load(META_PKL)
    feature_cols = meta.get("feature_cols", [])
    if len(feature_cols) == 0:
        st.warning("feature_cols missing in meta.pkl.")
        return None, None

    model = LSTMRegressor(input_size=len(feature_cols))
    model_path = BEST_MODEL if os.path.exists(BEST_MODEL) else FINAL_MODEL

    # Try to load state_dict using weights_only=True if supported
    try:
        # new torch versions accept weights_only param
        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        # older torch - no weights_only param
        state = torch.load(model_path, map_location="cpu")
    except Exception as e:
        st.error(f"Failed to load model state_dict: {e}")
        return None, None

    try:
        model.load_state_dict(state)
    except Exception as e:
        # maybe state is a dict with 'model_state' key from older checkpoint - try to extract
        if isinstance(state, dict) and "model_state" in state:
            try:
                model.load_state_dict(state["model_state"])
            except Exception as e2:
                st.error(f"Failed to load state_dict from checkpoint: {e2}")
                return None, None
        else:
            st.error(f"Failed to load state_dict into model: {e}")
            return None, None

    model.eval()
    return torch, model

# -------------------------
# Data loader
# -------------------------
@st.cache_data
def load_df(path):
    if not os.path.exists(path):
        st.error(f"Dataset not found at: {path}")
        return None
    df = pd.read_csv(path)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    # must have these for per-cell pipeline
    if "cell_id" not in df.columns or "cycle" not in df.columns or "capacity_Ah" not in df.columns:
        st.error("Dataset must be per-cell summary with columns: cell_id, cycle, capacity_Ah, and feature columns.")
        return None
    df.sort_values(["cell_id", "cycle"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df = load_df(DATA_CSV)
if df is None:
    st.stop()

# load artifacts
scaler = joblib.load(SCALER_PKL) if os.path.exists(SCALER_PKL) else None
y_scaler = joblib.load(Y_SCALER_PKL) if os.path.exists(Y_SCALER_PKL) else None
meta = joblib.load(META_PKL) if os.path.exists(META_PKL) else None
history = json.load(open(HISTORY_JSON)) if os.path.exists(HISTORY_JSON) else None
eval_metrics = json.load(open(EVAL_JSON)) if os.path.exists(EVAL_JSON) else None

FEATURE_COLS = meta["feature_cols"] if meta and "feature_cols" in meta else []
SEQ_LEN = int(meta["seq_len"]) if meta and "seq_len" in meta else 12

# load torch+model lazily
torch_mod, model = load_model_and_torch()

# -------------------------
# Utility functions
# -------------------------
def create_sequences_for_cell(df_cell, feature_cols, seq_len):
    arr = df_cell[feature_cols].values.astype(float)
    Xs, cycles = [], []
    for i in range(seq_len, len(arr)):
        Xs.append(arr[i-seq_len:i, :])
        cycles.append(int(df_cell.loc[i, "cycle"]))
    if len(Xs) == 0:
        return np.empty((0, seq_len, len(feature_cols))), []
    return np.stack(Xs).astype(np.float32), cycles

def inverse_y(scaled_vals):
    if y_scaler is None:
        return scaled_vals
    try:
        return y_scaler.inverse_transform(scaled_vals.reshape(-1,1)).ravel()
    except Exception:
        return scaled_vals

def predict_for_cell(df_cell):
    """Returns (preds, true_cap, cycles) or (None, None, None) if unavailable."""
    if model is None or scaler is None:
        return None, None, None
    X_seq, cycles = create_sequences_for_cell(df_cell, FEATURE_COLS, SEQ_LEN)
    if X_seq.shape[0] == 0:
        return None, None, None
    flat = X_seq.reshape(-1, X_seq.shape[-1])
    flat_s = scaler.transform(flat)
    Xs = flat_s.reshape(X_seq.shape)
    # use torch_mod if available, else import inline
    if torch_mod is None:
        import torch as _torch
        _torch_mod = _torch
    else:
        _torch_mod = torch_mod
    with _torch_mod.no_grad():
        xb = _torch_mod.from_numpy(Xs).float()
        preds_scaled = model(xb).cpu().numpy().ravel()
    preds = inverse_y(preds_scaled)
    true_cap = df_cell["capacity_Ah"].values[SEQ_LEN:]
    return preds, true_cap, cycles

def sparkline(y, color="#2563eb"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=y, mode="lines", line=dict(color=color, width=2)))
    fig.update_layout(
        margin=dict(l=0, r=0, t=12, b=0),
        height=80,
        template="plotly_white",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )
    return fig

# -------------------------
# Sidebar (sparklines)
# -------------------------
cells = sorted(df["cell_id"].unique().tolist())
sel_cell = st.sidebar.selectbox("🔋 Select Cell", cells, index=0)
cell_df = df[df["cell_id"] == sel_cell].sort_values("cycle").reset_index(drop=True)
preds, true_cap, cycles = predict_for_cell(cell_df)
base = float(cell_df["base_capacity"].iloc[0]) if "base_capacity" in cell_df.columns else cell_df["capacity_Ah"].max()

st.sidebar.markdown("### 📊 Quick Trends")
last_capacity = float(cell_df["capacity_Ah"].iloc[-1])
st.sidebar.metric("Last Capacity", f"{last_capacity:.3f} Ah")
st.sidebar.plotly_chart(sparkline(cell_df["capacity_Ah"].values, "#0ea5e9"), use_container_width=True, key="sb_cap")

if preds is not None:
    next_pred = float(preds[-1])
    soh_perc = (next_pred / base) * 100 if base>0 else 0.0
    slope = (preds[-1] - preds[0]) / max(len(preds)-1,1)
    rul_est = int((0.8*base - preds[-1]) / slope) if slope < 0 else None

    st.sidebar.metric("Predicted Next", f"{next_pred:.3f} Ah")
    st.sidebar.plotly_chart(sparkline(preds, "#10b981"), use_container_width=True, key="sb_pred")
    st.sidebar.metric("SOH (%)", f"{soh_perc:.2f}%")
    st.sidebar.plotly_chart(sparkline((preds/base)*100, "#f97316"), use_container_width=True, key="sb_soh")
    st.sidebar.metric("RUL (cycles)", str(rul_est if rul_est else "N/A"))
    st.sidebar.plotly_chart(sparkline([rul_est if rul_est else 0 for _ in range(len(preds))], "#6366f1"), use_container_width=True, key="sb_rul")
else:
    st.sidebar.info("No predictions yet (model or artifacts missing).")

# -------------------------
# Main Area & Tabs
# -------------------------
st.title("⚡ BattMind Dashboard")

tab0, tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Prediction", "Training Loss Curve", "Comparison", "Evaluation"])

with tab0:
    st.markdown(f"### 📈 Overview for {sel_cell}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Last Capacity (Ah)", f"{last_capacity:.4f}")
    col1.plotly_chart(sparkline(cell_df["capacity_Ah"].values), use_container_width=True, key="ov_cap")
    if preds is not None:
        col2.metric("Pred. Next Cap (Ah)", f"{next_pred:.4f}")
        col2.plotly_chart(sparkline(preds, "#10b981"), use_container_width=True, key="ov_pred")
        col3.metric("Est. SOH (%)", f"{soh_perc:.2f}%")
        col3.plotly_chart(sparkline((preds/base)*100, "#f97316"), use_container_width=True, key="ov_soh")
        col4.metric("Est. RUL (cycles)", str(rul_est if rul_est else "N/A"))
        col4.plotly_chart(sparkline([rul_est if rul_est else 0 for _ in range(len(preds))], "#6366f1"), use_container_width=True, key="ov_rul")
    else:
        st.info("Model or artifacts not available for predictions. Train the model first and ensure model_artifacts exist.")

    st.markdown("**SOH (State of Health)** — :")
    st.markdown("- SOH is the battery's current usable capacity relative to its nominal capacity. Expressed as a percentage (100% = new).")
    st.markdown("- We compute a predicted next-cycle capacity and express SOH = (predicted_capacity / nominal_capacity) × 100.")
    st.markdown("**RUL (Remaining Useful Life)** — :")
    st.markdown("- RUL is an estimate of how many cycles remain before capacity falls below a practical threshold (e.g., 80% of nominal).")
    st.markdown("- Here we estimate RUL by linear extrapolation of recent predicted capacity decline; for production use, use probabilistic or physics-informed models.")

with tab1:
    st.subheader(f"Cell {sel_cell} Capacity Over Cycles")
    fig = px.line(cell_df, x="cycle", y="capacity_Ah", title="Capacity Degradation", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True, key="cap_over")

with tab2:
    st.subheader("Training Loss")
    if history:
        tr, val = history.get("train_loss", []), history.get("val_loss", [])
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=tr, mode="lines+markers", name="Train Loss"))
        if val: fig.add_trace(go.Scatter(y=val, mode="lines+markers", name="Val Loss"))
        fig.update_layout(template="plotly_white", title="Loss Curve")
        st.plotly_chart(fig, use_container_width=True, key="loss_curve")
    else:
        st.info("No training history (training_history.json) found in model_artifacts.")

with tab3:
    st.subheader("Actual vs Predicted for selected cell")
    if preds is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cycles, y=true_cap, name="Actual", line=dict(color="#2563eb")))
        fig.add_trace(go.Scatter(x=cycles, y=preds, name="Predicted", line=dict(color="#10b981")))
        fig.update_layout(template="plotly_white", title=f"Comparison for Cell {sel_cell}")
        st.plotly_chart(fig, use_container_width=True, key="comp_single")
    else:
        st.info("No predictions to show.")

    st.markdown("### 🔀 Multi-cell Comparison")
    multi_cells = st.multiselect("Select multiple cells to compare", cells, default=[sel_cell])
    if multi_cells:
        # Raw capacity overlay
        fig_multi = go.Figure()
        for cid in multi_cells:
            df_c = df[df["cell_id"] == cid].sort_values("cycle")
            fig_multi.add_trace(go.Scatter(x=df_c["cycle"], y=df_c["capacity_Ah"], mode="lines", name=f"{cid}"))
        fig_multi.update_layout(template="plotly_white", title="Multi-Cell Capacity Degradation")
        st.plotly_chart(fig_multi, use_container_width=True, key="comp_multi_cap")

        # Predicted SOH overlay for each selected cell
        fig_soh = go.Figure()
        for cid in multi_cells:
            df_c = df[df["cell_id"] == cid].sort_values("cycle").reset_index(drop=True)
            preds_c, _, cycles_c = predict_for_cell(df_c)
            if preds_c is not None:
                base_c = df_c["base_capacity"].iloc[0] if "base_capacity" in df_c.columns else df_c["capacity_Ah"].max()
                soh_curve = (preds_c / base_c) * 100
                fig_soh.add_trace(go.Scatter(x=cycles_c, y=soh_curve, mode="lines", name=f"{cid}"))
        fig_soh.update_layout(template="plotly_white", title="Multi-Cell SOH Prediction Curves", yaxis_title="SOH (%)")
        st.plotly_chart(fig_soh, use_container_width=True, key="comp_multi_soh")

with tab4:
    st.subheader("📊 Evaluation Metrics (Test set)")
    if eval_metrics:
        st.metric("RMSE", f"{eval_metrics['rmse']:.4f}")
        st.metric("MAE", f"{eval_metrics['mae']:.4f}")
        st.metric("R²", f"{eval_metrics['r2']:.4f}")
    else:
        st.info("No evaluation metrics found (eval_metrics.json). Train with train_model.py to generate.")

# End
st.markdown("---")
st.caption("Thank You")
