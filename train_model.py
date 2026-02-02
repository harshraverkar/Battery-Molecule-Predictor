# train_model.py
"""
Train an LSTM model for battery capacity prediction.
- Looks for per-cell summary CSV (synthetic_battery_safe/cycles_summary.csv) first.
- Builds sequences per cell, scales features & target, trains LSTM, saves artifacts.
Artifacts saved to `model_artifacts/`:
 - scaler.pkl         (feature MinMaxScaler)
 - y_scaler.pkl       (target MinMaxScaler)
 - meta.pkl           (feature_cols, seq_len)
 - training_history.json
 - best_model.pth     (state_dict only)
 - final_model.pth    (state_dict only)
 - eval_metrics.json  (rmse/mae/r2 on test set)
"""
import os
import json
import math
import joblib
import numpy as np
import pandas as pd
from tqdm import trange
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# Config
# -----------------------------
# Try these input paths (first exists will be used)
CANDIDATE_DATA_PATHS = [
    "synthetic_battery_safe/cycles_summary.csv",
    "synthetic_battery_dataset.csv"
]
ARTIFACT_DIR = "model_artifacts"
SEQ_LEN = 12          # sliding window length (tunable)
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
RANDOM_SEED = 42
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

os.makedirs(ARTIFACT_DIR, exist_ok=True)

# -----------------------------
# Select dataset path
# -----------------------------
dataset_path = None
for p in CANDIDATE_DATA_PATHS:
    if os.path.exists(p):
        dataset_path = p
        break

if dataset_path is None:
    raise FileNotFoundError(
        f"No dataset found. Please place one of the expected files in the project folder: {CANDIDATE_DATA_PATHS}"
    )

print(f"Using dataset: {dataset_path}")

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(dataset_path)
print("Initial rows:", len(df))
# Basic cleaning
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print("Rows after dropna:", len(df))

# Detect format: per-cell summary (cycles_summary) or flat cycle records
IS_PER_CELL = "cell_id" in df.columns and "cycle" in df.columns and "capacity_Ah" in df.columns
if IS_PER_CELL:
    print("Detected per-cell summary dataset (per-cycle summary). Using per-cell pipeline.")
    # define features matching generate_dataset.py output
    FEATURE_COLS = [
        "v_mean", "v_std", "temp_mean", "current_mean",
        "dVdQ_mean", "dVdQ_std", "dVdQ_max", "dVdQ_area"
    ]
    TARGET_COL = "capacity_Ah"
    ID_COL = "cell_id"
    CYCLE_COL = "cycle"
else:
    print("Detected flat cycle dataset. Using flat pipeline.")
    # fallback features for earlier synthetic flat dataset
    FEATURE_COLS = ["Capacity", "Voltage", "Current", "Temperature", "dV/dQ"]
    TARGET_COL = "Capacity"
    ID_COL = None
    CYCLE_COL = "Cycle" if "Cycle" in df.columns else None

# Ensure feature columns exist
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Expected feature columns not found in dataset: {missing}")

# -----------------------------
# Sequence creation (per-cell)
# -----------------------------
def create_sequences_per_cell(df_local, feature_cols, target_col, seq_len):
    X_list, y_list, meta = [], [], []
    grouped = df_local.groupby(ID_COL) if ID_COL is not None else [("single", df_local)]
    for key, grp in grouped:
        grp = grp.sort_values(CYCLE_COL) if CYCLE_COL is not None else grp.sort_index()
        grp = grp.reset_index(drop=True)
        arr = grp[feature_cols].values.astype(float)
        targets = grp[target_col].values.astype(float)
        n = len(grp)
        if n <= seq_len:
            continue
        for i in range(seq_len, n):
            X_list.append(arr[i-seq_len:i, :])
            y_list.append(targets[i])
            # store metadata (cell_id, cycle)
            meta.append((key, int(grp.loc[i, CYCLE_COL]) if CYCLE_COL in grp.columns else i))
    if len(X_list)==0:
        return np.empty((0, seq_len, len(feature_cols))), np.empty((0,)), []
    return np.stack(X_list).astype(np.float32), np.array(y_list).astype(np.float32), meta

# Create sequences
if IS_PER_CELL:
    X, y, meta = create_sequences_per_cell(df, FEATURE_COLS, TARGET_COL, SEQ_LEN)
else:
    # flat pipeline (create sequences across whole dataset)
    def create_sequences_flat(df_local, feature_cols, target_col, seq_len):
        arr = df_local[feature_cols].values.astype(float)
        targ = df_local[target_col].values.astype(float)
        Xs, ys = [], []
        for i in range(seq_len, len(arr)):
            Xs.append(arr[i-seq_len:i, :])
            ys.append(targ[i])
        if len(Xs)==0:
            return np.empty((0, seq_len, len(feature_cols))), np.empty((0,))
        return np.stack(Xs).astype(np.float32), np.array(ys).astype(np.float32)
    X, y = create_sequences_flat(df, FEATURE_COLS, TARGET_COL, SEQ_LEN)
    meta = [("single", i+SEQ_LEN) for i in range(len(y))]

print("Total sequence samples:", X.shape[0], "Sequence length:", SEQ_LEN, "Num features:", X.shape[-1] if X.size else 0)
if X.shape[0] == 0:
    raise ValueError("No training samples were created. Increase dataset size or reduce SEQ_LEN.")

# -----------------------------
# Train/Val/Test split (chronological)
# -----------------------------
n = len(y)
test_frac = 0.15
val_frac = 0.15
n_test = int(math.floor(n * test_frac))
n_val = int(math.floor(n * val_frac))
n_train = n - n_val - n_test

if n_train <= 0:
    # fallback to sklearn shuffle split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED)
else:
    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val = X[n_train:n_train+n_val]
    y_val = y[n_train:n_train+n_val]
    X_test = X[n_train+n_val:]
    y_test = y[n_train+n_val:]

print("Split sizes -> train:", len(y_train), "val:", len(y_val), "test:", len(y_test))

# -----------------------------
# Scaling (fit on training data)
# -----------------------------
nsamples, s_len, nfeat = X_train.shape
scaler = MinMaxScaler()
scaler.fit(X_train.reshape(-1, nfeat))
def transform_X(X_in, scaler_obj):
    shp = X_in.shape
    flat = X_in.reshape(-1, shp[-1])
    flat_t = scaler_obj.transform(flat)
    return flat_t.reshape(shp)

X_train_s = transform_X(X_train, scaler)
X_val_s = transform_X(X_val, scaler) if X_val.size else X_val
X_test_s = transform_X(X_test, scaler) if X_test.size else X_test

# target scaler
y_scaler = MinMaxScaler()
y_train_s = y_scaler.fit_transform(y_train.reshape(-1,1)).ravel()
y_val_s = y_scaler.transform(y_val.reshape(-1,1)).ravel() if y_val.size else y_val
y_test_s = y_scaler.transform(y_test.reshape(-1,1)).ravel() if y_test.size else y_test

# Save scalers & meta
joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "scaler.pkl"))
joblib.dump(y_scaler, os.path.join(ARTIFACT_DIR, "y_scaler.pkl"))
joblib.dump({"feature_cols": FEATURE_COLS, "seq_len": SEQ_LEN}, os.path.join(ARTIFACT_DIR, "meta.pkl"))

# -----------------------------
# Datasets & Loaders
# -----------------------------
class SeqDataset(Dataset):
    def __init__(self, X_, y_):
        self.X = torch.from_numpy(X_).float()
        self.y = torch.from_numpy(y_).float()
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

train_ds = SeqDataset(X_train_s, y_train_s)
val_ds = SeqDataset(X_val_s, y_val_s) if X_val_s.size else None
test_ds = SeqDataset(X_test_s, y_test_s) if X_test_s.size else None

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False) if val_ds is not None else None

# -----------------------------
# Model Definition
# -----------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)

model = LSTMRegressor(input_size=nfeat).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

# -----------------------------
# Training loop with best-model saving
# -----------------------------
best_val = float("inf")
history = {"train_loss": [], "val_loss": []}
best_path = os.path.join(ARTIFACT_DIR, "best_model.pth")

for ep in range(1, EPOCHS+1):
    model.train()
    train_loss_accum = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        train_loss_accum += loss.item() * xb.size(0)
    avg_train = train_loss_accum / len(train_loader.dataset)

    # Validation
    avg_val = None
    if val_loader is not None:
        model.eval()
        val_accum = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                val_accum += loss_fn(out, yb).item() * xb.size(0)
        avg_val = val_accum / len(val_loader.dataset)
    else:
        avg_val = avg_train  # fallback

    history["train_loss"].append(float(avg_train))
    history["val_loss"].append(float(avg_val))
    print(f"Epoch {ep}/{EPOCHS}  Train MSE: {avg_train:.6f}  Val MSE: {avg_val:.6f}")

    # Save best model (state_dict)
    if avg_val < best_val:
        best_val = avg_val
        torch.save(model.state_dict(), best_path)
        print("Saved best model ->", best_path)

# Save final state dict too
final_model_path = os.path.join(ARTIFACT_DIR, "final_model.pth")
torch.save(model.state_dict(), final_model_path)

# Save training history
with open(os.path.join(ARTIFACT_DIR, "training_history.json"), "w") as f:
    json.dump(history, f)

# -----------------------------
# Evaluation on test set
# -----------------------------
eval_metrics = {}
if test_ds is not None:
    model.eval()
    Xtest = X_test_s
    with torch.no_grad():
        preds_s = model(torch.from_numpy(Xtest).to(DEVICE)).cpu().numpy().ravel()
    preds = y_scaler.inverse_transform(preds_s.reshape(-1,1)).ravel()
    y_true = y_test
    rmse = mean_squared_error(y_true, preds, squared=False)
    mae = mean_absolute_error(y_true, preds)
    r2 = r2_score(y_true, preds)
    eval_metrics = {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}
    print("Test RMSE:", rmse, "MAE:", mae, "R2:", r2)
    # save test predictions csv for inspection
    out_df = pd.DataFrame({"y_true": y_true, "y_pred": preds})
    out_df.to_csv(os.path.join(ARTIFACT_DIR, "test_predictions.csv"), index=False)
    with open(os.path.join(ARTIFACT_DIR, "eval_metrics.json"), "w") as f:
        json.dump(eval_metrics, f)
else:
    print("No test dataset available to evaluate.")

print("Training artifacts saved to:", ARTIFACT_DIR)
