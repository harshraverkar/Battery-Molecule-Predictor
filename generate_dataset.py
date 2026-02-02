# generate_dataset.py
import os
import math
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from tqdm import trange

def synth_cycle_trace(num_points=200, base_v=3.7, noise_v=0.002):
    # time vector (s)
    t = np.linspace(0, 3600, num_points)  # 1 hour window
    # current profile (A) - discharge shape
    I = 1.0 + 0.2 * np.sin(np.linspace(0, 3.14, num_points))
    # voltage baseline (S-shape) + small peaks
    x = np.linspace(-3, 3, num_points)
    V = base_v + 0.2 * np.tanh(x)
    peaks = 0.01 * np.sin(np.linspace(0, 6*np.pi, num_points)) * (1 + 0.1*np.sin(np.linspace(0,2*np.pi,num_points)))
    V = V + peaks + np.random.normal(0, noise_v, size=num_points)
    # temp small variations
    T = 25 + 2 * (I - 1.0) + 0.5*np.sin(np.linspace(0,6,num_points))
    return t, V, I, T

def compute_capacity_from_current(t, I, target_capacity_Ah):
    # compute cumulative Ah from current; scale to match target_capacity_Ah
    cum_As = np.cumsum(np.abs(I) * np.diff(t, prepend=t[0]))  # A * s
    cum_Ah = cum_As / 3600.0
    # scale factor
    if cum_Ah[-1] <= 0:
        scale = 1.0
    else:
        scale = target_capacity_Ah / cum_Ah[-1]
    I_scaled = I * scale
    q_cum = np.cumsum(np.abs(I_scaled) * np.diff(t, prepend=t[0])) / 3600.0
    return I_scaled, q_cum

def safe_dv_dq(voltage, q_cum, smooth_win=11, poly=3):
    # smooth voltage to reduce noise
    if len(voltage) < 7:
        v_s = voltage
    else:
        try:
            v_s = savgol_filter(voltage, window_length=min(smooth_win, len(voltage)//2*2+1), polyorder=poly)
        except Exception:
            v_s = voltage
    dq = np.gradient(q_cum) + 1e-9  # avoid zero division
    dv = np.gradient(v_s)
    dv_dq = dv / dq
    # clip extreme values to avoid infinities
    dv_dq = np.nan_to_num(dv_dq, nan=0.0, posinf=np.sign(dv_dq)*1e3, neginf=np.sign(dv_dq)*-1e3)
    return dv_dq, v_s

def generate_synthetic_dataset(out_dir="synthetic_battery_safe", num_cells=150, num_cycles=500, seed=123):
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    traces_dir = os.path.join(out_dir, "traces")
    os.makedirs(traces_dir, exist_ok=True)

    rows = []
    for cid in trange(1, num_cells+1, desc="cells"):
        cell_id = f"cell_{cid:03d}"
        base_capacity = np.random.uniform(1.8, 2.2)  # Ah nominal
        memory_coef = np.random.uniform(0.0003, 0.0012)  # controls fade
        peak_shift = np.random.normal(0, 0.02)
        capacity = base_capacity

        for cycle in range(1, num_cycles+1):
            # capacity decay model (smooth, monotonic, with noise)
            capacity = base_capacity - memory_coef * math.sqrt(cycle) - np.random.normal(0, 0.0015)
            capacity = max(capacity, 0.4 * base_capacity)

            # generate trace
            t, V, I, T = synth_cycle_trace(num_points=300, base_v=3.7 + 0.05*peak_shift)
            I_scaled, q_cum = compute_capacity_from_current(t, I, target_capacity_Ah=capacity)

            # shift voltage slightly with cycle to emulate degradation
            V_shifted = V + 0.01 * np.sin(2*np.pi*q_cum/ (q_cum.max() + 1e-9)) * (0.3 * (cycle/num_cycles)) + np.random.normal(0, 0.002, size=V.shape)

            dv_dq, v_smooth = safe_dv_dq(V_shifted, q_cum, smooth_win=11, poly=3)

            # summary features for this cycle (statistics over discharge)
            f = {
                "cell_id": cell_id,
                "cycle": cycle,
                "capacity_Ah": capacity,
                "v_mean": float(np.mean(V_shifted)),
                "v_std": float(np.std(V_shifted)),
                "temp_mean": float(np.mean(T)),
                "current_mean": float(np.mean(I_scaled)),
                "dVdQ_mean": float(np.mean(dv_dq)),
                "dVdQ_std": float(np.std(dv_dq)),
                "dVdQ_max": float(np.max(dv_dq)),
                "dVdQ_area": float(np.trapz(np.abs(dv_dq), q_cum)),
                "base_capacity": base_capacity,
                "memory_coef": memory_coef
            }
            rows.append(f)

            # save a few traces for example visualization
            if cycle <= 3 or cycle % 100 == 0:
                trace_df = pd.DataFrame({
                    "time_s": t,
                    "voltage_V": V_shifted,
                    "current_A": I_scaled,
                    "capacity_Ah": q_cum,
                    "temp_C": T
                })
                trace_df.to_csv(os.path.join(traces_dir, f"{cell_id}_cycle{cycle:04d}.csv"), index=False)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "cycles_summary.csv"), index=False)
    print("Saved:", os.path.join(out_dir, "cycles_summary.csv"))
    return df

if __name__ == "__main__":
    df = generate_synthetic_dataset(out_dir="synthetic_battery_safe", num_cells=150, num_cycles=600, seed=42)
    print(df.head())
