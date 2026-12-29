from pathlib import Path
from collections import Counter

import joblib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.signal import savgol_filter

from dataset import create_windows
from gru import GRUForecaster

DATA_DIR = "pre_data/test"

WINDOW_SIZE = 200
HORIZON = 20

MODEL_PATH = "gru_h20.keras"
CLF_PATH = "diagnostics_xgb_3.joblib"
SCALER_PATH = "scaler_class_xgb_3.joblib"
CAL_PATH = "diagnostics_xgb_calibrated_3.joblib"

TREND_MIN_CONSECUTIVE = 15
TREND_RATIO_THRESHOLD = 3.5
BASELINE_FRACTION = 0.15
MIN_ABS_ERROR = 1e-4
SMOOTH_WINDOW = 41

NORMAL_RATIO_THRESHOLD = 0.82
MIN_FAULT_WINDOWS = 25
MIN_FAULT_PROBABILITY = 0.65

LABEL_MAP = {
    0: "NORMAL",
    1: "INTAKE_LEAK",
    2: "INTERCOOLER_PRESSURE",
    3: "AIR_FLOW",
    4: "PIM",
}

FAULT_COLORS = {
    1: "#E24B4A",
    2: "#EF9F27",
    3: "#D85A30",
    4: "#A32D2D",
}

def extract_features(y_true, y_pred):
    err = y_true - y_pred
    abs_err = np.abs(err)

    H = err.shape[1]
    third = H // 3

    mean_err = np.mean(err, axis=1)
    std_err = np.std(err, axis=1)
    max_err = np.max(abs_err, axis=1)
    median_err = np.median(err, axis=1)

    mean_true = np.mean(y_true, axis=1)

    diff_true = np.diff(y_true, axis=1)
    mean_diff = np.mean(diff_true, axis=1)
    std_diff = np.std(diff_true, axis=1)

    err_first = np.mean(abs_err[:, :third, :], axis=1)
    err_last = np.mean(abs_err[:, 2 * third:, :], axis=1)
    err_trend = err_last - err_first

    p75_err = np.percentile(abs_err, 75, axis=1)
    p95_err = np.percentile(abs_err, 95, axis=1)

    centered = err - mean_err[:, np.newaxis, :]
    kurtosis = np.mean(centered ** 4, axis=1) / (std_err ** 4 + 1e-8)

    return np.concatenate([
        mean_err,
        std_err,
        max_err,
        median_err,
        mean_true,
        mean_diff,
        std_diff,
        err_first,
        err_last,
        err_trend,
        p75_err,
        p95_err,
        kurtosis,
    ], axis=1)

def decide(preds, proba):
    counts = Counter(preds)
    total = sum(counts.values())

    normal_ratio = counts.get(0, 0) / total

    mean_proba = proba.mean(axis=0)
    sorted_idx = np.argsort(mean_proba)[::-1]

    final_class = int(sorted_idx[0])
    confidence = float(mean_proba[final_class])

    second_conf = (
        float(mean_proba[sorted_idx[1]])
        if len(sorted_idx) > 1 else 0.0
    )

    separation = confidence - second_conf

    if normal_ratio >= NORMAL_RATIO_THRESHOLD:
        return 0, "NORMAL", normal_ratio

    if confidence < MIN_FAULT_PROBABILITY:
        return 0, "NORMAL", 1.0 - confidence

    if separation < 0.15:
        return final_class, "UNCERTAIN", confidence

    if final_class == 0:
        return 0, "NORMAL", confidence

    return final_class, "FAULT", min(confidence, 0.99)

def detect_fault_onset(err_per_window):
    N = len(err_per_window)

    n_baseline = max(10, int(N * BASELINE_FRACTION))

    baseline = np.median(err_per_window[:n_baseline])
    baseline = max(baseline, MIN_ABS_ERROR)

    sw = min(SMOOTH_WINDOW, N if N % 2 == 1 else N - 1)
    sw = max(sw, 7)

    if sw % 2 == 0:
        sw -= 1

    if N >= sw:
        err_smooth = savgol_filter(
            err_per_window,
            window_length=sw,
            polyorder=2
        )
    else:
        err_smooth = err_per_window.copy()

    err_smooth = np.maximum(err_smooth, 0)

    dynamic_std = np.std(err_per_window[:n_baseline])

    threshold = max(
        baseline * TREND_RATIO_THRESHOLD,
        baseline + 3.0 * dynamic_std
    )

    above_thr = err_smooth > threshold

    onset_window = None
    run = 0

    for i, v in enumerate(above_thr):
        if v:
            run += 1

            if run >= TREND_MIN_CONSECUTIVE:
                onset_window = i - TREND_MIN_CONSECUTIVE + 1
                break
        else:
            run = 0

    return {
        "onset_window": onset_window,
        "err_smooth": err_smooth,
        "baseline": baseline,
        "threshold": threshold,
        "above_thr": above_thr,
    }

def run(data_file):
    file_path = Path(data_file)

    print(f"\n{'=' * 60}")
    print(f"Файл: {file_path.name}")
    print(f"{'=' * 60}")

    df_raw = pd.read_csv(file_path)

    if "time" in df_raw.columns:
        df_raw = df_raw.sort_values("time").reset_index(drop=True)

    num_cols = df_raw.select_dtypes(include="number").columns.tolist()

    signals = [c for c in num_cols if c != "time"]

    time_col = (
        df_raw["time"].values
        if "time" in df_raw.columns
        else np.arange(len(df_raw))
    )

    n_features = len(signals)
    n_rows = len(df_raw)

    df = df_raw[signals].copy()

    gru = GRUForecaster(
        WINDOW_SIZE,
        n_features,
        horizon=HORIZON,
        model_path=MODEL_PATH,
    )

    clf_cal = joblib.load(CAL_PATH)
    scaler = joblib.load(SCALER_PATH)

    X, y_true_raw = create_windows(
        df,
        WINDOW_SIZE,
        HORIZON
    )

    if len(X) == 0:
        print("Недостаточно данных")
        return

    y_true = y_true_raw.reshape(
        -1,
        HORIZON,
        n_features
    )

    y_pred_gru = gru.predict_batch(X).reshape(
        -1,
        HORIZON,
        n_features
    )

    N_windows = len(X)

    err_per_window = np.mean(
        np.abs(y_true - y_pred_gru),
        axis=(1, 2)
    )

    target_start = np.arange(N_windows) + WINDOW_SIZE

    det = detect_fault_onset(err_per_window)

    onset_win = det["onset_window"]

    if onset_win is not None:
        mask = (
            (np.arange(N_windows) >= onset_win)
            & det["above_thr"]
        )
    else:
        mask = np.zeros(N_windows, dtype=bool)

    if mask.sum() >= MIN_FAULT_WINDOWS:
        feats = extract_features(
            y_true[mask],
            y_pred_gru[mask]
        )

        feats_sc = scaler.transform(feats)

        preds_clf = clf_cal.predict(feats_sc)
        proba_clf = clf_cal.predict_proba(feats_sc)

        final_class, state, confidence = decide(
            preds_clf,
            proba_clf
        )
    else:
        final_class = 0
        state = "NORMAL"
        confidence = 1.0

    if state == "NORMAL":
        onset_win = None

    if onset_win is not None:
        onset_row = int(
            target_start[min(onset_win, N_windows - 1)]
        )

        onset_time = time_col[
            min(onset_row, n_rows - 1)
        ]
    else:
        onset_row = None
        onset_time = None

    fault_label = LABEL_MAP.get(
        final_class,
        "UNKNOWN"
    )

    print(f"Состояние : {state}")
    print(f"Тип       : {fault_label}")
    print(f"Уверен.   : {confidence:.1%}")

    if onset_time is not None:
        print(f"Onset     : {onset_time:.2f}")

    X_last = df.values[-WINDOW_SIZE:][np.newaxis]

    pred_last = gru.predict_batch(X_last).reshape(
        HORIZON,
        n_features
    )

    if "time" in df_raw.columns and n_rows > 1:
        dt = time_col[-1] - time_col[-2]

        forecast_time = (
            time_col[-1]
            + dt * np.arange(1, HORIZON + 1)
        )
    else:
        forecast_time = np.arange(
            n_rows,
            n_rows + HORIZON
        )

    n_rows_plot = n_features + 1

    fig, axes = plt.subplots(
        n_rows_plot,
        1,
        figsize=(17, 3 * n_features + 2.5),
        gridspec_kw={
            "height_ratios": [3] * n_features + [2]
        },
    )

    title_color = (
        "#A32D2D"
        if state == "FAULT"
        else "#854F0B"
        if state == "UNCERTAIN"
        else "#3B6D11"
    )

    onset_sfx = (
        f" | onset @ time={onset_time:.1f}"
        if onset_time is not None
        else ""
    )

    fig.suptitle(
        f"{file_path.name} | {state}: {fault_label} ({confidence:.1%}){onset_sfx}",
        fontsize=12,
        fontweight="bold",
        color=title_color,
        y=1.002,
    )

    fault_col = FAULT_COLORS.get(
        final_class,
        "#E24B4A"
    )

    for si, sig in enumerate(signals):
        ax = axes[si]

        sig_vals = df[sig].values

        ax.plot(
            time_col,
            sig_vals,
            color="#378ADD",
            linewidth=0.9,
            zorder=2,
        )

        ax.plot(
            forecast_time,
            pred_last[:, si],
            color="#D85A30",
            linewidth=1.8,
            linestyle="--",
            marker="o",
            markersize=2.5,
            zorder=4,
        )

        ax.axvline(
            time_col[-1],
            color="#D85A30",
            linewidth=0.8,
            linestyle=":",
            alpha=0.6,
            zorder=3,
        )

        if onset_time is not None and state in ("FAULT", "UNCERTAIN"):
            ax.axvspan(
                onset_time,
                time_col[-1],
                alpha=0.12,
                color=fault_col,
                zorder=1,
            )

            ax.axvline(
                onset_time,
                color=fault_col,
                linewidth=1.5,
                linestyle="--",
                alpha=0.9,
                zorder=3,
            )

        vmin = sig_vals.min()
        vmax = sig_vals.max()

        ax.set_title(
            f"{sig} [min={vmin:.4f} max={vmax:.4f}]",
            fontsize=8,
            loc="left",
            pad=2,
            color="#5F5E5A",
        )

        ax.set_ylabel(sig, fontsize=8)

        ax.tick_params(labelsize=7)

        ax.grid(True, linewidth=0.35, alpha=0.45)

        ax.set_xlim(
            time_col[0],
            forecast_time[-1]
        )

    ax_err = axes[-1]

    err_x = time_col[
        np.minimum(
            target_start + HORIZON // 2,
            n_rows - 1
        )
    ]

    ax_err.fill_between(
        err_x,
        0,
        err_per_window,
        color="#888780",
        alpha=0.25,
    )

    ax_err.plot(
        err_x,
        err_per_window,
        color="#888780",
        linewidth=0.7,
        alpha=0.6,
    )

    ax_err.plot(
        err_x,
        det["err_smooth"],
        color="#533AB7",
        linewidth=1.8,
        zorder=3,
    )

    ax_err.axhline(
        det["baseline"],
        color="#3B6D11",
        linewidth=1.0,
        linestyle="--",
        alpha=0.9,
    )

    ax_err.axhline(
        det["threshold"],
        color="#A32D2D",
        linewidth=1.0,
        linestyle="--",
        alpha=0.9,
    )

    if onset_time is not None and state in ("FAULT", "UNCERTAIN"):
        ax_err.axvspan(
            onset_time,
            time_col[-1],
            alpha=0.10,
            color=fault_col,
        )

        ax_err.axvline(
            onset_time,
            color=fault_col,
            linewidth=1.5,
            linestyle="--",
            alpha=0.9,
        )

    ax_err.set_ylabel("MAE", fontsize=8)
    ax_err.set_xlabel("time", fontsize=9)

    ax_err.tick_params(labelsize=7)

    ax_err.grid(True, linewidth=0.35, alpha=0.45)

    ax_err.set_xlim(
        time_col[0],
        forecast_time[-1]
    )

    handles = [
        mpatches.Patch(
            color="#378ADD",
            label="фактические данные",
        ),
        mpatches.Patch(
            color="#D85A30",
            label=f"прогноз GRU (+{HORIZON})",
        ),
        mpatches.Patch(
            color="#533AB7",
            label="ошибка GRU",
        ),
    ]

    if onset_time is not None and state in ("FAULT", "UNCERTAIN"):
        handles.append(
            mpatches.Patch(
                color=fault_col,
                alpha=0.4,
                label=f"зона: {fault_label}",
            )
        )

    fig.legend(
        handles=handles,
        loc="upper right",
        fontsize=8,
        framealpha=0.9,
        ncol=len(handles),
    )

    plt.tight_layout()

    out_name = f"diagnose_{file_path.stem}.png"

    fig.savefig(
        out_name,
        dpi=150,
        bbox_inches="tight",
    )

    print(f"График сохранён: {out_name}")

    return {
        "file_name": file_path.name,
        "state": state,
        "fault_label": fault_label,
        "confidence": confidence,
        "onset_time": onset_time,
        "figure": fig,
        "image_path": out_name,
    }

if __name__ == "__main__":
    data_dir = Path(DATA_DIR)

    if data_dir.exists() and data_dir.is_dir():
        files = sorted(data_dir.glob("*.csv"))

        if not files:
            print(f"Нет CSV-файлов в директории: {data_dir}")
        for f in files:
            run(f)
    else:
        print(f"Директория не найдена: {data_dir}")