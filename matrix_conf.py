from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from keras.models import load_model

# ===================== SETTINGS =====================
DATA_DIR         = Path("pre_data/test")

WINDOW_SIZE      = 200
HORIZON          = 20

MODEL_PATH       = "smart_model/smart_gru_attn_h20.keras"
SCALER_PATH      = "smart_model/smart_scaler.joblib"
CAL_PATH         = "smart_model/smart_xgb_cal.joblib"
FEAT_SCALER_PATH = "smart_model/smart_feat_scaler.joblib"

label_map = {
    0: "NORMAL",
    1: "INTAKE_LEAK",
    2: "INTERCOOLER_PRESSURE",
    3: "AIR_FLOW",
    4: "INTAKE_MANIFOLD_PRESSURE",
}

# ===================== ATTENTION =====================
class SimpleAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):

        self.W = self.add_weight(
            name="attn_W",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )

        self.b = self.add_weight(
            name="attn_b",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True,
        )

        super().build(input_shape)

    def call(self, x):

        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)

        return tf.reduce_sum(x * a, axis=1)

# ===================== LOAD =====================
model = load_model(
    MODEL_PATH,
    custom_objects={"SimpleAttention": SimpleAttention}
)

scaler = joblib.load(SCALER_PATH)

clf = joblib.load(CAL_PATH)

feat_scaler = joblib.load(FEAT_SCALER_PATH)

# ===================== HELPERS =====================
def detect_signals(folder: Path):

    for f in sorted(folder.rglob("*.csv")):

        df = pd.read_csv(f)

        cols = df.select_dtypes(include="number").columns.tolist()

        return [c for c in cols if c != "time"]

    raise FileNotFoundError("CSV not found")


def get_label_from_path(file_path: Path):

    name = file_path.name.lower()

    # NORMAL
    if "_nf_" in name or name.startswith("nf"):
        return 0

    # faults
    fault_map = {
        "f_iml": 1,
        "f_pic": 2,
        "f_waf": 3,
        "f_pim": 4,
    }

    for key, val in fault_map.items():

        if key in name:
            return val

    return -1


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
    std_true = np.std(y_true, axis=1)
    max_true = np.max(y_true, axis=1)
    min_true = np.min(y_true, axis=1)

    diff = np.diff(y_true, axis=1)

    mean_diff = np.mean(diff, axis=1)
    std_diff = np.std(diff, axis=1)

    err_first = np.mean(abs_err[:, :third, :], axis=1)
    err_last = np.mean(abs_err[:, 2 * third:, :], axis=1)

    err_trend = err_last - err_first

    p75_err = np.percentile(abs_err, 75, axis=1)
    p95_err = np.percentile(abs_err, 95, axis=1)

    centered = err - mean_err[:, np.newaxis, :]

    kurtosis = np.mean(centered ** 4, axis=1) / (std_err ** 4 + 1e-8)

    rmse = np.sqrt(np.mean(err ** 2, axis=1))
    mae = np.mean(abs_err, axis=1)

    return np.concatenate([
        mean_err,
        std_err,
        max_err,
        median_err,

        mean_true,
        std_true,
        max_true,
        min_true,

        mean_diff,
        std_diff,

        err_first,
        err_last,
        err_trend,

        p75_err,
        p95_err,

        kurtosis,

        rmse,
        mae,
    ], axis=1)


def reshape_predictions(y_pred_seq, horizon, n_features):

    if y_pred_seq.ndim == 3:
        return y_pred_seq

    if (
        y_pred_seq.ndim == 2 and
        y_pred_seq.shape[1] == horizon * n_features
    ):
        return y_pred_seq.reshape(
            -1,
            horizon,
            n_features
        )

    raise ValueError(
        f"Unexpected prediction shape: {y_pred_seq.shape}"
    )

# ===================== MAIN =====================
signals = detect_signals(DATA_DIR)

# ===== classification =====
y_true_all = []
y_pred_all = []

# ===== forecasting =====
forecast_true = []
forecast_pred = []

files = sorted(DATA_DIR.rglob("*.csv"))

for file_path in files:

    true_label = get_label_from_path(file_path)

    if true_label == -1:
        continue

    print(f"Processing: {file_path.name}")

    df = pd.read_csv(file_path)

    if "time" in df.columns:
        df = df.sort_values("time")

    values = df[signals].astype(np.float32).values

    values_scaled = scaler.transform(values)

    X_list = []
    y_list = []

    max_start = len(values_scaled) - WINDOW_SIZE - HORIZON

    if max_start <= 0:
        continue

    for i in range(max_start):

        X_list.append(
            values_scaled[i:i + WINDOW_SIZE]
        )

        y_list.append(
            values_scaled[
                i + WINDOW_SIZE:
                i + WINDOW_SIZE + HORIZON
            ]
        )

    X = np.array(X_list)

    y_true_seq = np.array(y_list)

    # ================= FORECAST =================
    y_pred_seq = model.predict(X, verbose=0)

    y_pred_seq = reshape_predictions(
        y_pred_seq,
        HORIZON,
        len(signals)
    )

    # ===== save forecasting arrays =====
    forecast_true.append(
        y_true_seq.reshape(-1)
    )

    forecast_pred.append(
        y_pred_seq.reshape(-1)
    )

    # ================= FEATURES =================
    feats = extract_features(
        y_true_seq,
        y_pred_seq
    )

    feats_scaled = feat_scaler.transform(feats)

    # ================= CLASSIFICATION =================
    preds = clf.predict(feats_scaled)

    # IMPORTANT:
    # classification per forecasting window
    y_true_all.extend(
        [true_label] * len(preds)
    )

    y_pred_all.extend(preds)

# ===================== FORECAST METRICS =====================
forecast_true = np.concatenate(forecast_true)
forecast_pred = np.concatenate(forecast_pred)

mse = mean_squared_error(
    forecast_true,
    forecast_pred
)

mae = mean_absolute_error(
    forecast_true,
    forecast_pred
)

r2 = r2_score(
    forecast_true,
    forecast_pred
)

rmse = np.sqrt(mse)

print("\n" + "=" * 60)
print("FORECASTING METRICS")
print("=" * 60)

print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"R2   : {r2:.6f}")

# ===================== CONFUSION MATRIX =====================
labels = [0, 1, 2, 3, 4]

cm = confusion_matrix(
    y_true_all,
    y_pred_all,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=[f"TRUE_{label_map[i]}" for i in labels],
    columns=[f"PRED_{label_map[i]}" for i in labels]
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm_df)

# ===================== CLASSIFICATION REPORT =====================
print("\n" + "=" * 60)
print("CLASSIFICATION METRICS")
print("=" * 60)

print(
    classification_report(
        y_true_all,
        y_pred_all,
        labels=labels,
        target_names=[
            label_map[i]
            for i in labels
        ],
        digits=6,
        zero_division=0
    )
)