#train.py
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from dataset import build_dataset
from lstm import LSTMForecaster
from gru import GRUForecaster

DATA_DIR   = Path("pre_data")
TRAIN_NF   = DATA_DIR / "train" / "NF"
OUTPUT_DIR = Path("results_multi")

WINDOW_SIZE = 200
HORIZON     = 20
VAL_SPLIT   = 0.15

SIGNALS = None


def detect_signals(folder):
    for f in sorted(folder.rglob("*.csv")):
        df = pd.read_csv(f)
        cols = df.select_dtypes(include="number").columns.tolist()
        return [c for c in cols if c != "time"]
    raise FileNotFoundError


def train_val_split(X, y, val_ratio):
    split = int(len(X) * (1 - val_ratio))
    return X[:split], y[:split], X[split:], y[split:]


def compute_metrics_multi(y_true, y_pred):
    y_true_f = y_true.reshape(-1, y_true.shape[-1])
    y_pred_f = y_pred.reshape(-1, y_pred.shape[-1])

    mse = mean_squared_error(y_true_f, y_pred_f)
    mae = mean_absolute_error(y_true_f, y_pred_f)
    r2  = r2_score(y_true_f, y_pred_f)

    y_true_last = y_true[:, -1, :]
    y_pred_last = y_pred[:, -1, :]

    mse_last = mean_squared_error(y_true_last, y_pred_last)

    return {"MSE": mse, "MAE": mae, "R2": r2, "MSE_last": mse_last}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    global SIGNALS
    SIGNALS = detect_signals(TRAIN_NF)
    n_features = len(SIGNALS)

    X, y = build_dataset(TRAIN_NF, SIGNALS, WINDOW_SIZE, HORIZON)

    if y.ndim == 2:
        y = y.reshape(-1, HORIZON, n_features)

    X_tr, y_tr, X_val, y_val = train_val_split(X, y, VAL_SPLIT)

    lstm = LSTMForecaster(WINDOW_SIZE, n_features, horizon=HORIZON,
                          model_path=f"lstm_h{HORIZON}.keras")
    lstm.fit(X_tr, y_tr)

    gru = GRUForecaster(WINDOW_SIZE, n_features, horizon=HORIZON,
                        model_path=f"gru_h{HORIZON}.keras")
    gru.fit(X_tr, y_tr)

    y_pred = {
        "LSTM": lstm.predict_batch(X_val).reshape(-1, HORIZON, n_features),
        "GRU":  gru.predict_batch(X_val).reshape(-1, HORIZON, n_features),
    }

    results = {
        name: compute_metrics_multi(y_val, pred)
        for name, pred in y_pred.items()
    }

    df = pd.DataFrame(results).T
    df.to_csv(OUTPUT_DIR / "metrics_multi.csv")

    print(df)


if __name__ == "__main__":
    main()