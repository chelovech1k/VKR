from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from dataset import create_windows
from lstm import LSTMForecaster
from gru import GRUForecaster
from resh import SVRForecaster


DATA_DIR = Path("pre_data/test")

MODEL_DIR_30  = Path("window_size30")
MODEL_DIR_200 = Path("window_size200")

WINDOW_30  = 30
WINDOW_200 = 200
HORIZON    = 20

SELECTED_FILES = [
    "wltp_f_pic_105.csv", "wltp_NF_2.csv", "wltp_f_waf_080.csv"
]

OUTPUT = Path("results_compare")
OUTPUT.mkdir(exist_ok=True)


def detect_signals(folder):
    for f in sorted(folder.rglob("*.csv")):
        df = pd.read_csv(f)
        cols = df.select_dtypes(include="number").columns.tolist()
        return [c for c in cols if c != "time"]
    raise FileNotFoundError


def load_selected(folder, signals):
    dfs = []
    for f in sorted(folder.rglob("*.csv")):
        if f.name in SELECTED_FILES:
            df = pd.read_csv(f)
            if "time" in df.columns:
                df = df.sort_values("time").reset_index(drop=True)
            df = df[signals]
            dfs.append((f.name, df))
    return dfs


def metrics(y_true, y_pred):
    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2":  r2_score(y_true, y_pred),
    }


def metrics_multi(y_true, y_pred):
    y_true_f = y_true.reshape(-1, y_true.shape[-1])
    y_pred_f = y_pred.reshape(-1, y_pred.shape[-1])

    mse = mean_squared_error(y_true_f, y_pred_f)
    mae = mean_absolute_error(y_true_f, y_pred_f)
    r2  = r2_score(y_true_f, y_pred_f)

    y_last_true = y_true[:, -1, :]
    y_last_pred = y_pred[:, -1, :]

    mse_last = mean_squared_error(y_last_true, y_last_pred)

    return {
        "MSE": mse,
        "MAE": mae,
        "R2": r2,
        "MSE_last": mse_last
    }



def main():
    signals = detect_signals(DATA_DIR)
    n_features = len(signals)

    dfs = load_selected(DATA_DIR, signals)

    if len(dfs) == 0:
        raise RuntimeError("No selected files found")

    results = []

    print("\nA) 1-step window=30")

    lstm30 = LSTMForecaster(WINDOW_30, n_features, model_path=MODEL_DIR_30 / "lstm.keras")
    gru30  = GRUForecaster(WINDOW_30, n_features, model_path=MODEL_DIR_30 / "gru.keras")
    svr30  = SVRForecaster(WINDOW_30, n_features, model_path=MODEL_DIR_30 / "resh.joblib")

    for name, df in dfs:
        X, y = create_windows(df, WINDOW_30)

        preds = {
            "LSTM": lstm30.predict_batch(X),
            "GRU":  gru30.predict_batch(X),
            "SVR":  svr30.predict_batch(X),
        }

        for model, yp in preds.items():
            m = metrics(y, yp)
            results.append({
                "setting": "1step_w30",
                "model": model,
                "file": name,
                **m
            })

    print("\nB) 1-step window=200")

    lstm200 = LSTMForecaster(WINDOW_200, n_features, model_path=MODEL_DIR_200 / "lstm.keras")
    gru200  = GRUForecaster(WINDOW_200, n_features, model_path=MODEL_DIR_200 / "gru.keras")
    svr200  = SVRForecaster(WINDOW_200, n_features, model_path=MODEL_DIR_200 / "resh.joblib")

    for name, df in dfs:
        X, y = create_windows(df, WINDOW_200)

        preds = {
            "LSTM": lstm200.predict_batch(X),
            "GRU":  gru200.predict_batch(X),
            "SVR":  svr200.predict_batch(X),
        }

        for model, yp in preds.items():
            m = metrics(y, yp)
            results.append({
                "setting": "1step_w200",
                "model": model,
                "file": name,
                **m
            })

    print("\nC) multi-step window=200 h=20")

    lstm_h20 = LSTMForecaster(WINDOW_200, n_features, horizon=HORIZON,
                             model_path=MODEL_DIR_200 / "lstm_h20.keras")

    gru_h20 = GRUForecaster(WINDOW_200, n_features, horizon=HORIZON,
                           model_path=MODEL_DIR_200 / "gru_h20.keras")

    for name, df in dfs:
        X, y = create_windows(df, WINDOW_200, horizon=HORIZON)

        y = y.reshape(-1, HORIZON, n_features)

        preds = {
            "LSTM": lstm_h20.predict_batch(X).reshape(-1, HORIZON, n_features),
            "GRU":  gru_h20.predict_batch(X).reshape(-1, HORIZON, n_features),
        }

        for model, yp in preds.items():
            m = metrics_multi(y, yp)
            results.append({
                "setting": "multistep_w200_h20",
                "model": model,
                "file": name,
                **m
            })



    df = pd.DataFrame(results)
    df.to_csv(OUTPUT / "compare_all.csv", index=False)

    summary = df.groupby(["setting", "model"]).mean(numeric_only=True).reset_index()
    summary.to_csv(OUTPUT / "summary.csv", index=False)

    print("\n=== SUMMARY ===")
    print(summary)


if __name__ == "__main__":
    main()