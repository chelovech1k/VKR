# dataset.py
from pathlib import Path
import numpy as np
import pandas as pd


def load_folder(folder_path, signals):
    folder = Path(folder_path)
    dfs = []
    for file in sorted(folder.rglob("*.csv")):
        df = pd.read_csv(file)
        if "time" in df.columns:
            df = df.sort_values("time").reset_index(drop=True)
        df = df[signals]
        dfs.append(df)
    return dfs


def create_windows(df, window_size, horizon=1):
    values = df.values
    X, y = [], []
    max_start = len(values) - window_size - horizon
    for i in range(max_start):
        X.append(values[i:i + window_size])
        if horizon == 1:
            y.append(values[i + window_size])
        else:
            y.append(values[i + window_size:i + window_size + horizon])
    return np.array(X), np.array(y)


def build_dataset(folder_path, signals, window_size, horizon=1):
    dfs = load_folder(folder_path, signals)
    X_all, y_all = [], []
    for df in dfs:
        X, y = create_windows(df, window_size, horizon=horizon)
        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)
    if len(X_all) == 0:
        return None, None
    X_all = np.vstack(X_all)
    y_all = np.vstack(y_all)
    return X_all, y_all


def flatten(X):
    return X.reshape(X.shape[0], -1)