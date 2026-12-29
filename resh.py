#resh.py
import os
import numpy as np
import joblib
from sklearn.svm import SVR

MAX_ROWS_PER_FILE = 10000


def subsample_per_file(X_flat, y, df_list, window_size, max_rows=MAX_ROWS_PER_FILE):

    selected = []
    offset = 0

    for df in df_list:
        n_windows = max(0, len(df) - window_size)
        take = min(n_windows, max_rows)
        idx = np.arange(offset, offset + take)
        selected.append(idx)
        offset += take

    selected = np.concatenate(selected)
    return X_flat[selected], y[selected]


class SVRForecaster:
    def __init__(self, window_size, n_features, model_path="resh.joblib"):
        self.window_size = window_size
        self.n_features = n_features
        self.model_path = model_path
        self.models = []

        if os.path.exists(self.model_path):
            self.models = joblib.load(self.model_path)

    def fit(self, X, y, df_list=None):
        if os.path.exists(self.model_path):
            self.models = joblib.load(self.model_path)
            return

        X_flat = X.reshape(X.shape[0], -1)

        print(f"Training SVR on {len(X_flat)} samples...")

        self.models = []
        for i in range(y.shape[1]):
            print(f"Fitting SVR for feature {i + 1}/{y.shape[1]}...")
            model = SVR(kernel="rbf")
            model.fit(X_flat, y[:, i])
            self.models.append(model)

        joblib.dump(self.models, self.model_path)

    def predict_next(self, window):
        window_flat = window.reshape(1, -1)
        preds = [m.predict(window_flat)[0] for m in self.models]
        return np.array(preds)

    def predict_batch(self, X):
        if not self.models:
            raise ValueError(f"No SVR models loaded from {self.model_path}")

        X_flat = X.reshape(X.shape[0], -1)
        preds = np.stack([m.predict(X_flat) for m in self.models], axis=1)
        return preds

    def predict_from_point(self, data, start_idx):
        window = data[start_idx:start_idx + self.window_size]
        return self.predict_next(window)

    def forecast(self, window, steps):
        window = window.copy()
        preds = []
        for _ in range(steps):
            pred = self.predict_next(window)
            preds.append(pred)
            window = np.vstack([window[1:], pred])
        return np.array(preds)