from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from dataset import create_windows
from gru import GRUForecaster


DATA_DIR = Path("pre_data")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

WINDOW_SIZE = 200
HORIZON = 20

MODEL_PATH = "gru_h20.keras"
CLF_PATH = "diagnostics_rf.joblib"


def get_label_from_path(file_path):
    name = file_path.name.lower()
    parts = {part.lower() for part in file_path.parts}

    if "nf" in parts:
        return 0

    fault_map = {
        "f_iml": 1,
        "f_pic": 2,
        "f_waf": 3,
        "f_pim": 4,
    }

    if "fault" in parts:
        for key, val in fault_map.items():
            if key in name:
                return val

    return -1


def detect_signals(folder):
    for f in sorted(folder.rglob("*.csv")):
        df = pd.read_csv(f)
        cols = df.select_dtypes(include="number").columns.tolist()
        return [c for c in cols if c != "time"]
    raise FileNotFoundError


def extract_features(y_true, y_pred):
    err = y_true - y_pred
    mean_err = np.mean(err, axis=1)
    std_err = np.std(err, axis=1)
    max_err = np.max(np.abs(err), axis=1)
    mean_true = np.mean(y_true, axis=1)
    return np.concatenate([mean_err, std_err, max_err, mean_true], axis=1)


def build_train_dataset(signals, model):
    X_all = []
    y_all = []

    for file_path in sorted(TRAIN_DIR.rglob("*.csv")):
        label = get_label_from_path(file_path)
        if label == -1:
            continue

        df = pd.read_csv(file_path)

        if "time" in df.columns:
            df = df.sort_values("time").reset_index(drop=True)

        df = df[signals]

        X, y = create_windows(df, WINDOW_SIZE, HORIZON)
        if len(X) == 0:
            continue

        n_features = len(signals)
        y = y.reshape(-1, HORIZON, n_features)

        y_pred = model.predict_batch(X).reshape(-1, HORIZON, n_features)

        feats = extract_features(y, y_pred)

        X_all.append(feats)
        y_all.append(np.full(len(feats), label))

    if not X_all:
        raise ValueError(
            f"No labeled training windows were created from {TRAIN_DIR}. "
            "Check the folder structure and label detection rules."
        )

    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)

    return X_all, y_all


def train_classifier(X, y):
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
    clf.fit(X, y)
    joblib.dump(clf, CLF_PATH)
    return clf


def evaluate(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred))


def run_inference(signals, model, clf):
    results = []

    for file_path in sorted(TEST_DIR.rglob("*.csv")):
        df = pd.read_csv(file_path)

        if "time" in df.columns:
            df = df.sort_values("time").reset_index(drop=True)

        df = df[signals]

        X, y = create_windows(df, WINDOW_SIZE, HORIZON)
        if len(X) == 0:
            continue

        n_features = len(signals)
        y = y.reshape(-1, HORIZON, n_features)

        y_pred = model.predict_batch(X).reshape(-1, HORIZON, n_features)

        feats = extract_features(y, y_pred)

        preds = clf.predict(feats)

        fault_ratio = (preds != 0).mean()

        state = "FAULT" if fault_ratio > 0.6 else "NORMAL"

        results.append({
            "file": file_path.name,
            "windows": len(preds),
            "fault_ratio": float(fault_ratio),
            "state": state
        })

    df_res = pd.DataFrame(results)

    print("\n=== TEST RESULTS ===")
    print(df_res)

    df_res.to_csv("test_results.csv", index=False)


def main():
    signals = detect_signals(TRAIN_DIR)
    n_features = len(signals)

    model = GRUForecaster(
        WINDOW_SIZE,
        n_features,
        horizon=HORIZON,
        model_path=MODEL_PATH
    )

    X, y = build_train_dataset(signals, model)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if Path(CLF_PATH).exists():
        clf = joblib.load(CLF_PATH)
    else:
        clf = train_classifier(X_train, y_train)

    evaluate(clf, X_test, y_test)

    run_inference(signals, model, clf)


if __name__ == "__main__":
    main()