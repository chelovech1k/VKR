
from __future__ import annotations

import os
import random
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import pearsonr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[WARN] lightgbm не установлен, будет использован только XGBoost")

# ─────────────────────────── SEED ───────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ─────────────────────────── ПУТИ ───────────────────────────────────────────
DATA_DIR   = Path("pre_data")
TRAIN_DIR  = DATA_DIR / "train"
TEST_DIR   = DATA_DIR / "test"

# Загружаемые (уже обученные) артефакты
MODEL_PATH      = "smart_gru_attn_h20.keras"
SCALER_PATH     = "smart_scaler.joblib"

# Новые артефакты классификатора
CLF_OUT_PATH        = "smart_clf_v2.joblib"
CAL_OUT_PATH        = "smart_xgb_cal_v2.joblib"
FEAT_SCALER_OUT     = "smart_feat_scaler_v2.joblib"
THRESHOLDS_OUT      = "thresholds_v2.joblib"

# ─────────────────────────── ПАРАМЕТРЫ ──────────────────────────────────────
WINDOW_SIZE       = 200
HORIZON           = 20
BATCH_SIZE        = 256

# Порог ошибки для фильтрации окон fault-класса.
# Для NORMAL используются ВСЕ окна независимо от этого порога.
ERR_THRESHOLD_FAULT = 0.002   # снижено с 0.0045 — ловим слабые неисправности

LABEL_MAP = {
    0: "NORMAL",
    1: "INTAKE_LEAK",
    2: "INTERCOOLER_PRESSURE",
    3: "AIR_FLOW",
    4: "PIM",
}

# ─────────────────────────── СЛОЙ ВНИМАНИЯ (для загрузки модели) ────────────
class SimpleAttention(tf.keras.layers.Layer):
    def build(self, input_shape):
        self.W = self.add_weight(
            name="attn_W", shape=(input_shape[-1], 1),
            initializer="glorot_uniform", trainable=True,
        )
        self.b = self.add_weight(
            name="attn_b", shape=(input_shape[1], 1),
            initializer="zeros", trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(x * a, axis=1)


# ─────────────────────────── УТИЛИТЫ ────────────────────────────────────────
def detect_signals(folder: Path) -> list[str]:
    for f in sorted(folder.rglob("*.csv")):
        df   = pd.read_csv(f)
        cols = df.select_dtypes(include="number").columns.tolist()
        return [c for c in cols if c != "time"]
    raise FileNotFoundError("Нет CSV-файлов")


def get_label(path: Path) -> int:
    parts = [p.lower() for p in path.parts]
    name  = path.name.lower()
    if "nf" in parts:
        return 0
    fault_map = {"f_iml": 1, "f_pic": 2, "f_waf": 3, "f_pim": 4}
    for key, val in fault_map.items():
        if key in name:
            return val
    return -1


def get_test_label(path: Path) -> int:
    name = path.name.lower()
    if "nf" in name:
        return 0
    fault_map = {"f_iml": 1, "f_pic": 2, "f_waf": 3, "f_pim": 4}
    for key, val in fault_map.items():
        if key in name:
            return val
    return -1


def load_df(path: Path, signals: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)
    return df[signals].astype(np.float32)


def iter_windows_batch(values: np.ndarray, window_size: int, horizon: int, batch_size: int):
    max_start = len(values) - window_size - horizon
    for start in range(0, max_start, batch_size):
        end = min(start + batch_size, max_start)
        X = np.stack([values[i : i + window_size] for i in range(start, end)])
        y = np.stack([values[i + window_size : i + window_size + horizon] for i in range(start, end)])
        yield X.astype(np.float32), y.astype(np.float32)


# ─────────────────────────── РАСШИРЕННЫЕ ПРИЗНАКИ ───────────────────────────
def _autocorr_lag1(x: np.ndarray) -> np.ndarray:
    """
    Автокорреляция остатков при лаге 1.
    x: (N, H, F) -> (N, F)
    """
    mu   = np.mean(x, axis=1, keepdims=True)
    xc   = x - mu
    num  = np.mean(xc[:, :-1, :] * xc[:, 1:, :], axis=1)
    den  = np.mean(xc ** 2, axis=1) + 1e-8
    return num / den


def extract_features(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
) -> np.ndarray:
    """
    y_true, y_pred: (N, HORIZON, n_features)
    Возвращает:     (N, n_features * 22 + cross_feat_terms)
    """
    err     = y_true - y_pred          # (N, H, F)
    abs_err = np.abs(err)

    H     = err.shape[1]
    third = max(1, H // 3)

    # ── базовая статистика ошибки ──────────────────────────────────────────
    mean_err   = np.mean(err,     axis=1)   # (N, F)
    std_err    = np.std(err,      axis=1)
    max_err    = np.max(abs_err,  axis=1)
    median_err = np.median(err,   axis=1)
    p75_err    = np.percentile(abs_err, 75, axis=1)
    p95_err    = np.percentile(abs_err, 95, axis=1)
    rmse       = np.sqrt(np.mean(err ** 2, axis=1))
    mae        = np.mean(abs_err, axis=1)

    # ── форма ошибки ───────────────────────────────────────────────────────
    err_first  = np.mean(abs_err[:, :third,     :], axis=1)
    err_last   = np.mean(abs_err[:, 2*third:,   :], axis=1)
    err_trend  = err_last - err_first

    centered   = err - mean_err[:, np.newaxis, :]
    kurtosis   = np.mean(centered ** 4, axis=1) / (std_err ** 4 + 1e-8)

    def _skew(x):
        mu  = np.mean(x, axis=1, keepdims=True)
        sig = np.std(x,  axis=1, keepdims=True) + 1e-8
        return np.mean(((x - mu) / sig) ** 3, axis=1)

    skew_err   = _skew(err)
    autocorr   = _autocorr_lag1(err)     # новый признак

    # ── статистика истинного сигнала ───────────────────────────────────────
    mean_true  = np.mean(y_true, axis=1)
    std_true   = np.std(y_true,  axis=1)
    max_true   = np.max(y_true,  axis=1)
    min_true   = np.min(y_true,  axis=1)

    diff_true  = np.diff(y_true, axis=1)
    mean_diff  = np.mean(diff_true, axis=1)
    std_diff   = np.std(diff_true,  axis=1)

    # ── relative MAE: насколько ошибка велика относительно диапазона ──────
    # помогает обнаружить слабые неисправности на больших сигналах
    sig_range  = (max_true - min_true) + 1e-8   # (N, F)
    rel_mae    = mae / sig_range                  # (N, F)

    # ── rolling std change: резкое изменение волатильности ────────────────
    half   = H // 2
    std_h1 = np.std(y_true[:, :half,  :], axis=1)
    std_h2 = np.std(y_true[:, half:,  :], axis=1)
    std_change = std_h2 - std_h1                  # (N, F)

    # ── межсигнальные корреляционные признаки (глобальные скаляры) ────────
    # Среднее попарной корреляции предсказания и истины по всем парам сигналов
    cross_feats = []
    if n_features > 1:
        for fi in range(n_features):
            for fj in range(fi + 1, n_features):
                err_i = abs_err[:, :, fi]   # (N, H)
                err_j = abs_err[:, :, fj]

                # корреляция профилей ошибок между парой сигналов
                mu_i  = np.mean(err_i, axis=1, keepdims=True)
                mu_j  = np.mean(err_j, axis=1, keepdims=True)
                num   = np.mean((err_i - mu_i) * (err_j - mu_j), axis=1)
                den   = (np.std(err_i, axis=1) * np.std(err_j, axis=1)) + 1e-8
                cross_feats.append((num / den)[:, np.newaxis])   # (N, 1)

    parts = [
        mean_err,   std_err,    max_err,    median_err,
        p75_err,    p95_err,    rmse,       mae,
        err_first,  err_last,   err_trend,
        kurtosis,   skew_err,   autocorr,
        mean_true,  std_true,   max_true,   min_true,
        mean_diff,  std_diff,
        rel_mae,    std_change,
    ]
    if cross_feats:
        parts += cross_feats

    return np.concatenate(parts, axis=1)


# ─────────────────────────── РЕШЕНИЕ О КЛАССЕ ───────────────────────────────
def decide(
    preds: np.ndarray,
    proba: np.ndarray,
    thr: dict,
) -> tuple[int, str, float]:
    counts       = Counter(preds.tolist())
    total        = sum(counts.values())
    normal_ratio = counts.get(0, 0) / total

    mean_proba  = proba.mean(axis=0)
    sorted_idx  = np.argsort(mean_proba)[::-1]
    final_class = int(sorted_idx[0])
    confidence  = float(mean_proba[final_class])
    second_conf = float(mean_proba[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
    separation  = confidence - second_conf

    if normal_ratio >= thr["normal_ratio"]:
        return 0, "NORMAL", float(normal_ratio)

    if confidence < thr["conf"] or separation < thr["sep"]:
        return final_class, "UNCERTAIN", confidence

    if final_class == 0:
        return 0, "NORMAL", confidence

    return final_class, "FAULT", min(confidence, 0.99)


# ─────────────────────────── ПОДБОР ПОРОГОВ ─────────────────────────────────
def tune_thresholds(
    y_true_files: np.ndarray,
    preds_list:   list,
    proba_list:   list,
) -> tuple[dict, float]:
    best_thr   = None
    best_score = -1.0

    for nr in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        for cf in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            for sp in [0.05, 0.08, 0.10, 0.12, 0.15]:
                thr = {"normal_ratio": nr, "conf": cf, "sep": sp}
                y_pred = []
                for p, proba in zip(preds_list, proba_list):
                    counts       = Counter(p.tolist())
                    total        = sum(counts.values())
                    normal_ratio = counts.get(0, 0) / total
                    mean_proba   = proba.mean(axis=0)
                    sorted_idx   = np.argsort(mean_proba)[::-1]
                    fc           = int(sorted_idx[0])
                    conf         = float(mean_proba[fc])
                    sep          = conf - (float(mean_proba[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0)

                    if normal_ratio >= thr["normal_ratio"]:
                        y_pred.append(0)
                    elif conf < thr["conf"] or sep < thr["sep"]:
                        y_pred.append(fc)
                    elif fc == 0:
                        y_pred.append(0)
                    else:
                        y_pred.append(fc)

                score = f1_score(y_true_files, y_pred, average="macro", zero_division=0)
                if score > best_score:
                    best_score = score
                    best_thr   = thr

    return best_thr, best_score


# ─────────────────────────── ОСНОВНОЙ ПАЙПЛАЙН ──────────────────────────────
def main() -> None:
    print("=" * 60)
    print("  RETRAIN CLASSIFIER (GRU не трогается)")
    print("=" * 60)

    # ── загрузка GRU и скейлера ──────────────────────────────────────────
    print(f"\n[1] Загрузка GRU из {MODEL_PATH} ...")
    model  = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"SimpleAttention": SimpleAttention},
    )
    scaler = joblib.load(SCALER_PATH)

    signals    = detect_signals(TRAIN_DIR)
    n_features = len(signals)
    print(f"    Сигналы ({n_features}): {signals}")

    # ── сбор признаков по всем файлам train ──────────────────────────────
    print("\n[2] Генерация признаков ...")

    train_files = sorted(TRAIN_DIR.rglob("*.csv"))
    # test-файлы НЕ используем для обучения clf, только для финального теста

    feats_list, labels_list, file_ids = [], [], []

    for file_idx, fp in enumerate(train_files):
        label = get_label(fp)
        if label == -1:
            continue

        df     = load_df(fp, signals)
        values = scaler.transform(df.values)

        for Xb, yb in iter_windows_batch(values, WINDOW_SIZE, HORIZON, BATCH_SIZE):
            pred   = model.predict(Xb, verbose=0).reshape(-1, HORIZON, n_features)
            y_true = yb.reshape(-1, HORIZON, n_features)

            feats  = extract_features(y_true, pred, n_features)
            err    = np.mean(np.abs(y_true - pred), axis=(1, 2))

            if label == 0:
                # NORMAL: все окна
                mask = np.ones(len(err), dtype=bool)
            else:
                # FAULT: только окна с достаточной ошибкой
                mask = err > ERR_THRESHOLD_FAULT

            if mask.sum() == 0:
                continue

            feats_list.append(feats[mask])
            labels_list.append(np.full(mask.sum(), label, dtype=np.int64))
            file_ids.extend([file_idx] * int(mask.sum()))

    feats_all  = np.vstack(feats_list).astype(np.float32)
    labels_all = np.concatenate(labels_list)
    file_ids   = np.array(file_ids)

    dist = Counter(labels_all.tolist())
    print("    Распределение классов: " +
          " | ".join(f"{LABEL_MAP[k]}={v}" for k, v in sorted(dist.items())))

    # ── разбивка train / val (по файлам, не по окнам) ────────────────────
    unique_files  = np.unique(file_ids)
    file_labels   = np.array([
        labels_all[file_ids == fid][0] for fid in unique_files
    ])

    rng = np.random.RandomState(SEED)
    tr_files_list, va_files_list = [], []
    file_label_counts = Counter(file_labels.tolist())

    for cls, cls_count in sorted(file_label_counts.items()):
        cls_files = unique_files[file_labels == cls].copy()
        rng.shuffle(cls_files)

        if cls_count == 1:
            tr_files_list.append(int(cls_files[0]))
            print(
                f"    [WARN] Класс {LABEL_MAP.get(cls, cls)} имеет только 1 файл: "
                "он оставлен в train."
            )
            continue

        n_val = max(1, int(round(0.20 * cls_count)))
        n_val = min(n_val, cls_count - 1)  # в train должен остаться минимум 1 файл класса

        va_files_list.extend(cls_files[:n_val].tolist())
        tr_files_list.extend(cls_files[n_val:].tolist())

    tr_files = np.array(sorted(set(int(x) for x in tr_files_list)), dtype=unique_files.dtype)
    va_files = np.array(sorted(set(int(x) for x in va_files_list)), dtype=unique_files.dtype)

    if len(va_files) == 0:
        print(
            "    [WARN] Не удалось собрать отдельные val-файлы без потери классов в train. "
            "Для eval_set будет использован train."
        )
        va_files = tr_files

    tr_mask = np.isin(file_ids, tr_files)
    va_mask = np.isin(file_ids, va_files)

    X_tr, y_tr = feats_all[tr_mask], labels_all[tr_mask]
    X_va, y_va = feats_all[va_mask], labels_all[va_mask]

    feat_scaler = StandardScaler()
    X_tr_sc     = feat_scaler.fit_transform(X_tr)
    X_va_sc     = feat_scaler.transform(X_va)

    print(f"    train окна={len(X_tr)} | val окна={len(X_va)}")

    # ── обучение XGBoost ─────────────────────────────────────────────────
    print("\n[3] Обучение XGBoost ...")
    weights_tr = compute_sample_weight("balanced", y_tr)

    xgb = XGBClassifier(
        n_estimators     = 600,
        max_depth        = 6,
        learning_rate    = 0.04,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 3,
        objective        = "multi:softprob",
        num_class        = 5,
        eval_metric      = "mlogloss",
        early_stopping_rounds = 40,
        random_state     = SEED,
        verbosity        = 0,
    )
    xgb.fit(
        X_tr_sc, y_tr,
        sample_weight = weights_tr,
        eval_set      = [(X_va_sc, y_va)],
        verbose       = False,
    )

    xgb_cal = CalibratedClassifierCV(xgb, method="isotonic", cv="prefit")
    xgb_cal.fit(X_va_sc, y_va)

    # ── LightGBM (если установлен) ────────────────────────────────────────
    if HAS_LGB:
        print("[3b] Обучение LightGBM ...")
        lgb_clf = lgb.LGBMClassifier(
            n_estimators     = 600,
            max_depth        = 7,
            learning_rate    = 0.03,
            num_leaves       = 63,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            class_weight     = "balanced",
            objective        = "multiclass",
            num_class        = 5,
            random_state     = SEED,
            verbose          = -1,
        )
        lgb_clf.fit(
            X_tr_sc, y_tr,
            sample_weight = weights_tr,
            eval_set      = [(X_va_sc, y_va)],
            callbacks     = [lgb.early_stopping(40, verbose=False), lgb.log_evaluation(-1)],
        )
        lgb_cal = CalibratedClassifierCV(lgb_clf, method="isotonic", cv="prefit")
        lgb_cal.fit(X_va_sc, y_va)

    # ── ансамблевые вероятности ───────────────────────────────────────────
    def ensemble_proba(X_sc: np.ndarray) -> np.ndarray:
        p_xgb = xgb_cal.predict_proba(X_sc)
        if HAS_LGB:
            p_lgb = lgb_cal.predict_proba(X_sc)
            return 0.45 * p_xgb + 0.55 * p_lgb
        return p_xgb

    # ── быстрый отчёт на val ──────────────────────────────────────────────
    proba_va = ensemble_proba(X_va_sc)
    pred_va  = np.argmax(proba_va, axis=1)
    print("\n=== Val report (window-level) ===")
    print(classification_report(
        y_va, pred_va,
        labels=list(range(5)),
        target_names=[LABEL_MAP[i] for i in range(5)],
        zero_division=0,
    ))

    # ── подбор порогов на уровне файлов ──────────────────────────────────
    print("[4] Подбор порогов decide() на val-файлах ...")
    preds_list, proba_list, y_true_files = [], [], []

    for fid in va_files:
        idx = file_ids == fid
        if idx.sum() == 0:
            continue
        X_f    = feat_scaler.transform(feats_all[idx])
        p_f    = ensemble_proba(X_f)
        preds_f = np.argmax(p_f, axis=1)
        preds_list.append(preds_f)
        proba_list.append(p_f)
        y_true_files.append(int(labels_all[idx][0]))

    best_thr, thr_score = tune_thresholds(
        np.array(y_true_files), preds_list, proba_list,
    )
    print(f"    Лучшие пороги: {best_thr}  macro-F1={thr_score:.4f}")

    # ── финальное дообучение на ВСЕХ train данных ─────────────────────────
    print("\n[5] Финальное дообучение на всех train данных ...")
    X_all_sc     = feat_scaler.fit_transform(feats_all)
    weights_all  = compute_sample_weight("balanced", labels_all)

    xgb_final = XGBClassifier(
        n_estimators     = 600,
        max_depth        = 6,
        learning_rate    = 0.04,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 3,
        objective        = "multi:softprob",
        num_class        = 5,
        random_state     = SEED,
        verbosity        = 0,
    )
    xgb_final.fit(X_all_sc, labels_all, sample_weight=weights_all, verbose=False)
    xgb_final_cal = CalibratedClassifierCV(xgb_final, method="isotonic", cv="prefit")
    xgb_final_cal.fit(X_all_sc, labels_all)

    if HAS_LGB:
        lgb_final = lgb.LGBMClassifier(
            n_estimators     = 600,
            max_depth        = 7,
            learning_rate    = 0.03,
            num_leaves       = 63,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            class_weight     = "balanced",
            objective        = "multiclass",
            num_class        = 5,
            random_state     = SEED,
            verbose          = -1,
        )
        lgb_final.fit(X_all_sc, labels_all, sample_weight=weights_all)
        lgb_final_cal = CalibratedClassifierCV(lgb_final, method="isotonic", cv="prefit")
        lgb_final_cal.fit(X_all_sc, labels_all)

    # ── сохранение ────────────────────────────────────────────────────────
    # Сохраняем как единый объект-словарь для простоты загрузки в тест
    clf_bundle = {
        "xgb": xgb_final_cal,
        "lgb": lgb_final_cal if HAS_LGB else None,
        "has_lgb": HAS_LGB,
    }
    joblib.dump(clf_bundle,  CAL_OUT_PATH)
    joblib.dump(feat_scaler, FEAT_SCALER_OUT)
    joblib.dump(best_thr,    THRESHOLDS_OUT)

    print(f"\n[OK] Сохранено:")
    print(f"     {CAL_OUT_PATH}")
    print(f"     {FEAT_SCALER_OUT}")
    print(f"     {THRESHOLDS_OUT}")

    # ── быстрый тест на test-файлах ───────────────────────────────────────
    print("\n[6] Быстрый тест на pre_data/test/ ...")

    def run_file(fp: Path) -> dict:
        df     = load_df(fp, signals)
        values = scaler.transform(df.values)

        all_feats, all_err = [], []
        for Xb, yb in iter_windows_batch(values, WINDOW_SIZE, HORIZON, BATCH_SIZE):
            pred   = model.predict(Xb, verbose=0).reshape(-1, HORIZON, n_features)
            y_true = yb.reshape(-1, HORIZON, n_features)
            all_feats.append(extract_features(y_true, pred, n_features))
            all_err.append(np.mean(np.abs(y_true - pred), axis=(1, 2)))

        if not all_feats:
            return {"file": fp.name, "pred": "NO_DATA"}

        feats_f = np.vstack(all_feats)
        err_f   = np.concatenate(all_err)

        # используем все окна для классификации (порог только для маски fault)
        feats_sc = feat_scaler.transform(feats_f)
        p_xgb    = xgb_final_cal.predict_proba(feats_sc)
        if HAS_LGB:
            p_lgb = lgb_final_cal.predict_proba(feats_sc)
            proba = 0.45 * p_xgb + 0.55 * p_lgb
        else:
            proba = p_xgb

        preds    = np.argmax(proba, axis=1)
        fc, state, conf = decide(preds, proba, best_thr)

        return {
            "file"      : fp.name,
            "true"      : LABEL_MAP.get(get_test_label(fp), "?"),
            "predicted" : LABEL_MAP.get(fc, "?"),
            "state"     : state,
            "confidence": f"{conf:.1%}",
            "correct"   : LABEL_MAP.get(get_test_label(fp), "?") == LABEL_MAP.get(fc, "?"),
        }

    results = []
    for fp in sorted(TEST_DIR.rglob("*.csv")):
        r = run_file(fp)
        results.append(r)
        mark = "✓" if r.get("correct") else "✗"
        print(f"  {mark} {r['file']:<35} true={r['true']:<25} pred={r['predicted']:<25} {r['confidence']}")

    df_res = pd.DataFrame(results)
    acc    = df_res["correct"].mean() if "correct" in df_res.columns else None
    print(f"\n  Accuracy на test: {acc:.1%}" if acc is not None else "")
    df_res.to_csv("test_results_v2.csv", index=False)
    print("  Сохранено: test_results_v2.csv")

    print("\n✓ Готово!")


if __name__ == "__main__":
    main()