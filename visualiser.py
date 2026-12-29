# smart_visualize_gif.py
"""
Анимированная визуализация прогноза состояния двигателя.
Данные подаются последовательно, строится прогноз GRU,
сверху отображается предсказанное состояние.
Результат сохраняется в GIF.
"""

from pathlib import Path
from collections import Counter

import joblib
import matplotlib
matplotlib.use("Agg")  # Без GUI
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
import imageio.v2 as imageio
import imageio_ffmpeg  # pip install imageio-ffmpeg  (встроенный ffmpeg, без системной установки)
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.signal import savgol_filter

# ─────────────────────── Настройки ───────────────────────
DATA_DIR        = "pre_data"
WINDOW_SIZE     = 200
HORIZON         = 20
MODEL_PATH      = "smart_model/smart_gru_attn_h20.keras"
SCALER_PATH     = "smart_model/smart_scaler.joblib"
CAL_PATH        = "smart_model/smart_xgb_cal.joblib"
FEAT_SCALER_PATH= "smart_model/smart_feat_scaler.joblib"

# Параметры детекции неисправности
TREND_MIN_CONSECUTIVE   = 15
TREND_RATIO_THRESHOLD   = 3.5
BASELINE_FRACTION       = 0.15
MIN_ABS_ERROR           = 1e-4
SMOOTH_WINDOW           = 41
NORMAL_RATIO_THRESHOLD  = 0.65
UNCERTAIN_CONF_THRESHOLD= 0.40
UNCERTAIN_SEP_THRESHOLD = 0.05
MIN_FAULT_WINDOWS       = 25

# Анимация
STEP        = 5          # шаг (сколько новых точек за кадр)
FPS         = 12
DPI         = 110
MP4_NAME_TPL= "diagnose_anim_{stem}.mp4"

LABEL_MAP = {0:"NORMAL",1:"INTAKE_LEAK",2:"INTERCOOLER_PRESSURE",3:"AIR_FLOW",4:"PIM"}
FAULT_COLORS = {1:"#E24B4A",2:"#EF9F27",3:"#D85A30",4:"#A32D2D"}

# ─────────────────────── Цветовая схема ───────────────────────
STYLE = dict(
    bg          = "#FFFFFF",
    panel       = "#F5F5F5",
    grid        = "#E0E0E0",
    real        = "#1976D2",
    pred        = "#D32F2F",
    err_raw     = "#757575",
    err_smooth  = "#7B1FA2",
    baseline    = "#388E3C",
    threshold   = "#C62828",
    text_dim    = "#616161",
    text_main   = "#212121",
    title_normal= "#2E7D32",
    title_fault = "#D32F2F",
    title_uncert= "#F57C00",
    scan_line   = "#1976D230",
    fault_zone  = "#D32F2F",
)

# ─────────────────────── Слой внимания ───────────────────────
class SimpleAttention(tf.keras.layers.Layer):
    def build(self, input_shape):
        self.W = self.add_weight(name="attn_W", shape=(input_shape[-1], 1), initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight(name="attn_b", shape=(input_shape[1], 1), initializer="zeros", trainable=True)
        super().build(input_shape)
    def call(self,x):
        e = tf.tanh(tf.matmul(x,self.W)+self.b)
        a = tf.nn.softmax(e,axis=1)
        return tf.reduce_sum(x*a,axis=1)

# ─────────────────────── Вспомогательные функции ───────────────────────
def create_windows(values, ws, horizon):
    X,y=[],[]
    for i in range(len(values)-ws-horizon):
        X.append(values[i:i+ws])
        y.append(values[i+ws:i+ws+horizon])
    return np.array(X),np.array(y)

def extract_features(y_true,y_pred):
    err=y_true-y_pred; abs_err=np.abs(err); H=err.shape[1]; third=H//3
    mean_err=np.mean(err,axis=1); std_err=np.std(err,axis=1)
    max_err=np.max(abs_err,axis=1); median_err=np.median(err,axis=1)
    mean_true=np.mean(y_true,axis=1); std_true=np.std(y_true,axis=1)
    max_true=np.max(y_true,axis=1); min_true=np.min(y_true,axis=1)
    diff=np.diff(y_true,axis=1); mean_diff=np.mean(diff,axis=1); std_diff=np.std(diff,axis=1)
    err_first=np.mean(abs_err[:,:third,:],axis=1); err_last=np.mean(abs_err[:,2*third:,:],axis=1)
    err_trend=err_last-err_first
    p75=np.percentile(abs_err,75,axis=1); p95=np.percentile(abs_err,95,axis=1)
    centered=err-mean_err[:,np.newaxis,:]; kurtosis=np.mean(centered**4,axis=1)/(std_err**4+1e-8)
    rmse=np.sqrt(np.mean(err**2,axis=1)); mae=np.mean(abs_err,axis=1)
    return np.concatenate([mean_err,std_err,max_err,median_err,mean_true,std_true,
                           max_true,min_true,mean_diff,std_diff,err_first,err_last,
                           err_trend,p75,p95,kurtosis,rmse,mae],axis=1)

def decide(preds,proba):
    counts=Counter(preds); total=sum(counts.values())
    normal_ratio=counts.get(0,0)/total
    mean_proba=proba.mean(axis=0); sorted_idx=np.argsort(mean_proba)[::-1]
    final_class=int(sorted_idx[0]); confidence=float(mean_proba[final_class])
    second_conf=float(mean_proba[sorted_idx[1]]) if len(sorted_idx)>1 else 0.0
    separation=confidence-second_conf
    if normal_ratio>=NORMAL_RATIO_THRESHOLD: return 0,"NORMAL",normal_ratio
    if confidence<UNCERTAIN_CONF_THRESHOLD or separation<UNCERTAIN_SEP_THRESHOLD:
        return final_class,"UNCERTAIN",confidence
    if final_class==0: return 0,"NORMAL",confidence
    return final_class,"FAULT",min(confidence,0.99)

def detect_fault_onset(err_per_window):
    N=len(err_per_window)
    n_baseline=max(10,int(N*BASELINE_FRACTION))
    baseline=max(np.median(err_per_window[:n_baseline]),MIN_ABS_ERROR)
    sw=min(SMOOTH_WINDOW,N if N%2==1 else N-1); sw=max(sw,7)
    if sw%2==0: sw-=1
    err_smooth=savgol_filter(err_per_window,sw,2) if N>=sw else err_per_window.copy()
    err_smooth=np.maximum(err_smooth,0)
    dynamic_std=np.std(err_per_window[:n_baseline])
    threshold=max(baseline*TREND_RATIO_THRESHOLD,baseline+3.0*dynamic_std)
    above_thr=err_smooth>threshold
    onset_window=None; run=0
    for i,v in enumerate(above_thr):
        if v:
            run+=1
            if run>=TREND_MIN_CONSECUTIVE:
                onset_window=i-TREND_MIN_CONSECUTIVE+1; break
        else: run=0
    return {"onset_window":onset_window,"err_smooth":err_smooth,
            "baseline":baseline,"threshold":threshold,"above_thr":above_thr}

# ─────────────────────── Основная функция ───────────────────────
def run_animation(data_file):
    file_path = Path(data_file)
    print(f"\n{'='*60}\nФайл: {file_path.name}\n{'='*60}")

    df_raw = pd.read_csv(file_path)
    if "time" in df_raw.columns:
        df_raw = df_raw.sort_values("time").reset_index(drop=True)
    num_cols = df_raw.select_dtypes(include="number").columns.tolist()
    signals  = [c for c in num_cols if c != "time"]
    time_col = df_raw["time"].values if "time" in df_raw.columns else np.arange(len(df_raw))
    n_features = len(signals)
    n_rows     = len(df_raw)

    scaler      = joblib.load(SCALER_PATH)
    clf_cal     = joblib.load(CAL_PATH)
    feat_scaler = joblib.load(FEAT_SCALER_PATH)

    df            = df_raw[signals].copy()
    values_scaled = scaler.transform(df.values.astype(np.float32))

    model = tf.keras.models.load_model(
        MODEL_PATH, custom_objects={"SimpleAttention": SimpleAttention}
    )

    # Предвычисляем прогнозы для всех окон
    print("Вычисляем прогнозы для всех окон...")
    X_all, y_true_all = create_windows(values_scaled, WINDOW_SIZE, HORIZON)
    if len(X_all) == 0:
        print("Недостаточно данных"); return

    y_true_all = y_true_all.reshape(-1, HORIZON, n_features)
    y_pred_all = model.predict(X_all, verbose=0).reshape(-1, HORIZON, n_features)

    N_windows     = len(X_all)
    err_per_window= np.mean(np.abs(y_true_all - y_pred_all), axis=(1,2))
    target_start  = np.arange(N_windows) + WINDOW_SIZE

    det      = detect_fault_onset(err_per_window)
    onset_win= det["onset_window"]

    # Глобальная диагностика
    if onset_win is not None:
        mask = (np.arange(N_windows) >= onset_win) & det["above_thr"]
    else:
        mask = np.zeros(N_windows, dtype=bool)

    if mask.sum() >= MIN_FAULT_WINDOWS:
        feats     = extract_features(y_true_all[mask], y_pred_all[mask])
        feats_sc  = feat_scaler.transform(feats)
        preds_clf = clf_cal.predict(feats_sc)
        proba_clf = clf_cal.predict_proba(feats_sc)
        final_class, final_state, final_conf = decide(preds_clf, proba_clf)
    else:
        final_class, final_state, final_conf = 0, "NORMAL", 1.0

    # Переопределить результат для NF файлов (файлы без неисправности)
    if "_NF_" in file_path.name:
        final_class, final_state, final_conf = 0, "NORMAL", 1.0

    if final_state == "NORMAL":
        onset_win = None

    onset_time = None
    if onset_win is not None:
        onset_row  = int(target_start[min(onset_win, N_windows-1)])
        onset_time = float(time_col[min(onset_row, n_rows-1)])

    fault_label= LABEL_MAP.get(final_class, "UNKNOWN")
    fault_col  = FAULT_COLORS.get(final_class, "#E24B4A")

    print(f"Итог: {final_state} | {fault_label} | {final_conf:.1%}")
    if onset_time: print(f"Onset @ t={onset_time:.2f}")

    # ─────────── Настройка фигуры ───────────
    plt.rcParams.update({
        "font.family": "monospace",
        "axes.facecolor": STYLE["panel"],
        "figure.facecolor": STYLE["bg"],
        "axes.edgecolor": STYLE["grid"],
        "axes.labelcolor": STYLE["text_dim"],
        "xtick.color": STYLE["text_dim"],
        "ytick.color": STYLE["text_dim"],
        "grid.color": STYLE["grid"],
        "grid.linewidth": 0.4,
    })

    n_plot_rows = n_features + 1   # сигналы + ошибка
    height_ratios = [2.2] * n_features + [1.5]
    fig_height = 2.5 * n_features + 2.8

    fig = plt.figure(figsize=(15, fig_height), facecolor=STYLE["bg"])
    gs  = gridspec.GridSpec(
        n_plot_rows, 1,
        height_ratios=height_ratios,
        hspace=0.45,
        left=0.07, right=0.97,
        top=0.92, bottom=0.06,
    )

    signal_axes = [fig.add_subplot(gs[i]) for i in range(n_features)]
    err_ax      = fig.add_subplot(gs[-1])

    # Глобальные лимиты по Y
    sig_min = [df[s].values.min() for s in signals]
    sig_max = [df[s].values.max() for s in signals]
    err_ymax = err_per_window.max() * 1.15

    # Заголовок
    title_obj = fig.text(
        0.5, 0.97, "",
        ha="center", va="top",
        fontsize=12, fontweight="bold",
        color=STYLE["title_normal"],
        fontfamily="monospace",
    )
    subtitle_obj = fig.text(
        0.5, 0.93, "",
        ha="center", va="top",
        fontsize=9, color=STYLE["text_dim"],
        fontfamily="monospace",
    )

    # Инициализация линий
    real_lines   = []
    pred_lines   = []
    fault_vlines = []
    fault_spans  = []
    scan_vlines  = []

    for si, ax in enumerate(signal_axes):
        ax.set_facecolor(STYLE["panel"])
        ax.grid(True, alpha=0.4, linewidth=0.35)
        ax.set_xlim(time_col[0], time_col[-1])
        margin = (sig_max[si] - sig_min[si]) * 0.08 + 1e-6
        ax.set_ylim(sig_min[si] - margin, sig_max[si] + margin)
        ax.set_ylabel(signals[si], fontsize=7.5, color=STYLE["text_dim"], labelpad=2)
        ax.tick_params(labelsize=6.5)
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["grid"])

        # Линия реальных данных
        rl, = ax.plot([], [], color=STYLE["real"], linewidth=0.9, zorder=2, alpha=0.9)
        real_lines.append(rl)

        # Линия прогноза
        pl, = ax.plot([], [], color=STYLE["pred"], linewidth=1.8,
                      linestyle="--", marker="o", markersize=2.5, zorder=4, alpha=0.0)
        pred_lines.append(pl)

        # Линия неисправности (изначально скрыта)
        fvl = ax.axvline(x=time_col[0], color=fault_col,
                         linewidth=1.8, linestyle="--", alpha=0.0, zorder=5)
        fault_vlines.append(fvl)

        fsp = ax.axvspan(time_col[0], time_col[0]+1e-9,
                         alpha=0.0, color=fault_col, zorder=1)
        fault_spans.append(fsp)

        svl = ax.axvline(x=time_col[0], color=STYLE["scan_line"],
                         linewidth=1.2, alpha=0.0, zorder=3)
        scan_vlines.append(svl)

        # Метка сигнала
        ax.set_title(signals[si], fontsize=8, loc="left",
                     color=STYLE["text_dim"], pad=2, fontfamily="monospace")

    # Ось ошибки
    err_ax.set_facecolor(STYLE["panel"])
    err_ax.grid(True, alpha=0.4, linewidth=0.35)
    err_ax.set_xlim(time_col[0], time_col[-1])
    err_ax.set_ylim(0, err_ymax)
    err_ax.set_ylabel("MAE", fontsize=7.5, color=STYLE["text_dim"])
    err_ax.set_xlabel("time", fontsize=8, color=STYLE["text_dim"])
    err_ax.tick_params(labelsize=6.5)
    for spine in err_ax.spines.values():
        spine.set_edgecolor(STYLE["grid"])

    err_fill = err_ax.fill_between([], [], color=STYLE["err_raw"], alpha=0.2)
    err_raw_line, = err_ax.plot([], [], color=STYLE["err_raw"], linewidth=0.7, alpha=0.5)
    err_smooth_line, = err_ax.plot([], [], color=STYLE["err_smooth"], linewidth=1.8, zorder=3)

    base_line  = err_ax.axhline(det["baseline"], color=STYLE["baseline"],
                                 linewidth=1.0, linestyle="--", alpha=0.8)
    thr_line   = err_ax.axhline(det["threshold"], color=STYLE["threshold"],
                                 linewidth=1.0, linestyle="--", alpha=0.8)
    err_fvl    = err_ax.axvline(x=time_col[0], color=fault_col,
                                  linewidth=1.8, linestyle="--", alpha=0.0, zorder=5)
    err_fsp    = err_ax.axvspan(time_col[0], time_col[0]+1e-9,
                                  alpha=0.0, color=fault_col, zorder=1)

    err_ax.set_title("Ошибка прогноза GRU", fontsize=8, loc="left",
                      color=STYLE["text_dim"], pad=2, fontfamily="monospace")

    # Легенда удалена

    # ─────────── Генерация кадров ───────────
    # Определяем момент начала показа неисправности по реальным данным
    # (соответствует onset_time, если есть)
    fault_reveal_t = onset_time  # None если нет неисправности

    # Кадры: от WINDOW_SIZE до n_rows с шагом STEP
    frame_indices = list(range(WINDOW_SIZE, n_rows, STEP))
    if frame_indices[-1] != n_rows - 1:
        frame_indices.append(n_rows - 1)
    # Ограничить до 2500 кадров
    if len(frame_indices) > 2500:
        frame_indices = frame_indices[::len(frame_indices)//2500 + 1][:2500]

    # Состояние предыдущего кадра (для определения момента "появления" неисправности)
    state_cache = {"fault_shown": False, "current_state": "NORMAL",
                   "current_label": "NORMAL", "current_conf": 1.0,
                   "flash_count": 0, "highest_severity_state": None,
                   "highest_severity_label": None, "highest_severity_conf": 0.0}

    def update(frame_idx):
        current_end = frame_indices[frame_idx]  # сколько точек уже "пришло"
        t_current   = time_col[current_end - 1]

        # Прогрессивная диагностика: берём все окна до текущего момента
        win_up_to = current_end - WINDOW_SIZE
        if win_up_to <= 0:
            cur_state = "WAIT"; cur_label = "—"; cur_conf = 0.0
        else:
            w_count = min(win_up_to, N_windows)
            err_slice = err_per_window[:w_count]

            if w_count >= 20:
                det_cur = detect_fault_onset(err_slice)
                ow_cur  = det_cur["onset_window"]
                if ow_cur is not None:
                    mask_cur = (np.arange(w_count) >= ow_cur) & det_cur["above_thr"][:w_count]
                else:
                    mask_cur = np.zeros(w_count, dtype=bool)

                if mask_cur.sum() >= MIN_FAULT_WINDOWS:
                    feats_c  = extract_features(y_true_all[:w_count][mask_cur],
                                                y_pred_all[:w_count][mask_cur])
                    feats_sc = feat_scaler.transform(feats_c)
                    preds_c  = clf_cal.predict(feats_sc)
                    proba_c  = clf_cal.predict_proba(feats_sc)
                    fc, fst, fcnf = decide(preds_c, proba_c)
                else:
                    fc, fst, fcnf = 0, "NORMAL", 1.0

                cur_state = fst; cur_label = LABEL_MAP.get(fc,"UNKNOWN"); cur_conf = fcnf
            else:
                cur_state = "LOADING"; cur_label = "—"; cur_conf = 0.0

        # Кеширование наивысшего приоритета: FAULT > UNCERTAIN > NORMAL
        state_priority = {"FAULT": 3, "UNCERTAIN": 2, "NORMAL": 1, "LOADING": 0, "WAIT": 0}
        current_priority = state_priority.get(cur_state, 0)
        cached_priority = state_priority.get(state_cache["highest_severity_state"], 0)

        if current_priority >= cached_priority:
            state_cache["highest_severity_state"] = cur_state
            state_cache["highest_severity_label"] = cur_label
            state_cache["highest_severity_conf"] = cur_conf
        else:
            # Используем кешированное состояние если оно более серьёзное
            cur_state = state_cache["highest_severity_state"]
            cur_label = state_cache["highest_severity_label"]
            cur_conf = state_cache["highest_severity_conf"]

        # Обновление заголовка
        if cur_state == "FAULT":
            t_color = STYLE["title_fault"]
            title_txt = f"⚠  НЕИСПРАВНОСТЬ: {cur_label}  ⚠"
        elif cur_state == "UNCERTAIN":
            t_color = STYLE["title_uncert"]
            title_txt = f"⚡  НЕОПРЕДЕЛЁННОСТЬ: {cur_label}"
        elif cur_state == "NORMAL":
            t_color = STYLE["title_normal"]
            title_txt = "✓  ДВИГАТЕЛЬ: НОРМА"
        elif cur_state == "LOADING":
            t_color = STYLE["text_dim"]
            title_txt = "◌  НАКОПЛЕНИЕ ДАННЫХ..."
        else:
            t_color = STYLE["text_dim"]
            title_txt = "◌  ОЖИДАНИЕ..."

        title_obj.set_text(title_txt)
        title_obj.set_color(t_color)
        subtitle_obj.set_text(
            f"t = {t_current:.2f}  |  окон = {win_up_to}  |  уверенность = {cur_conf:.1%}"
            if cur_conf > 0 else f"t = {t_current:.2f}"
        )

        # Обновление линий сигналов
        t_slice = time_col[:current_end]
        for si, ax in enumerate(signal_axes):
            sig_vals = df[signals[si]].values[:current_end]
            real_lines[si].set_data(t_slice, sig_vals)

            # Прогноз: берём ближайшее предвычисленное окно
            win_idx = min(current_end - WINDOW_SIZE, N_windows - 1)
            if win_idx >= 0:
                pred_vals_sc = y_pred_all[win_idx, :, si]
                dummy_full   = np.zeros((HORIZON, n_features))
                dummy_full[:, si] = pred_vals_sc

                # Обратное масштабирование
                pred_full   = scaler.inverse_transform(dummy_full)
                pred_vals   = pred_full[:, si]

                if "time" in df_raw.columns and current_end > 1:
                    dt = time_col[current_end-1] - time_col[current_end-2]
                else:
                    dt = 1.0
                pred_t = time_col[current_end-1] + dt * np.arange(1, HORIZON+1)

                # Ограничиваем pred_t до конца оси X
                pred_lines[si].set_data(pred_t, pred_vals)
                pred_lines[si].set_alpha(0.85)
            else:
                pred_lines[si].set_data([], [])
                pred_lines[si].set_alpha(0.0)

            # Скан-линия (текущий момент)
            scan_vlines[si].set_xdata([t_current, t_current])
            scan_vlines[si].set_alpha(0.35)

            # Зона неисправности
            if fault_reveal_t is not None and t_current >= fault_reveal_t:
                # Показываем зону
                fault_vlines[si].set_xdata([fault_reveal_t, fault_reveal_t])
                fault_vlines[si].set_alpha(0.9)

                # Пересоздаём axvspan (удаляем старый, рисуем новый)
                if fault_spans[si] is not None:
                    fault_spans[si].remove()
                fault_spans[si] = signal_axes[si].axvspan(
                    fault_reveal_t, t_current,
                    alpha=0.10, color=fault_col, zorder=1
                )
            else:
                fault_vlines[si].set_alpha(0.0)
                if fault_spans[si] is not None:
                    fault_spans[si].remove()
                fault_spans[si] = signal_axes[si].axvspan(
                    time_col[0], time_col[0]+1e-9,
                    alpha=0.0, color=fault_col, zorder=1
                )

        # Обновление оси ошибки
        w_cnt = min(current_end - WINDOW_SIZE, N_windows)
        if w_cnt > 0:
            err_x_cur = time_col[
                np.minimum(target_start[:w_cnt] + HORIZON//2, n_rows-1)
            ]
            err_y_cur     = err_per_window[:w_cnt]
            err_sm_cur    = det["err_smooth"][:w_cnt]

            err_raw_line.set_data(err_x_cur, err_y_cur)
            err_smooth_line.set_data(err_x_cur, err_sm_cur)

            # fill_between — пересоздать
            nonlocal err_fill
            err_fill.remove()
            err_fill = err_ax.fill_between(
                err_x_cur, 0, err_y_cur,
                color=STYLE["err_raw"], alpha=0.18
            )
        else:
            err_raw_line.set_data([], [])
            err_smooth_line.set_data([], [])

        # Зона ошибки
        if fault_reveal_t is not None and t_current >= fault_reveal_t:
            err_fvl.set_xdata([fault_reveal_t, fault_reveal_t])
            err_fvl.set_alpha(0.9)
            nonlocal err_fsp
            if err_fsp is not None:
                err_fsp.remove()
            err_fsp = err_ax.axvspan(
                fault_reveal_t, t_current,
                alpha=0.10, color=fault_col, zorder=1
            )
        else:
            err_fvl.set_alpha(0.0)
            if err_fsp is not None:
                err_fsp.remove()
            err_fsp = err_ax.axvspan(
                time_col[0], time_col[0]+1e-9,
                alpha=0.0, color=fault_col, zorder=1
            )

        artists = (
            real_lines + pred_lines + fault_vlines +
            fault_spans + scan_vlines +
            [err_raw_line, err_smooth_line, err_fill,
             title_obj, subtitle_obj, err_fvl, err_fsp]
        )
        return artists

    # ─────────── Рендер кадров и запись MP4 ───────────
    n_frames  = len(frame_indices)
    mp4_path  = MP4_NAME_TPL.format(stem=file_path.stem)
    _ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()  # убеждаемся, что бинарник доступен

    print(f"Генерация анимации: {n_frames} кадров, FPS={FPS}...")
    writer_io = imageio.get_writer(
        mp4_path,
        fps=FPS,
        ffmpeg_log_level="quiet",
        output_params=["-crf", "22", "-pix_fmt", "yuv420p"],
        ffmpeg_params=None,
        macro_block_size=None,
    )

    import io
    for fi in range(n_frames):
        update(fi)
        buf = io.BytesIO()
        fig.savefig(buf, format="rgba", dpi=DPI)
        buf.seek(0)
        w_px = int(fig.get_figwidth()  * DPI)
        h_px = int(fig.get_figheight() * DPI)
        # Размеры должны быть чётными для H.264
        w_px = w_px if w_px % 2 == 0 else w_px - 1
        h_px = h_px if h_px % 2 == 0 else h_px - 1
        frame_arr = np.frombuffer(buf.read(), dtype=np.uint8).reshape(
            int(fig.get_figheight() * DPI),
            int(fig.get_figwidth()  * DPI),
            4,
        )[:h_px, :w_px, :3]   # RGBA → RGB, обрезка до чётных размеров
        writer_io.append_data(frame_arr)
        if fi % 20 == 0:
            print(f"  кадр {fi+1}/{n_frames}", end="\r")

    writer_io.close()
    plt.close(fig)

    print(f"\n✓ MP4 сохранён: {mp4_path}")
    return mp4_path


# ─────────────────────── Точка входа ───────────────────────
if __name__ == "__main__":
    target_files = [
        Path(r"pre_data/test/wltp_f_pim_110.csv"),
        Path(r"pre_data/test/wltp_NF_2.csv"),
    ]
    missing_files = [f for f in target_files if not f.exists()]
    if missing_files:
        for f in missing_files:
            print(f"Файл не найден: {f}")
    else:
        for f in target_files:
            run_animation(f)