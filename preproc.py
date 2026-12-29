# preproc.py
from pathlib import Path
from io import StringIO
import pandas as pd
from sklearn.preprocessing import RobustScaler
import joblib
import matplotlib.pyplot as plt

data_dir = Path("data")
output_dir = Path("pre_data")
train_dir = data_dir / "trainingdata"


def is_nf_file(file_path):
    return file_path.name.startswith("wltp_NF")


def save_corr_matrix_image(df: pd.DataFrame, image_path: Path, title: str):
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) < 2:
        return

    corr = df[num_cols].corr()

    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.index)

    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(image_path, dpi=180)
    plt.close(fig)


def save_before_after_plot(df_before, df_after, image_path, title):
    cols = [c for c in df_before.columns if c != "time" and c in df_after.columns]

    if not cols:
        return

    min_len = min(len(df_before), len(df_after))

    if "time" in df_before.columns:
        x = df_before["time"].iloc[:min_len]
    else:
        x = range(min_len)

    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 2 * len(cols)), sharex=True)

    if len(cols) == 1:
        axes = [axes]

    for i, col in enumerate(cols):
        axes[i].plot(x, df_before[col].iloc[:min_len], label="before", linewidth=1)
        axes[i].plot(x, df_after[col].iloc[:min_len], label="cleaned", linewidth=1)

        axes[i].set_title(col)
        axes[i].grid()

    axes[0].legend()
    axes[-1].set_xlabel("time")

    fig.suptitle(title)
    fig.tight_layout()

    image_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(image_path, dpi=150)
    plt.close()


def print_df_snapshot(df: pd.DataFrame, title: str):
    print(f"\n--- {title} ---")
    print("df.head():")
    print(df.head())
    print(f"df.shape: {df.shape}")
    print(f"df.columns: {list(df.columns)}")
    print("df.info():")
    buffer = StringIO()
    df.info(buf=buffer)
    print(buffer.getvalue(), end="")




train_dfs = []

for file_path in train_dir.rglob("*.csv"):
    if not is_nf_file(file_path):
        continue

    df = pd.read_csv(file_path)

    df = df.drop(columns=[c for c in ["ambient_pressure", "ambient_temperature"] if c in df.columns])

    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    train_dfs.append(df)

train_full = pd.concat(train_dfs, ignore_index=True)

num_cols = train_full.select_dtypes(include="number").columns.tolist()
fill_cols = [c for c in num_cols if c != "time"]

scaler = RobustScaler()
scaler.fit(train_full[fill_cols])

output_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(scaler, output_dir / "diplom_scaler.joblib")


for file_path in sorted(data_dir.rglob("*.csv")):
    print(f"{file_path.name}")

    df = pd.read_csv(file_path)
    df_before = df.copy()

    print_df_snapshot(df, f"{file_path.name} ")

    rel_path = file_path.relative_to(data_dir)

    save_corr_matrix_image(
        df,
        output_dir / "correlation_matrices" / f"{file_path.stem}_before.png",
        f"{file_path.stem} (before)"
    )

    df = df.drop(columns=[c for c in ["ambient_pressure", "ambient_temperature"] if c in df.columns])

    duplicates_found = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Найдено дубликатов: {duplicates_found}")

    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    num_cols = df.select_dtypes(include="number").columns.tolist()
    fill_cols = [c for c in num_cols if c != "time"]

    missing_before = int(df[fill_cols].isna().sum().sum()) if fill_cols else 0

    df[fill_cols] = df[fill_cols].ffill().bfill()
    missing_after_fill = int(df[fill_cols].isna().sum().sum()) if fill_cols else 0
    missing_replaced = missing_before - missing_after_fill
    print(f"Найдено пропусков: {missing_before}")

    outliers_found = 0
    for col in fill_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers_found += int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = df[col].clip(lower, upper)

    print(f"Найдено выбросов: {outliers_found}")

    df_before_scaling = df.copy()

    print_df_snapshot(df, f"{file_path.name} ")

    df[fill_cols] = scaler.transform(df[fill_cols])

    compare_plot_path = output_dir / "comparison_plots" / rel_path.parent / f"{file_path.stem}_before_after.png"
    save_before_after_plot(
        df_before,
        df_before_scaling,
        compare_plot_path,
        f"{file_path.stem} (before vs cleaned)"
    )

    save_corr_matrix_image(
        df,
        output_dir / "correlation_matrices" / f"{file_path.stem}_after.png",
        f"{file_path.stem} (after)"
    )

    source_split = rel_path.parts[0]

    if source_split == "trainingdata":
        if is_nf_file(file_path):
            out_path = output_dir / "train" / "NF" / file_path.name
        else:
            out_path = output_dir / "train" / "fault" / file_path.name

    elif source_split == "testdata":
        out_path = output_dir / "test" / file_path.name

    else:
        out_path = output_dir / file_path.name

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    if source_split == "trainingdata" and "time" in df.columns:
        time_numeric = pd.to_numeric(df["time"], errors="coerce")

        t0 = time_numeric.iloc[0]
        df_nf_part = df.loc[time_numeric <= t0 + 120].copy()

        if len(df_nf_part) > 0:
            nf_name = f"wltp_NF_{file_path.stem}.csv"
            nf_path = output_dir / "train" / "NF" / nf_name

            nf_path.parent.mkdir(parents=True, exist_ok=True)
            df_nf_part.to_csv(nf_path, index=False)

print("\nГотово!")