"""Generate phase1/base visualization figures from summary.csv."""
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _bar_plot(
    df: pd.DataFrame,
    metric_mean: str,
    metric_std: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    """Render a bar chart with optional error bars."""
    cols = ["model", metric_mean, metric_std]
    data = df[cols].dropna(subset=[metric_mean]).copy()
    if data.empty:
        return

    errs = data[metric_std].fillna(0.0).to_numpy()
    positions = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(positions, data[metric_mean], yerr=errs, color="#4c72b0", alpha=0.85, capsize=4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions)
    ax.set_xticklabels(data["model"], rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    log_x: bool = False,
) -> None:
    """Scatter plot with labels for each point."""
    data = df[["model", x_col, y_col]].dropna()
    if data.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(data[x_col], data[y_col], s=80, color="#c44e52", alpha=0.85)
    for _, row in data.iterrows():
        ax.annotate(
            row["model"],
            (row[x_col], row[y_col]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_x:
        ax.set_xscale("log")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _load_phase_summary(summary_path: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_path)
    mask = (df["phase"] == "phase1") & (df["profile"] == "base")
    phase_df = df.loc[mask].copy()
    if phase_df.empty:
        raise SystemExit("No rows found for phase1/base in summary.csv")
    return phase_df.sort_values("MAE_mean")


def main(out_dir: Optional[Path] = None) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary_path = repo_root / "3_output" / "tables" / "summary.csv"
    target_dir = out_dir or (repo_root / "3_output" / "figures" / "phase1_base_summary")
    target_dir.mkdir(parents=True, exist_ok=True)

    phase_df = _load_phase_summary(summary_path)

    _bar_plot(
        phase_df,
        "MAE_mean",
        "MAE_std",
        "Phase1 Base – MAE by Model",
        "MAE (cm)",
        target_dir / "phase1_base_mae.png",
    )
    _bar_plot(
        phase_df,
        "RMSE_mean",
        "RMSE_std",
        "Phase1 Base – RMSE by Model",
        "RMSE (cm)",
        target_dir / "phase1_base_rmse.png",
    )

    acc_df = phase_df.dropna(subset=["Accuracy_mean"])
    if not acc_df.empty:
        _bar_plot(
            acc_df,
            "Accuracy_mean",
            "Accuracy_std",
            "Phase1 Base – Accuracy by Model",
            "Accuracy (%)",
            target_dir / "phase1_base_accuracy.png",
        )

    _scatter_plot(
        phase_df,
        "TrainTimeSec_mean",
        "MAE_mean",
        "Phase1 Base – Train Time vs MAE",
        "Train Time (s)",
        "MAE (cm)",
        target_dir / "phase1_base_train_time_vs_mae.png",
    )
    _scatter_plot(
        phase_df,
        "InferTimeMS_mean",
        "MAE_mean",
        "Phase1 Base – Inference Time vs MAE",
        "Inference Time (ms, log scale)",
        "MAE (cm)",
        target_dir / "phase1_base_infer_time_vs_mae.png",
        log_x=True,
    )

    print(f"Saved figures to {target_dir}")


if __name__ == "__main__":
    main()
