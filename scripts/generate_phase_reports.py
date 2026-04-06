"""Generate Markdown tables and visualization figures for key benchmark phases."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE_CONFIG: Dict[str, Tuple[str, str]] = {
    "phase1_apple": ("Phase 1 – Apple-to-Apple", "동일한 20D 입력으로 모든 모델을 공정 비교합니다."),
    "phase2_native": ("Phase 2 – Native Input", "각 모델이 설계된 고유 입력(예: CIR, 8D 등)을 그대로 사용합니다."),
    "phase3_ablation": ("Phase 3 – Proposed Ablation", "Proposed 모델의 핵심 구성 요소를 하나씩 제거하며 기여도를 측정합니다."),
}

TABLE_COLUMNS = [
    ("MAE_mean", "MAE_std", "MAE (cm)"),
    ("RMSE_mean", "RMSE_std", "RMSE (cm)"),
    ("CEP50_mean", "CEP50_std", "CEP50 (cm)"),
    ("CEP95_mean", "CEP95_std", "CEP95 (cm)"),
    ("Accuracy_mean", "Accuracy_std", "Accuracy (%)"),
    ("F1Macro_mean", "F1Macro_std", "F1 Macro"),
    ("ConfidenceMean_mean", "ConfidenceMean_std", "Confidence"),
    ("TrainTimeSec_mean", "TrainTimeSec_std", "Train Time (s)"),
    ("InferTimeMS_mean", "InferTimeMS_std", "Infer Time (ms)"),
]

BAR_COLORS = {
    "MAE_mean": "#4c72b0",
    "RMSE_mean": "#dd8452",
    "Accuracy_mean": "#55a868",
}


def _format_number(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    value = float(value)
    abs_val = abs(value)
    if abs_val >= 100:
        return f"{value:.1f}"
    if abs_val >= 1:
        return f"{value:.2f}"
    if abs_val >= 0.1:
        return f"{value:.3f}"
    if abs_val >= 0.01:
        return f"{value:.4f}"
    return f"{value:.2e}"


def _format_metric(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "N/A"
    mean_str = _format_number(mean)
    if pd.isna(std) or float(std) == 0:
        return mean_str
    return f"{mean_str} +/- {_format_number(std)}"


def _format_label(model: str, profile: str) -> str:
    if not profile or profile.lower() == "base":
        return model
    return f"{model} ({profile})"


def _bar_plot(
    df: pd.DataFrame,
    metric_mean: str,
    metric_std: str,
    title: str,
    ylabel: str,
    out_path: Path,
    ylim: Tuple[float, float] | None = None,
) -> None:
    data = df[["label", metric_mean, metric_std]].dropna(subset=[metric_mean])
    if data.empty:
        return
    values = data[metric_mean].to_numpy()
    errs = data[metric_std].fillna(0.0).to_numpy()
    positions = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(12, 6))
    color = BAR_COLORS.get(metric_mean, "#4c72b0")
    ax.bar(positions, values, yerr=errs, color=color, alpha=0.85, capsize=4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions)
    ax.set_xticklabels(data["label"], rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    if ylim is not None:
        ax.set_ylim(*ylim)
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
    data = df[["label", x_col, y_col]].dropna()
    if data.empty:
        return
    if log_x:
        data = data[data[x_col] > 0]
        if data.empty:
            return

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(data[x_col], data[y_col], s=80, color="#c44e52", alpha=0.85)
    for _, row in data.iterrows():
        ax.annotate(row["label"], (row[x_col], row[y_col]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_x:
        ax.set_xscale("log")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_markdown_table(phase_key: str, title: str, description: str, df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{phase_key}.md"
    header_cols = ["Model", "Profile"] + [label for _, _, label in TABLE_COLUMNS]
    header = "| " + " | ".join(header_cols) + " |"
    separator = "| " + " | ".join(["---"] * len(header_cols)) + " |"

    lines = [
        f"# {title}",
        "",
        f"{description} (`summary.csv` phase = `{phase_key}`). 모든 값은 `mean +/- std` 형식으로 작성했고, 생략된 항목은 실험에서 제공되지 않았음을 의미합니다.",
        "",
        header,
        separator,
    ]

    for _, row in df.iterrows():
        profile = row.get("profile")
        profile_str = "-" if pd.isna(profile) or profile == "" else str(profile)
        cells = [row["model"], profile_str]
        for mean_col, std_col, _ in TABLE_COLUMNS:
            cells.append(_format_metric(row.get(mean_col), row.get(std_col)))
        lines.append("| " + " | ".join(cells) + " |")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _generate_figures(phase_key: str, df: pd.DataFrame, figures_root: Path) -> None:
    phase_dir = figures_root / phase_key
    phase_dir.mkdir(parents=True, exist_ok=True)

    _bar_plot(
        df,
        "MAE_mean",
        "MAE_std",
        f"{phase_key}: MAE by Model",
        "MAE (cm)",
        phase_dir / f"{phase_key}_mae.png",
    )
    _bar_plot(
        df,
        "RMSE_mean",
        "RMSE_std",
        f"{phase_key}: RMSE by Model",
        "RMSE (cm)",
        phase_dir / f"{phase_key}_rmse.png",
    )

    acc_data = df.dropna(subset=["Accuracy_mean"])
    ylim = (0, 100) if not acc_data.empty and acc_data["Accuracy_mean"].between(0, 100).all() else None
    _bar_plot(
        acc_data,
        "Accuracy_mean",
        "Accuracy_std",
        f"{phase_key}: Accuracy by Model",
        "Accuracy (%)",
        phase_dir / f"{phase_key}_accuracy.png",
        ylim=ylim,
    )

    _scatter_plot(
        df,
        "TrainTimeSec_mean",
        "MAE_mean",
        f"{phase_key}: Train Time vs MAE",
        "Train Time (s)",
        "MAE (cm)",
        phase_dir / f"{phase_key}_train_time_vs_mae.png",
    )
    _scatter_plot(
        df,
        "InferTimeMS_mean",
        "MAE_mean",
        f"{phase_key}: Inference Time vs MAE",
        "Infer Time (ms, log scale)",
        "MAE (cm)",
        phase_dir / f"{phase_key}_infer_time_vs_mae.png",
        log_x=True,
    )


def generate_reports(phases: Iterable[str] | None = None) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary_path = repo_root / "3_output" / "tables" / "summary.csv"
    table_dir = repo_root / "3_output" / "tables" / "phase_reports"
    figures_root = repo_root / "3_output" / "figures" / "phase_reports"

    df = pd.read_csv(summary_path)
    target_phases = phases or PHASE_CONFIG.keys()

    for phase_key in target_phases:
        if phase_key not in df["phase"].unique():
            print(f"[WARN] Phase '{phase_key}' not found in summary.csv; skipping.")
            continue
        phase_df = df[df["phase"] == phase_key].copy()
        if phase_df.empty:
            print(f"[WARN] Phase '{phase_key}' has no data; skipping.")
            continue

        phase_df["profile"] = phase_df["profile"].fillna("base")
        phase_df["label"] = phase_df.apply(lambda r: _format_label(r["model"], str(r["profile"])), axis=1)
        phase_df = phase_df.sort_values("MAE_mean", na_position="last").reset_index(drop=True)

        title, description = PHASE_CONFIG.get(phase_key, (phase_key, ""))
        _write_markdown_table(phase_key, title, description, phase_df, table_dir)
        _generate_figures(phase_key, phase_df, figures_root)
        print(f"[INFO] Generated outputs for {phase_key}")


if __name__ == "__main__":
    generate_reports()
