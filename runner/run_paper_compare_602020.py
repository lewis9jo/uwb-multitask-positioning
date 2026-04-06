from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..paths import package_path
from . import run_paper_compare_701515 as base


DEFAULT_OUTPUT_ROOT = package_path("3_output", "runs", "paper_compare_602020")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classroom 60/20/20 full paper comparison models on new_bench_03."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory to write metrics, errors, checkpoints, and manifest.",
    )
    parser.add_argument("--seeds", default="42,43,44,45,46", help="Comma-separated seed list.")
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated model override. Defaults to the full paper model set.",
    )
    parser.add_argument("--profile", default="base", help="Feature profile to use.")
    parser.add_argument("--force-data", action="store_true", help="Rebuild dataset cache from raw files.")
    parser.add_argument(
        "--cache-name",
        default="dataset_cache_classroom_lineage_602020_compare",
        help="Dataset cache name under new_bench_03/1_data/processed.",
    )
    parser.add_argument(
        "--summary-name",
        default="paper_compare_metrics.csv",
        help="Per-seed metrics CSV name inside output-root.",
    )
    parser.add_argument(
        "--summary-by-model-name",
        default="paper_compare_summary.csv",
        help="Per-model mean/std summary CSV name inside output-root.",
    )
    parser.add_argument("--batch-size", type=int, default=96, help="Proposed model batch size.")
    parser.add_argument("--epochs", type=int, default=200, help="Proposed model epochs.")
    parser.add_argument("--lr", type=float, default=8e-4, help="Proposed model learning rate.")
    parser.add_argument("--weight-decay", type=float, default=2e-4, help="Proposed model weight decay.")
    parser.add_argument("--patience", type=int, default=45, help="Proposed model early stopping patience.")
    parser.add_argument("--min-epochs", type=int, default=60, help="Proposed model minimum epochs.")
    parser.add_argument("--cls-weight", type=float, default=2.5, help="Proposed model classification loss weight.")
    parser.add_argument("--conf-weight", type=float, default=0.7, help="Proposed model confidence loss weight.")
    parser.add_argument("--pos-weight", type=float, default=3.0, help="Proposed model position loss weight.")
    parser.add_argument("--nlos-boost", type=float, default=0.5, help="Proposed model extra position weighting for NLOS.")
    parser.add_argument(
        "--selection-metric",
        choices=("val_total", "val_mae", "train_total", "train_mae"),
        default="val_mae",
        help="Checkpoint selection metric for proposed models.",
    )
    parser.add_argument(
        "--progress-style",
        choices=("compact", "sakura", "quiet"),
        default="sakura",
        help="Progress display for proposed models only.",
    )
    parser.add_argument("--sakura-width", type=int, default=0, help="Optional fixed width for sakura rendering.")
    parser.add_argument("--sakura-height", type=int, default=0, help="Optional fixed height for sakura rendering.")
    parser.add_argument("--sakura-title", default="Paper Compare 60/20/20", help="Sakura title prefix.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    forwarded = [
        "run_paper_compare_701515",
        "--output-root",
        str(args.output_root),
        "--seeds",
        args.seeds,
        "--profile",
        args.profile,
        "--train-ratio",
        "0.6",
        "--val-ratio",
        "0.2",
        "--cache-name",
        args.cache_name,
        "--summary-name",
        args.summary_name,
        "--summary-by-model-name",
        args.summary_by_model_name,
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--patience",
        str(args.patience),
        "--min-epochs",
        str(args.min_epochs),
        "--cls-weight",
        str(args.cls_weight),
        "--conf-weight",
        str(args.conf_weight),
        "--pos-weight",
        str(args.pos_weight),
        "--nlos-boost",
        str(args.nlos_boost),
        "--selection-metric",
        args.selection_metric,
        "--progress-style",
        args.progress_style,
        "--sakura-title",
        args.sakura_title,
        "--model-group",
        "paper_full",
    ]
    if args.models.strip():
        forwarded.extend(["--models", args.models])
    if args.sakura_width > 0:
        forwarded.extend(["--sakura-width", str(args.sakura_width)])
    if args.sakura_height > 0:
        forwarded.extend(["--sakura-height", str(args.sakura_height)])
    if args.force_data:
        forwarded.append("--force-data")

    original_argv = sys.argv[:]
    try:
        sys.argv = forwarded
        base.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
