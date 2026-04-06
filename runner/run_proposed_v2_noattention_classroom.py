from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from sakura_logger import SakuraCallback

from ..data.provider import DataProvider, SplitData
from ..models.base import BaseModel
from ..models.registry import create_model
from ..output.evaluator import Evaluator
from ..paths import package_path


MODEL_NAME = "Proposed_V2_NoAttention"
CLASSROOM_FILES = ("los.xlsx", "nlos_static.xlsx", "nlos_dynamic.xlsx")
DEFAULT_OUTPUT_ROOT = package_path("3_output", "runs", "proposed_v2_noattention_classroom")
RESULT_COLUMNS = [
    "timestamp",
    "phase",
    "model",
    "profile",
    "seed",
    "MAE",
    "RMSE",
    "CEP50",
    "CEP95",
    "Accuracy",
    "NLOSAccuracy",
    "F1Macro",
    "PrecisionMacro",
    "RecallMacro",
    "PerClassPrecision",
    "PerClassRecall",
    "PerClassF1",
    "PerClassSupport",
    "ConfusionMatrix",
    "ClassLabels",
    "MAEPerClass",
    "AccuracyPerClass",
    "ConfidenceMean",
    "TrainMAE",
    "ValMAE",
    "TrainAccuracy",
    "ValAccuracy",
    "TrainConfidence",
    "ValConfidence",
    "BestEpoch",
    "SelectionMetric",
    "BestSelectionValue",
    "TrainTimeSec",
    "InferTimeMS",
    "ParamK",
    "ModelSizeMB",
    "FLOPsM",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run new_bench_03 Proposed_V2_NoAttention on classroom-only data."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory to write metrics, errors, checkpoints, and manifest.",
    )
    parser.add_argument(
        "--seeds",
        default="42,43,44,45,46",
        help="Comma-separated seed list. Default matches the preserved lineage.",
    )
    parser.add_argument("--profile", default="base", help="Feature profile to use.")
    parser.add_argument("--batch-size", type=int, default=96, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=8e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=2e-4, help="Weight decay.")
    parser.add_argument("--patience", type=int, default=45, help="Early stopping patience.")
    parser.add_argument("--min-epochs", type=int, default=60, help="Minimum epochs before early stopping.")
    parser.add_argument("--cls-weight", type=float, default=2.5, help="Classification loss weight.")
    parser.add_argument("--conf-weight", type=float, default=0.7, help="Confidence loss weight.")
    parser.add_argument("--pos-weight", type=float, default=3.0, help="Position loss weight.")
    parser.add_argument("--nlos-boost", type=float, default=0.5, help="Extra position weighting for NLOS.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Point-wise temporal train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Point-wise temporal validation ratio.")
    parser.add_argument("--force-data", action="store_true", help="Rebuild dataset cache from raw files.")
    parser.add_argument(
        "--cache-name",
        default="dataset_cache_classroom_lineage",
        help="Dataset cache name under new_bench_03/1_data/processed.",
    )
    parser.add_argument(
        "--summary-name",
        default="classroom_metrics.csv",
        help="Main output CSV name inside output-root.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("val_total", "val_mae", "train_total", "train_mae"),
        default="val_total",
        help="Checkpoint selection metric. Use val_mae to favor stable regression over mixed total loss.",
    )
    parser.add_argument(
        "--progress-style",
        choices=("compact", "table", "sakura", "quiet"),
        default="compact",
        help="Terminal progress layout for epoch updates.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable live epoch progress output.",
    )
    parser.add_argument(
        "--sakura-width",
        type=int,
        default=0,
        help="Optional fixed width for sakura progress rendering. 0 means terminal width.",
    )
    parser.add_argument(
        "--sakura-height",
        type=int,
        default=0,
        help="Optional fixed height for sakura progress rendering. 0 means terminal height.",
    )
    parser.add_argument(
        "--sakura-title",
        default=MODEL_NAME,
        help="Title shown in sakura progress mode.",
    )
    return parser.parse_args()


def _resolve_output_root(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def _set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def _append_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in RESULT_COLUMNS})


def _stringify(value):
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist(), ensure_ascii=False)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def _write_history(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                ordered.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ordered)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _safe_float(value: object) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _fmt(value: object, digits: int = 2, suffix: str = "") -> str:
    value = _safe_float(value)
    if not math.isfinite(value):
        return "-"
    return f"{value:.{digits}f}{suffix}"


def _bar(epoch: int, total: int, width: int = 18) -> str:
    total = max(1, total)
    filled = min(width, int(round((epoch / total) * width)))
    return f"{'#' * filled}{'-' * (width - filled)}"


def _make_progress_callback(seed: int, total_seeds: int, style: str):
    def _callback(info: Dict[str, object]) -> None:
        if style == "quiet":
            return
        epoch = int(info.get("epoch", 0))
        epochs = int(info.get("epochs", 0))
        prefix = f"[seed {seed}/{total_seeds}][{epoch:03d}/{epochs:03d}]"
        improved = "*" if info.get("improved") else " "
        if style == "table":
            line = (
                f"{prefix}{improved} "
                f"train_mae={_fmt(info.get('train_mae_cm'), 2, 'cm')} "
                f"val_mae={_fmt(info.get('val_mae_cm'), 2, 'cm')} "
                f"val_acc={_fmt(info.get('val_accuracy'), 2, '%')} "
                f"best={_fmt(info.get('best_metric_value'), 4)} "
                f"pat={int(info.get('patience_counter', 0))}/{int(info.get('patience', 0))}"
            )
        else:
            line = (
                f"{prefix}{improved}[{_bar(epoch, epochs)}] "
                f"train {_fmt(info.get('train_mae_cm'), 2, 'cm')} "
                f"val {_fmt(info.get('val_mae_cm'), 2, 'cm')} "
                f"acc {_fmt(info.get('val_accuracy'), 2, '%')} "
                f"best {_fmt(info.get('best_metric_value'), 4)} "
                f"pat {int(info.get('patience_counter', 0))}/{int(info.get('patience', 0))}"
            )
        print(line, flush=True)

    return _callback


def _extract_features(bundle, split_name: str, profile: str) -> np.ndarray:
    split = getattr(bundle, split_name)
    if split is None:
        return np.zeros((0, 0), dtype=np.float32)
    if profile == "base":
        return split.X
    split_store = bundle.feature_store.get(split_name, {})
    return split_store.get(profile, split.X)


def _repack(original: SplitData, features: np.ndarray) -> SplitData:
    meta = {}
    if getattr(original, "meta", None):
        meta = {key: np.array(value, copy=True) for key, value in original.meta.items()}
    return SplitData(features.astype(np.float32), original.y_pos, original.y_class, meta)


def _count_parameters(model: BaseModel) -> Optional[int]:
    candidates = [model]
    for attr in ("state", "artifacts"):
        candidate = getattr(model, attr, None)
        if candidate is not None:
            candidates.append(candidate)
    for candidate in candidates:
        if isinstance(candidate, torch.nn.Module):
            return sum(p.numel() for p in candidate.parameters())
        if hasattr(candidate, "model") and isinstance(candidate.model, torch.nn.Module):
            return sum(p.numel() for p in candidate.model.parameters())
    return None


def _load_bundle(args: argparse.Namespace):
    provider = DataProvider(
        cache_name=args.cache_name,
        dataset_mode="classroom",
        file_whitelist=CLASSROOM_FILES,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    bundle = provider.prepare_once(force=args.force_data)
    return provider, bundle


def _build_model(
    args: argparse.Namespace,
    seed: int,
    input_dim: int,
    num_classes: int,
    output_root: Path,
    progress_callback=None,
) -> BaseModel:
    return create_model(
        MODEL_NAME,
        input_dim=input_dim,
        num_classes=num_classes,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_epochs=args.min_epochs,
        cls_weight=args.cls_weight,
        conf_weight=args.conf_weight,
        pos_weight=args.pos_weight,
        nlos_boost=args.nlos_boost,
        selection_metric=args.selection_metric,
        progress_callback=progress_callback,
        cache_dir=str(output_root / "checkpoints" / "classroom" / f"seed_{seed}"),
    )


def _build_progress_ui(args: argparse.Namespace, seed: int, total_seeds: int):
    if args.no_progress or args.progress_style == "quiet":
        return None, None
    if args.progress_style == "sakura":
        title = f"{args.sakura_title}  seed {seed}/{total_seeds}"
        ui = SakuraCallback(
            total_epochs=args.epochs,
            title=title,
            width=args.sakura_width or None,
            height=args.sakura_height or None,
        )
        return ui.progress_hook, ui
    return _make_progress_callback(seed, total_seeds, args.progress_style), None


def _evaluate_split(model: BaseModel, split: Optional[SplitData]) -> Dict[str, object]:
    if split is None or split.X.size == 0:
        return {
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "Accuracy": float("nan"),
            "F1Macro": float("nan"),
            "ConfidenceMean": float("nan"),
        }
    evaluator = Evaluator()
    output = model.predict(split.X)
    result = evaluator.evaluate(output, split.y_pos, split.y_class)
    return {
        "MAE": result.metrics.get("MAE", float("nan")),
        "RMSE": result.metrics.get("RMSE", float("nan")),
        "Accuracy": result.metrics.get("Accuracy", float("nan")),
        "F1Macro": result.metrics.get("F1Macro", float("nan")),
        "ConfidenceMean": result.metrics.get("ConfidenceMean", float("nan")),
    }


def _run_seed(args: argparse.Namespace, seed: int, bundle, output_root: Path, total_seeds: int) -> Dict[str, object]:
    _set_seed(seed)
    profile = args.profile
    train_split = _repack(bundle.train, _extract_features(bundle, "train", profile))
    val_split = _repack(bundle.val, _extract_features(bundle, "val", profile)) if bundle.val is not None else None
    test_split = _repack(bundle.test, _extract_features(bundle, "test", profile))

    input_dim = int(train_split.X.shape[1])
    num_classes = int(train_split.y_class.max() + 1) if train_split.y_class.size else 1
    progress_callback, progress_ui = _build_progress_ui(args, seed, total_seeds)
    model = _build_model(args, seed, input_dim, num_classes, output_root, progress_callback=progress_callback)
    if progress_ui is not None:
        progress_ui.on_train_begin(
            {
                "epoch": 0,
                "loss": None,
                "accuracy": None,
                "val_loss": None,
                "val_accuracy": None,
                "train_mae": None,
                "val_mae": None,
            }
        )

    t0 = time.perf_counter()
    if model.requires_fit:
        model.fit(train_split, val_split)
    train_time = time.perf_counter() - t0

    history = list(getattr(model, "training_history", []))
    if history:
        _write_history(output_root / "logs" / f"{MODEL_NAME}_seed{seed}_history.csv", history)

    t0 = time.perf_counter()
    output = model.predict(test_split.X)
    infer_time_ms = (time.perf_counter() - t0) / max(1, len(test_split.X)) * 1000.0

    evaluator = Evaluator()
    result = evaluator.evaluate(output, test_split.y_pos, test_split.y_class)

    error_dir = output_root / "errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    np.save(error_dir / f"{MODEL_NAME}_seed{seed}_errors.npy", result.errors_cm)

    confusion = result.metrics.get("ConfusionMatrix")
    if confusion:
        np.save(error_dir / f"{MODEL_NAME}_seed{seed}_confusion.npy", np.asarray(confusion, dtype=np.int64))

    param_count = _count_parameters(model)
    param_k = float("nan")
    model_size_mb = float("nan")
    if param_count is not None:
        param_k = param_count / 1000.0
        model_size_mb = (param_count * 4) / (1024.0 * 1024.0)

    split_metrics = {
        "train": _evaluate_split(model, train_split),
        "val": _evaluate_split(model, val_split),
        "test": {
            "MAE": result.metrics.get("MAE", float("nan")),
            "RMSE": result.metrics.get("RMSE", float("nan")),
            "Accuracy": result.metrics.get("Accuracy", float("nan")),
            "F1Macro": result.metrics.get("F1Macro", float("nan")),
            "ConfidenceMean": result.metrics.get("ConfidenceMean", float("nan")),
        },
    }
    best_epoch_info = dict(getattr(model, "best_epoch_info", {}))
    if progress_ui is not None:
        progress_ui.on_train_end(
            {
                "epoch": best_epoch_info.get("epoch", args.epochs),
                "final_accuracy": split_metrics["test"].get("Accuracy", float("nan")),
                "test_mae": split_metrics["test"].get("MAE", float("nan")),
                "best_epoch": best_epoch_info.get("epoch", ""),
            }
        )
    _write_json(
        output_root / "diagnostics" / f"{MODEL_NAME}_seed{seed}_split_metrics.json",
        {
            "seed": seed,
            "selection_metric": args.selection_metric,
            "best_epoch_info": best_epoch_info,
            "split_metrics": split_metrics,
        },
    )

    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "phase": "phase1_apple",
        "model": MODEL_NAME,
        "profile": profile,
        "seed": seed,
        "MAE": result.metrics.get("MAE", float("nan")),
        "RMSE": result.metrics.get("RMSE", float("nan")),
        "CEP50": result.metrics.get("CEP50", float("nan")),
        "CEP95": result.metrics.get("CEP95", float("nan")),
        "Accuracy": result.metrics.get("Accuracy", float("nan")),
        "NLOSAccuracy": result.metrics.get("NLOSAccuracy", float("nan")),
        "F1Macro": result.metrics.get("F1Macro", float("nan")),
        "PrecisionMacro": result.metrics.get("PrecisionMacro", float("nan")),
        "RecallMacro": result.metrics.get("RecallMacro", float("nan")),
        "PerClassPrecision": _stringify(result.metrics.get("PerClassPrecision", [])),
        "PerClassRecall": _stringify(result.metrics.get("PerClassRecall", [])),
        "PerClassF1": _stringify(result.metrics.get("PerClassF1", [])),
        "PerClassSupport": _stringify(result.metrics.get("PerClassSupport", [])),
        "ConfusionMatrix": _stringify(result.metrics.get("ConfusionMatrix", [])),
        "ClassLabels": _stringify(result.metrics.get("ClassLabels", [])),
        "MAEPerClass": _stringify(result.metrics.get("MAEPerClass", [])),
        "AccuracyPerClass": _stringify(result.metrics.get("AccuracyPerClass", [])),
        "ConfidenceMean": result.metrics.get("ConfidenceMean", float("nan")),
        "TrainMAE": split_metrics["train"].get("MAE", float("nan")),
        "ValMAE": split_metrics["val"].get("MAE", float("nan")),
        "TrainAccuracy": split_metrics["train"].get("Accuracy", float("nan")),
        "ValAccuracy": split_metrics["val"].get("Accuracy", float("nan")),
        "TrainConfidence": split_metrics["train"].get("ConfidenceMean", float("nan")),
        "ValConfidence": split_metrics["val"].get("ConfidenceMean", float("nan")),
        "BestEpoch": best_epoch_info.get("epoch", ""),
        "SelectionMetric": best_epoch_info.get("metric_name", args.selection_metric),
        "BestSelectionValue": best_epoch_info.get("metric_value", float("nan")),
        "TrainTimeSec": train_time,
        "InferTimeMS": infer_time_ms,
        "ParamK": param_k,
        "ModelSizeMB": model_size_mb,
        "FLOPsM": float("nan"),
    }
    if not args.no_progress:
        print(
            f"[seed {seed}] best_epoch={row['BestEpoch']} "
            f"train_mae={_fmt(row['TrainMAE'], 2, 'cm')} "
            f"val_mae={_fmt(row['ValMAE'], 2, 'cm')} "
            f"test_mae={_fmt(row['MAE'], 2, 'cm')}",
            flush=True,
        )
    return row


def main() -> None:
    args = _parse_args()
    output_root = _resolve_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    provider, bundle = _load_bundle(args)
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    rows = [_run_seed(args, seed, bundle, output_root, len(seeds)) for seed in seeds]
    csv_path = output_root / args.summary_name
    _append_rows(csv_path, rows)

    manifest = {
        "timestamp": datetime.utcnow().isoformat(),
        "model": MODEL_NAME,
        "dataset_mode": "classroom",
        "file_whitelist": list(CLASSROOM_FILES),
        "profile": args.profile,
        "seeds": seeds,
        "output_root": str(output_root),
        "summary_csv": str(csv_path),
        "cache_name": args.cache_name,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "min_epochs": args.min_epochs,
        "cls_weight": args.cls_weight,
        "conf_weight": args.conf_weight,
        "pos_weight": args.pos_weight,
        "nlos_boost": args.nlos_boost,
        "selection_metric": args.selection_metric,
        "progress_style": args.progress_style,
        "progress_enabled": not args.no_progress,
        "sakura_width": args.sakura_width,
        "sakura_height": args.sakura_height,
        "sakura_title": args.sakura_title,
        "bundle_metadata": bundle.metadata,
        "mae_average": float(np.mean([float(row["MAE"]) for row in rows])) if rows else float("nan"),
    }
    with (output_root / "run_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"summary={csv_path}")
    print(f"mae_avg={manifest['mae_average']}")
    print(f"seeds={len(rows)}")


if __name__ == "__main__":
    main()
