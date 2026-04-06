from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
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


CLASSROOM_FILES = ("los.xlsx", "nlos_static.xlsx", "nlos_dynamic.xlsx")
PAPER_SMALL_MODELS = ["Proposed_V2_NoAttention", "LSTM", "FC-SVM", "EKF"]
PAPER_FULL_MODELS = [
    "Proposed_V2_NoAttention",
    "LSTM",
    "FC-SVM",
    "EKF",
    "LS",
    "WLS",
    "LMKF",
    "PF",
    "BO-FDT",
    "CNN-MLP",
    "FCN-Att",
    "F-BERT",
    "DNN-EKF",
    "Att-LSTM",
]
DEFAULT_OUTPUT_ROOT = package_path("3_output", "runs", "paper_compare_701515")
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
SUMMARY_COLUMNS = [
    "model",
    "count",
    "MAE_mean",
    "MAE_std",
    "RMSE_mean",
    "RMSE_std",
    "Accuracy_mean",
    "Accuracy_std",
    "F1Macro_mean",
    "F1Macro_std",
    "CEP50_mean",
    "CEP50_std",
    "CEP95_mean",
    "CEP95_std",
    "TrainTimeSec_mean",
    "InferTimeMS_mean",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classroom 70/15/15 paper comparison models on new_bench_03."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory to write metrics, errors, checkpoints, and manifest.",
    )
    parser.add_argument(
        "--model-group",
        choices=("paper_small", "paper_full"),
        default="paper_small",
        help="Default comparison model set. paper_small matches the v3 figure overlay baselines.",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated model override. Example: Proposed_V2_NoAttention,LSTM,FC-SVM,EKF",
    )
    parser.add_argument("--seeds", default="42,43,44,45,46", help="Comma-separated seed list.")
    parser.add_argument("--profile", default="base", help="Feature profile to use.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Point-wise temporal train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Point-wise temporal validation ratio.")
    parser.add_argument("--force-data", action="store_true", help="Rebuild dataset cache from raw files.")
    parser.add_argument(
        "--cache-name",
        default="dataset_cache_classroom_701515_compare",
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
        default="val_total",
        help="Checkpoint selection metric for proposed models.",
    )
    parser.add_argument(
        "--progress-style",
        choices=("compact", "sakura", "quiet"),
        default="compact",
        help="Progress display for proposed models only.",
    )
    parser.add_argument("--sakura-width", type=int, default=0, help="Optional fixed width for sakura rendering.")
    parser.add_argument("--sakura-height", type=int, default=0, help="Optional fixed height for sakura rendering.")
    parser.add_argument("--sakura-title", default="Paper Compare 70/15/15", help="Sakura title prefix.")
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


def _write_rows(path: Path, rows: List[Dict[str, object]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def _write_history(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered: List[str] = []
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


def _select_models(args: argparse.Namespace) -> List[str]:
    if args.models.strip():
        return [item.strip() for item in args.models.split(",") if item.strip()]
    if args.model_group == "paper_full":
        return list(PAPER_FULL_MODELS)
    return list(PAPER_SMALL_MODELS)


def _load_bundle(args: argparse.Namespace):
    provider = DataProvider(
        cache_name=args.cache_name,
        dataset_mode="classroom",
        file_whitelist=CLASSROOM_FILES,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    return provider, provider.prepare_once(force=args.force_data)


def _build_progress_callback(model_name: str, seed: int, style: str):
    def _callback(info: Dict[str, object]) -> None:
        if style == "quiet":
            return
        epoch = int(info.get("epoch", 0))
        epochs = int(info.get("epochs", 0))
        improved = "*" if info.get("improved") else " "
        print(
            f"[{model_name}][seed {seed}]{improved}[{_bar(epoch, epochs)}] "
            f"{epoch:03d}/{epochs:03d} "
            f"train {_fmt(info.get('train_mae_cm'), 2, 'cm')} "
            f"val {_fmt(info.get('val_mae_cm'), 2, 'cm')} "
            f"acc {_fmt(info.get('val_accuracy'), 2, '%')} "
            f"best {_fmt(info.get('best_metric_value'), 4)}",
            flush=True,
        )

    return _callback


def _build_progress_ui(args: argparse.Namespace, model_name: str, seed: int):
    if not model_name.lower().startswith("proposed") or args.progress_style == "quiet":
        return None, None
    if args.progress_style == "sakura":
        ui = SakuraCallback(
            total_epochs=args.epochs,
            title=f"{args.sakura_title} | {model_name} | seed {seed}",
            width=args.sakura_width or None,
            height=args.sakura_height or None,
        )
        return ui.progress_hook, ui
    return _build_progress_callback(model_name, seed, args.progress_style), None


def _build_model(
    args: argparse.Namespace,
    model_name: str,
    seed: int,
    input_dim: int,
    num_classes: int,
    output_root: Path,
    progress_callback=None,
) -> BaseModel:
    cfg: Dict[str, object] = {"random_state": seed}
    if model_name.lower().startswith("proposed"):
        cfg.update(
            {
                "input_dim": input_dim,
                "num_classes": num_classes,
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
                "progress_callback": progress_callback,
                "cache_dir": str(output_root / "checkpoints" / model_name / f"seed_{seed}"),
            }
        )
    return create_model(model_name, **cfg)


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


def _summarize_by_model(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model"]), []).append(row)

    def _agg(values: List[float]) -> tuple[float, float]:
        valid = [value for value in values if math.isfinite(value)]
        if not valid:
            return float("nan"), float("nan")
        mean = float(np.mean(valid))
        std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
        return mean, std

    summaries: List[Dict[str, object]] = []
    for model_name, model_rows in grouped.items():
        metrics = {key: [_safe_float(row.get(key)) for row in model_rows] for key in ("MAE", "RMSE", "Accuracy", "F1Macro", "CEP50", "CEP95")}
        mae_mean, mae_std = _agg(metrics["MAE"])
        rmse_mean, rmse_std = _agg(metrics["RMSE"])
        acc_mean, acc_std = _agg(metrics["Accuracy"])
        f1_mean, f1_std = _agg(metrics["F1Macro"])
        cep50_mean, cep50_std = _agg(metrics["CEP50"])
        cep95_mean, cep95_std = _agg(metrics["CEP95"])
        train_time_mean, _ = _agg([_safe_float(row.get("TrainTimeSec")) for row in model_rows])
        infer_ms_mean, _ = _agg([_safe_float(row.get("InferTimeMS")) for row in model_rows])
        summaries.append(
            {
                "model": model_name,
                "count": len(model_rows),
                "MAE_mean": mae_mean,
                "MAE_std": mae_std,
                "RMSE_mean": rmse_mean,
                "RMSE_std": rmse_std,
                "Accuracy_mean": acc_mean,
                "Accuracy_std": acc_std,
                "F1Macro_mean": f1_mean,
                "F1Macro_std": f1_std,
                "CEP50_mean": cep50_mean,
                "CEP50_std": cep50_std,
                "CEP95_mean": cep95_mean,
                "CEP95_std": cep95_std,
                "TrainTimeSec_mean": train_time_mean,
                "InferTimeMS_mean": infer_ms_mean,
            }
        )
    summaries.sort(key=lambda item: (_safe_float(item["MAE_mean"]), item["model"]))
    return summaries


def _run_one(
    args: argparse.Namespace,
    model_name: str,
    seed: int,
    bundle,
    output_root: Path,
) -> Dict[str, object]:
    _set_seed(seed)
    profile = args.profile
    train_split = _repack(bundle.train, _extract_features(bundle, "train", profile))
    val_split = _repack(bundle.val, _extract_features(bundle, "val", profile)) if bundle.val is not None else None
    test_split = _repack(bundle.test, _extract_features(bundle, "test", profile))
    input_dim = int(train_split.X.shape[1])
    num_classes = int(train_split.y_class.max() + 1) if train_split.y_class.size else 1

    progress_callback, progress_ui = _build_progress_ui(args, model_name, seed)
    model = _build_model(args, model_name, seed, input_dim, num_classes, output_root, progress_callback=progress_callback)

    t0 = time.perf_counter()
    if model.requires_fit:
        model.fit(train_split, val_split)
    train_time = time.perf_counter() - t0

    history = list(getattr(model, "training_history", []))
    if history:
        _write_history(output_root / "logs" / f"{model_name}_seed{seed}_history.csv", history)

    t0 = time.perf_counter()
    output = model.predict(test_split.X)
    infer_time_ms = (time.perf_counter() - t0) / max(1, len(test_split.X)) * 1000.0

    evaluator = Evaluator()
    result = evaluator.evaluate(output, test_split.y_pos, test_split.y_class)

    error_dir = output_root / "errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    np.save(error_dir / f"{model_name}_seed{seed}_errors.npy", result.errors_cm)

    confusion = result.metrics.get("ConfusionMatrix")
    if confusion:
        np.save(error_dir / f"{model_name}_seed{seed}_confusion.npy", np.asarray(confusion, dtype=np.int64))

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
        output_root / "diagnostics" / f"{model_name}_seed{seed}_split_metrics.json",
        {
            "model": model_name,
            "seed": seed,
            "selection_metric": args.selection_metric if model_name.lower().startswith("proposed") else "",
            "best_epoch_info": best_epoch_info,
            "split_metrics": split_metrics,
        },
    )

    param_count = _count_parameters(model)
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "phase": "paper_compare_701515",
        "model": model_name,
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
        "SelectionMetric": best_epoch_info.get("metric_name", args.selection_metric if model_name.lower().startswith("proposed") else ""),
        "BestSelectionValue": best_epoch_info.get("metric_value", float("nan")),
        "TrainTimeSec": train_time,
        "InferTimeMS": infer_time_ms,
        "ParamK": param_count / 1000.0 if param_count is not None else float("nan"),
        "ModelSizeMB": (param_count * 4) / (1024.0 * 1024.0) if param_count is not None else float("nan"),
        "FLOPsM": float("nan"),
    }
    print(
        f"[{model_name}][seed {seed}] "
        f"train={_fmt(row['TrainMAE'], 2, 'cm')} "
        f"val={_fmt(row['ValMAE'], 2, 'cm')} "
        f"test={_fmt(row['MAE'], 2, 'cm')} "
        f"acc={_fmt(row['Accuracy'], 2, '%')}",
        flush=True,
    )
    return row


def main() -> None:
    args = _parse_args()
    output_root = _resolve_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    _, bundle = _load_bundle(args)
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    models = _select_models(args)

    rows: List[Dict[str, object]] = []
    for model_name in models:
        for seed in seeds:
            rows.append(_run_one(args, model_name, seed, bundle, output_root))

    raw_csv = output_root / args.summary_name
    summary_csv = output_root / args.summary_by_model_name
    _write_rows(raw_csv, rows, RESULT_COLUMNS)
    summary_rows = _summarize_by_model(rows)
    _write_rows(summary_csv, summary_rows, SUMMARY_COLUMNS)

    manifest = {
        "timestamp": datetime.utcnow().isoformat(),
        "phase": "paper_compare_701515",
        "dataset_mode": "classroom",
        "file_whitelist": list(CLASSROOM_FILES),
        "profile": args.profile,
        "models": models,
        "model_group": args.model_group,
        "seeds": seeds,
        "output_root": str(output_root),
        "raw_csv": str(raw_csv),
        "summary_by_model_csv": str(summary_csv),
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
        "bundle_metadata": bundle.metadata,
        "best_model_by_mae": summary_rows[0]["model"] if summary_rows else "",
    }
    _write_json(output_root / "run_manifest.json", manifest)

    print(f"raw={raw_csv}")
    print(f"summary={summary_csv}")
    print(f"models={len(models)}")
    print(f"seeds={len(seeds)}")


if __name__ == "__main__":
    main()
