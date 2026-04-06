from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ..data.provider import DataProvider, SplitData
from ..models.registry import create_model
from ..output.evaluator import Evaluator


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare split-test vs full-dataset evaluation using saved Proposed_V2_NoAttention checkpoints."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Run directory containing run_manifest.json and checkpoints/.",
    )
    parser.add_argument(
        "--output-name",
        default="protocol_compare.csv",
        help="CSV filename to create inside run-root.",
    )
    return parser.parse_args()


def _load_manifest(run_root: Path) -> Dict[str, object]:
    with (run_root / "run_manifest.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_bundle(manifest: Dict[str, object]):
    provider = DataProvider(
        cache_name=str(manifest["cache_name"]),
        dataset_mode=str(manifest["dataset_mode"]),
        file_whitelist=tuple(manifest["file_whitelist"]),
        train_ratio=float(manifest["train_ratio"]),
        val_ratio=float(manifest["val_ratio"]),
    )
    bundle = provider.prepare_once(force=False)
    return provider, bundle


def _build_full_split(provider: DataProvider, bundle) -> SplitData:
    raw = provider._load_raw()
    filtered = provider._apply_filter(raw)
    return provider._build_split(
        filtered,
        scaler=bundle.scaler,
        encoder=bundle.label_encoder,
        fit_scaler=False,
        fit_encoder=False,
    )


def _load_model(run_root: Path, manifest: Dict[str, object], seed: int, input_dim: int, num_classes: int):
    cache_dir = run_root / "checkpoints" / "classroom" / f"seed_{seed}"
    model = create_model(
        str(manifest["model"]),
        input_dim=input_dim,
        num_classes=num_classes,
        batch_size=int(manifest["batch_size"]),
        epochs=int(manifest["epochs"]),
        lr=float(manifest["lr"]),
        weight_decay=float(manifest["weight_decay"]),
        patience=int(manifest["patience"]),
        min_epochs=int(manifest["min_epochs"]),
        cls_weight=float(manifest["cls_weight"]),
        conf_weight=float(manifest["conf_weight"]),
        pos_weight=float(manifest["pos_weight"]),
        nlos_boost=float(manifest["nlos_boost"]),
        cache_dir=str(cache_dir),
    )
    model.artifacts = model._init_state()
    ckpt = cache_dir / "ProposedV2NoAttentionModel" / f"proposed_best_c{num_classes}.pth"
    model.artifacts.model.load_state_dict(torch.load(ckpt, map_location=model.artifacts.device))
    return model


def _evaluate(model, split: SplitData) -> Dict[str, float]:
    output = model.predict(split.X)
    result = Evaluator().evaluate(output, split.y_pos, split.y_class)
    errors = result.errors_cm.astype(float)
    metrics = dict(result.metrics)
    metrics["Samples"] = int(len(errors))
    metrics["P99"] = float(np.percentile(errors, 99)) if errors.size else float("nan")
    metrics["MaxError"] = float(errors.max()) if errors.size else float("nan")
    metrics["ErrorsGT20"] = int((errors > 20).sum())
    metrics["ErrorsGT50"] = int((errors > 50).sum())
    return metrics


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "seed",
        "version",
        "samples",
        "MAE",
        "RMSE",
        "CEP50",
        "CEP95",
        "P99",
        "MaxError",
        "Accuracy",
        "F1Macro",
        "ErrorsGT20",
        "ErrorsGT50",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = _parse_args()
    run_root = args.run_root.resolve()
    manifest = _load_manifest(run_root)
    provider, bundle = _load_bundle(manifest)
    full_split = _build_full_split(provider, bundle)
    split_test = bundle.test
    num_classes = int(np.max(full_split.y_class) + 1) if full_split.y_class.size else 1

    rows: List[Dict[str, object]] = []
    for seed in manifest["seeds"]:
        model = _load_model(run_root, manifest, int(seed), int(split_test.X.shape[1]), num_classes)
        split_metrics = _evaluate(model, split_test)
        rows.append(
            {
                "seed": int(seed),
                "version": "split_test",
                "samples": split_metrics["Samples"],
                "MAE": split_metrics.get("MAE", float("nan")),
                "RMSE": split_metrics.get("RMSE", float("nan")),
                "CEP50": split_metrics.get("CEP50", float("nan")),
                "CEP95": split_metrics.get("CEP95", float("nan")),
                "P99": split_metrics.get("P99", float("nan")),
                "MaxError": split_metrics.get("MaxError", float("nan")),
                "Accuracy": split_metrics.get("Accuracy", float("nan")),
                "F1Macro": split_metrics.get("F1Macro", float("nan")),
                "ErrorsGT20": split_metrics.get("ErrorsGT20", 0),
                "ErrorsGT50": split_metrics.get("ErrorsGT50", 0),
            }
        )
        full_metrics = _evaluate(model, full_split)
        rows.append(
            {
                "seed": int(seed),
                "version": "full_dataset_eval",
                "samples": full_metrics["Samples"],
                "MAE": full_metrics.get("MAE", float("nan")),
                "RMSE": full_metrics.get("RMSE", float("nan")),
                "CEP50": full_metrics.get("CEP50", float("nan")),
                "CEP95": full_metrics.get("CEP95", float("nan")),
                "P99": full_metrics.get("P99", float("nan")),
                "MaxError": full_metrics.get("MaxError", float("nan")),
                "Accuracy": full_metrics.get("Accuracy", float("nan")),
                "F1Macro": full_metrics.get("F1Macro", float("nan")),
                "ErrorsGT20": full_metrics.get("ErrorsGT20", 0),
                "ErrorsGT50": full_metrics.get("ErrorsGT50", 0),
            }
        )

    out_path = run_root / args.output_name
    _write_csv(out_path, rows)
    print(f"comparison={out_path}")
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
