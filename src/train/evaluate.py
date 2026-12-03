"""Held-out test evaluation and numerical reporting for 2D-CNN classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.outputs import model_output_directory, validate_model_name
from src.preprocessing.preprocess import PROJECT_ROOT, PreparedData, positive_integer


TEST_OUTPUT_DIR = PROJECT_ROOT / "output" / "test_output"
NUMERICAL_DIR = PROJECT_ROOT / "output" / "numerical"


@dataclass
class EvaluationResult:
    run_id: str
    predictions: pd.DataFrame
    metrics: dict
    predictions_path: Path
    metrics_path: Path
    numerical_paths: dict[str, Path] = field(default_factory=dict)


def calculate_classification_metrics(actual: np.ndarray, probabilities: np.ndarray,
                                     threshold: float = 0.5) -> dict:
    y_true = np.asarray(actual, dtype=np.int32).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if not len(y_true) or y_true.shape != probs.shape:
        raise ValueError("Actual labels and predicted probabilities must have matching, nonempty shapes.")
    if not np.isfinite(probs).all():
        raise ValueError("Predicted probabilities must be finite.")
    probs_clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    y_pred = (probs >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2

    return {
        "test_samples": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean() * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100.0) if both_classes else float((y_pred == y_true).mean() * 100.0),
        "precision": float(precision_score(y_true, y_pred, zero_division=0) * 100.0),
        "recall": float(recall_score(y_true, y_pred, zero_division=0) * 100.0),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0) * 100.0),
        "roc_auc": float(roc_auc_score(y_true, probs) * 100.0) if both_classes else None,
        "brier_score": float(np.mean((probs - y_true) ** 2)),
        "binary_cross_entropy": float(log_loss(y_true, probs_clipped, labels=[0, 1])),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def _group_accuracy_table(predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = predictions.groupby(column, sort=True)
    table = grouped.agg(
        segments=("actual", "size"),
        class_0_count=("actual", lambda s: int((s == 0).sum())),
        class_1_count=("actual", lambda s: int((s == 1).sum())),
        correct_count=("correct", "sum"),
        accuracy_percent=("correct", lambda s: float(s.mean() * 100.0)),
        mean_probability=("probability", "mean"),
        mean_total_rentals=("total_cnt", "mean"),
    )
    return table.reset_index()


def evaluate_model(model, data: PreparedData, metadata: dict,
                   output_dir: Path = TEST_OUTPUT_DIR,
                   batch_size: int | None = None, *,
                   numerical_dir: Path = NUMERICAL_DIR,
                   history: dict | None = None) -> EvaluationResult:
    name = validate_model_name(metadata["model_name"])
    batch_size = positive_integer(metadata["batch_size"] if batch_size is None else batch_size, "Batch size")

    chunks = []
    for start in range(0, len(data.test.y), batch_size):
        output = np.asarray(model(data.test.X[start:start + batch_size], training=False), dtype=np.float64)
        expected = min(batch_size, len(data.test.y) - start)
        if output.shape != (expected, 1):
            raise ValueError(f"Expected predictions with shape ({expected}, 1); got {output.shape}.")
        chunks.append(output)
    if not chunks:
        raise ValueError("No test segments are available for evaluation.")

    probs = np.concatenate(chunks, axis=0).reshape(-1)
    y_true = data.test.y.astype(np.int32)
    scores = calculate_classification_metrics(y_true, probs)

    test_meta = data.daily_summary.iloc[data.test.segment_indices].reset_index(drop=True)
    y_pred = (probs >= scores["threshold"]).astype(np.int32)
    class_names = {int(k): v for k, v in metadata["class_names"].items()}

    predictions = pd.DataFrame({
        "segment_index": data.test.segment_indices,
        "dteday": data.test.dates,
        "actual": y_true,
        "actual_label": [class_names[int(val)] for val in y_true],
        "predicted": y_pred,
        "predicted_label": [class_names[int(val)] for val in y_pred],
        "probability": probs,
        "correct": (y_pred == y_true).astype(np.int32),
        "season": test_meta["season"].to_numpy(),
        "weekday": test_meta["weekday"].to_numpy(),
        "max_weathersit": test_meta["max_weathersit"].to_numpy(),
        "total_cnt": test_meta["total_cnt"].to_numpy(),
        "peak_cnt": test_meta["peak_cnt"].to_numpy(),
        "anomaly_score": test_meta["anomaly_score"].to_numpy(),
    })

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    metrics = {
        "model_name": name,
        "evaluation_run": run_id,
        "task": metadata["task"],
        "mode": metadata["mode"],
        "encoding": metadata["encoding"],
        "encoding_label": metadata["encoding_label"],
        "image_size": metadata["image_size"],
        "channels": metadata["channels"],
        "kernel_size": metadata["kernel_size"],
        "filters": metadata["filters"],
        **scores,
    }

    target_dir = model_output_directory(output_dir, name)
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / f"{name}_{run_id}_predictions.csv"
    metrics_path = target_dir / f"{name}_{run_id}_metrics.json"
    result = EvaluationResult(run_id, predictions, metrics, csv_path, metrics_path)

    written = []
    try:
        with csv_path.open("x", encoding="utf-8", newline="") as handle:
            written.append(csv_path)
            predictions.to_csv(handle, index=False)
        with metrics_path.open("x", encoding="utf-8") as handle:
            written.append(metrics_path)
            json.dump(metrics, handle, indent=2, allow_nan=False)
            handle.write("\n")
        result.numerical_paths = save_numerical_results(
            result,
            encoding_stats=data.encoding_stats,
            history=history,
            output_dir=numerical_dir,
        )
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return result


def save_numerical_results(evaluation: EvaluationResult, *,
                           encoding_stats: dict[str, float] | None = None,
                           history: dict | None = None,
                           output_dir: Path = NUMERICAL_DIR) -> dict[str, Path]:
    name = validate_model_name(evaluation.metrics["model_name"])
    validate_model_name(evaluation.run_id)
    preds = evaluation.predictions.copy()

    tables: dict[str, pd.DataFrame] = {
        "classification_metrics": pd.DataFrame(
            {"metric": list(evaluation.metrics.keys()), "value": list(evaluation.metrics.values())}
        ),
        "confusion_matrix": pd.DataFrame([
            {"actual": 0, "predicted_0": evaluation.metrics["tn"], "predicted_1": evaluation.metrics["fp"]},
            {"actual": 1, "predicted_0": evaluation.metrics["fn"], "predicted_1": evaluation.metrics["tp"]},
        ]),
        "seasonal_performance": _group_accuracy_table(preds, "season"),
        "weekday_performance": _group_accuracy_table(preds, "weekday"),
    }
    if encoding_stats:
        tables["encoding_statistics"] = pd.DataFrame(
            {"feature": list(encoding_stats.keys()), "value": list(encoding_stats.values())}
        )
    if history and history.get("loss") and history.get("val_loss"):
        training = pd.DataFrame(history)
        training.insert(0, "epoch", np.arange(1, len(training) + 1))
        best_idx = int(np.argmin(np.asarray(history["val_loss"], dtype=float)))
        training["is_best_validation_epoch"] = training["epoch"] == (best_idx + 1)
        tables["training_history"] = training

    summary = {
        **evaluation.metrics,
        "first_test_date": str(preds["dteday"].iloc[0]),
        "last_test_date": str(preds["dteday"].iloc[-1]),
        "encoding_statistics": encoding_stats or {},
    }

    directory = model_output_directory(output_dir, name)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}_{evaluation.run_id}"
    paths = {key: directory / f"{prefix}_{key}.csv" for key in tables}
    paths["summary"] = directory / f"{prefix}_summary.json"

    written = []
    try:
        for key, table in tables.items():
            with paths[key].open("x", encoding="utf-8", newline="") as handle:
                written.append(paths[key])
                table.to_csv(handle, index=False)
        with paths["summary"].open("x", encoding="utf-8") as handle:
            written.append(paths["summary"])
            json.dump(summary, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return paths
