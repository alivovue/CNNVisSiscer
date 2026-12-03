"""Validation-based 2D-CNN training, saved model bundles, and encoding benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd

from src.outputs import model_output_directory, validate_model_name
from src.preprocessing.encoding import (
    ENCODING_SPECS,
    pearson_feature_correlations,
    validate_encoding,
)
from src.preprocessing.preprocess import (
    DATASET_PATH,
    FEATURES,
    PROJECT_ROOT,
    TASKS,
    PreparedData,
    positive_integer,
    prepare_data,
)
from src.train.evaluate import NUMERICAL_DIR, calculate_classification_metrics
from src.train.model import build_model


MODEL_DIR = PROJECT_ROOT / "output" / "model"
SCHEMA_VERSION = 2
SEED = 42


@dataclass
class LoadedModel:
    model: object
    metadata: dict
    history: dict | None


@dataclass
class BenchmarkResult:
    run_name: str
    run_id: str
    task: str
    mode: str
    comparison_table: pd.DataFrame
    pearson_table: pd.DataFrame
    paths: dict[str, Path]


def artifact_paths(name: str, model_dir: Path = MODEL_DIR) -> dict[str, Path]:
    validate_model_name(name)
    directory = model_output_directory(model_dir, name)
    return {
        "model": directory / f"{name}.keras",
        "metadata": directory / f"{name}_metadata.json",
        "history": directory / f"{name}_history.json",
    }


def ensure_name_available(name: str, model_dir: Path = MODEL_DIR) -> None:
    directory = model_output_directory(model_dir, name)
    if directory.exists():
        raise FileExistsError(f"Model '{name}' already has saved artifacts. Choose a different name.")


def train_model(model, data: PreparedData, epochs: int = 40, batch_size: int = 32,
                verbose: int = 1) -> tuple[dict, dict]:
    positive_integer(epochs, "Epochs")
    positive_integer(batch_size, "Batch size")
    import tensorflow as tf

    stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    t_start = time.perf_counter()
    # Bound tf.data's thread pool on machines with many visible CPU cores.
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    training = tf.data.Dataset.from_tensor_slices((data.train.X, data.train.y)).batch(batch_size).with_options(options)
    validation = tf.data.Dataset.from_tensor_slices((data.validation.X, data.validation.y)).batch(batch_size).with_options(options)
    raw_history = model.fit(
        training,
        validation_data=validation,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=verbose,
        callbacks=[stopping, tf.keras.callbacks.TerminateOnNaN()],
    ).history
    training_seconds = float(time.perf_counter() - t_start)

    history = {key: [float(value) for value in values] for key, values in raw_history.items()}
    if not history.get("val_loss") or not history.get("loss"):
        raise ValueError("Training did not produce training and validation losses.")
    if not all(np.isfinite(values).all() for values in history.values()):
        raise ValueError("Training produced nonfinite losses or metrics; the model was not saved.")

    best = int(np.argmin(history["val_loss"]))
    summary = {
        "max_epochs": int(epochs),
        "completed_epochs": int(len(history["loss"])),
        "best_validation_epoch": int(best + 1),
        "best_validation_loss": float(history["val_loss"][best]),
        "best_validation_accuracy": float(history["val_accuracy"][best] * 100.0) if "val_accuracy" in history else None,
        "batch_size": int(batch_size),
        "early_stopping_patience": 10,
        "early_stopping_triggered": bool(stopping.stopped_epoch > 0),
        "training_seconds": training_seconds,
    }
    return history, summary


def save_bundle(model, data: PreparedData, name: str, kernel_size: int, filters: int,
                history: dict, summary: dict, model_dir: Path = MODEL_DIR,
                seed: int = SEED) -> dict:
    ensure_name_available(name, model_dir)
    paths = artifact_paths(name, model_dir)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    metadata = {
        **data.metadata,
        **summary,
        "schema_version": SCHEMA_VERSION,
        "model_name": name,
        "kernel_size": int(kernel_size),
        "filters": int(filters),
        "random_seed": int(seed),
        "history_path": paths["history"].name,
    }

    directory = paths["model"].parent
    directory.mkdir(exist_ok=False)
    reserved = []
    try:
        for path in paths.values():
            with path.open("xb"):
                pass
            reserved.append(path)
        model.save(paths["model"])
        paths["history"].write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        paths["metadata"].write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except BaseException:
        for path in reserved:
            path.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return metadata


def train_and_save(data: PreparedData, name: str, kernel_size: int = 3, filters: int = 16,
                   epochs: int = 40, batch_size: int = 32, model_dir: Path = MODEL_DIR,
                   seed: int = SEED, verbose: int = 1) -> LoadedModel:
    ensure_name_available(name, model_dir)
    model = build_model(
        image_size=data.metadata["image_size"],
        kernel_size=kernel_size,
        filters=filters,
        channels=data.metadata["channels"],
        seed=seed,
    )
    history, summary = train_model(model, data, epochs=epochs, batch_size=batch_size, verbose=verbose)
    metadata = save_bundle(model, data, name, kernel_size, filters, history, summary, model_dir=model_dir, seed=seed)
    return LoadedModel(model=model, metadata=metadata, history=history)


def list_models(model_dir: Path = MODEL_DIR) -> list[str]:
    root = Path(model_dir)
    if not root.is_dir():
        return []
    names = []
    for keras_path in sorted(root.glob("*/*.keras")):
        if not keras_path.is_file() or keras_path.parent.is_symlink() or keras_path.stem != keras_path.parent.name:
            continue
        meta_path = keras_path.parent / f"{keras_path.stem}_metadata.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if isinstance(meta, dict) and meta.get("schema_version") == SCHEMA_VERSION:
            names.append(keras_path.stem)
    return names


def load_bundle(name: str, model_dir: Path = MODEL_DIR) -> LoadedModel:
    paths = artifact_paths(name, model_dir)
    for kind in ("model", "metadata"):
        if not paths[kind].is_file():
            raise FileNotFoundError(f"Missing {kind} file: {paths[kind]}")
    try:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read model metadata: {exc}") from exc

    required = {
        "schema_version", "model_name", "dataset_path", "task", "mode", "features",
        "encoding", "paa_factor", "image_size", "channels", "kernel_size", "filters",
        "batch_size", "max_epochs", "completed_epochs", "best_validation_epoch",
        "best_validation_loss", "random_seed", "boundaries", "history_path", "dataset_quality",
    }
    if not isinstance(metadata, dict) or required.difference(metadata):
        raise ValueError("Model metadata is incomplete or malformed.")
    if metadata["schema_version"] != SCHEMA_VERSION or metadata["model_name"] != name:
        raise ValueError("Unsupported metadata schema version or mismatched model name.")
    if metadata["task"] not in TASKS or metadata["mode"] not in FEATURES:
        raise ValueError("Saved task or mode configuration is invalid.")
    validate_encoding(metadata["encoding"])

    import tensorflow as tf

    model = tf.keras.models.load_model(paths["model"], compile=False)
    expected_shape = (metadata["image_size"], metadata["image_size"], metadata["channels"])
    if tuple(model.input_shape[1:]) != expected_shape or model.output_shape[-1] != 1:
        raise ValueError("Saved 2D-CNN input/output dimensions disagree with its metadata.")

    history = None
    if paths["history"].is_file():
        try:
            history = json.loads(paths["history"].read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            warnings.warn(f"Training history is unavailable; skipping loss graph: {exc}", stacklevel=2)
    return LoadedModel(model=model, metadata=metadata, history=history)


def run_encoding_benchmark(path: Path = DATASET_PATH, *,
                           task: str = "workingday",
                           mode: str = "univariate",
                           encodings: list[str] | tuple[str, ...] | None = None,
                           paa_factor: int = 1,
                           kernel_size: int = 3,
                           filters: int = 16,
                           epochs: int = 35,
                           batch_size: int = 32,
                           seed: int = SEED,
                           run_name: str = "encoding_benchmark",
                           output_dir: Path = NUMERICAL_DIR,
                           verbose: int = 0,
                           report=print) -> BenchmarkResult:
    """Compare 2D image encodings with Conv2D accuracy and Pearson correlations."""
    selected = [validate_encoding(enc) for enc in (encodings or list(ENCODING_SPECS.keys()))]
    validate_model_name(run_name)

    rows = []
    for encoding in selected:
        data = prepare_data(
            path,
            task=task,
            mode=mode,
            encoding=encoding,
            paa_factor=paa_factor,
            report=lambda _: None,
        )
        model = build_model(
            image_size=data.metadata["image_size"],
            kernel_size=kernel_size,
            filters=filters,
            channels=data.metadata["channels"],
            seed=seed,
        )
        t_cnn_start = time.perf_counter()
        history, summary = train_model(model, data, epochs=epochs, batch_size=batch_size, verbose=verbose)
        train_probs = np.asarray(model(data.train.X, training=False), dtype=np.float64).reshape(-1)
        val_probs = np.asarray(model(data.validation.X, training=False), dtype=np.float64).reshape(-1)
        test_probs = np.asarray(model(data.test.X, training=False), dtype=np.float64).reshape(-1)
        cnn_seconds = float(time.perf_counter() - t_cnn_start)

        train_acc = float(((train_probs >= 0.5).astype(np.int32) == data.train.y).mean() * 100.0)
        val_acc = float(((val_probs >= 0.5).astype(np.int32) == data.validation.y).mean() * 100.0)
        test_scores = calculate_classification_metrics(data.test.y, test_probs)

        t_enc = float(data.metadata["encoding_seconds"])
        total_sec = t_enc + cnn_seconds
        saving_pct = (cnn_seconds / total_sec * 100.0) if total_sec > 0 else 0.0

        stats = data.encoding_stats
        row = {
            "encoding": encoding,
            "encoding_label": ENCODING_SPECS[encoding]["label"],
            "family": ENCODING_SPECS[encoding]["family"],
            "delta_mean": stats["delta_mean"],
            "delta_sd": stats["delta_sd"],
            "delta_count": stats["delta_count"],
            "intra_l2": stats["intra_l2"],
            "inter_l2": stats["inter_l2"],
            "delta_l2": stats["delta_l2"],
            "inter_intra_ratio": stats["inter_intra_ratio"],
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "test_accuracy": test_scores["accuracy"],
            "balanced_accuracy": test_scores["balanced_accuracy"],
            "f1_score": test_scores["f1_score"],
            "roc_auc": test_scores["roc_auc"],
            "completed_epochs": summary["completed_epochs"],
            "best_validation_epoch": summary["best_validation_epoch"],
            "ts_to_matrix_seconds": t_enc,
            "cnn_trial_seconds": cnn_seconds,
            "total_seconds": total_sec,
            "time_saving_percent": saving_pct,
        }
        rows.append(row)
        report(
            f"[{ENCODING_SPECS[encoding]['label']:16s}] "
            f"dMean={stats['delta_mean']:.4f} dSD={stats['delta_sd']:.4f} "
            f"dCount={stats['delta_count']:6.2f} dL2={stats['delta_l2']:5.2f} | "
            f"Test Acc={test_scores['accuracy']:6.2f}% (BAcc={test_scores['balanced_accuracy']:6.2f}%)"
        )

    comparison_df = pd.DataFrame(rows)
    pearson_df = pearson_feature_correlations(comparison_df, target_col="test_accuracy")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    directory = model_output_directory(output_dir, run_name)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{run_name}_{run_id}"
    paths = {
        "comparison": directory / f"{prefix}_encoding_comparison.csv",
        "pearson": directory / f"{prefix}_pearson_correlations.csv",
        "summary": directory / f"{prefix}_benchmark_summary.json",
    }

    summary_payload = {
        "run_name": run_name,
        "run_id": run_id,
        "task": task,
        "task_label": TASKS[task]["label"],
        "mode": mode,
        "paa_factor": paa_factor,
        "kernel_size": kernel_size,
        "filters": filters,
        "max_epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "encoding_statistics_split": "training",
        "best_encoding_by_test_accuracy": str(comparison_df.loc[comparison_df["test_accuracy"].idxmax(), "encoding"]),
        "best_test_accuracy": float(comparison_df["test_accuracy"].max()),
        "mean_ts_to_matrix_seconds": float(comparison_df["ts_to_matrix_seconds"].mean()),
        "mean_cnn_trial_seconds": float(comparison_df["cnn_trial_seconds"].mean()),
        "mean_time_saving_percent": float(comparison_df["time_saving_percent"].mean()),
        "pearson_correlations": pearson_df.to_dict(orient="records"),
    }

    written = []
    try:
        with paths["comparison"].open("x", encoding="utf-8", newline="") as handle:
            written.append(paths["comparison"])
            comparison_df.to_csv(handle, index=False)
        with paths["pearson"].open("x", encoding="utf-8", newline="") as handle:
            written.append(paths["pearson"])
            pearson_df.to_csv(handle, index=False)
        with paths["summary"].open("x", encoding="utf-8") as handle:
            written.append(paths["summary"])
            json.dump(summary_payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise

    return BenchmarkResult(
        run_name=run_name,
        run_id=run_id,
        task=task,
        mode=mode,
        comparison_table=comparison_df,
        pearson_table=pearson_df,
        paths=paths,
    )
