"""Chronological preparation of 24-hour Bike Sharing segments and 2D image encodings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from typing import Callable
from uuid import uuid4

import numpy as np
import pandas as pd

from src.outputs import model_output_directory
from src.preprocessing.encoding import (
    ENCODING_SPECS,
    dataset_encoding_statistics,
    encode_batch,
    validate_encoding,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "hour.csv"
PRE_RESULT_DIR = PROJECT_ROOT / "output" / "pre_result"

SEGMENT_HOURS = 24
TRAIN_DAYS = 455
VALIDATION_END_DAYS = 535

FEATURES = {
    "univariate": ["cnt"],
    "multivariate": ["cnt", "temp", "hum", "windspeed"],
}

TASKS = {
    "workingday": {
        "label": "Klasifikasi Pola Harian (Akhir Pekan/Libur vs Hari Kerja)",
        "class_names": {0: "Akhir Pekan / Libur", 1: "Hari Kerja"},
        "short_names": {0: "Holiday/Weekend", 1: "Workingday"},
    },
    "anomaly": {
        "label": "Deteksi Anomali Penyewaan (Normal vs Anomali Ekstrem)",
        "class_names": {0: "Normal", 1: "Anomali"},
        "short_names": {0: "Normal", 1: "Anomaly"},
    },
}


@dataclass
class SegmentSplit:
    X: np.ndarray
    raw_segments: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    segment_indices: np.ndarray


@dataclass
class PreparedData:
    frame: pd.DataFrame
    daily_summary: pd.DataFrame
    train: SegmentSplit
    validation: SegmentSplit
    test: SegmentSplit
    encoding_stats: dict[str, float]
    metadata: dict


def positive_integer(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return int(value)


def validate_task(task: str) -> str:
    key = task.strip().lower() if isinstance(task, str) else ""
    if key not in TASKS:
        raise ValueError(f"Task must be one of: {', '.join(TASKS)}.")
    return key


def load_dataset(path: Path = DATASET_PATH) -> tuple[pd.DataFrame, dict]:
    """Validate hour.csv without dropping observations, filling counts, or altering the CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Place the UCI hourly CSV at data/hour.csv.")

    contents = path.read_bytes()
    frame = pd.read_csv(BytesIO(contents))
    required = {"dteday", "hr", "workingday", "holiday", "weekday", "season", "weathersit", *FEATURES["multivariate"]}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise ValueError("Dataset contains no observations.")
    nulls = frame.isna().sum()
    if nulls.any():
        raise ValueError(f"Missing values cannot be safely filled: {nulls[nulls > 0].to_dict()}.")

    for column in frame.columns.difference(["dteday"]):
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Column '{column}' contains nonnumeric attributes.") from exc
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{column}' contains nonfinite attributes.")

    if ((frame.hr < 0) | (frame.hr > 23) | (frame.hr % 1 != 0)).any():
        raise ValueError("Hour values must be integers from 0 to 23.")
    for column in ("cnt", "casual", "registered"):
        if column in frame and (frame[column] < 0).any():
            raise ValueError(f"Negative rental counts in '{column}' are invalid.")
    if (frame.cnt % 1 != 0).any():
        raise ValueError("Rental counts must be whole numbers.")
    for column in ("temp", "hum", "windspeed", "atemp"):
        if column in frame and not frame[column].between(0, 1).all():
            raise ValueError(f"Normalized attribute '{column}' must be between 0 and 1.")

    try:
        dates = pd.to_datetime(frame.dteday, format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Column 'dteday' must contain valid YYYY-MM-DD dates.") from exc

    frame["timestamp"] = dates + pd.to_timedelta(frame.hr, unit="h")
    if frame.timestamp.duplicated().any():
        duplicates = frame.loc[frame.timestamp.duplicated(), "timestamp"].head(3).astype(str).tolist()
        raise ValueError(f"Duplicate hourly timestamps cannot be resolved safely: {duplicates}.")

    was_sorted = bool(frame.timestamp.is_monotonic_increasing)
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    diff_hours = frame.timestamp.diff().dropna().dt.total_seconds() / 3600.0
    gap_sizes = diff_hours[diff_hours > 1.0]
    quality = {
        "rows": len(frame),
        "unique_dates": int(frame.dteday.nunique()),
        "missing_values": 0,
        "duplicate_timestamps": 0,
        "input_was_sorted": was_sorted,
        "hourly_gaps": int(len(gap_sizes)),
        "missing_hours": int(np.round(gap_sizes - 1.0).sum()),
        "first_timestamp": frame.timestamp.iloc[0].isoformat(),
        "last_timestamp": frame.timestamp.iloc[-1].isoformat(),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }
    return frame, quality


def extract_complete_days(frame: pd.DataFrame) -> tuple[list[tuple[str, pd.DataFrame]], int]:
    """Keep only complete 24-hour calendar days (00:00..23:00) so pixel axes align to exact hours."""
    expected_hours = np.arange(SEGMENT_HOURS, dtype=np.int64)
    complete = []
    skipped_dates = 0
    for dteday, group in frame.groupby("dteday", sort=True):
        hours = group["hr"].to_numpy(dtype=np.int64)
        if len(group) == SEGMENT_HOURS and np.array_equal(hours, expected_hours):
            complete.append((str(dteday), group.reset_index(drop=True)))
        else:
            skipped_dates += 1
    if len(complete) < VALIDATION_END_DAYS + 10:
        raise ValueError(
            f"At least {VALIDATION_END_DAYS + 10} complete 24-hour days are required; found {len(complete)}."
        )
    return complete, skipped_dates


def _compute_causal_anomaly_profiles(days: list[tuple[str, pd.DataFrame]],
                                     warmup_train_days: int = 90,
                                     trailing_window: int = 90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build historical demand profiles; the first 60 training days use a 90-day warm-up.

    Validation/test references contain only earlier complete days. The training
    warm-up is retrospective and must not be described as an online detector.
    """
    warmup_limit = min(warmup_train_days, TRAIN_DAYS)
    relative_curves = []
    max_daytime_scores = []
    labels = []

    for idx, (_, group) in enumerate(days):
        wd = int(group["workingday"].iloc[0])
        ref_slice = days[max(0, idx - trailing_window):idx] if idx >= 60 else days[:warmup_limit]
        same_type = [item[1] for item in ref_slice if int(item[1]["workingday"].iloc[0]) == wd]
        if not same_type:
            same_type = [item[1] for item in days[:warmup_limit]]
        ref_df = pd.concat(same_type, ignore_index=True)
        grouped = ref_df.groupby("hr")["cnt"]
        median = grouped.median().reindex(range(SEGMENT_HOURS)).clip(lower=5.0).to_numpy(dtype=np.float64)
        iqr = (grouped.quantile(0.75) - grouped.quantile(0.25)).reindex(range(SEGMENT_HOURS)).clip(lower=5.0).to_numpy(dtype=np.float64)

        counts = group["cnt"].to_numpy(dtype=np.float64)
        standardized = (counts - median) / iqr
        # Experimental offset: MTF normal depends on this scale, unlike RPM/GAF.
        relative_curves.append(3.0 + standardized)
        daytime_score = float(np.max(np.abs(standardized[7:22])))
        max_daytime_scores.append(daytime_score)
        labels.append(int(daytime_score >= 2.2))

    return (
        np.stack(relative_curves).astype(np.float64),
        np.asarray(max_daytime_scores, dtype=np.float64),
        np.asarray(labels, dtype=np.int32),
    )


def split_boundaries(dates: np.ndarray, labels: np.ndarray) -> dict[str, dict]:
    boundaries = {}
    slices = (
        ("training", 0, TRAIN_DAYS),
        ("validation", TRAIN_DAYS, VALIDATION_END_DAYS),
        ("testing", VALIDATION_END_DAYS, len(dates)),
    )
    for name, start, stop in slices:
        sub_y = labels[start:stop]
        boundaries[name] = {
            "start": int(start),
            "stop": int(stop),
            "segments": int(stop - start),
            "first_date": str(dates[start]),
            "last_date": str(dates[stop - 1]),
            "class_0_count": int((sub_y == 0).sum()),
            "class_1_count": int((sub_y == 1).sum()),
        }
    return boundaries


def prepare_data(path: Path = DATASET_PATH, *,
                 task: str = "workingday",
                 mode: str = "univariate",
                 encoding: str = "rpm",
                 paa_factor: int = 1,
                 saved_metadata: dict | None = None,
                 report: Callable[[str], None] = print) -> PreparedData:
    task = validate_task(task)
    if mode not in FEATURES:
        raise ValueError("Mode must be 'univariate' or 'multivariate'.")
    encoding = validate_encoding(encoding)
    positive_integer(paa_factor, "PAA reduction factor")
    if paa_factor > SEGMENT_HOURS // 2:
        raise ValueError(f"PAA reduction factor must not exceed {SEGMENT_HOURS // 2}.")

    report("Loading dataset and validating hourly records without modifying hour.csv...")
    frame, quality = load_dataset(path)
    days, skipped_dates = extract_complete_days(frame)

    features = FEATURES[mode].copy()
    dates = np.array([item[0] for item in days], dtype="U10")
    rel_curves, anom_scores, anom_labels = _compute_causal_anomaly_profiles(days)
    wd_labels = np.array([int(item[1]["workingday"].iloc[0]) for item in days], dtype=np.int32)
    labels = wd_labels if task == "workingday" else anom_labels

    raw_list = []
    summary_rows = []
    for idx, (dteday, group) in enumerate(days):
        seg = group[features].to_numpy(dtype=np.float64)
        if task == "anomaly":
            # Replace raw volume with the causal relative-demand signal on channel 0 to isolate anomalies from annual trend.
            seg[:, 0] = rel_curves[idx]
        raw_list.append(seg)
        split_name = "training" if idx < TRAIN_DAYS else ("validation" if idx < VALIDATION_END_DAYS else "testing")
        summary_rows.append({
            "segment_index": idx,
            "dteday": dteday,
            "split": split_name,
            "workingday": int(group["workingday"].iloc[0]),
            "holiday": int(group["holiday"].iloc[0]),
            "weekday": int(group["weekday"].iloc[0]),
            "season": int(group["season"].iloc[0]),
            "max_weathersit": int(group["weathersit"].max()),
            "severe_weather_hours": int((group["weathersit"] >= 3).sum()),
            "total_cnt": int(group["cnt"].sum()),
            "peak_cnt": int(group["cnt"].max()),
            "anomaly_score": float(anom_scores[idx]),
            "label": int(labels[idx]),
        })

    raw_segments = np.stack(raw_list).astype(np.float32)
    daily_summary = pd.DataFrame(summary_rows)
    boundaries = split_boundaries(dates, labels)

    if saved_metadata is not None:
        if saved_metadata.get("dataset_quality", {}).get("sha256") != quality["sha256"]:
            raise ValueError("Dataset has changed since training (SHA-256 mismatch); original hour.csv is required.")
        for field_name, current in (
            ("task", task),
            ("mode", mode),
            ("encoding", encoding),
            ("paa_factor", paa_factor),
            ("features", features),
            ("boundaries", boundaries),
        ):
            if saved_metadata.get(field_name) != current:
                raise ValueError(f"Saved preprocessing field '{field_name}' disagrees with current configuration.")

    t_start = time.perf_counter()
    encoded = encode_batch(raw_segments, encoding=encoding, paa_factor=paa_factor)
    encoding_seconds = float(time.perf_counter() - t_start)

    image_size = int(encoded.shape[1])
    # Keep class-separation features independent of validation/test labels.
    encoding_stats = dataset_encoding_statistics(encoded[:TRAIN_DAYS], labels[:TRAIN_DAYS])

    splits = []
    for start, stop in ((0, TRAIN_DAYS), (TRAIN_DAYS, VALIDATION_END_DAYS), (VALIDATION_END_DAYS, len(days))):
        indices = np.arange(start, stop, dtype=np.int64)
        splits.append(
            SegmentSplit(
                X=encoded[start:stop],
                raw_segments=raw_segments[start:stop],
                y=labels[start:stop],
                dates=dates[start:stop],
                segment_indices=indices,
            )
        )
    train_split, val_split, test_split = splits

    metadata = {
        "dataset_path": str(Path(path).resolve()),
        "task": task,
        "task_label": TASKS[task]["label"],
        "class_names": {str(k): v for k, v in TASKS[task]["class_names"].items()},
        "mode": mode,
        "features": features,
        "encoding": encoding,
        "encoding_label": ENCODING_SPECS[encoding]["label"],
        "paa_factor": paa_factor,
        "segment_hours": SEGMENT_HOURS,
        "image_size": image_size,
        "channels": int(encoded.shape[-1]),
        "complete_days": len(days),
        "skipped_incomplete_dates": skipped_dates,
        "boundaries": boundaries,
        "dataset_quality": quality,
        "encoding_seconds": encoding_seconds,
        "encoding_statistics": encoding_stats,
        "encoding_statistics_split": "training",
        "anomaly_profile": {
            "trailing_complete_days": 90,
            "retrospective_training_warmup_days": 60,
            "warmup_reference_complete_days": 90,
            "signal_offset": 3.0,
            "daytime_hours_inclusive": [7, 21],
            "threshold": 2.2,
        },
        "samples": {
            "training": int(len(train_split.y)),
            "validation": int(len(val_split.y)),
            "testing": int(len(test_split.y)),
        },
    }

    report(
        f"Dataset: {quality['rows']:,} hourly rows across {quality['unique_dates']} dates; "
        f"{len(days)} complete 24-hour segments ({skipped_dates} incomplete dates skipped)."
    )
    report(
        f"Encoded {len(days)} segments into {image_size}x{image_size}x{encoded.shape[-1]} "
        f"{ENCODING_SPECS[encoding]['label']} images in {encoding_seconds:.3f}s."
    )
    for split_name, info in boundaries.items():
        report(
            f"{split_name.capitalize()}: {info['segments']} days ({info['first_date']} to {info['last_date']}), "
            f"class 0={info['class_0_count']}, class 1={info['class_1_count']}."
        )
    return PreparedData(
        frame=frame,
        daily_summary=daily_summary,
        train=train_split,
        validation=val_split,
        test=test_split,
        encoding_stats=encoding_stats,
        metadata=metadata,
    )


def save_preprocessed_data(data: PreparedData, model_name: str,
                           output_dir: Path = PRE_RESULT_DIR) -> dict[str, Path]:
    """Persist daily segment summary, encoded 2D tensors, and metadata without overwriting runs."""
    directory = model_output_directory(output_dir, model_name)
    directory.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    prefix = f"{model_name}_{run_id}"
    paths = {
        "segments": directory / f"{prefix}_daily_segments.csv",
        "windows": directory / f"{prefix}_encoded_images.npz",
        "metadata": directory / f"{prefix}_metadata.json",
    }

    arrays = {}
    for key, split in (("train", data.train), ("val", data.validation), ("test", data.test)):
        arrays[f"X_{key}"] = split.X
        arrays[f"raw_{key}"] = split.raw_segments
        arrays[f"y_{key}"] = split.y
        arrays[f"dates_{key}"] = split.dates
        arrays[f"segment_indices_{key}"] = split.segment_indices

    payload = {
        **data.metadata,
        "model_name": model_name,
        "preprocessing_run": run_id,
        "files": {key: path.name for key, path in paths.items()},
    }
    written = []
    try:
        with paths["segments"].open("x", encoding="utf-8", newline="") as handle:
            written.append(paths["segments"])
            data.daily_summary.to_csv(handle, index=False)
        with paths["windows"].open("xb") as handle:
            written.append(paths["windows"])
            np.savez_compressed(handle, **arrays)
        with paths["metadata"].open("x", encoding="utf-8") as handle:
            written.append(paths["metadata"])
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return paths
