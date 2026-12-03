"""Two-dimensional image encodings and matrix statistics for hourly segments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr


MTF_BINS = (2, 4, 6, 8)
MTF_STRATEGIES = ("uniform", "quantile", "normal")

ENCODING_SPECS: dict[str, dict] = {
    "rpm": {
        "label": "RPM",
        "family": "rpm",
        "value_range": (-1.0, 1.0),
        "cmap": "viridis",
    },
    "gadf": {
        "label": "GADF",
        "family": "gaf",
        "kind": "gadf",
        "value_range": (-1.0, 1.0),
        "cmap": "rainbow",
    },
    "gasf": {
        "label": "GASF",
        "family": "gaf",
        "kind": "gasf",
        "value_range": (-1.0, 1.0),
        "cmap": "rainbow",
    },
    **{
        f"mtf_{strategy}_{bins}": {
            "label": f"MTF {strategy.capitalize()} {bins}",
            "family": "mtf",
            "strategy": strategy,
            "n_bins": bins,
            "value_range": (0.0, 1.0),
            "cmap": "rainbow",
        }
        for strategy in MTF_STRATEGIES
        for bins in MTF_BINS
    },
}


def validate_encoding(encoding: str) -> str:
    key = encoding.strip().lower() if isinstance(encoding, str) else ""
    if key not in ENCODING_SPECS:
        choices = ", ".join(ENCODING_SPECS)
        raise ValueError(f"Unsupported image encoding '{encoding}'. Choose one of: {choices}.")
    return key


def paa_reduce(series: np.ndarray, factor: int = 1) -> np.ndarray:
    """Piecewise Aggregate Approximation matching Chen and Shi (2019), Eq. (2)."""
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError("PAA reduction factor must be a positive integer.")
    values = np.asarray(series, dtype=np.float64).reshape(-1)
    if not len(values):
        raise ValueError("Time-series segment must not be empty.")
    if factor == 1:
        return values.copy()
    if factor > len(values):
        raise ValueError("PAA reduction factor must not exceed the segment length.")
    length = int(np.ceil(len(values) / factor))
    reduced = np.empty(length, dtype=np.float64)
    for idx in range(length):
        start = idx * factor
        stop = min((idx + 1) * factor, len(values))
        reduced[idx] = values[start:stop].mean()
    return reduced


def encode_rpm(series: np.ndarray, paa_factor: int = 1, *, gray_scale: bool = False) -> np.ndarray:
    """Encode a 1D series via Relative Position Matrix (Chen and Shi, 2019, Eq. 1-4)."""
    values = np.asarray(series, dtype=np.float64).reshape(-1)
    std = float(values.std(ddof=0))
    normalized = (values - values.mean()) / std if std > 1e-12 else np.zeros_like(values)
    reduced = paa_reduce(normalized, paa_factor)
    # M[i, j] = x_j - x_i treats timestamp i as the row reference point.
    matrix = reduced[None, :] - reduced[:, None]
    low, high = float(matrix.min()), float(matrix.max())
    if high <= low:
        return np.zeros_like(matrix)
    unit = (matrix - low) / (high - low)
    if gray_scale:
        return unit * 255.0
    return 2.0 * unit - 1.0


def encode_gaf(series: np.ndarray, kind: str = "gadf") -> np.ndarray:
    """Encode a 1D series via GADF or GASF (Rahadian et al., 2023, Eq. 1-4)."""
    if kind not in ("gadf", "gasf"):
        raise ValueError("GAF kind must be 'gadf' or 'gasf'.")
    values = np.asarray(series, dtype=np.float64).reshape(-1)
    low, high = float(values.min()), float(values.max())
    if high > low:
        scaled = np.clip(2.0 * (values - low) / (high - low) - 1.0, -1.0, 1.0)
    else:
        scaled = np.zeros_like(values)
    angles = np.arccos(scaled)
    if kind == "gadf":
        return np.sin(angles[:, None] - angles[None, :])
    return np.cos(angles[:, None] + angles[None, :])


def encode_mtf(series: np.ndarray, n_bins: int = 4, strategy: str = "uniform") -> np.ndarray:
    """Encode a 1D series via Markov Transition Field (Rahadian et al., 2023, Eq. 5-7)."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("MTF n_bins must be an integer >= 2.")
    if strategy not in MTF_STRATEGIES:
        raise ValueError(f"MTF strategy must be one of {MTF_STRATEGIES}.")
    values = np.asarray(series, dtype=np.float64).reshape(-1)
    low, high = float(values.min()), float(values.max())
    if high <= low:
        bins = np.zeros(len(values), dtype=np.int64)
        effective_bins = 1
    elif strategy == "uniform":
        edges = np.linspace(low, high, n_bins + 1)[1:-1]
        bins = np.digitize(values, edges, right=False)
        effective_bins = int(n_bins)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        bins = np.digitize(values, edges, right=False)
        effective_bins = len(edges) + 1
    else:
        # Match pyts strategy='normal': standard normal quantile edges applied to raw values.
        edges = norm.ppf(np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
        bins = np.digitize(values, edges, right=False)
        effective_bins = int(n_bins)

    transitions = np.zeros((effective_bins, effective_bins), dtype=np.float64)
    for idx in range(len(bins) - 1):
        transitions[bins[idx], bins[idx + 1]] += 1.0
    row_sums = transitions.sum(axis=1, keepdims=True)
    nonzero = row_sums.squeeze(-1) > 0
    transitions[nonzero] /= row_sums[nonzero]
    return transitions[bins[:, None], bins[None, :]]


def encode_1d(series: np.ndarray, encoding: str = "rpm", paa_factor: int = 1) -> np.ndarray:
    key = validate_encoding(encoding)
    spec = ENCODING_SPECS[key]
    if spec["family"] == "rpm":
        return encode_rpm(series, paa_factor=paa_factor, gray_scale=False)
    series_in = paa_reduce(series, paa_factor) if paa_factor > 1 else series
    if spec["family"] == "gaf":
        return encode_gaf(series_in, kind=spec["kind"])
    return encode_mtf(series_in, n_bins=spec["n_bins"], strategy=spec["strategy"])


def encode_segment(segment: np.ndarray, encoding: str = "rpm", paa_factor: int = 1) -> np.ndarray:
    """Convert a (T,) or (T, C) time-series segment into an (H, W, C) float32 image."""
    array = np.asarray(segment, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError("Segment must have shape (T,) or (T, C) with T >= 2.")
    channels = [encode_1d(array[:, ch], encoding=encoding, paa_factor=paa_factor) for ch in range(array.shape[1])]
    return np.stack(channels, axis=-1).astype(np.float32)


def encode_batch(segments: np.ndarray, encoding: str = "rpm", paa_factor: int = 1) -> np.ndarray:
    """Convert (N, T, C) segments into (N, H, W, C) float32 encoded images."""
    batch = np.asarray(segments, dtype=np.float64)
    if batch.ndim == 2:
        batch = batch[..., None]
    if batch.ndim != 3 or not len(batch):
        raise ValueError("Batch must be a nonempty array with shape (N, T, C) or (N, T).")
    return np.stack([encode_segment(seg, encoding=encoding, paa_factor=paa_factor) for seg in batch]).astype(np.float32)


def matrix_statistics(matrix: np.ndarray, decimals: int = 5) -> dict[str, float | int]:
    """Descriptive features (mean, SD, distinct value count) per Rahadian et al. (2023)."""
    values = np.asarray(matrix, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=0)),
        "count": int(len(np.unique(np.round(values, decimals)))),
    }


def segment_pair_statistics(matrix_a: np.ndarray, matrix_b: np.ndarray, decimals: int = 5) -> dict[str, float | int]:
    stats_a = matrix_statistics(matrix_a, decimals=decimals)
    stats_b = matrix_statistics(matrix_b, decimals=decimals)
    return {
        "class_0": stats_a,
        "class_1": stats_b,
        "delta_mean": abs(float(stats_a["mean"]) - float(stats_b["mean"])),
        "delta_sd": abs(float(stats_a["sd"]) - float(stats_b["sd"])),
        "delta_count": abs(int(stats_a["count"]) - int(stats_b["count"])),
    }


def dataset_encoding_statistics(images: np.ndarray, labels: np.ndarray, *,
                                decimals: int = 5, sample_limit: int = 40,
                                seed: int = 42) -> dict[str, float]:
    """Aggregate descriptive deltas and normalized L2 intra/inter-class distances."""
    primary = np.asarray(images, dtype=np.float64)
    if primary.ndim == 4:
        primary = primary[:, :, :, 0]
    if primary.ndim != 3:
        raise ValueError("Encoded images must have shape (N, H, W) or (N, H, W, C).")
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(primary) != len(y):
        raise ValueError("Image count and label count must match.")
    mask_0, mask_1 = y == 0, y == 1
    if not mask_0.any() or not mask_1.any():
        raise ValueError("Both classes (0 and 1) must be present to compute class separation statistics.")

    per_item = [matrix_statistics(mat, decimals=decimals) for mat in primary]
    means = np.array([item["mean"] for item in per_item], dtype=np.float64)
    sds = np.array([item["sd"] for item in per_item], dtype=np.float64)
    counts = np.array([item["count"] for item in per_item], dtype=np.float64)

    mean_0, mean_1 = float(means[mask_0].mean()), float(means[mask_1].mean())
    sd_0, sd_1 = float(sds[mask_0].mean()), float(sds[mask_1].mean())
    cnt_0, cnt_1 = float(counts[mask_0].mean()), float(counts[mask_1].mean())

    # Normalize each image to [0, 1] before L2 comparison (Chen and Shi, 2019, Eq. 7).
    low = primary.min(axis=(1, 2), keepdims=True)
    high = primary.max(axis=(1, 2), keepdims=True)
    span = high - low
    normed = np.divide(primary - low, span, out=np.zeros_like(primary), where=span > 1e-12)

    rng = np.random.default_rng(seed)
    idx_0 = np.flatnonzero(mask_0)
    idx_1 = np.flatnonzero(mask_1)
    if len(idx_0) > sample_limit:
        idx_0 = rng.choice(idx_0, size=sample_limit, replace=False)
    if len(idx_1) > sample_limit:
        idx_1 = rng.choice(idx_1, size=sample_limit, replace=False)

    def mean_pairwise_l2(indices: np.ndarray) -> float:
        if len(indices) < 2:
            return 0.0
        dists = [
            float(np.linalg.norm(normed[i] - normed[j]))
            for pos, i in enumerate(indices)
            for j in indices[pos + 1:]
        ]
        return float(np.mean(dists))

    intra_0 = mean_pairwise_l2(idx_0)
    intra_1 = mean_pairwise_l2(idx_1)
    intra_l2 = 0.5 * (intra_0 + intra_1)
    inter_l2 = float(np.mean([np.linalg.norm(normed[i] - normed[j]) for i in idx_0 for j in idx_1]))
    ratio = float(inter_l2 / intra_l2) if intra_l2 > 1e-12 else 0.0

    return {
        "class_0_mean": mean_0,
        "class_0_sd": sd_0,
        "class_0_count": cnt_0,
        "class_1_mean": mean_1,
        "class_1_sd": sd_1,
        "class_1_count": cnt_1,
        "delta_mean": abs(mean_0 - mean_1),
        "delta_sd": abs(sd_0 - sd_1),
        "delta_count": abs(cnt_0 - cnt_1),
        "intra_l2": intra_l2,
        "inter_l2": inter_l2,
        "delta_l2": inter_l2 - intra_l2,
        "inter_intra_ratio": ratio,
    }


def interpret_pearson(magnitude: float) -> str:
    """Interpretation thresholds from Table 1 of Rahadian et al. (2023)."""
    val = abs(float(magnitude))
    if val < 0.10:
        return "Negligible"
    if val < 0.40:
        return "Weak"
    if val < 0.70:
        return "Moderate"
    if val < 0.90:
        return "Strong"
    return "Very strong"


def pearson_feature_correlations(benchmark_df: pd.DataFrame,
                                 target_col: str = "test_accuracy") -> pd.DataFrame:
    """Correlate statistical and L2 separation features against 2D-CNN accuracy."""
    features = [
        ("delta_mean", "r1 (delta_mean ~ accuracy)"),
        ("delta_sd", "r2 (delta_sd ~ accuracy)"),
        ("delta_count", "r3 (delta_count ~ accuracy)"),
        ("delta_l2", "r4 (delta_l2 ~ accuracy)"),
    ]
    y = benchmark_df[target_col].to_numpy(dtype=np.float64)
    rows = []
    for col, label in features:
        if col not in benchmark_df.columns:
            continue
        x = benchmark_df[col].to_numpy(dtype=np.float64)
        if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
            r_val, p_val = 0.0, 1.0
        else:
            res = pearsonr(x, y)
            r_val, p_val = float(res.statistic), float(res.pvalue)
        rows.append({
            "feature": col,
            "label": label,
            "pearson_r": r_val,
            "r_squared": r_val ** 2,
            "p_value": p_val,
            "interpretation": interpret_pearson(r_val),
        })
    return pd.DataFrame(rows)
