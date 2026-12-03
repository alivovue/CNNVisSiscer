"""Unit tests for 2D time-series encodings, matrix statistics, and Conv2D evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.preprocessing.encoding import (
    ENCODING_SPECS,
    dataset_encoding_statistics,
    encode_batch,
    encode_gaf,
    encode_mtf,
    encode_rpm,
    matrix_statistics,
    paa_reduce,
    pearson_feature_correlations,
)
from src.preprocessing.preprocess import (
    DATASET_PATH, _compute_causal_anomaly_profiles, extract_complete_days,
    load_dataset, prepare_data,
)
from src.train.evaluate import calculate_classification_metrics, save_numerical_results, EvaluationResult


class EncodingAndMetricsTests(unittest.TestCase):
    def test_rpm_skew_symmetry_and_gray_bounds(self) -> None:
        series = np.array([10.0, 25.0, 18.0, 42.0, 5.0, 30.0])
        rpm = encode_rpm(series, paa_factor=1, gray_scale=False)
        self.assertEqual(rpm.shape, (6, 6))
        np.testing.assert_allclose(np.diag(rpm), 0.0, atol=1e-12)
        np.testing.assert_allclose(rpm, -rpm.T, atol=1e-12)
        self.assertAlmostEqual(float(rpm.mean()), 0.0, places=10)

        gray = encode_rpm(series, paa_factor=1, gray_scale=True)
        self.assertAlmostEqual(float(gray.min()), 0.0, places=10)
        self.assertAlmostEqual(float(gray.max()), 255.0, places=10)

    def test_paa_handles_divisible_and_nondivisible_lengths(self) -> None:
        series = np.arange(1, 11, dtype=float)
        reduced = paa_reduce(series, factor=3)
        self.assertEqual(len(reduced), 4)
        np.testing.assert_allclose(reduced, [2.0, 5.0, 8.0, 10.0])

    def test_gadf_zero_mean_and_gasf_symmetry(self) -> None:
        series = np.array([4.0, 12.0, 35.0, 20.0, 8.0, 2.0])
        gadf = encode_gaf(series, kind="gadf")
        gasf = encode_gaf(series, kind="gasf")
        np.testing.assert_allclose(gadf, -gadf.T, atol=1e-12)
        self.assertAlmostEqual(float(gadf.mean()), 0.0, places=12)
        np.testing.assert_allclose(gasf, gasf.T, atol=1e-12)
        self.assertTrue(np.all((gasf >= -1.0 - 1e-12) & (gasf <= 1.0 + 1e-12)))

    def test_mtf_strategies_stay_in_probability_range(self) -> None:
        series = np.linspace(-2.0, 6.0, 24)
        for strategy in ("uniform", "quantile", "normal"):
            mtx = encode_mtf(series, n_bins=4, strategy=strategy)
            self.assertEqual(mtx.shape, (24, 24))
            self.assertTrue(np.all((mtx >= 0.0) & (mtx <= 1.0 + 1e-12)))

    def test_constant_segment_produces_finite_matrices(self) -> None:
        constant = np.full((2, 24, 1), 5.0, dtype=np.float32)
        for key in ENCODING_SPECS:
            encoded = encode_batch(constant, encoding=key)
            self.assertEqual(encoded.shape, (2, 24, 24, 1))
            self.assertTrue(np.isfinite(encoded).all(), msg=key)

    def test_dataset_statistics_and_pearson_table(self) -> None:
        seg_0 = np.sin(np.linspace(0, np.pi, 24))
        seg_1 = np.r_[np.zeros(8), np.ones(2) * 10.0, np.zeros(7), np.ones(2) * 10.0, np.zeros(5)]
        batch = np.stack([seg_0, seg_0 * 1.05, seg_1, seg_1 * 0.95])[..., None]
        images = encode_batch(batch, encoding="rpm")
        stats = dataset_encoding_statistics(images, np.array([0, 0, 1, 1]))
        self.assertGreater(stats["inter_l2"], stats["intra_l2"])
        self.assertGreater(stats["delta_l2"], 0.0)

        bench = pd.DataFrame({
            "delta_mean": [0.0, 0.05, 0.10, 0.20],
            "delta_sd": [0.01, 0.04, 0.09, 0.15],
            "delta_count": [0.0, 2.0, 5.0, 12.0],
            "delta_l2": [0.1, 1.5, 3.2, 5.0],
            "test_accuracy": [66.0, 82.0, 94.0, 99.0],
        })
        corr = pearson_feature_correlations(bench)
        self.assertEqual(len(corr), 4)
        self.assertTrue(bool((corr["pearson_r"] > 0.85).all()))

    def test_classification_metrics_and_report_export(self) -> None:
        y_true = np.array([0, 0, 1, 1], dtype=np.int32)
        probs = np.array([0.1, 0.7, 0.8, 0.9], dtype=np.float64)
        metrics = calculate_classification_metrics(y_true, probs)
        self.assertAlmostEqual(metrics["accuracy"], 75.0)
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (1, 1, 0, 2))

        preds = pd.DataFrame({
            "segment_index": [0, 1, 2, 3],
            "dteday": ["2012-10-01", "2012-10-02", "2012-10-03", "2012-10-04"],
            "actual": y_true,
            "actual_label": ["Normal", "Normal", "Anomali", "Anomali"],
            "predicted": [0, 1, 1, 1],
            "predicted_label": ["Normal", "Anomali", "Anomali", "Anomali"],
            "probability": probs,
            "correct": [1, 0, 1, 1],
            "season": [4, 4, 4, 4],
            "weekday": [1, 2, 3, 4],
            "max_weathersit": [1, 2, 3, 1],
            "total_cnt": [4000, 4200, 1200, 6500],
            "peak_cnt": [500, 520, 180, 820],
            "anomaly_score": [0.8, 1.1, 3.2, 2.9],
        })
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ev = EvaluationResult(
                run_id="run_01",
                predictions=preds,
                metrics={"model_name": "unit_model", **metrics},
                predictions_path=tmp_dir / "preds.csv",
                metrics_path=tmp_dir / "metrics.json",
            )
            paths = save_numerical_results(
                ev,
                encoding_stats=matrix_statistics(np.eye(4)),
                history={"loss": [0.6, 0.4], "val_loss": [0.55, 0.42]},
                output_dir=tmp_dir,
            )
            self.assertTrue(paths["summary"].is_file())
            self.assertTrue(paths["confusion_matrix"].is_file())

    def test_real_dataset_remains_byte_identical(self) -> None:
        before = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
        _, quality = load_dataset(DATASET_PATH)
        data = prepare_data(DATASET_PATH, task="workingday", mode="univariate", encoding="rpm", report=lambda _: None)
        after = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertEqual(before, quality["sha256"])
        self.assertEqual(data.metadata["complete_days"], 655)
        self.assertEqual(data.train.X.shape, (455, 24, 24, 1))
        self.assertEqual(data.validation.X.shape, (80, 24, 24, 1))
        self.assertEqual(data.test.X.shape, (120, 24, 24, 1))
        self.assertEqual(data.metadata["encoding_statistics_split"], "training")
        training_stats = dataset_encoding_statistics(data.train.X, data.train.y)
        self.assertEqual(data.encoding_stats, training_stats)

    def test_future_test_counts_do_not_change_earlier_anomaly_profiles(self) -> None:
        frame, _ = load_dataset(DATASET_PATH)
        days, _ = extract_complete_days(frame)
        # Include the validation/test boundary and mutate a later test day in memory.
        prefix = days[:541]
        before = _compute_causal_anomaly_profiles(prefix)
        altered = [(date, group.copy()) for date, group in prefix]
        altered[540][1].loc[:, "cnt"] *= 10
        after = _compute_causal_anomaly_profiles(altered)
        for old, new in zip(before, after):
            np.testing.assert_array_equal(old[:540], new[:540])
        self.assertFalse(np.array_equal(before[0][540], after[0][540]))


if __name__ == "__main__":
    unittest.main()
