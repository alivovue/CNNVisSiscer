"""Publication-grade 2D image-encoding, distribution, Conv2D feature-map, and benchmark figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.outputs import model_output_directory
from src.preprocessing.encoding import ENCODING_SPECS, encode_1d, validate_encoding
from src.preprocessing.preprocess import PROJECT_ROOT, PreparedData
from src.train.evaluate import EvaluationResult
from src.train.train import BenchmarkResult


VISUALIZATION_DIR = PROJECT_ROOT / "output" / "visualization"


def _pick_representative_pairs(data: PreparedData, count: int = 4) -> list[tuple[int, int]]:
    """Select evenly spaced segment indices from class 0 and class 1 for visual comparison."""
    summary = data.daily_summary
    idx_0 = summary.index[summary["label"] == 0].to_numpy(dtype=int)
    idx_1 = summary.index[summary["label"] == 1].to_numpy(dtype=int)
    n_pairs = min(count, len(idx_0), len(idx_1))
    if n_pairs < 1:
        raise ValueError("Both classes must have at least one segment to render comparison images.")
    pos_0 = np.linspace(0, len(idx_0) - 1, n_pairs, dtype=int)
    pos_1 = np.linspace(0, len(idx_1) - 1, n_pairs, dtype=int)
    return [(int(idx_0[a]), int(idx_1[b])) for a, b in zip(pos_0, pos_1)]


def _all_raw_primary_series(data: PreparedData) -> np.ndarray:
    return np.concatenate(
        [data.train.raw_segments[:, :, 0], data.validation.raw_segments[:, :, 0], data.test.raw_segments[:, :, 0]],
        axis=0,
    )


def _all_encoded_primary_images(data: PreparedData) -> np.ndarray:
    return np.concatenate(
        [data.train.X[:, :, :, 0], data.validation.X[:, :, :, 0], data.test.X[:, :, :, 0]],
        axis=0,
    )


def _density_points(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a fitted Gaussian at distinct pixel values (not an empirical density)."""
    values = np.unique(np.round(np.asarray(matrix, dtype=np.float64).reshape(-1), 4))
    mean = float(matrix.mean())
    sd = float(matrix.std(ddof=0))
    if sd <= 1e-8:
        return np.array([mean]), np.array([1.0])
    return values, norm.pdf(values, loc=mean, scale=sd)


def plot_distribution_and_images(data: PreparedData, encoding: str, output_path: Path, *,
                                 dpi: int = 300) -> Path:
    """Render Rahadian and Joelianto (2023) Fig. 7/8 style distribution and rainbow 2D images."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    enc_key = validate_encoding(encoding)
    spec = ENCODING_SPECS[enc_key]
    vmin, vmax = spec["value_range"]
    enc_label = spec["label"]
    class_0_name = data.metadata["class_names"]["0"]
    class_1_name = data.metadata["class_names"]["1"]
    paa_factor = int(data.metadata["paa_factor"])

    raw_series = _all_raw_primary_series(data)
    dates = data.daily_summary["dteday"].to_numpy()
    pairs = _pick_representative_pairs(data, count=4)

    fig, axes = plt.subplots(
        len(pairs),
        3,
        figsize=(12.8, 3.1 * len(pairs)),
        gridspec_kw={"width_ratios": [1.08, 1.0, 1.08]},
        constrained_layout=True,
    )
    if len(pairs) == 1:
        axes = axes[None, :]

    try:
        for row_idx, (idx_0, idx_1) in enumerate(pairs):
            mtx_0 = encode_1d(raw_series[idx_0], encoding=enc_key, paa_factor=paa_factor)
            mtx_1 = encode_1d(raw_series[idx_1], encoding=enc_key, paa_factor=paa_factor)

            ax_dist, ax_img0, ax_img1 = axes[row_idx]
            x0, y0 = _density_points(mtx_0)
            x1, y1 = _density_points(mtx_1)
            ax_dist.scatter(x0, y0, color="#15803d", s=20, label=class_0_name.lower())
            ax_dist.scatter(x1, y1, color="#dc2626", s=20, label=class_1_name.lower())
            ax_dist.set_title(f"seg-{idx_0}/{idx_1} {enc_label} Distribution", fontsize=10, fontweight="bold")
            ax_dist.set_xlabel("Nilai matriks", fontsize=9)
            ax_dist.set_ylabel("Densitas normal terpasang", fontsize=9)
            ax_dist.set_xlim(vmin - 0.08, vmax + 0.08)
            ax_dist.grid(alpha=0.22)
            ax_dist.legend(loc="best", fontsize=8, framealpha=0.9)

            im0 = ax_img0.imshow(mtx_0, vmin=vmin, vmax=vmax, cmap="rainbow", origin="lower", aspect="equal")
            ax_img0.set_title(f"{enc_label} ({class_0_name}: {dates[idx_0]})", fontsize=9.5, fontweight="bold")
            ax_img0.set_xlabel("Jam (j)", fontsize=8.5)
            ax_img0.set_ylabel("Jam (i)", fontsize=8.5)

            im1 = ax_img1.imshow(mtx_1, vmin=vmin, vmax=vmax, cmap="rainbow", origin="lower", aspect="equal")
            ax_img1.set_title(f"{enc_label} ({class_1_name}: {dates[idx_1]})", fontsize=9.5, fontweight="bold")
            ax_img1.set_xlabel("Jam (j)", fontsize=8.5)
            ax_img1.set_ylabel("Jam (i)", fontsize=8.5)
            fig.colorbar(im1, ax=ax_img1, fraction=0.046, pad=0.03)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
    finally:
        plt.close(fig)
    return output_path


def plot_intra_inter_class_grid(data: PreparedData, output_path: Path, *,
                                encodings: tuple[str, ...] = ("rpm", "gadf", "gasf", "mtf_uniform_4", "mtf_quantile_4"),
                                dpi: int = 300) -> Path:
    """Render Chen and Shi (2019) Fig. 2/3/10 style intra-class and inter-class 2D comparison."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    raw_series = _all_raw_primary_series(data)
    dates = data.daily_summary["dteday"].to_numpy()
    summary = data.daily_summary
    idx_0 = summary.index[summary["label"] == 0].to_numpy(dtype=int)
    idx_1 = summary.index[summary["label"] == 1].to_numpy(dtype=int)

    # Pick two interior samples from each class to show intra-class consistency and inter-class contrast.
    pick_0 = [int(idx_0[len(idx_0) // 4]), int(idx_0[(3 * len(idx_0)) // 5])]
    pick_1 = [int(idx_1[len(idx_1) // 4]), int(idx_1[(3 * len(idx_1)) // 5])]
    sample_indices = pick_0 + pick_1
    paa_factor = int(data.metadata["paa_factor"])
    class_0_name = data.metadata["class_names"]["0"]
    class_1_name = data.metadata["class_names"]["1"]

    n_rows = 1 + len(encodings)
    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(11.5, 2.25 * n_rows),
        gridspec_kw={"height_ratios": [0.78] + [1.0] * len(encodings)},
        constrained_layout=True,
    )

    try:
        hours = np.arange(raw_series.shape[1])
        for col, seg_idx in enumerate(sample_indices):
            ax_ts = axes[0, col]
            cls_tag = class_0_name if col < 2 else class_1_name
            line_color = "#0f766e" if col < 2 else "#b45309"
            ax_ts.plot(hours, raw_series[seg_idx], color=line_color, linewidth=1.6)
            ax_ts.set_title(f"{cls_tag}\n({dates[seg_idx]})", fontsize=9.5, fontweight="bold")
            ax_ts.set_xticks([0, 8, 16, 23])
            ax_ts.grid(alpha=0.25)
            if col == 0:
                ax_ts.set_ylabel("Deret 24 Jam", fontsize=9, fontweight="bold")

        for r_idx, enc_key in enumerate(encodings, start=1):
            spec = ENCODING_SPECS[validate_encoding(enc_key)]
            vmin, vmax = spec["value_range"]
            for col, seg_idx in enumerate(sample_indices):
                ax = axes[r_idx, col]
                mtx = encode_1d(raw_series[seg_idx], encoding=enc_key, paa_factor=paa_factor)
                ax.imshow(mtx, vmin=vmin, vmax=vmax, cmap="viridis", origin="lower", aspect="equal")
                ax.set_xticks([0, 8, 17, 23])
                ax.set_yticks([0, 8, 17, 23])
                ax.tick_params(labelsize=7.5)
                if col == 0:
                    ax.set_ylabel(spec["label"], fontsize=9.5, fontweight="bold")

        fig.suptitle(
            f"Kemiripan Intra-Kelas (Kolom 1-2: {class_0_name}) vs Kontras Inter-Kelas (Kolom 3-4: {class_1_name})",
            fontsize=11,
            fontweight="bold",
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
    finally:
        plt.close(fig)
    return output_path


def plot_conv2d_feature_maps(model, data: PreparedData, evaluation: EvaluationResult,
                             output_path: Path, *, dpi: int = 300) -> Path:
    """Visualize intermediate Conv2D feature maps alongside test confusion matrix."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import tensorflow as tf

    y_test = data.test.y
    idx_0 = int(np.flatnonzero(y_test == 0)[0])
    idx_1 = int(np.flatnonzero(y_test == 1)[0])
    sample_batch = np.stack([data.test.X[idx_0], data.test.X[idx_1]], axis=0)

    conv_layers = [layer for layer in model.layers if "conv2d" in layer.name]
    probe_input = tf.keras.Input(shape=model.input_shape[1:])
    x = probe_input
    conv_outputs = []
    for layer in model.layers:
        x = layer(x)
        if "conv2d" in layer.name:
            conv_outputs.append(x)
    extractor = tf.keras.Model(inputs=probe_input, outputs=conv_outputs)
    activations = extractor(sample_batch, training=False)
    if not isinstance(activations, (list, tuple)):
        activations = [activations]

    class_0_name = data.metadata["class_names"]["0"]
    class_1_name = data.metadata["class_names"]["1"]
    spec = ENCODING_SPECS[data.metadata["encoding"]]
    vmin, vmax = spec["value_range"]

    fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.6), constrained_layout=True)
    try:
        for row_idx, (test_pos, cls_name) in enumerate(((idx_0, class_0_name), (idx_1, class_1_name))):
            date_str = str(data.test.dates[test_pos])
            ax_in = axes[row_idx, 0]
            ax_in.imshow(
                data.test.X[test_pos, :, :, 0],
                vmin=vmin,
                vmax=vmax,
                cmap=spec["cmap"],
                origin="lower",
            )
            ax_in.set_title(f"Input {spec['label']}\n{cls_name} ({date_str})", fontsize=9, fontweight="bold")
            ax_in.set_xticks([0, 8, 17, 23])
            ax_in.set_yticks([0, 8, 17, 23])

            for block_idx in range(min(3, len(activations))):
                fmap = np.asarray(activations[block_idx][row_idx], dtype=np.float64)
                # Show the strongest-energy filter map to highlight learned spatial detectors.
                best_ch = int(np.argmax(np.mean(np.abs(fmap), axis=(0, 1))))
                ax_f = axes[row_idx, block_idx + 1]
                ax_f.imshow(fmap[:, :, best_ch], cmap="magma", origin="lower")
                ax_f.set_title(
                    f"{conv_layers[block_idx].name} (ch {best_ch})\n{fmap.shape[0]}x{fmap.shape[1]}",
                    fontsize=8.5,
                )
                ax_f.tick_params(labelsize=7.5)

        # Column 4: Confusion matrix (top) and probability histogram (bottom).
        cm = np.array([
            [evaluation.metrics["tn"], evaluation.metrics["fp"]],
            [evaluation.metrics["fn"], evaluation.metrics["tp"]],
        ])
        ax_cm = axes[0, 4]
        ax_cm.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax_cm.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold")
        ax_cm.set_xticks([0, 1], labels=["Pred 0", "Pred 1"], fontsize=8.5)
        ax_cm.set_yticks([0, 1], labels=["Aktual 0", "Aktual 1"], fontsize=8.5)
        ax_cm.set_title(f"Confusion Matrix\nAcc: {evaluation.metrics['accuracy']:.2f}%", fontsize=9, fontweight="bold")

        ax_prob = axes[1, 4]
        probs = evaluation.predictions["probability"].to_numpy()
        actual = evaluation.predictions["actual"].to_numpy()
        ax_prob.hist(probs[actual == 0], bins=12, alpha=0.75, color="#0f766e", label=class_0_name)
        ax_prob.hist(probs[actual == 1], bins=12, alpha=0.75, color="#dc2626", label=class_1_name)
        ax_prob.axvline(0.5, color="black", linestyle="--", linewidth=1.0)
        ax_prob.set_title("Distribusi Probabilitas Uji", fontsize=9, fontweight="bold")
        ax_prob.set_xlabel("P(Kelas 1)", fontsize=8.5)
        ax_prob.legend(loc="best", fontsize=7.5)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
    finally:
        plt.close(fig)
    return output_path


def plot_training_curves(metadata: dict, history: dict, output_path: Path, *, dpi: int = 300) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    epochs = np.arange(1, len(history["loss"]) + 1)
    best = int(metadata["best_validation_epoch"])

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    try:
        ax_loss.plot(epochs, history["loss"], label="Training loss", color="#2563eb", linewidth=1.6)
        ax_loss.plot(epochs, history["val_loss"], label="Validation loss", color="#dc2626", linewidth=1.6)
        ax_loss.axvline(best, color="#16a34a", linestyle="--", label=f"Epoch terbaik ({best})")
        ax_loss.set_title("Binary Cross-Entropy Loss", fontsize=10.5, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(alpha=0.25)
        ax_loss.legend(loc="best")

        if "accuracy" in history and "val_accuracy" in history:
            ax_acc.plot(epochs, np.asarray(history["accuracy"]) * 100.0, label="Training accuracy", color="#2563eb", linewidth=1.6)
            ax_acc.plot(epochs, np.asarray(history["val_accuracy"]) * 100.0, label="Validation accuracy", color="#dc2626", linewidth=1.6)
            ax_acc.axvline(best, color="#16a34a", linestyle="--", label=f"Epoch terbaik ({best})")
            ax_acc.set_title("Akurasi Klasifikasi 2D-CNN", fontsize=10.5, fontweight="bold")
            ax_acc.set_xlabel("Epoch")
            ax_acc.set_ylabel("Akurasi (%)")
            ax_acc.grid(alpha=0.25)
            ax_acc.legend(loc="best")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
    finally:
        plt.close(fig)
    return output_path


def generate_visualizations(data: PreparedData, evaluation: EvaluationResult, metadata: dict,
                            history: dict | None = None, model=None,
                            output_dir: Path = VISUALIZATION_DIR,
                            report=print) -> list[Path]:
    """Generate all diagnostic and 2D image-encoding visualizations for an evaluated model."""
    target_dir = model_output_directory(output_dir, metadata["model_name"])
    target_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{metadata['model_name']}_{evaluation.run_id}"
    saved: list[Path] = []

    grid_path = plot_intra_inter_class_grid(
        data,
        target_dir / f"{prefix}_intra_inter_class_grid.png",
    )
    saved.append(grid_path)
    report(f"Saved {grid_path}")

    for enc_key in dict.fromkeys((metadata["encoding"], "rpm", "gadf", "gasf")):
        dist_path = plot_distribution_and_images(
            data,
            enc_key,
            target_dir / f"{prefix}_{enc_key}_distribution_images.png",
        )
        saved.append(dist_path)
        report(f"Saved {dist_path}")

    if model is not None:
        fmap_path = plot_conv2d_feature_maps(
            model,
            data,
            evaluation,
            target_dir / f"{prefix}_conv2d_feature_maps.png",
        )
        saved.append(fmap_path)
        report(f"Saved {fmap_path}")

    if history and history.get("loss") and history.get("val_loss"):
        curve_path = plot_training_curves(
            metadata,
            history,
            target_dir / f"{prefix}_training_curves.png",
        )
        saved.append(curve_path)
        report(f"Saved {curve_path}")

    return saved


def generate_benchmark_visualizations(benchmark: BenchmarkResult, *,
                                      output_dir: Path = VISUALIZATION_DIR,
                                      dpi: int = 300,
                                      report=print) -> list[Path]:
    """Generate Pearson regression curves (Rahadian et al. Fig. 9) and L2 similarity bars (Chen & Shi Fig. 11)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    target_dir = model_output_directory(output_dir, benchmark.run_name)
    target_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{benchmark.run_name}_{benchmark.run_id}"
    df = benchmark.comparison_table.copy()
    pearson_map = benchmark.pearson_table.set_index("feature").to_dict(orient="index")
    saved: list[Path] = []

    # 1. Linear regression curves of statistical features vs CNN accuracy (Rahadian et al., 2023, Fig. 9).
    specs = [
        ("delta_mean", r"$\Delta$Mean", r"$\Delta$Mean - Akurasi 2D-CNN"),
        ("delta_sd", r"$\Delta$SD", r"$\Delta$Standar Deviasi - Akurasi 2D-CNN"),
        ("delta_count", r"$\Delta$Count", r"$\Delta$Count - Akurasi 2D-CNN"),
        ("delta_l2", r"$\Delta L_2$ (Inter - Intra)", r"$\Delta L_2$ Spasial - Akurasi 2D-CNN"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6), constrained_layout=True)
    try:
        y = df["test_accuracy"].to_numpy(dtype=np.float64) / 100.0
        high_mask = df["test_accuracy"].to_numpy(dtype=np.float64) >= 90.0

        for ax, (col, xlabel, title) in zip(axes.ravel(), specs):
            x = df[col].to_numpy(dtype=np.float64)
            ax.scatter(x[~high_mask], y[~high_mask], color="#dc2626", s=46, label="Akurasi < 90%", zorder=3)
            ax.scatter(x[high_mask], y[high_mask], color="#1d4ed8", s=46, label="Akurasi >= 90%", zorder=3)
            if np.std(x) > 1e-12:
                slope, intercept = np.polyfit(x, y, 1)
                xs = np.linspace(float(x.min()), float(x.max()), 100)
                ax.plot(xs, slope * xs + intercept, color="black", linewidth=1.3, zorder=2)

            p_info = pearson_map.get(col, {"pearson_r": 0.0, "r_squared": 0.0, "p_value": 1.0})
            box_text = (
                f"$R^2$ = {p_info['r_squared']:.3f}\n"
                f"Pearson r = {p_info['pearson_r']:.3f} (p = {p_info['p_value']:.4f})"
            )
            ax.text(
                0.05,
                0.08,
                box_text,
                transform=ax.transAxes,
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef08a", "edgecolor": "#65a30d", "alpha": 0.9},
            )
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel("Akurasi Uji CNN (proporsi)", fontsize=9)
            ax.set_ylim(0.35, 1.08)
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left", fontsize=8)

        pearson_path = target_dir / f"{prefix}_pearson_regression.png"
        fig.savefig(pearson_path, dpi=dpi)
        saved.append(pearson_path)
        report(f"Saved {pearson_path}")
    finally:
        plt.close(fig)

    # 2. Intra-class vs inter-class L2 Euclidean distance bar chart (Chen & Shi, 2019, Fig. 11).
    subset_keys = ["rpm", "gadf", "gasf", "mtf_uniform_4", "mtf_quantile_4", "mtf_normal_4"]
    sub = df[df["encoding"].isin(subset_keys)].copy()
    if len(sub):
        fig2, (ax_l2, ax_acc) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
        try:
            pos = np.arange(len(sub))
            width = 0.36
            ax_l2.bar(pos - width / 2, sub["intra_l2"], width=width, color="#2563eb", label="Intra-kelas (lebih kecil lebih mirip)")
            ax_l2.bar(pos + width / 2, sub["inter_l2"], width=width, color="#dc2626", label="Inter-kelas (lebih besar lebih terpisah)")
            ax_l2.set_xticks(pos, labels=sub["encoding_label"], rotation=20, ha="right", fontsize=8.5)
            ax_l2.set_ylabel("Jarak Euclidean $L_2$", fontsize=9.5)
            ax_l2.set_title("Pengukuran Kemiripan Citra 2D (Intra vs Inter-Kelas)", fontsize=10, fontweight="bold")
            ax_l2.grid(axis="y", alpha=0.25)
            ax_l2.legend(loc="best", fontsize=8)

            bars = ax_acc.bar(pos, sub["test_accuracy"], width=0.52, color="#0f766e")
            for bar, val in zip(bars, sub["test_accuracy"]):
                ax_acc.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontsize=8)
            ax_acc.set_xticks(pos, labels=sub["encoding_label"], rotation=20, ha="right", fontsize=8.5)
            ax_acc.set_ylim(0, 108)
            ax_acc.set_ylabel("Akurasi Uji 2D-CNN (%)", fontsize=9.5)
            ax_acc.set_title("Perbandingan Akurasi Uji 2D-CNN per Encoding", fontsize=10, fontweight="bold")
            ax_acc.grid(axis="y", alpha=0.25)

            l2_path = target_dir / f"{prefix}_l2_and_accuracy_bars.png"
            fig2.savefig(l2_path, dpi=dpi)
            saved.append(l2_path)
            report(f"Saved {l2_path}")
        finally:
            plt.close(fig2)

    return saved
