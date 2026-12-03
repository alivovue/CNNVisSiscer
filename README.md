# CNNVisSiscer

An interactive TensorFlow/Keras **2D-CNN (`Conv2D`)** framework for **time-series 2D image encoding, visual pattern analysis, and classification** on the UCI Bike Sharing Dataset (`data/hour.csv`).

Instead of feeding raw 1D sequences directly into `Conv1D`, each 24-hour daily segment (`00:00` to `23:00`) is transformed into a $24 \times 24$ 2D matrix/image using **Relative Position Matrix (RPM)**, **Gramian Angular Difference/Summation Field (GADF/GASF)**, and **Markov Transition Field (MTF)**, following:
- W. Chen and K. Shi, *"A deep learning framework for time series classification using Relative Position Matrix and Convolutional Neural Network,"* Neurocomputing, vol. 359, pp. 384-394, 2019.
- H. Rahadian, S. Bandong, A. Widyotriatmo, and E. Joelianto, *"Image encoding selection based on Pearson correlation coefficient for time series anomaly detection,"* Alexandria Engineering Journal, vol. 82, pp. 304-322, 2023.

## Setup and run

Use Python 3.10-3.13 in a virtual environment:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.main
```

Run from the project root. `data/hour.csv` is verified by SHA-256 and is never modified.

The main menu provides four operations:

1. **Encode 2D images and train a new Conv2D model.** Select the analysis task (`workingday` or `anomaly`), feature mode (`univariate` or `multivariate`), 2D encoding (`rpm`, `gadf`, `gasf`, or one of 12 `mtf` configurations), PAA reduction factor, kernel size, filter count, maximum epochs, batch size, and model name.
2. **Run 15-encoding benchmark and Pearson correlation analysis.** Evaluates all 15 image-encoding configurations (`RPM`, `GADF`, `GASF`, and `MTF` with `uniform`, `quantile`, and `normal` strategies across `n_bins` $\in \{2, 4, 6, 8\}$), computes matrix descriptive features ($\Delta\text{Mean}$, $\Delta\text{SD}$, $\Delta\text{Count}$) and intra/inter-class Euclidean distances ($\Delta L_2$), trains `Conv2D` classifiers, and exports Pearson correlation tables and regression plots.
3. **Load an existing saved Conv2D model.** Re-evaluates the held-out chronological test split after verifying dataset SHA-256 and split boundaries.
4. **Exit.**

## Tasks, encodings, and 2D-CNN architecture

### Tasks on `data/hour.csv`

Out of 731 calendar dates in `data/hour.csv` (17,379 hourly records), 655 dates contain all 24 consecutive hours (`00:00` to `23:00`). Incomplete dates with missing hourly observations are skipped rather than filled with synthetic values, so pixel coordinates $(i, j)$ always correspond to exact hours of the day.

| Split | Segment slice | Complete 24h days | Date range |
| --- | --- | --- | --- |
| Training | `0:455` | 455 | `2011-01-01` to `2012-06-08` |
| Validation | `455:535` | 80 | `2012-06-09` to `2012-08-27` |
| Testing | `535:655` | 120 | `2012-08-28` to `2012-12-31` |

| Task key | Objective | Class 0 | Class 1 |
| --- | --- | --- | --- |
| `workingday` | Daily activity pattern classification | Holiday / Weekend (`workingday=0`) | Workingday (`workingday=1`) |
| `anomaly` | Extreme hourly demand anomaly detection | Normal daily demand | Extreme daytime surge/drop (`max \|z_hr\| >= 2.2`) |

### Supported 2D image encodings (15 variants)

- **RPM (`rpm`)**: Z-score normalization, optional PAA reduction, pairwise relative difference $M_{i,j} = x_j - x_i$, and linear scaling.
- **GADF (`gadf`)** and **GASF (`gasf`)**: Min-max scaling to $[-1, 1]$, polar angle mapping $\vartheta_i = \arccos(\tilde{x}_i)$, and $\sin(\vartheta_i - \vartheta_j)$ or $\cos(\vartheta_i + \vartheta_j)$.
- **MTF (`mtf_<strategy>_<bins>`)**: First-order Markov transition probabilities projected onto the $24 \times 24$ grid for `uniform`, `quantile`, and `normal` strategies with `2, 4, 6, 8` bins.

### 2D-CNN (`Conv2D`) architecture

- Univariate input shape: `(24, 24, 1)` (`cnt`)
- Multivariate input shape: `(24, 24, 4)` (`cnt`, `temp`, `hum`, `windspeed`)

```text
Input (24, 24, C)
-> Conv2D(16, 3x3, same, ReLU) -> MaxPooling2D(2x2)
-> Conv2D(32, 3x3, same, ReLU) -> MaxPooling2D(2x2)
-> Conv2D(64, 3x3, same, ReLU) -> MaxPooling2D(2x2)
-> Flatten
-> Dense(128, ReLU)
-> Dense(1, sigmoid)
```

Trained with Adam (`lr=1e-3`), binary cross-entropy loss, and `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`.

## Generated visualizations and numerical outputs

All outputs are grouped under `output/<category>/<name>/`:

- `output/model/<name>/`: `.keras` model, metadata JSON, and training history JSON.
- `output/pre_result/<name>/`: validated daily segment summary CSV, compressed `.npz` encoded image tensors, and preprocessing metadata JSON.
- `output/test_output/<name>/`: per-day test predictions CSV and classification metrics JSON (`accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, confusion matrix counts).
- `output/numerical/<name>/`: confusion matrix, seasonal and weekday accuracy breakdowns, matrix statistical features, Pearson correlation tables, and computation time savings.
- `output/visualization/<name>/`:
  - `*_intra_inter_class_grid.png`: raw 24-hour waveforms and 2D encoded heatmaps (`RPM`, `GADF`, `GASF`, `MTF`) comparing intra-class similarity vs inter-class contrast (Chen & Shi Fig. 2/3/10 style).
  - `*_rpm_distribution_images.png`, `*_gadf_distribution_images.png`, `*_gasf_distribution_images.png`: matrix value probability distributions alongside rainbow 2D encoded images for Class 0 vs Class 1 (Rahadian & Joelianto Fig. 7/8 style).
  - `*_conv2d_feature_maps.png`: learned `Conv2D` activation maps across layers 1-3, test confusion matrix, and predicted probability histogram.
  - `*_pearson_regression.png` and `*_l2_and_accuracy_bars.png`: linear regression curves with Pearson correlation $r$ and intra/inter-class Euclidean $L_2$ distance comparisons.

## Standalone Indonesian notebook

[`docs/CNNVis.ipynb`](docs/CNNVis.ipynb) is completely self-contained (no imports from `src/`) with Indonesian explanations and interpretations for every code stage, executed outputs, 2D image-encoding visualizations (`RPM`, `GADF`, `GASF`, `MTF`), `Conv2D` evaluation, and Pearson correlation insights.

## LaTeX report

Source files and vector PDF figures live in [`docs/latex/`](docs/latex/README.md). To build `docs/latex/LaporanInsight.pdf`:

```bash
latexmk -r docs/latex/.latexmkrc -cd docs/latex/LaporanInsight.tex
```

## Tests

```bash
python -m unittest -v test_numerical
```
