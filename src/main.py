"""Interactive CLI for 2D time-series image encoding and Conv2D analysis (`python -m src.main`)."""

from __future__ import annotations

from pathlib import Path

from src.preprocessing.encoding import ENCODING_SPECS
from src.preprocessing.preprocess import DATASET_PATH, TASKS, prepare_data, save_preprocessed_data
from src.train.evaluate import evaluate_model
from src.train.train import (
    MODEL_DIR,
    ensure_name_available,
    list_models,
    load_bundle,
    run_encoding_benchmark,
    train_and_save,
)
from src.visualization.visualize import generate_benchmark_visualizations, generate_visualizations


def banner(title: str) -> None:
    print(f"\n{'=' * 48}\n{title:^48}\n{'=' * 48}\n")


def prompt_choice(prompt: str, choices: tuple[str, ...] | list[str]) -> str:
    while True:
        value = input(prompt).strip()
        if value in choices:
            return value
        print(f"Invalid choice. Enter one of: {', '.join(choices)}.")


def prompt_integer(label: str, default: int, maximum: int | None = None) -> int:
    while True:
        raw = input(f"Enter {label} (default: {default}): ").strip()
        try:
            value = int(raw) if raw else default
            if value < 1 or (maximum is not None and value > maximum):
                raise ValueError
            return value
        except ValueError:
            limit = f" from 1 to {maximum:,}" if maximum is not None else " greater than zero"
            print(f"Enter a whole number{limit}.")


def prompt_model_name(prompt_label: str = "Enter a name for the model: ",
                      model_dir: Path = MODEL_DIR) -> str:
    while True:
        name = input(prompt_label).strip()
        try:
            ensure_name_available(name, model_dir)
            return name
        except (ValueError, FileExistsError) as exc:
            print(exc)


def select_task() -> str:
    keys = list(TASKS.keys())
    print("Select classification / detection task:\n")
    for idx, key in enumerate(keys, 1):
        print(f"[{idx}] {TASKS[key]['label']} ({key})")
    print()
    choice = prompt_choice("Enter your choice: ", [str(i) for i in range(1, len(keys) + 1)])
    return keys[int(choice) - 1]


def select_encoding() -> str:
    keys = list(ENCODING_SPECS.keys())
    print("Select 2D time-series image encoding:\n")
    for idx, key in enumerate(keys, 1):
        print(f"[{idx:2d}] {ENCODING_SPECS[key]['label']} ({key})")
    print()
    raw = input("Enter choice number (default: 1 for RPM): ").strip()
    if not raw:
        return keys[0]
    while raw not in {str(i) for i in range(1, len(keys) + 1)}:
        raw = input(f"Enter a number from 1 to {len(keys)}: ").strip()
    return keys[int(raw) - 1]


def select_model(model_dir: Path = MODEL_DIR) -> str | None:
    names = list_models(model_dir)
    if not names:
        print(f"No saved 2D-CNN models found in {model_dir}.")
        return None
    print("Saved 2D-CNN models:")
    for number, name in enumerate(names, 1):
        print(f"[{number}] {name}")
    while True:
        choice = input("Select a model by name or number (Enter to return): ").strip()
        if not choice:
            return None
        if choice in names:
            return choice
        if choice.isascii() and choice.isdecimal() and 1 <= int(choice) <= len(names):
            return names[int(choice) - 1]
        print("Select a listed model name or number.")


def evaluate_and_visualize(bundle, data) -> None:
    banner("2D-CNN EVALUATION")
    print("Evaluating held-out chronological test segments...")
    result = evaluate_model(bundle.model, data, bundle.metadata, history=bundle.history)
    for label, key in (
        ("Accuracy (%)", "accuracy"),
        ("Balanced Accuracy (%)", "balanced_accuracy"),
        ("Precision (%)", "precision"),
        ("Recall (%)", "recall"),
        ("F1-Score (%)", "f1_score"),
    ):
        print(f"{label:24s}: {result.metrics[key]:.2f}")
    if result.metrics["roc_auc"] is not None:
        print(f"{'ROC-AUC (%)':24s}: {result.metrics['roc_auc']:.2f}")
    print(f"Test segments           : {result.metrics['test_samples']}")
    print(f"Predictions saved to    : {result.predictions_path}")
    print(f"Metrics saved to        : {result.metrics_path}")
    print(f"Numerical reports in    : {result.numerical_paths['summary'].parent}")

    banner("VISUALIZATION")
    print("Generate 2D image-encoding and Conv2D visualizations?\n\n[1] Yes\n[2] No\n")
    if prompt_choice("Enter your choice: ", ("1", "2")) == "1":
        paths = generate_visualizations(
            data,
            result,
            bundle.metadata,
            bundle.history,
            model=bundle.model,
        )
        print(f"Generated {len(paths)} visualization figures.")
    banner("PROCESS COMPLETE")


def new_model_workflow() -> None:
    banner("2D-CNN MODEL CONFIGURATION")
    task = select_task()
    print("\nSelect feature mode:\n\n[1] Univariate (cnt -> 24x24x1)\n[2] Multivariate (cnt, temp, hum, windspeed -> 24x24x4)\n")
    mode = {"1": "univariate", "2": "multivariate"}[prompt_choice("Enter your choice: ", ("1", "2"))]
    encoding = select_encoding()
    paa_factor = prompt_integer("PAA reduction factor", 1, maximum=12)
    img_dim = (24 + paa_factor - 1) // paa_factor
    kernel_size = prompt_integer("2D convolution kernel size", min(3, img_dim), maximum=img_dim)
    filters = prompt_integer("base Conv2D filter count", 16, maximum=128)
    epochs = prompt_integer("maximum training epochs", 40, maximum=200)
    batch_size = prompt_integer("batch size", 32, maximum=256)
    name = prompt_model_name()

    banner("2D IMAGE ENCODING & PREPROCESSING")
    data = prepare_data(DATASET_PATH, task=task, mode=mode, encoding=encoding, paa_factor=paa_factor)
    saved_pre = save_preprocessed_data(data, name)
    print(f"Preprocessed images saved to {saved_pre['metadata'].parent}")

    banner("2D-CNN TRAINING")
    bundle = train_and_save(data, name, kernel_size=kernel_size, filters=filters, epochs=epochs, batch_size=batch_size)
    meta = bundle.metadata
    if meta["early_stopping_triggered"]:
        print("Early stopping triggered.")
    print(f"Completed epochs      : {meta['completed_epochs']}")
    print(f"Best validation epoch : {meta['best_validation_epoch']}")
    print(f"Best validation loss  : {meta['best_validation_loss']:.6f}")
    evaluate_and_visualize(bundle, data)


def benchmark_workflow() -> None:
    banner("15-ENCODING BENCHMARK & PEARSON ANALYSIS")
    task = select_task()
    print("\nSelect feature mode:\n\n[1] Univariate\n[2] Multivariate\n")
    mode = {"1": "univariate", "2": "multivariate"}[prompt_choice("Enter your choice: ", ("1", "2"))]
    epochs = prompt_integer("maximum epochs per encoding", 35, maximum=200)
    run_name = input("Enter benchmark output folder name (default: benchmark_run): ").strip() or "benchmark_run"

    result = run_encoding_benchmark(
        DATASET_PATH,
        task=task,
        mode=mode,
        epochs=epochs,
        run_name=run_name,
    )
    print("\nPearson Correlation Summary:")
    print(result.pearson_table.to_string(index=False))
    print(f"\nSaved benchmark tables to {result.paths['summary'].parent}")
    vis_paths = generate_benchmark_visualizations(result)
    print(f"Generated {len(vis_paths)} benchmark figures.")
    banner("BENCHMARK COMPLETE")


def load_model_workflow() -> None:
    name = select_model()
    if name is None:
        return
    bundle = load_bundle(name)
    meta = bundle.metadata
    print(
        f"Loaded {name}: task={meta['task']}, mode={meta['mode']}, "
        f"encoding={meta['encoding_label']}, shape={meta['image_size']}x{meta['image_size']}x{meta['channels']}."
    )
    path = Path(meta["dataset_path"])
    if not path.is_file():
        path = DATASET_PATH
    data = prepare_data(
        path,
        task=meta["task"],
        mode=meta["mode"],
        encoding=meta["encoding"],
        paa_factor=meta["paa_factor"],
        saved_metadata=meta,
    )
    evaluate_and_visualize(bundle, data)


def main() -> None:
    while True:
        try:
            banner("2D TIME-SERIES IMAGING & CNN ANALYSIS")
            print("Dataset: UCI Bike Sharing Dataset (data/hour.csv)\n")
            print(
                "Select an operation:\n\n"
                "[1] Encode 2D images & train a new Conv2D model (RPM / GADF / GASF / MTF)\n"
                "[2] Run 15-encoding benchmark & Pearson correlation analysis\n"
                "[3] Load an existing saved Conv2D model\n"
                "[4] Exit\n"
            )
            choice = prompt_choice("Enter your choice: ", ("1", "2", "3", "4"))
            if choice == "4":
                print("Goodbye.")
                return
            if choice == "1":
                new_model_workflow()
            elif choice == "2":
                benchmark_workflow()
            else:
                load_model_workflow()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            return
        except Exception as exc:
            print(f"\nOperation failed: {exc}\nReturning to the main menu.")


if __name__ == "__main__":
    main()
