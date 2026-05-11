"""End-to-end Milestone 2 supervised machine-vision pipeline.

Run from the project root:
    python demos/demo_milestone2.py --quick

The script creates a six-class dataset, applies MiniCV preprocessing and
training-only augmentation, extracts a feature pool, performs MRMR selection,
trains KNN/softmax/CNN-from-scratch, optionally trains the ConvNeXt paper
benchmark, and saves logs/checkpoints/evaluation outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

import numpy as np
import pandas as pd

from minicv import read_image
from minicv_ml import CLASS_NAMES
from minicv_ml.dataset import generate_shape_dataset, load_annotations, split_summary
from minicv_ml.feature_pool import build_feature_pool
from minicv_ml.metrics import classification_report, confusion_matrix
from minicv_ml.models import sweep_knn_k, train_cnn, train_softmax_regression
from minicv_ml.models.paper_convnext import TorchUnavailableError, train_tiny_convnext, numpy_images_to_torch
from minicv_ml.preprocessing import preprocess_image
from minicv_ml.selection import mrmr_select
from minicv_ml.viz import plot_augmentation_panel, plot_class_distribution, plot_confusion, plot_training_log


def _standardize(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-8
    return (train - mean) / std, *[(x - mean) / std for x in others]


def _feature_split(features: pd.DataFrame, selected_features: list[str], split: str) -> tuple[np.ndarray, np.ndarray]:
    df = features[features["split"] == split].reset_index(drop=True)
    X = df[selected_features].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)
    return X, y


def _load_images_from_rows(rows: pd.DataFrame, dataset_root: Path, generated_root: Path, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []
    for _, row in rows.iterrows():
        root = generated_root if bool(row.get("is_augmented", False)) else dataset_root
        img = preprocess_image(root / row["relative_path"], image_size=image_size, as_gray=False, normalize="unit")
        images.append(img)
        labels.append(int(row["label"]))
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def _balanced_sample(rows: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    sampled = []
    for _, group in rows.groupby("label"):
        n = min(per_class, len(group))
        sampled.append(group.sample(n=n, random_state=seed))
    return pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path) -> dict[str, float | str]:
    report, summary = classification_report(y_true, y_pred, CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, len(CLASS_NAMES))
    model_dir = output_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(model_dir / "classification_report.csv", index=False)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(model_dir / "confusion_matrix.csv")
    plot_confusion(cm, CLASS_NAMES, model_dir / "confusion_matrix.png", title=f"{name} confusion matrix")
    row = {"model": name, **summary}
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a faster demo with fewer epochs/images.")
    parser.add_argument("--skip-paper", action="store_true", help="Skip optional PyTorch ConvNeXt paper benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_root = project_root / "data" / "milestone2_shapes"
    results_root = project_root / "results" / "milestone2"
    runs_root = project_root / "runs" / "milestone2"
    results_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    images_per_class = 50 if args.quick else 100
    softmax_epochs = 8 if args.quick else 25
    cnn_epochs = 3 if args.quick else 8
    paper_epochs = 2 if args.quick else 6
    max_aug_per_image = 5

    annotations_csv = generate_shape_dataset(data_root, images_per_class=images_per_class, image_size=96, seed=args.seed)
    annotations = load_annotations(annotations_csv)
    split_summary(annotations).to_csv(results_root / "class_distribution_table.csv")
    plot_class_distribution(annotations, results_root / "class_distribution.png")

    first_train = annotations[annotations["split"] == "train"].iloc[0]
    plot_augmentation_panel(data_root / first_train["relative_path"], results_root / "augmentation_before_after.png", seed=args.seed)

    features_df, expanded_annotations, feature_names = build_feature_pool(
        annotations,
        dataset_root=data_root,
        output_dir=results_root,
        image_size=(64, 64),
        augment_train=True,
        max_aug_per_image=max_aug_per_image,
        seed=args.seed,
    )

    train_features = features_df[features_df["split"] == "train"].reset_index(drop=True)
    X_train_all = train_features[feature_names].to_numpy(dtype=np.float32)
    y_train_all = train_features["label"].to_numpy(dtype=np.int64)
    selected = mrmr_select(X_train_all, y_train_all, feature_names, k=40)
    selected.to_csv(results_root / "mrmr_selected_features.csv", index=False)
    selected_features = selected["feature_name"].tolist()

    X_train, y_train = _feature_split(features_df, selected_features, "train")
    X_val, y_val = _feature_split(features_df, selected_features, "val")
    X_test, y_test = _feature_split(features_df, selected_features, "test")
    X_train, X_val, X_test = _standardize(X_train, X_val, X_test)

    comparison_rows = []

    # 1) KNN from scratch with k sweep.
    knn, k_sweep = sweep_knn_k(X_train, y_train, X_val, y_val, k_values=[1, 3, 5, 7, 9])
    k_sweep.to_csv(results_root / "knn_k_sweep.csv", index=False)
    comparison_rows.append(_evaluate_model("knn_from_scratch", y_test, knn.predict(X_test), results_root))

    # 2) Softmax regression from scratch.
    softmax = train_softmax_regression(
        X_train,
        y_train,
        X_val,
        y_val,
        num_classes=len(CLASS_NAMES),
        run_dir=runs_root / "softmax_regression",
        config={"epochs": softmax_epochs, "batch_size": 32, "optimizer": "adam", "lr": 0.03},
    )
    comparison_rows.append(_evaluate_model("softmax_regression_from_scratch", y_test, softmax.predict(X_test), results_root))
    plot_training_log(runs_root / "softmax_regression" / "logs.csv", results_root / "softmax_training_curves.png", "Softmax regression training")

    # 3) CNN from scratch. Use original validation/test, and a balanced subset of augmented training rows for speed.
    train_rows = expanded_annotations[expanded_annotations["split"] == "train"].reset_index(drop=True)
    per_class = 16 if args.quick else 45
    train_rows = _balanced_sample(train_rows, per_class=per_class, seed=args.seed)
    val_rows = expanded_annotations[(expanded_annotations["split"] == "val") & (~expanded_annotations["is_augmented"].astype(bool))].reset_index(drop=True)
    test_rows = expanded_annotations[(expanded_annotations["split"] == "test") & (~expanded_annotations["is_augmented"].astype(bool))].reset_index(drop=True)
    Xc_train, yc_train = _load_images_from_rows(train_rows, data_root, results_root, image_size=(32, 32))
    Xc_val, yc_val = _load_images_from_rows(val_rows, data_root, results_root, image_size=(32, 32))
    Xc_test, yc_test = _load_images_from_rows(test_rows, data_root, results_root, image_size=(32, 32))
    cnn = train_cnn(
        Xc_train,
        yc_train,
        Xc_val,
        yc_val,
        num_classes=len(CLASS_NAMES),
        run_dir=runs_root / "cnn_from_scratch",
        config={"epochs": cnn_epochs, "batch_size": 12, "optimizer": "adam", "lr": 0.004, "num_filters": 5},
    )
    comparison_rows.append(_evaluate_model("cnn_from_scratch", yc_test, cnn.predict(Xc_test), results_root))
    plot_training_log(runs_root / "cnn_from_scratch" / "logs.csv", results_root / "cnn_training_curves.png", "CNN from scratch training")

    # 4) Paper architecture benchmark: Tiny ConvNeXt-style model using PyTorch if available.
    if not args.skip_paper:
        try:
            paper_model, paper_history = train_tiny_convnext(
                Xc_train,
                yc_train,
                Xc_val,
                yc_val,
                num_classes=len(CLASS_NAMES),
                epochs=paper_epochs,
                batch_size=16,
                lr=1e-3,
                run_dir=runs_root / "paper_convnext_tiny",
            )
            import torch
            paper_model.eval()
            with torch.no_grad():
                logits = paper_model(numpy_images_to_torch(Xc_test))
                preds = logits.argmax(1).cpu().numpy().astype(np.int64)
            comparison_rows.append(_evaluate_model("paper_convnext_tiny_pytorch", yc_test, preds, results_root))
        except TorchUnavailableError as exc:
            comparison_rows.append({"model": "paper_convnext_tiny_pytorch", "accuracy": np.nan, "macro_f1": np.nan, "weighted_f1": np.nan, "status": str(exc)})

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(results_root / "model_comparison.csv", index=False)
    with (results_root / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "images_per_class": images_per_class,
            "classes": CLASS_NAMES,
            "feature_pool_dimensionality": len(feature_names),
            "mrmr_selected_k": len(selected_features),
            "augmentation_transforms_per_train_image": max_aug_per_image,
            "softmax_epochs": softmax_epochs,
            "cnn_epochs": cnn_epochs,
            "paper_epochs": paper_epochs,
        }, f, indent=2)

    print("Milestone 2 run complete.")
    print(f"Dataset annotations: {annotations_csv}")
    print(f"Results: {results_root}")
    print(f"Runs/checkpoints: {runs_root}")
    print(comparison)


if __name__ == "__main__":
    main()
