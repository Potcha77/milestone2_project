"""Feature-pool construction using MiniCV descriptors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from minicv import gradient_statistics, grayscale_histogram_descriptor, hog_descriptor, intensity_statistics, read_image, resize
from minicv.io import rgb_to_grayscale
from .augmentation import build_augmented_training_rows


def color_moments_descriptor(image: np.ndarray) -> pd.Series:
    """Compute RGB color moments: mean, std, and skew per channel."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"color_moments_descriptor expects RGB shape (H, W, 3), got {image.shape}.")
    data: dict[str, float] = {}
    names = ["r", "g", "b"]
    img = image.astype(np.float32)
    for c, name in enumerate(names):
        values = img[..., c].ravel()
        mean = values.mean()
        std = values.std() + 1e-8
        skew = np.mean(((values - mean) / std) ** 3)
        data[f"color_{name}_mean"] = float(mean)
        data[f"color_{name}_std"] = float(std)
        data[f"color_{name}_skew"] = float(skew)
    return pd.Series(data)


def extract_feature_vector(image: np.ndarray, image_size: tuple[int, int] = (64, 64)) -> pd.Series:
    """Extract and concatenate at least three feature families from one RGB image.

    Families used:
    1. intensity statistics,
    2. grayscale histogram,
    3. Sobel gradient statistics,
    4. Histogram of Oriented Gradients,
    5. RGB color moments.
    """
    rgb = resize(image, image_size, interpolation="bilinear")
    gray = rgb_to_grayscale(rgb)
    parts = [
        intensity_statistics(gray).add_prefix("intensity__"),
        grayscale_histogram_descriptor(gray, bins=16).add_prefix("hist16__"),
        gradient_statistics(gray, magnitude_bins=8, orientation_bins=8).add_prefix("grad__"),
        hog_descriptor(gray, cell_size=16, bins=9).add_prefix("hog__"),
        color_moments_descriptor(rgb).add_prefix("color__"),
    ]
    return pd.concat(parts).astype(np.float32)


def build_feature_pool(
    annotations: pd.DataFrame,
    dataset_root: str | Path,
    output_dir: str | Path,
    image_size: tuple[int, int] = (64, 64),
    augment_train: bool = True,
    max_aug_per_image: int = 5,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build feature matrix rows and a feature-name/index table.

    Returns
    -------
    features_df:
        Table with metadata columns plus feature columns.
    expanded_annotations:
        Original annotations plus training-only augmentation rows.
    feature_names:
        Ordered list of feature columns.
    """
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original = annotations.copy()
    original["is_augmented"] = False
    original["augmentation"] = "original"
    expanded = original
    if augment_train:
        augmented = build_augmented_training_rows(original, dataset_root, output_dir, max_aug_per_image=max_aug_per_image, seed=seed)
        expanded = pd.concat([original, augmented], ignore_index=True)

    rows: list[dict[str, object]] = []
    feature_names: list[str] | None = None
    for _, row in expanded.iterrows():
        root = output_dir if bool(row.get("is_augmented", False)) else dataset_root
        image = read_image(root / row["relative_path"], mode="rgb")
        vector = extract_feature_vector(image, image_size=image_size)
        if feature_names is None:
            feature_names = list(vector.index)
        record = {
            "image_id": row["image_id"],
            "label": int(row["label"]),
            "class_name": row["class_name"],
            "split": row["split"],
            "is_augmented": bool(row.get("is_augmented", False)),
            "augmentation": row.get("augmentation", "original"),
        }
        record.update(vector.to_dict())
        rows.append(record)

    features_df = pd.DataFrame(rows)
    feature_names = feature_names or []
    index_df = pd.DataFrame({
        "feature_index": np.arange(len(feature_names), dtype=int),
        "feature_name": feature_names,
        "family": [name.split("__", 1)[0] for name in feature_names],
    })
    features_df.to_csv(output_dir / "features_all.csv", index=False)
    expanded.to_csv(output_dir / "annotations_with_augmented_train.csv", index=False)
    index_df.to_csv(output_dir / "feature_index.csv", index=False)
    return features_df, expanded, feature_names
