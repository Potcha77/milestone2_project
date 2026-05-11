"""Dataset preparation for Milestone 2.

This module creates a balanced six-class synthetic machine-vision dataset with
controlled intra-class variability. It stores every ground-truth label in a CSV
annotation file and creates train/validation/test splits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from minicv import clip_pixels, gaussian_filter, save_image, rotate, translate

CLASS_NAMES = ["circle", "square", "triangle", "diamond", "cross", "ring"]


def _base_background(size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a noisy RGB background with lighting variation."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    gradient = 30 + 30 * (xx / max(size - 1, 1)) + 20 * (yy / max(size - 1, 1))
    cx = rng.uniform(0.25 * size, 0.75 * size)
    cy = rng.uniform(0.25 * size, 0.75 * size)
    radial = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (0.45 * size) ** 2)) * rng.uniform(20, 55)
    noise = rng.normal(0, rng.uniform(3, 10), size=(size, size))
    gray = gradient + radial + noise
    tint = rng.uniform(0.85, 1.15, size=3).astype(np.float32)
    bg = gray[..., None] * tint[None, None, :]
    return clip_pixels(bg, 0, 255)


def _random_color(class_id: int, rng: np.random.Generator) -> np.ndarray:
    """Return a class-stable but variable RGB color."""
    palettes = np.array([
        [230, 80, 80],
        [80, 180, 240],
        [80, 220, 130],
        [230, 180, 70],
        [180, 90, 230],
        [245, 245, 120],
    ], dtype=np.float32)
    color = palettes[class_id] + rng.normal(0, 20, size=3)
    return np.clip(color, 35, 245).astype(np.float32)


def _draw_shape_mask(class_id: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a binary mask for one object class.

    NumPy is used here only to synthesize dataset labels and pixels; all
    preprocessing and augmentation later use the student's MiniCV backend.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size / 2 + rng.uniform(-5, 5)
    cy = size / 2 + rng.uniform(-5, 5)
    scale = rng.uniform(0.22, 0.33) * size

    if class_id == 0:  # circle
        return ((xx - cx) ** 2 + (yy - cy) ** 2 <= scale ** 2)
    if class_id == 1:  # square
        return (np.abs(xx - cx) <= scale) & (np.abs(yy - cy) <= scale)
    if class_id == 2:  # triangle
        p1 = np.array([cx, cy - 1.25 * scale])
        p2 = np.array([cx - 1.15 * scale, cy + scale])
        p3 = np.array([cx + 1.15 * scale, cy + scale])
        return _points_in_triangle(xx, yy, p1, p2, p3)
    if class_id == 3:  # diamond
        return (np.abs(xx - cx) + np.abs(yy - cy)) <= 1.35 * scale
    if class_id == 4:  # cross
        arm = scale * 0.42
        long = scale * 1.35
        vertical = (np.abs(xx - cx) <= arm) & (np.abs(yy - cy) <= long)
        horizontal = (np.abs(yy - cy) <= arm) & (np.abs(xx - cx) <= long)
        return vertical | horizontal
    if class_id == 5:  # ring
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        return (r2 <= (1.18 * scale) ** 2) & (r2 >= (0.62 * scale) ** 2)
    raise ValueError(f"class_id must be in [0, {len(CLASS_NAMES)-1}], got {class_id}.")


def _points_in_triangle(xx: np.ndarray, yy: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Vectorized point-in-triangle test."""
    denominator = ((p2[1] - p3[1]) * (p1[0] - p3[0]) + (p3[0] - p2[0]) * (p1[1] - p3[1]))
    a = ((p2[1] - p3[1]) * (xx - p3[0]) + (p3[0] - p2[0]) * (yy - p3[1])) / denominator
    b = ((p3[1] - p1[1]) * (xx - p3[0]) + (p1[0] - p3[0]) * (yy - p3[1])) / denominator
    c = 1.0 - a - b
    return (a >= 0) & (b >= 0) & (c >= 0)


def make_shape_image(class_id: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Generate one RGB synthetic image for a class.

    Parameters
    ----------
    class_id:
        Integer index into ``CLASS_NAMES``.
    size:
        Height and width of the generated square image.
    rng:
        Random number generator.

    Returns
    -------
    numpy.ndarray
        RGB float32 image in ``[0, 255]``.
    """
    bg = _base_background(size, rng)
    mask = _draw_shape_mask(class_id, size, rng)
    color = _random_color(class_id, rng)
    image = bg.copy()
    image[mask] = 0.72 * image[mask] + 0.28 * color
    image[mask] = 0.20 * image[mask] + 0.80 * color

    # Soft class-independent appearance changes.
    if rng.random() < 0.55:
        image = gaussian_filter(image, kernel_size=3, sigma=rng.uniform(0.5, 1.1))
    image = rotate(image, float(rng.uniform(-22, 22)), interpolation="bilinear", fill_value=float(np.median(bg)))
    image = translate(image, float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4)), interpolation="bilinear", fill_value=float(np.median(bg)))
    contrast = rng.uniform(0.85, 1.25)
    brightness = rng.uniform(-18, 18)
    image = (image - 127.5) * contrast + 127.5 + brightness
    return clip_pixels(image, 0, 255)


def generate_shape_dataset(
    output_dir: str | Path,
    images_per_class: int = 30,
    image_size: int = 96,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    """Generate a balanced six-class dataset and an annotation CSV.

    Parameters
    ----------
    output_dir:
        Folder where ``images/`` and ``annotations.csv`` will be created.
    images_per_class:
        Number of original images per class.
    image_size:
        Width and height of each generated image.
    train_ratio, val_ratio:
        Split ratios; the remaining samples become test samples.
    seed:
        Reproducibility seed.

    Returns
    -------
    pathlib.Path
        Path to the generated annotation CSV.
    """
    if images_per_class < 6:
        raise ValueError("images_per_class should be at least 6 so every split receives samples.")
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")

    output_dir = Path(output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        indices = np.arange(images_per_class)
        rng.shuffle(indices)
        n_train = int(round(images_per_class * train_ratio))
        n_val = int(round(images_per_class * val_ratio))
        train_ids = set(indices[:n_train])
        val_ids = set(indices[n_train:n_train + n_val])
        for i in range(images_per_class):
            split = "train" if i in train_ids else "val" if i in val_ids else "test"
            image = make_shape_image(class_id, image_size, rng)
            file_name = f"{class_name}_{i:03d}.png"
            save_image(image_dir / file_name, image)
            rows.append({
                "image_id": f"{class_name}_{i:03d}",
                "relative_path": f"images/{file_name}",
                "label": class_id,
                "class_name": class_name,
                "split": split,
                "width": image_size,
                "height": image_size,
            })

    annotations = pd.DataFrame(rows).sort_values(["class_name", "image_id"]).reset_index(drop=True)
    csv_path = output_dir / "annotations.csv"
    annotations.to_csv(csv_path, index=False)
    return csv_path


def load_annotations(path: str | Path) -> pd.DataFrame:
    """Load and validate the dataset annotation CSV."""
    df = pd.read_csv(path)
    required = {"image_id", "relative_path", "label", "class_name", "split"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"annotation file is missing columns: {sorted(missing)}")
    if df["class_name"].nunique() < 6:
        raise ValueError("Milestone 2 requires at least 6 classes.")
    return df


def split_summary(annotations: pd.DataFrame) -> pd.DataFrame:
    """Return a class-by-split count table."""
    return annotations.pivot_table(index="class_name", columns="split", values="image_id", aggfunc="count", fill_value=0)
