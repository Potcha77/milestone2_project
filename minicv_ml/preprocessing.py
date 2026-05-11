"""Preprocessing utilities using the MiniCV image-processing backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from minicv import clip_pixels, read_image, resize, rgb_to_grayscale


def preprocess_image(
    path: str | Path,
    image_size: tuple[int, int] = (64, 64),
    as_gray: bool = False,
    normalize: str = "unit",
) -> np.ndarray:
    """Read, resize, and normalize one image.

    Parameters
    ----------
    path:
        Image path.
    image_size:
        Output ``(height, width)``.
    as_gray:
        If true, return a 2D grayscale image.
    normalize:
        ``"none"`` keeps the MiniCV ``[0, 255]`` convention; ``"unit"`` returns
        values in ``[0, 1]``; ``"zero_mean"`` returns approximately standardized
        pixels. Unit normalization is used for model training because it keeps
        gradients numerically stable.

    Returns
    -------
    numpy.ndarray
        Preprocessed float32 image.
    """
    image = read_image(path, mode="rgb")
    image = resize(image, image_size, interpolation="bilinear")
    image = clip_pixels(image, 0.0, 255.0)
    if as_gray:
        image = rgb_to_grayscale(image)
    if normalize == "none":
        return image.astype(np.float32)
    if normalize == "unit":
        return (image.astype(np.float32) / 255.0)
    if normalize == "zero_mean":
        image = image.astype(np.float32) / 255.0
        return ((image - image.mean()) / (image.std() + 1e-8)).astype(np.float32)
    raise ValueError("normalize must be one of 'none', 'unit', or 'zero_mean'.")


def images_to_array(
    annotations: pd.DataFrame,
    dataset_root: str | Path,
    split: str,
    image_size: tuple[int, int] = (32, 32),
    as_gray: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one split into NumPy arrays for model training/evaluation."""
    dataset_root = Path(dataset_root)
    rows = annotations[annotations["split"] == split].reset_index(drop=True)
    images = []
    labels = []
    ids = []
    for _, row in rows.iterrows():
        image = preprocess_image(dataset_root / row["relative_path"], image_size=image_size, as_gray=as_gray, normalize="unit")
        images.append(image)
        labels.append(int(row["label"]))
        ids.append(str(row["image_id"]))
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64), ids
