"""Training-only image augmentation transforms for Milestone 2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from minicv import clip_pixels, gaussian_filter, read_image, rotate, save_image, translate


def horizontal_flip(image: np.ndarray) -> np.ndarray:
    """Flip an image left-to-right.

    This is implemented inside the project library so the pipeline does not use
    external image-processing tools for augmentation.
    """
    return image[:, ::-1].astype(np.float32)


def brightness_contrast(image: np.ndarray, brightness: float = 0.0, contrast: float = 1.0) -> np.ndarray:
    """Apply brightness and contrast perturbation."""
    if contrast <= 0:
        raise ValueError("contrast must be positive.")
    out = (image.astype(np.float32) - 127.5) * contrast + 127.5 + brightness
    return clip_pixels(out, 0, 255)


def gaussian_noise(image: np.ndarray, rng: np.random.Generator, sigma: float = 8.0) -> np.ndarray:
    """Add Gaussian sensor noise."""
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    return clip_pixels(image.astype(np.float32) + rng.normal(0, sigma, size=image.shape), 0, 255)


def random_crop_resize(image: np.ndarray, rng: np.random.Generator, crop_ratio: float = 0.86) -> np.ndarray:
    """Crop the central/random region and resize back using MiniCV resize."""
    from minicv import resize

    if not (0 < crop_ratio <= 1):
        raise ValueError("crop_ratio must be in (0, 1].")
    h, w = image.shape[:2]
    ch = max(2, int(round(h * crop_ratio)))
    cw = max(2, int(round(w * crop_ratio)))
    top = int(rng.integers(0, h - ch + 1))
    left = int(rng.integers(0, w - cw + 1))
    crop = image[top:top + ch, left:left + cw]
    return resize(crop, (h, w), interpolation="bilinear")


def augment_training_image(image: np.ndarray, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    """Return six deterministic categories of augmentations for a training image.

    The required five transforms are exceeded here: rotation, translation,
    horizontal flip, brightness/contrast, blur, noise, and crop-resize.
    """
    image = image.astype(np.float32)
    return [
        ("rot", rotate(image, float(rng.uniform(-18, 18)), interpolation="bilinear", fill_value=float(np.median(image)))),
        ("trans", translate(image, float(rng.uniform(-5, 5)), float(rng.uniform(-5, 5)), interpolation="bilinear", fill_value=float(np.median(image)))),
        ("flip", horizontal_flip(image)),
        ("bc", brightness_contrast(image, brightness=float(rng.uniform(-20, 20)), contrast=float(rng.uniform(0.82, 1.22)))),
        ("blur", gaussian_filter(image, kernel_size=3, sigma=float(rng.uniform(0.55, 1.15)))),
        ("noise", gaussian_noise(image, rng, sigma=float(rng.uniform(4, 12)))),
        ("crop", random_crop_resize(image, rng, crop_ratio=float(rng.uniform(0.82, 0.92)))),
    ]


def build_augmented_training_rows(
    annotations: pd.DataFrame,
    dataset_root: str | Path,
    output_dir: str | Path,
    max_aug_per_image: int = 5,
    seed: int = 123,
) -> pd.DataFrame:
    """Create augmented PNG files for training samples only and return new rows."""
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    aug_dir = output_dir / "augmented_train"
    aug_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    train_rows = annotations[annotations["split"] == "train"].reset_index(drop=True)
    for _, row in train_rows.iterrows():
        image = read_image(dataset_root / row["relative_path"], mode="rgb")
        for aug_index, (name, aug) in enumerate(augment_training_image(image, rng)[:max_aug_per_image]):
            image_id = f"{row['image_id']}_aug_{name}"
            file_name = f"{image_id}.png"
            save_image(aug_dir / file_name, aug)
            new_row = dict(row)
            new_row.update({
                "image_id": image_id,
                "relative_path": str(Path("augmented_train") / file_name).replace("\\", "/"),
                "split": "train",
                "is_augmented": True,
                "augmentation": name,
            })
            rows.append(new_row)
    return pd.DataFrame(rows)
