"""Visualization helpers for reports and verification panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from minicv import read_image
from .augmentation import augment_training_image


def plot_class_distribution(annotations: pd.DataFrame, output_path: str | Path) -> None:
    """Save a class-by-split distribution plot."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = annotations.pivot_table(index="class_name", columns="split", values="image_id", aggfunc="count", fill_value=0)
    table.plot(kind="bar", figsize=(9, 4))
    plt.title("Class Distribution by Split")
    plt.ylabel("Number of images")
    plt.xlabel("Class")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_augmentation_panel(image_path: str | Path, output_path: str | Path, seed: int = 1) -> None:
    """Save a before/after augmentation panel for one training image."""
    image = read_image(image_path, mode="rgb")
    rng = np.random.default_rng(seed)
    augmented = augment_training_image(image, rng)[:5]
    items = [("original", image)] + augmented
    cols = len(items)
    plt.figure(figsize=(2.2 * cols, 2.4))
    for i, (title, img) in enumerate(items, start=1):
        plt.subplot(1, cols, i)
        plt.imshow(np.clip(img, 0, 255).astype(np.uint8))
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion(cm: np.ndarray, class_names: list[str], output_path: str | Path, title: str) -> None:
    """Save a confusion matrix plot."""
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_training_log(log_csv: str | Path, output_path: str | Path, title: str) -> None:
    """Save a loss/accuracy training curve from logs.csv."""
    df = pd.read_csv(log_csv)
    plt.figure(figsize=(7, 4))
    plt.plot(df["epoch"], df["train_loss"], label="train_loss")
    plt.plot(df["epoch"], df["val_loss"], label="val_loss")
    plt.plot(df["epoch"], df["train_acc"], label="train_acc")
    plt.plot(df["epoch"], df["val_acc"], label="val_acc")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()
