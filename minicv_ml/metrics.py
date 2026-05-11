"""Evaluation metrics computed from scratch."""

from __future__ import annotations

import numpy as np
import pandas as pd


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return classification accuracy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred must have same shape, got {y_true.shape} and {y_pred.shape}.")
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Return a CxC confusion matrix where rows are true labels."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        cm[t, p] += 1
    return cm


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute precision, recall, F1 per class plus macro/weighted F1."""
    num_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, num_classes)
    rows = []
    supports = cm.sum(axis=1)
    f1_values = []
    for idx, name in enumerate(class_names):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - cm[idx, idx])
        fn = float(cm[idx, :].sum() - cm[idx, idx])
        precision = tp / max(tp + fp, 1e-12)
        recall = tp / max(tp + fn, 1e-12)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1_values.append(f1)
        rows.append({
            "class": name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(supports[idx]),
        })
    macro_f1 = float(np.mean(f1_values))
    weighted_f1 = float(np.sum(np.asarray(f1_values) * supports) / max(supports.sum(), 1))
    summary = {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": macro_f1, "weighted_f1": weighted_f1}
    return pd.DataFrame(rows), summary
