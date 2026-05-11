"""K-nearest-neighbor classifier implemented from scratch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from minicv_ml.metrics import accuracy_score


class KNNClassifier:
    """Simple KNN classifier with a from-scratch Euclidean distance metric."""

    def __init__(self, k: int = 3) -> None:
        if k <= 0:
            raise ValueError("k must be positive.")
        self.k = int(k)
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        """Store training features and labels."""
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}.")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")
        self.X_train = X.astype(np.float32)
        self.y_train = y.astype(np.int64)
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        """Compute Euclidean distances without using sklearn/scipy."""
        if self.X_train is None:
            raise RuntimeError("KNNClassifier must be fitted before prediction.")
        X = X.astype(np.float32)
        diff = X[:, None, :] - self.X_train[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels for feature matrix X."""
        if self.y_train is None:
            raise RuntimeError("KNNClassifier must be fitted before prediction.")
        dists = self._distances(X)
        nearest = np.argsort(dists, axis=1)[:, : self.k]
        predictions = []
        for neighbors in nearest:
            labels, counts = np.unique(self.y_train[neighbors], return_counts=True)
            predictions.append(int(labels[np.argmax(counts)]))
        return np.asarray(predictions, dtype=np.int64)


def sweep_knn_k(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, k_values: list[int]) -> tuple[KNNClassifier, pd.DataFrame]:
    """Train KNN over several k values and return the best validation model."""
    records = []
    best_model = None
    best_acc = -1.0
    for k in k_values:
        model = KNNClassifier(k=k).fit(X_train, y_train)
        pred = model.predict(X_val)
        acc = accuracy_score(y_val, pred)
        records.append({"k": k, "val_acc": acc})
        if acc > best_acc:
            best_acc = acc
            best_model = model
    assert best_model is not None
    return best_model, pd.DataFrame(records)
