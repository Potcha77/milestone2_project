"""MRMR feature selection for the dominant feature subset."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _discretize_feature(x: np.ndarray, bins: int = 10) -> np.ndarray:
    """Discretize a continuous feature into equal-frequency-ish bins."""
    x = np.asarray(x, dtype=np.float64)
    if np.allclose(x, x[0]):
        return np.zeros_like(x, dtype=np.int64)
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.digitize(x, edges[1:-1], right=False).astype(np.int64)
    return np.digitize(x, edges[1:-1], right=False).astype(np.int64)


def _mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """Compute discrete mutual information I(a;b) from scratch."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    a_vals, a_inv = np.unique(a, return_inverse=True)
    b_vals, b_inv = np.unique(b, return_inverse=True)
    joint = np.zeros((len(a_vals), len(b_vals)), dtype=np.float64)
    for i in range(a.size):
        joint[a_inv[i], b_inv[i]] += 1.0
    joint /= max(a.size, 1)
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    expected = pa @ pb
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log((joint[mask] + 1e-12) / (expected[mask] + 1e-12))))


def mrmr_select(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    k: int = 30,
    bins: int = 10,
) -> pd.DataFrame:
    """Select top-K features using Minimum Redundancy Maximum Relevance.

    Relevance is mutual information with the class label. Redundancy is the
    average absolute Pearson correlation with features already selected. The
    selected feature score is ``relevance - redundancy``.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}.")
    if len(feature_names) != X.shape[1]:
        raise ValueError("feature_names length must equal X.shape[1].")
    k = min(int(k), X.shape[1])
    if k <= 0:
        raise ValueError("k must be positive.")

    Xd = np.column_stack([_discretize_feature(X[:, j], bins=bins) for j in range(X.shape[1])])
    relevance = np.array([_mutual_information(Xd[:, j], y) for j in range(X.shape[1])], dtype=np.float64)
    selected: list[int] = []
    remaining = set(range(X.shape[1]))
    scores: list[float] = []
    redundancies: list[float] = []

    corr = np.corrcoef(np.nan_to_num(X, copy=True), rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)

    for _ in range(k):
        best_j = None
        best_score = -np.inf
        best_red = 0.0
        for j in remaining:
            redundancy = 0.0 if not selected else float(np.mean(corr[j, selected]))
            score = float(relevance[j] - redundancy)
            if score > best_score:
                best_score = score
                best_j = j
                best_red = redundancy
        assert best_j is not None
        selected.append(best_j)
        remaining.remove(best_j)
        scores.append(best_score)
        redundancies.append(best_red)

    return pd.DataFrame({
        "rank": np.arange(1, len(selected) + 1),
        "feature_index": selected,
        "feature_name": [feature_names[i] for i in selected],
        "family": [feature_names[i].split("__", 1)[0] for i in selected],
        "relevance_mi": relevance[selected],
        "redundancy_corr": redundancies,
        "mrmr_score": scores,
    })
