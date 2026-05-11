"""Multiclass softmax regression from scratch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from minicv_ml.training_utils import (
    StepLRScheduler,
    accuracy_from_logits,
    append_log,
    clip_gradients,
    cross_entropy_from_logits,
    load_checkpoint,
    make_optimizer,
    save_checkpoint,
)


class SoftmaxRegression:
    """Linear multiclass classifier trained with softmax cross-entropy."""

    def __init__(self, input_dim: int, num_classes: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.params = {
            "W": rng.normal(0, 0.01, size=(input_dim, num_classes)).astype(np.float32),
            "b": np.zeros(num_classes, dtype=np.float32),
        }

    def logits(self, X: np.ndarray) -> np.ndarray:
        """Compute class logits."""
        return X @ self.params["W"] + self.params["b"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return np.argmax(self.logits(X), axis=1).astype(np.int64)

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> tuple[float, dict[str, np.ndarray]]:
        """Return cross-entropy loss and gradients."""
        logits = self.logits(X)
        loss, probs = cross_entropy_from_logits(logits, y)
        if l2 > 0:
            loss += 0.5 * l2 * float(np.sum(self.params["W"] ** 2))
        probs[np.arange(len(y)), y.astype(int)] -= 1.0
        probs /= len(y)
        grads = {
            "W": X.T @ probs + l2 * self.params["W"],
            "b": probs.sum(axis=0),
        }
        return float(loss), {k: v.astype(np.float32) for k, v in grads.items()}

    def set_params(self, params: dict[str, np.ndarray]) -> None:
        """Replace model parameters."""
        self.params = {k: v.astype(np.float32) for k, v in params.items()}


def train_softmax_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    run_dir: str | Path,
    config: dict[str, Any] | None = None,
    resume: bool = False,
) -> SoftmaxRegression:
    """Train softmax regression with mini-batches, optimizer, scheduler, and checkpoints."""
    cfg = {
        "epochs": 25,
        "batch_size": 32,
        "lr": 0.05,
        "optimizer": "adam",
        "weight_decay": 1e-4,
        "l2": 1e-4,
        "grad_clip": 5.0,
        "patience": 6,
        "scheduler_step": 8,
        "scheduler_gamma": 0.5,
        "seed": 7,
    }
    if config:
        cfg.update(config)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    model = SoftmaxRegression(X_train.shape[1], num_classes, seed=cfg["seed"])
    scheduler = StepLRScheduler(cfg["lr"], cfg["scheduler_step"], cfg["scheduler_gamma"])
    optimizer = make_optimizer(cfg["optimizer"], cfg["lr"], cfg["weight_decay"])
    start_epoch = 0
    best_val = np.inf

    if resume and (run_dir / "best_checkpoint.npz").exists():
        params, metadata = load_checkpoint(run_dir)
        model.set_params(params)
        optimizer.load_state_dict(metadata.get("optimizer_state", {}))
        start_epoch = int(metadata.get("epoch", -1)) + 1
        best_val = float(metadata.get("val_loss", np.inf))

    wait = 0
    for epoch in range(start_epoch, cfg["epochs"]):
        optimizer.lr = scheduler.lr_at(epoch)
        indices = rng.permutation(len(X_train))
        for start in range(0, len(indices), cfg["batch_size"]):
            batch_idx = indices[start:start + cfg["batch_size"]]
            _, grads = model.loss_and_grads(X_train[batch_idx], y_train[batch_idx], l2=cfg["l2"])
            grads = clip_gradients(grads, cfg["grad_clip"])
            optimizer.step(model.params, grads)

        train_loss, _ = model.loss_and_grads(X_train, y_train, l2=cfg["l2"])
        val_loss, _ = model.loss_and_grads(X_val, y_val, l2=cfg["l2"])
        train_acc = accuracy_from_logits(model.logits(X_train), y_train)
        val_acc = accuracy_from_logits(model.logits(X_val), y_val)
        append_log(run_dir / "logs.csv", {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "learning_rate": optimizer.lr,
        })
        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            save_checkpoint(run_dir, model.params, optimizer, cfg, epoch, val_loss)
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break

    if (run_dir / "best_checkpoint.npz").exists():
        params, _ = load_checkpoint(run_dir)
        model.set_params(params)
    return model
