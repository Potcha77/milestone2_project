"""Optimizers, schedulers, logging, and checkpoint helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels to one-hot rows."""
    out = np.zeros((len(y), num_classes), dtype=np.float32)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def cross_entropy_from_logits(logits: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> tuple[float, np.ndarray]:
    """Return cross-entropy loss and probabilities."""
    probs = stable_softmax(logits)
    clipped = np.clip(probs[np.arange(len(y)), y.astype(int)], eps, 1.0)
    return float(-np.mean(np.log(clipped))), probs


def accuracy_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    """Return accuracy from logits."""
    return float(np.mean(np.argmax(logits, axis=1) == y))


def clip_gradients(grads: dict[str, np.ndarray], max_norm: float | None) -> dict[str, np.ndarray]:
    """Clip gradients by global L2 norm."""
    if max_norm is None or max_norm <= 0:
        return grads
    total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        return {k: g * scale for k, g in grads.items()}
    return grads


class StepLRScheduler:
    """Step-decay learning-rate scheduler."""

    def __init__(self, initial_lr: float, step_size: int = 5, gamma: float = 0.5) -> None:
        self.initial_lr = float(initial_lr)
        self.step_size = int(step_size)
        self.gamma = float(gamma)

    def lr_at(self, epoch: int) -> float:
        """Return learning rate for a zero-based epoch."""
        return self.initial_lr * (self.gamma ** (epoch // max(self.step_size, 1)))


class SGDOptimizer:
    """Plain stochastic gradient descent."""

    def __init__(self, lr: float, weight_decay: float = 0.0) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        """Update parameters in place."""
        for k in params:
            grad = grads[k] + self.weight_decay * params[k]
            params[k] -= self.lr * grad

    def state_dict(self) -> dict[str, Any]:
        return {"lr": self.lr, "weight_decay": self.weight_decay}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lr = float(state.get("lr", self.lr))
        self.weight_decay = float(state.get("weight_decay", self.weight_decay))


class AdamOptimizer:
    """Adam optimizer implemented with NumPy."""

    def __init__(self, lr: float, weight_decay: float = 0.0, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        """Update parameters in place."""
        self.t += 1
        for k in params:
            grad = grads[k] + self.weight_decay * params[k]
            self.m.setdefault(k, np.zeros_like(params[k]))
            self.v.setdefault(k, np.zeros_like(params[k]))
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grad
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (grad * grad)
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "t": self.t,
            "m": {k: v.tolist() for k, v in self.m.items()},
            "v": {k: v.tolist() for k, v in self.v.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lr = float(state.get("lr", self.lr))
        self.weight_decay = float(state.get("weight_decay", self.weight_decay))
        self.beta1 = float(state.get("beta1", self.beta1))
        self.beta2 = float(state.get("beta2", self.beta2))
        self.eps = float(state.get("eps", self.eps))
        self.t = int(state.get("t", self.t))
        self.m = {k: np.asarray(v, dtype=np.float32) for k, v in state.get("m", {}).items()}
        self.v = {k: np.asarray(v, dtype=np.float32) for k, v in state.get("v", {}).items()}


def make_optimizer(name: str, lr: float, weight_decay: float) -> SGDOptimizer | AdamOptimizer:
    """Factory for required SGD and advanced Adam optimizers."""
    if name == "sgd":
        return SGDOptimizer(lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return AdamOptimizer(lr=lr, weight_decay=weight_decay)
    raise ValueError("optimizer name must be 'sgd' or 'adam'.")


def append_log(log_path: str | Path, row: dict[str, Any]) -> None:
    """Append one training row to logs.csv."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists()
    columns = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "learning_rate"]
    with log_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row[k] for k in columns})


def save_checkpoint(run_dir: str | Path, params: dict[str, np.ndarray], optimizer: Any, config: dict[str, Any], epoch: int, val_loss: float) -> None:
    """Save best checkpoint and full configuration for resumable training."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez(run_dir / "best_checkpoint.npz", **params)
    metadata = {
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
    }
    with (run_dir / "best_checkpoint.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_checkpoint(run_dir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load parameters and metadata from a checkpoint."""
    run_dir = Path(run_dir)
    arrays = np.load(run_dir / "best_checkpoint.npz")
    params = {k: arrays[k].astype(np.float32) for k in arrays.files}
    with (run_dir / "best_checkpoint.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return params, metadata
