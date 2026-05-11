"""Small CNN from scratch with Conv2D, ReLU, MaxPool, FC, and softmax loss."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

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


def conv2d_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Multi-channel valid Conv2D forward pass.

    Parameters
    ----------
    x:
        Input tensor ``(N, H, W, C)``.
    w:
        Filters ``(F, KH, KW, C)``.
    b:
        Bias ``(F,)``.
    """
    n, h, ww, c = x.shape
    f, kh, kw, wc = w.shape
    if c != wc:
        raise ValueError(f"input channels {c} do not match filter channels {wc}.")
    out_h = h - kh + 1
    out_w = ww - kw + 1
    out = np.zeros((n, out_h, out_w, f), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[:, i:i + kh, j:j + kw, :]
            out[:, i, j, :] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out, (x, w)


def conv2d_backward(dout: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-channel valid Conv2D backward pass."""
    x, w = cache
    n, h, ww, c = x.shape
    f, kh, kw, _ = w.shape
    _, out_h, out_w, _ = dout.shape
    dx = np.zeros_like(x, dtype=np.float32)
    dw = np.zeros_like(w, dtype=np.float32)
    db = dout.sum(axis=(0, 1, 2)).astype(np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[:, i:i + kh, j:j + kw, :]
            for filt in range(f):
                weights = dout[:, i, j, filt][:, None, None, None]
                dw[filt] += np.sum(patch * weights, axis=0)
                dx[:, i:i + kh, j:j + kw, :] += w[filt][None, ...] * weights
    return dx, dw, db


def relu_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ReLU forward pass."""
    return np.maximum(x, 0).astype(np.float32), x


def relu_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    """ReLU backward pass."""
    return (dout * (cache > 0)).astype(np.float32)


def maxpool2x2_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2x2 stride-2 max-pooling forward pass."""
    n, h, w, c = x.shape
    h2 = h // 2 * 2
    w2 = w // 2 * 2
    cropped = x[:, :h2, :w2, :]
    reshaped = cropped.reshape(n, h2 // 2, 2, w2 // 2, 2, c)
    out = reshaped.max(axis=(2, 4))
    return out.astype(np.float32), cropped


def maxpool2x2_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    """2x2 stride-2 max-pooling backward pass."""
    x = cache
    n, h, w, c = x.shape
    reshaped = x.reshape(n, h // 2, 2, w // 2, 2, c)
    max_values = reshaped.max(axis=(2, 4), keepdims=True)
    mask = reshaped == max_values
    counts = mask.sum(axis=(2, 4), keepdims=True)
    dx_reshaped = mask * (dout[:, :, None, :, None, :] / np.maximum(counts, 1))
    return dx_reshaped.reshape(n, h, w, c).astype(np.float32)


class SimpleCNN:
    """A compact CNN for six-class image classification from scratch."""

    def __init__(self, input_shape: tuple[int, int, int], num_classes: int, num_filters: int = 6, kernel_size: int = 3, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        h, w, c = input_shape
        conv_h = h - kernel_size + 1
        conv_w = w - kernel_size + 1
        pool_h = conv_h // 2
        pool_w = conv_w // 2
        flat_dim = pool_h * pool_w * num_filters
        scale = np.sqrt(2.0 / (kernel_size * kernel_size * c))
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.params = {
            "Wc": rng.normal(0, scale, size=(num_filters, kernel_size, kernel_size, c)).astype(np.float32),
            "bc": np.zeros(num_filters, dtype=np.float32),
            "Wf": rng.normal(0, 0.01, size=(flat_dim, num_classes)).astype(np.float32),
            "bf": np.zeros(num_classes, dtype=np.float32),
        }

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
        """Run a complete CNN forward pass."""
        conv, conv_cache = conv2d_forward(X, self.params["Wc"], self.params["bc"])
        relu, relu_cache = relu_forward(conv)
        pool, pool_cache = maxpool2x2_forward(relu)
        flat = pool.reshape(pool.shape[0], -1)
        logits = flat @ self.params["Wf"] + self.params["bf"]
        cache = {"conv": conv_cache, "relu": relu_cache, "pool": pool_cache, "pool_shape": pool.shape, "flat": flat}
        return logits.astype(np.float32), cache

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        logits, _ = self.forward(X)
        return np.argmax(logits, axis=1).astype(np.int64)

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> tuple[float, dict[str, np.ndarray]]:
        """Compute softmax cross-entropy loss and CNN gradients."""
        logits, cache = self.forward(X)
        loss, probs = cross_entropy_from_logits(logits, y)
        if l2 > 0:
            loss += 0.5 * l2 * (float(np.sum(self.params["Wc"] ** 2)) + float(np.sum(self.params["Wf"] ** 2)))
        probs[np.arange(len(y)), y.astype(int)] -= 1.0
        probs /= len(y)
        flat = cache["flat"]
        dWf = flat.T @ probs + l2 * self.params["Wf"]
        dbf = probs.sum(axis=0)
        dflat = probs @ self.params["Wf"].T
        dpool = dflat.reshape(cache["pool_shape"])
        drelu_crop = maxpool2x2_backward(dpool, cache["pool"])
        relu_cache = cache["relu"]
        drelu = np.zeros_like(relu_cache, dtype=np.float32)
        drelu[:, :drelu_crop.shape[1], :drelu_crop.shape[2], :] = drelu_crop
        dconv = relu_backward(drelu, relu_cache)
        _, dWc, dbc = conv2d_backward(dconv, cache["conv"])
        dWc += l2 * self.params["Wc"]
        grads = {"Wc": dWc, "bc": dbc, "Wf": dWf, "bf": dbf}
        return float(loss), {k: v.astype(np.float32) for k, v in grads.items()}

    def set_params(self, params: dict[str, np.ndarray]) -> None:
        """Replace parameters, used for checkpoint loading."""
        self.params = {k: v.astype(np.float32) for k, v in params.items()}


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    run_dir: str | Path,
    config: dict[str, Any] | None = None,
    resume: bool = False,
) -> SimpleCNN:
    """Train the from-scratch CNN with mini-batches, Adam/SGD, LR schedule, and early stopping."""
    cfg = {
        "epochs": 8,
        "batch_size": 16,
        "lr": 0.01,
        "optimizer": "adam",
        "weight_decay": 1e-4,
        "l2": 1e-4,
        "grad_clip": 5.0,
        "patience": 4,
        "scheduler_step": 4,
        "scheduler_gamma": 0.5,
        "num_filters": 6,
        "kernel_size": 3,
        "seed": 13,
    }
    if config:
        cfg.update(config)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    model = SimpleCNN(X_train.shape[1:], num_classes, num_filters=cfg["num_filters"], kernel_size=cfg["kernel_size"], seed=cfg["seed"])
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
        train_logits, _ = model.forward(X_train)
        val_logits, _ = model.forward(X_val)
        train_acc = accuracy_from_logits(train_logits, y_train)
        val_acc = accuracy_from_logits(val_logits, y_val)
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
