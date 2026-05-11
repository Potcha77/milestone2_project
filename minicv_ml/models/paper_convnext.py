"""Framework benchmark model inspired by ConvNeXt (Liu et al., CVPR 2022).

The Milestone 2 exception allows a deep-learning framework for the paper model
only. Dataset decoding and transformations should still happen through MiniCV
before tensors are passed into this PyTorch model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


class TorchUnavailableError(ImportError):
    """Raised when PyTorch is required but not installed."""


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        torch.set_num_threads(1)
    except Exception as exc:  # pragma: no cover - depends on local environment
        raise TorchUnavailableError("PyTorch is required for the optional ConvNeXt paper benchmark. Install torch to run it.") from exc
    return torch, nn


def build_tiny_convnext(num_classes: int = 6, in_channels: int = 3):
    """Build a tiny ConvNeXt-style classifier in PyTorch.

    The block uses depthwise convolution, channels-last LayerNorm, pointwise MLP
    layers, GELU, and residual connections: the central ideas of ConvNeXt.
    """
    torch, nn = _require_torch()

    class ConvNeXtBlock(nn.Module):
        def __init__(self, channels: int, mlp_ratio: int = 4) -> None:
            super().__init__()
            self.dwconv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
            self.norm = nn.LayerNorm(channels)
            self.pw1 = nn.Linear(channels, mlp_ratio * channels)
            self.act = nn.GELU()
            self.pw2 = nn.Linear(mlp_ratio * channels, channels)

        def forward(self, x):
            residual = x
            x = self.dwconv(x)
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
            x = self.pw1(x)
            x = self.act(x)
            x = self.pw2(x)
            x = x.permute(0, 3, 1, 2)
            return x + residual

    class TinyConvNeXt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 24, kernel_size=4, stride=4),
                nn.BatchNorm2d(24),
            )
            self.blocks = nn.Sequential(ConvNeXtBlock(24), ConvNeXtBlock(24))
            self.down = nn.Sequential(nn.Conv2d(24, 48, kernel_size=2, stride=2), nn.BatchNorm2d(48), ConvNeXtBlock(48))
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.LayerNorm(48), nn.Linear(48, num_classes))

        def forward(self, x):
            x = self.stem(x)
            x = self.blocks(x)
            x = self.down(x)
            return self.head(x)

    return TinyConvNeXt()


def numpy_images_to_torch(images: np.ndarray):
    """Convert MiniCV-preprocessed NHWC NumPy images in [0, 1] to torch NCHW."""
    torch, _ = _require_torch()
    if images.ndim != 4:
        raise ValueError(f"expected images with shape (N,H,W,C), got {images.shape}.")
    return torch.tensor(images.transpose(0, 3, 1, 2), dtype=torch.float32)


def train_tiny_convnext(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    run_dir: str | Path | None = None,
):
    """Train the optional paper model benchmark with PyTorch.

    When ``run_dir`` is provided, this function saves ``logs.csv`` plus a
    ``best_checkpoint.pt`` file containing the model state, optimizer state,
    best epoch, best validation loss, and the full run configuration.
    """
    import json
    import pandas as pd

    torch, nn = _require_torch()
    model = build_tiny_convnext(num_classes=num_classes, in_channels=X_train.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    train_x = numpy_images_to_torch(X_train)
    val_x = numpy_images_to_torch(X_val)
    train_y = torch.tensor(y_train, dtype=torch.long)
    val_y = torch.tensor(y_val, dtype=torch.long)
    history = []
    rng = np.random.default_rng(99)
    best_val = float("inf")
    best_payload = None
    config = {
        "model": "TinyConvNeXt-style PyTorch benchmark",
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(lr),
        "num_classes": int(num_classes),
        "input_shape": list(X_train.shape[1:]),
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "gradient_clipping": 5.0,
    }
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train_y))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            logits = model(train_x[idx])
            loss = loss_fn(logits, train_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_logits = model(train_x)
            val_logits = model(val_x)
            row = {
                "epoch": epoch,
                "train_loss": float(loss_fn(train_logits, train_y).item()),
                "val_loss": float(loss_fn(val_logits, val_y).item()),
                "train_acc": float((train_logits.argmax(1) == train_y).float().mean().item()),
                "val_acc": float((val_logits.argmax(1) == val_y).float().mean().item()),
                "learning_rate": lr,
            }
            history.append(row)
            if row["val_loss"] < best_val:
                best_val = row["val_loss"]
                best_payload = {
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": int(epoch),
                    "val_loss": float(best_val),
                    "config": config,
                }
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(run_dir / "logs.csv", index=False)
        with (run_dir / "best_checkpoint.json").open("w", encoding="utf-8") as f:
            json.dump({"epoch": best_payload["epoch"] if best_payload else None, "val_loss": best_val, "config": config}, f, indent=2)
        if best_payload is not None:
            torch.save(best_payload, run_dir / "best_checkpoint.pt")
    return model, history
