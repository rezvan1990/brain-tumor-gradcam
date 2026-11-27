"""Segmentation loss: weighted cross-entropy plus batch-level foreground Dice."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights_from_masks(masks: np.ndarray, n_classes: int = 4) -> torch.Tensor:
    """Inverse-square-root frequency. Stronger than uniform, gentler than 1/freq."""
    counts = np.bincount(masks.reshape(-1), minlength=n_classes).astype(np.float64)
    freq = counts / max(counts.sum(), 1.0)
    weights = 1.0 / np.sqrt(np.clip(freq, 1e-6, None))
    weights = np.clip(weights, 0.5, 6.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class SegLoss(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, target)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        # Foreground only. Summed over the batch, so empty slices add nothing.
        dims = (0, 2, 3)
        inter = (probs[:, 1:] * one_hot[:, 1:]).sum(dims)
        denom = probs[:, 1:].sum(dims) + one_hot[:, 1:].sum(dims)
        valid = denom > 1.0
        if valid.any():
            dice = (2 * inter[valid] + 1e-6) / (denom[valid] + 1e-6)
            dice_loss = 1.0 - dice.mean()
        else:
            dice_loss = probs.new_zeros(())
        return ce + dice_loss
