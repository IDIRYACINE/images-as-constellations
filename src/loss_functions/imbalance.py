"""Cross-entropy losses used by the paper.

Every loss takes (logits (B, C), target) where target is either class indices (B,) or soft
labels (B, C).

    ce        cross-entropy
    ce_lin    CE + linear-grade term, for ordinal tasks whose classes are severity grades
              (RetinaMNIST): CE + 0.2 * 0.5 * (E[grade] - grade)^2

Validation always uses plain cross-entropy on the raw logits; it is only logged, the
selection metric is AUC.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    if target.dim() == 2:
        return target.float()
    return F.one_hot(target.long(), num_classes).float()


class SoftCrossEntropy(nn.Module):
    """CE for hard or soft targets."""

    def forward(self, logits, target):
        logits = logits.float()
        y = _soft(target, logits.size(1))
        per_class = -y * F.log_softmax(logits, dim=1)
        return per_class.sum(1).mean()


class CELinearGrade(nn.Module):
    """CE + lam * 0.5 * (E[grade] - grade)^2; the target grade of a soft label is its mean."""

    def __init__(self, lam: float = 0.2):
        super().__init__()
        self.lam = lam
        self.ce = SoftCrossEntropy()

    def forward(self, logits, target):
        logits = logits.float()
        y = _soft(target, logits.size(1))
        k = torch.arange(logits.size(1), device=logits.device, dtype=logits.dtype)
        m = (F.softmax(logits, dim=1) * k).sum(1)
        return self.ce(logits, y) + self.lam * 0.5 * ((m - (y * k).sum(1)) ** 2).mean()


IMBALANCE_LOSSES = ("ce", "ce_lin")


def create_imbalance_loss(name: str, class_counts=None) -> tuple[nn.Module, nn.Module]:
    name = name.lower()
    if name == "ce":
        train = SoftCrossEntropy()
    elif name == "ce_lin":
        train = CELinearGrade()
    else:
        raise ValueError(f"unknown loss {name!r}; expected one of {IMBALANCE_LOSSES}")
    return train, SoftCrossEntropy()
