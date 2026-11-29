#!/usr/bin/env python3

import torch

from timm.loss import cross_entropy, asymmetric_loss
from .weighted_asymm import WeightedAsymmetricLossSingleLabel
from .imbalance import IMBALANCE_LOSSES, create_imbalance_loss


def create_loss_functions(loss_name: str = 'asymmetric',
                          gamma_neg: float = 4.0,
                          gamma_pos: float = 1.0,
                          class_weights: torch.Tensor = None,
                          device: torch.device = torch.device('cuda'),
                          class_counts=None,):

    if loss_name.lower() in IMBALANCE_LOSSES:
        train_loss_fn, validate_loss_fn = create_imbalance_loss(loss_name, class_counts)
        return train_loss_fn.to(device), validate_loss_fn.to(device)

    LOSS_MAP = {
        'asymmetric': lambda: asymmetric_loss.AsymmetricLossSingleLabel(
            gamma_neg=gamma_neg,
            gamma_pos=gamma_pos
        ),
        'cross_entropy': lambda: cross_entropy.LabelSmoothingCrossEntropy(),
        'w_asymmetric': lambda: WeightedAsymmetricLossSingleLabel(
            gamma_neg=gamma_neg,
            gamma_pos=gamma_pos,
            class_weights=class_weights
        )
    }

    if loss_name.lower() not in LOSS_MAP:
        raise ValueError(f"Unsupported loss_name: {loss_name}. Supported: {list(LOSS_MAP.keys())}")

    train_loss_fn = LOSS_MAP[loss_name.lower()]().to(device)
    validate_loss_fn = LOSS_MAP[loss_name.lower()]().to(device)

    return train_loss_fn, validate_loss_fn
