
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

def class_balanced_ce(logits: torch.Tensor, y: torch.Tensor, num_classes: int, eps: float = 1e-8) -> torch.Tensor:
    # compute weights from batch histogram (simple, dataset-agnostic)
    counts = torch.bincount(y, minlength=num_classes).float()
    weights = 1.0 / (counts + eps)
    weights = weights / weights.sum() * num_classes
    return F.cross_entropy(logits, y, weight=weights)

class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k,v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0-self.decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)
