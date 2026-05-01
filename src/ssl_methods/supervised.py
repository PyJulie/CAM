"""Supervised-only baseline: ignore unlabeled data."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class Supervised(SSLMethod):
    def __init__(self, model: nn.Module, label_smoothing: float = 0.0):
        super().__init__(model)
        self.label_smoothing = label_smoothing

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        logits = self.model(batch.lab_x)
        loss   = F.cross_entropy(logits, batch.lab_y, label_smoothing=self.label_smoothing)
        with torch.no_grad():
            acc = (logits.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss.item(), "acc_sup": acc}
