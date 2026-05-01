"""Supervised baseline + MixUp on labeled samples.

Pairs each labeled sample with another randomly-permuted labeled sample,
mixes images and one-hot targets via Beta(alpha, alpha) coefficient
(same dominant-partner trick as CAM: lam <- max(lam, 1-lam)).
Does NOT use the unlabeled pool. The point is to isolate the effect of
MixUp augmentation alone, separate from any SSL mechanism.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class SupervisedMixup(SSLMethod):
    def __init__(self, model: nn.Module, *, alpha: float = 0.75,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.alpha = alpha
        self.label_smoothing = label_smoothing
        # cache one-hot encoder dim later from logits
        self._C = None

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        x, y = batch.lab_x, batch.lab_y
        B = x.size(0)

        # Pair via random permutation
        idx = torch.randperm(B, device=x.device)
        x2, y2 = x[idx], y[idx]

        # Beta sample, keep dominant partner
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().item()
        lam = max(lam, 1.0 - lam)

        x_mix = lam * x + (1.0 - lam) * x2
        logits = self.model(x_mix)
        # Mixed-target cross entropy: lam·CE(y) + (1-lam)·CE(y2)
        loss = lam * F.cross_entropy(logits, y, label_smoothing=self.label_smoothing) \
             + (1.0 - lam) * F.cross_entropy(logits, y2, label_smoothing=self.label_smoothing)

        with torch.no_grad():
            acc = (logits.argmax(1) == y).float().mean().item()
        return loss, {"loss_sup": loss.item(), "acc_sup": acc, "lam": lam}
