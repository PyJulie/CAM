"""Supervised + CutMix [Yun et al., 2019].

Same role as supervised_mixup (labeled-only data augmentation), but
replaces pixel-blend MixUp with rectangular region replacement:
    M_ij in {0, 1}, x_mix_ij = M_ij * x1_ij + (1 - M_ij) * x2_ij
where M is a randomly-placed rectangular mask of area lam = sqrt(1 - lam_beta)
in each spatial dimension. The label-mix coefficient is the actual area
ratio (after clipping to image bounds), not lam_beta itself.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


def _rand_bbox(size, lam):
    """Return (x1, y1, x2, y2) for a CutMix box with target area = 1 - lam."""
    H, W = size[-2], size[-1]
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_h = int(H * cut_ratio); cut_w = int(W * cut_ratio)
    cy = torch.randint(0, H, (1,)).item()
    cx = torch.randint(0, W, (1,)).item()
    y1 = max(0, cy - cut_h // 2); y2 = min(H, cy + cut_h // 2)
    x1 = max(0, cx - cut_w // 2); x2 = min(W, cx + cut_w // 2)
    return x1, y1, x2, y2


class SupervisedCutmix(SSLMethod):
    def __init__(self, model: nn.Module, *, alpha: float = 1.0):
        super().__init__(model)
        self.alpha = alpha

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        x, y = batch.lab_x, batch.lab_y
        B = x.size(0)
        idx = torch.randperm(B, device=x.device)
        x2, y2 = x[idx], y[idx]

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().item()
        x1c, y1c, x2c, y2c = _rand_bbox(x.shape, lam)
        x_mix = x.clone()
        x_mix[..., y1c:y2c, x1c:x2c] = x2[..., y1c:y2c, x1c:x2c]

        # actual area ratio (not lam from Beta)
        area_replaced = (x2c - x1c) * (y2c - y1c)
        lam_actual = 1.0 - area_replaced / (x.size(-1) * x.size(-2))

        logits = self.model(x_mix)
        loss = lam_actual * F.cross_entropy(logits, y) \
             + (1.0 - lam_actual) * F.cross_entropy(logits, y2)
        with torch.no_grad():
            acc = (logits.argmax(1) == y).float().mean().item()
        return loss, {"loss_sup": loss.item(), "acc_sup": acc, "lam": lam_actual}
