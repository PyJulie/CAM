"""Supervised + ManifoldMixUp [Verma et al., ICML 2019].

Mix in feature space (after the backbone) instead of pixel space:
    f_mix = lam * f(x1) + (1-lam) * f(x2)
    logits = head(f_mix)
A simplified version: we mix the final pooled feature (after backbone
norm + fc_norm), just before the classifier head. The original paper
randomises the mixing layer; this single-layer variant captures the
'feature-space mixing' message and is the cleanest comparison against
pixel-space MixUp / CutMix / FMix in the same training loop.

Compatible with PanDerm ViT-B (uses .forward_features + .head) and
RetFound DINOv2 (uses .forward_features + .fc).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class SupervisedManifoldMixup(SSLMethod):
    def __init__(self, model: nn.Module, *, alpha: float = 1.0):
        super().__init__(model)
        self.alpha = alpha

    def _features_and_head(self, x):
        """Try common conventions for splitting backbone features and head."""
        m = self.model
        if hasattr(m, "forward_features") and hasattr(m, "head"):
            f = m.forward_features(x)
            return f, m.head
        if hasattr(m, "forward_features") and hasattr(m, "fc"):
            f = m.forward_features(x)
            return f, m.fc
        # fallback: use the whole model and pull head from last linear
        raise RuntimeError("Model lacks forward_features+head interface required by ManifoldMixUp")

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        x, y = batch.lab_x, batch.lab_y
        B = x.size(0)
        idx = torch.randperm(B, device=x.device)
        x2, y2 = x[idx], y[idx]

        f1, head = self._features_and_head(x)
        f2, _    = self._features_and_head(x2)

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().item()
        f_mix = lam * f1 + (1.0 - lam) * f2
        logits = head(f_mix)

        loss = lam * F.cross_entropy(logits, y) \
             + (1.0 - lam) * F.cross_entropy(logits, y2)
        with torch.no_grad():
            acc = (logits.argmax(1) == y).float().mean().item()
        return loss, {"loss_sup": loss.item(), "acc_sup": acc, "lam": lam}
