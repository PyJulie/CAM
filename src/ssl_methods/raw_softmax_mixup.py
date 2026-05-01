"""Labeled x unlabeled MixUp with the unlabeled side targeted by the
model's own softmax p_w (no confidence rescaling, no temperature
sharpening, no threshold, no sample dropping).

This is the cleanest 'CAM minus its specific target shape' baseline:
- Same training loop as CAM (mix labeled with unlabeled-strong, λ from Beta(α,α),
  λ ← max(λ, 1-λ) to keep labeled dominant, CE on mixed view).
- Different target shape: just p_w as-is.

If raw softmax mixup matches CAM, the confidence-rescaling soft target
form is empirically irrelevant; CAM's gain comes from "unlabeled images
participate in MixUp" rather than from the specific target shape.
If it underperforms, CAM's max-entropy fallback is contributing real
work beyond mere image-space mixing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class RawSoftmaxMixup(SSLMethod):
    def __init__(self, model: nn.Module, *, alpha: float = 0.75,
                 lambda_u: float = 1.0):
        super().__init__(model)
        self.alpha = alpha
        self.lambda_u = lambda_u

    @torch.no_grad()
    def _soft_target(self, x_u_weak):
        self.model.eval()
        p_w = F.softmax(self.model(x_u_weak), dim=-1)
        self.model.train()
        return p_w

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        x_l, y_l = batch.lab_x, batch.lab_y
        B = x_l.size(0); C = self.model.num_classes if hasattr(self.model, "num_classes") else None

        # Supervised loss on labeled
        logits_l = self.model(x_l)
        loss_sup = F.cross_entropy(logits_l, y_l)

        if batch.un_w is None or batch.un_s is None:
            return loss_sup, {"loss_sup": loss_sup.item()}

        # Unlabeled soft target = raw weak-aug softmax (no shaping)
        y_tilde = self._soft_target(batch.un_w)        # (B*mu, C)

        # Pair labeled with a slice of unlabeled-strong (size B)
        x_u = batch.un_s[:B]
        y_u = y_tilde[:B]
        if C is None:
            C = y_u.size(-1)

        # MixUp with dominant labeled side
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().item()
        lam = max(lam, 1.0 - lam)

        y_l_oh = F.one_hot(y_l, C).float()
        x_mix = lam * x_l + (1.0 - lam) * x_u
        y_mix = lam * y_l_oh + (1.0 - lam) * y_u

        logits_mix = self.model(x_mix)
        log_p = F.log_softmax(logits_mix, dim=-1)
        loss_u = -(y_mix * log_p).sum(dim=-1).mean()

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            acc = (logits_l.argmax(1) == y_l).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(),
                      "loss_u":  loss_u.item(),
                      "acc_sup": acc, "lam": lam}
