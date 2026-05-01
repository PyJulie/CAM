"""MixMatch (Berthelot et al., NeurIPS 2019).

- K augmentations of each unlabeled; average softmax; sharpen (T); pseudo-label
- MixUp on (labeled ∪ unlabeled-with-pseudo-labels)
- CE on labeled-side, MSE on unlabeled-side

In our setup we take K=2 using (weak, strong) augmentations the loader already
provides, which is a close, cheaper approximation to the original K=2 weak augs.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


def _sharpen(p: torch.Tensor, T: float) -> torch.Tensor:
    p = p.pow(1.0 / T)
    return p / p.sum(dim=-1, keepdim=True)


class MixMatch(SSLMethod):
    def __init__(self, model: nn.Module, *, T: float = 0.5, alpha: float = 0.75,
                 lambda_u: float = 75.0, rampup_iters: int = 1000,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.T = T
        self.alpha = alpha
        self.lambda_u_max = lambda_u
        self.rampup_iters = max(1, rampup_iters)
        self.label_smoothing = label_smoothing
        self.K = 2  # using (weak, strong) as 2 views

    def _ramp(self, it): return min(1.0, it / self.rampup_iters) * self.lambda_u_max

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B, U = batch.lab_x.size(0), batch.un_w.size(0)
        nc = self.model.head.out_features

        # 1) pseudo-label via averaged weak+strong softmax, sharpened
        with torch.no_grad():
            logits_uw = self.model(batch.un_w)
            logits_us = self.model(batch.un_s)
            probs_u = 0.5 * (F.softmax(logits_uw, -1) + F.softmax(logits_us, -1))
            q = _sharpen(probs_u, self.T).detach()  # (U, C)

        # 2) build combined pool with one-hot labels
        y_lab_oh = F.one_hot(batch.lab_y, nc).float()
        x_all = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        y_all = torch.cat([y_lab_oh, q, q], dim=0)
        # shuffle pool for mixup partner
        perm = torch.randperm(x_all.size(0), device=x_all.device)
        x2, y2 = x_all[perm], y_all[perm]

        lam = np.random.beta(self.alpha, self.alpha)
        lam = max(lam, 1 - lam)
        x_mix = lam * x_all + (1 - lam) * x2
        y_mix = lam * y_all + (1 - lam) * y2

        # 3) split mixed batch back into labeled vs unlabeled parts
        x_mix_lab = x_mix[:B]
        x_mix_un  = x_mix[B:]
        y_mix_lab = y_mix[:B]
        y_mix_un  = y_mix[B:]

        logits_lab = self.model(x_mix_lab)
        logits_un  = self.model(x_mix_un)

        loss_sup = -(y_mix_lab * F.log_softmax(logits_lab, -1)).sum(-1).mean()
        loss_u   = F.mse_loss(F.softmax(logits_un, -1), y_mix_un)

        w = self._ramp(iter_idx)
        loss = loss_sup + w * loss_u
        with torch.no_grad():
            # acc on the un-mixed labeled batch for a readable diagnostic
            pred_real = self.model(batch.lab_x).argmax(1)
            acc_sup = (pred_real == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "lambda_u": w, "acc_sup": acc_sup}
