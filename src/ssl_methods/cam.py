"""CAM — Confident-Aware Mixup.

Reject nothing. Every unlabeled sample contributes to training, but its weight
is *softened* by classifier confidence so OOD samples leak signal proportional
to how much we believe their pseudo-label.

  pseudo_y    = argmax softmax(weak_logits)
  conf        = max softmax(weak_logits)            ∈ [1/C, 1]
  soft_weight = (conf - 1/C) / (1 - 1/C)            ∈ [0, 1]   (rescaled)

Then we MixUp each strong-aug unlabeled with a labeled partner:
  λ ~ Beta(α, α);  λ = max(λ, 1-λ)
  x_mix = λ x_lab + (1-λ) x_un_strong
  y_mix = λ onehot(y_lab) + (1-λ) onehot(pseudo_y) * soft_weight
                                + (1-λ) (uniform/C) * (1 - soft_weight)
The "uniform fallback" puts the unconfident-pseudo mass on uniform — i.e.
when unconfident, the unlabeled sample teaches the model "this could be any
class" rather than being silently dropped.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class CAM(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 alpha: float = 0.75,
                 lambda_u: float = 1.0,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.alpha = alpha
        self.lambda_u = lambda_u
        self.label_smoothing = label_smoothing

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B  = batch.lab_x.size(0)
        nc = self.model.head.out_features

        # weak-aug forward, no grad — get pseudo-label + soft weight
        with torch.no_grad():
            logits_w = self.model(batch.un_w)
            probs_w  = torch.softmax(logits_w, dim=-1)
            conf, pseudo_y = probs_w.max(dim=-1)
            min_conf = 1.0 / nc
            soft_w   = ((conf - min_conf) / (1.0 - min_conf)).clamp(0, 1)
        # soft target: confidence × one-hot pseudo + (1-conf) × uniform
        oh_pseudo = F.one_hot(pseudo_y, nc).float()
        uniform   = torch.full_like(oh_pseudo, 1.0 / nc)
        y_un_soft = soft_w.unsqueeze(-1) * oh_pseudo + (1 - soft_w.unsqueeze(-1)) * uniform

        # supervised CE on the original labeled batch (no mix)
        logits_lab = self.model(batch.lab_x)
        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        # MixUp: pair each unlabeled-strong with a random labeled
        idx = torch.randperm(B, device=batch.un_s.device)
        # if N_u != B, repeat lab indices to match
        Nu = batch.un_s.size(0)
        idx = idx.repeat((Nu // B) + 1)[:Nu]
        x_partner = batch.lab_x[idx]
        y_partner = F.one_hot(batch.lab_y[idx], nc).float()

        lam = float(np.random.beta(self.alpha, self.alpha))
        lam = max(lam, 1 - lam)
        x_mix = lam * x_partner + (1 - lam) * batch.un_s
        y_mix = lam * y_partner + (1 - lam) * y_un_soft

        logits_mix = self.model(x_mix)
        loss_u = -(y_mix * F.log_softmax(logits_mix, dim=-1)).sum(-1).mean()

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup":   loss_sup.item(),
            "loss_u":     loss_u.item(),
            "acc_sup":    acc_sup,
            "soft_w_mean": soft_w.mean().item(),
            "lam":        lam,
        }
