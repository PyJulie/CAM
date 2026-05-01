"""FreeMatch (Wang et al., ICLR 2023).

Self-adaptive threshold:
  - global tau_t (EMA of max-prob mean)
  - local per-class tau_t[c] (EMA of class-specific expected confidence)
Plus self-adaptive class-fairness loss (SAF) — light simplified version.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class FreeMatch(SSLMethod):
    def __init__(self, model: nn.Module, *, lambda_u: float = 1.0,
                 lambda_saf: float = 1.0, ema_p: float = 0.999,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.lambda_u = lambda_u
        self.lambda_saf = lambda_saf
        self.ema_p = ema_p
        self.label_smoothing = label_smoothing
        nc = model.head.out_features
        self.register_buffer("tau_global", torch.tensor(1.0 / nc))
        self.register_buffer("p_hat",      torch.full((nc,), 1.0 / nc))

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)
        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        logits = self.model(all_x)
        logits_lab = logits[:B]
        logits_w, logits_s = logits[B:].chunk(2, dim=0)

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            # update EMAs
            self.tau_global.mul_(self.ema_p).add_(max_p.mean(), alpha=1 - self.ema_p)
            self.p_hat.mul_(self.ema_p).add_(probs_w.mean(0), alpha=1 - self.ema_p)
            # local per-class threshold
            tau_local = self.tau_global * (self.p_hat / self.p_hat.max())
            thresh_per = tau_local[pseudo_y]
            mask = (max_p >= thresh_per).float()

        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask).mean()

        # Self-adaptive fairness: encourage uniform class distribution among
        # high-confidence pseudo-labels. Implemented as the entropy of the
        # (mask-weighted) average class probability over the batch.
        if self.lambda_saf > 0:
            probs_s = torch.softmax(logits_s, dim=-1)
            cls_mean = (probs_s * mask.unsqueeze(-1)).mean(0) + 1e-8
            cls_mean = cls_mean / cls_mean.sum()
            loss_saf = (cls_mean * cls_mean.log()).sum()  # negative entropy
        else:
            loss_saf = torch.tensor(0.0, device=logits.device)

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_saf * loss_saf
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "loss_saf": float(loss_saf), "acc_sup": acc_sup,
                      "tau_g": self.tau_global.item(),
                      "mask_ratio": mask.mean().item()}
