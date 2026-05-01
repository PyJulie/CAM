"""UDA — Unsupervised Data Augmentation (Xie et al., NeurIPS 2020).

Like FixMatch, but:
  - Uses KL divergence (sharpened weak as target) instead of CE on hard pseudo
  - Same confidence mask (tau)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class UDA(SSLMethod):
    def __init__(self, model: nn.Module, *, tau: float = 0.8, lambda_u: float = 1.0,
                 T: float = 0.4, label_smoothing: float = 0.0):
        super().__init__(model)
        self.tau = tau
        self.lambda_u = lambda_u
        self.T = T  # sharpening temperature
        self.label_smoothing = label_smoothing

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
            probs_w_sharp = torch.softmax(logits_w / self.T, dim=-1)
            max_p, _ = torch.softmax(logits_w, dim=-1).max(-1)
            mask = (max_p >= self.tau).float().unsqueeze(-1)
        log_probs_s = F.log_softmax(logits_s, dim=-1)
        loss_u = (F.kl_div(log_probs_s, probs_w_sharp, reduction="none") * mask).sum(-1).mean()

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "acc_sup": acc_sup, "mask_ratio": mask.mean().item()}
