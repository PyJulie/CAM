"""Pseudo-Label (Lee, ICML-WS 2013).

Use model's own high-confidence predictions on unlabeled (no strong aug).
Cross-entropy on hard pseudo-labels with threshold.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class PseudoLabel(SSLMethod):
    def __init__(self, model: nn.Module, *, tau: float = 0.7, lambda_u: float = 1.0,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.tau = tau
        self.lambda_u = lambda_u
        self.label_smoothing = label_smoothing

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)
        # Use weak-augmented unlabeled only (classical Pseudo-Label has no strong aug)
        all_x = torch.cat([batch.lab_x, batch.un_w], dim=0)
        logits = self.model(all_x)
        logits_lab, logits_u = logits[:B], logits[B:]

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)
        with torch.no_grad():
            probs = torch.softmax(logits_u, dim=-1)
            max_p, pseudo_y = probs.max(dim=-1)
            mask = (max_p >= self.tau).float()
        loss_u_per = F.cross_entropy(logits_u, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask).mean()

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "acc_sup": acc_sup, "mask_ratio": mask.mean().item()}
