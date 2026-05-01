"""FixMatch (Sohn et al., NeurIPS 2020).

L = CE(labeled) + lambda_u * mean_i 1[max p_w_i > tau] * CE(p_w_i_argmax, p_s_i)
where p_w/p_s come from weak/strong augmentation of the same unlabeled image.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class FixMatch(SSLMethod):
    def __init__(self, model: nn.Module, *, tau: float = 0.95, lambda_u: float = 1.0,
                 T: float = 1.0, label_smoothing: float = 0.0):
        super().__init__(model)
        self.tau = tau
        self.lambda_u = lambda_u
        self.T = T
        self.label_smoothing = label_smoothing

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)

        # Concat to get a single forward pass: [labeled, weak, strong]
        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        all_logits = self.model(all_x)
        logits_lab = all_logits[:B]
        logits_w, logits_s = all_logits[B:].chunk(2, dim=0)

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        with torch.no_grad():
            probs_w = torch.softmax(logits_w / self.T, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            mask = (max_p >= self.tau).float()

        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask).mean()
        loss = loss_sup + self.lambda_u * loss_u

        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup":   loss_sup.item(),
            "loss_u":     loss_u.item(),
            "acc_sup":    acc_sup,
            "mask_ratio": mask.mean().item(),
        }
