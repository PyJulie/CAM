"""FlexMatch (Zhang et al., NeurIPS 2021).

Curriculum Pseudo-Labeling: per-class dynamic threshold depending on how many
unlabeled samples have already crossed the global threshold for that class.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class FlexMatch(SSLMethod):
    def __init__(self, model: nn.Module, *, tau: float = 0.95, lambda_u: float = 1.0,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.tau = tau
        self.lambda_u = lambda_u
        self.label_smoothing = label_smoothing
        nc = model.head.out_features
        self.register_buffer("cls_count", torch.zeros(nc))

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
            # per-class warmed-up threshold
            max_count = max(self.cls_count.max().item(), 1.0)
            beta = self.cls_count / max_count  # (C,)
            cls_thresh = (beta / (2.0 - beta)) * self.tau  # FlexMatch formula
            thresh_per = cls_thresh[pseudo_y]
            mask = (max_p >= thresh_per).float()
            # update running count with passed samples
            for c in range(self.cls_count.size(0)):
                self.cls_count[c] += ((pseudo_y == c) & (mask > 0)).sum()

        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask).mean()
        loss = loss_sup + self.lambda_u * loss_u

        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "acc_sup": acc_sup, "mask_ratio": mask.mean().item()}
