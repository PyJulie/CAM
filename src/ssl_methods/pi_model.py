"""Pi-model (Laine & Aila, ICLR 2017).

Consistency between two stochastic augmentations of the same unlabeled image.
We reuse the (weak, strong) pair from the loader as the two views.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class PiModel(SSLMethod):
    def __init__(self, model: nn.Module, *, lambda_u: float = 1.0,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        self.lambda_u = lambda_u
        self.label_smoothing = label_smoothing

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)

        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        logits = self.model(all_x)
        logits_lab = logits[:B]
        logits_v1, logits_v2 = logits[B:].chunk(2, dim=0)

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)
        # MSE on softmax (classical Pi-model consistency)
        loss_u = F.mse_loss(torch.softmax(logits_v1, dim=-1),
                            torch.softmax(logits_v2, dim=-1))

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(),
                      "loss_u":   loss_u.item(),
                      "acc_sup":  acc_sup}
