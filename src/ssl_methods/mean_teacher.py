"""Mean Teacher (Tarvainen & Valpola, NeurIPS 2017).

Teacher is an EMA of the student. Consistency loss = MSE between teacher(weak)
and student(strong) probabilities on unlabeled data.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class MeanTeacher(SSLMethod):
    def __init__(self, model: nn.Module, *, ema_decay: float = 0.999,
                 lambda_u: float = 1.0, label_smoothing: float = 0.0):
        super().__init__(model)
        self.ema_decay = ema_decay
        self.lambda_u = lambda_u
        self.label_smoothing = label_smoothing
        self.teacher = copy.deepcopy(model)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _update_teacher(self):
        d = self.ema_decay
        for p_t, p_s in zip(self.teacher.parameters(), self.model.parameters()):
            p_t.mul_(d).add_(p_s.detach(), alpha=1 - d)
        for b_t, b_s in zip(self.teacher.buffers(), self.model.buffers()):
            b_t.copy_(b_s)

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        self.teacher.eval()
        B = batch.lab_x.size(0)

        logits_lab = self.model(batch.lab_x)
        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        logits_s = self.model(batch.un_s)
        with torch.no_grad():
            logits_t = self.teacher(batch.un_w)
        # MSE on softmax probabilities (standard MT)
        loss_u = F.mse_loss(torch.softmax(logits_s, dim=-1),
                            torch.softmax(logits_t, dim=-1))

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup": loss_sup.item(),
            "loss_u":   loss_u.item(),
            "acc_sup":  acc_sup,
        }

    def on_iter_end(self, iter_idx: int):
        self._update_teacher()

    def eval_logits(self, x: torch.Tensor) -> torch.Tensor:
        # Use teacher (EMA) for evaluation — standard MT practice
        self.teacher.eval()
        with torch.no_grad():
            return self.teacher(x)
