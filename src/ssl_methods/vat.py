"""VAT — Virtual Adversarial Training (Miyato et al., PAMI 2018).

Find the adversarial direction `r_adv` that maximally perturbs the predictive
distribution; consistency loss is KL(model(x) || model(x + r_adv)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


def _l2_normalize(d: torch.Tensor) -> torch.Tensor:
    d = d / (d.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)
    return d


class VAT(SSLMethod):
    def __init__(self, model: nn.Module, *, xi: float = 1e-6, eps: float = 2.5,
                 n_power: int = 1, lambda_u: float = 1.0,
                 lambda_ent: float = 0.0, label_smoothing: float = 0.0):
        super().__init__(model)
        self.xi = xi
        self.eps = eps
        self.n_power = n_power
        self.lambda_u = lambda_u
        self.lambda_ent = lambda_ent
        self.label_smoothing = label_smoothing

    def _vat_perturbation(self, x: torch.Tensor, p_clean_detached: torch.Tensor):
        d = torch.randn_like(x)
        d = _l2_normalize(d)
        for _ in range(self.n_power):
            d.requires_grad_(True)
            logits_pert = self.model(x + self.xi * d)
            log_pert = F.log_softmax(logits_pert, dim=-1)
            adv_loss = F.kl_div(log_pert, p_clean_detached, reduction="batchmean")
            grad = torch.autograd.grad(adv_loss, d, retain_graph=False, create_graph=False)[0]
            d = _l2_normalize(grad.detach())
        return self.eps * d

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        logits_lab = self.model(batch.lab_x)
        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        x_u = batch.un_w
        with torch.no_grad():
            logits_clean = self.model(x_u)
            p_clean = torch.softmax(logits_clean, dim=-1).detach()
        r_adv = self._vat_perturbation(x_u, p_clean)
        logits_adv = self.model(x_u + r_adv)
        log_adv = F.log_softmax(logits_adv, dim=-1)
        loss_u = F.kl_div(log_adv, p_clean, reduction="batchmean")

        loss_ent = (-F.softmax(logits_clean, dim=-1) *
                    F.log_softmax(logits_clean, dim=-1)).sum(-1).mean() if self.lambda_ent > 0 else 0.0

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_ent * loss_ent
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": float(loss_u),
                      "acc_sup": acc_sup}
