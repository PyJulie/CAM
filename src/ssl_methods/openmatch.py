"""OpenMatch (Saito et al., NeurIPS 2022).

Adds a per-class one-vs-all (OVA) binary head; FixMatch pseudo-labeling only
fires on samples the OVA declares ID. We implement OVA as a parallel 2K-logits
linear head (2 logits per class: ID-vs-OOD) reading the same pooled features.
Following the paper we use:
  - OVA loss on labeled data (positive = true class; hardest negative = argmax
    of other-class OOD scores)
  - Soft-consistency on OVA outputs for weak/strong unlabeled
  - FixMatch CE on unlabeled samples that OVA classifies as ID for the
    pseudo-labelled class
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


def _get_backbone_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """PanDerm ViT: run forward_features then fc_norm; skip the final head."""
    feats = model.forward_features(x, is_train=False)  # (B, D)
    if hasattr(model, "fc_norm") and model.fc_norm is not None:
        feats = model.fc_norm(feats)
    return feats


class OpenMatch(SSLMethod):
    def __init__(self, model: nn.Module, *, tau: float = 0.95, lambda_u: float = 1.0,
                 lambda_ova: float = 0.5, lambda_oem: float = 0.1,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        in_dim = model.head.in_features
        nc = model.head.out_features
        self.nc = nc
        self.ova = nn.Linear(in_dim, 2 * nc)  # 2 logits per class (id, ood)
        self.tau = tau
        self.lambda_u = lambda_u
        self.lambda_ova = lambda_ova
        self.lambda_oem = lambda_oem
        self.label_smoothing = label_smoothing

    def _all_logits(self, x: torch.Tensor):
        feats = _get_backbone_features(self.model, x)
        cls_logits = self.model.head(feats)
        ova_logits = self.ova(feats).view(-1, self.nc, 2)  # (B, C, 2)
        return cls_logits, ova_logits

    def _ova_loss(self, ova_logits: torch.Tensor, y: torch.Tensor):
        """Positive term on true class, hard-negative OOD term on other classes."""
        N, C, _ = ova_logits.shape
        log_probs = F.log_softmax(ova_logits, dim=-1)  # (N, C, 2)
        # positive class: want index 0 (ID) high
        pos = -log_probs[torch.arange(N), y, 0]
        # for other classes: want index 1 (OOD) high
        mask = torch.ones_like(log_probs[..., 0]).scatter_(1, y.unsqueeze(1), 0)
        hard_neg = -(log_probs[..., 1] * mask).max(dim=1).values
        return (pos + hard_neg).mean()

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)
        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        cls_all, ova_all = self._all_logits(all_x)
        cls_lab, cls_w, cls_s = cls_all[:B], cls_all[B:B + (cls_all.size(0) - B) // 2], cls_all[B + (cls_all.size(0) - B) // 2:]
        ova_lab, ova_w, ova_s = ova_all[:B], ova_all[B:B + (ova_all.size(0) - B) // 2], ova_all[B + (ova_all.size(0) - B) // 2:]

        loss_sup = F.cross_entropy(cls_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)
        loss_ova_lab = self._ova_loss(ova_lab, batch.lab_y)

        with torch.no_grad():
            probs_w = torch.softmax(cls_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            # OVA says ID for pseudo_y when P(id) > P(ood) for that class
            ova_probs_w = F.softmax(ova_w, dim=-1)
            id_ok = (ova_probs_w[torch.arange(pseudo_y.size(0)), pseudo_y, 0] >
                     ova_probs_w[torch.arange(pseudo_y.size(0)), pseudo_y, 1]).float()
            mask = ((max_p >= self.tau) * id_ok).float()

        loss_u_per = F.cross_entropy(cls_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask).mean()

        # OVA consistency between weak and strong (MSE on softmax) on unlabeled
        loss_ova_cons = F.mse_loss(F.softmax(ova_s, dim=-1), F.softmax(ova_w, dim=-1))

        # Entropy minimisation on OVA for unlabeled — pushes confidence either way
        ova_probs_u = F.softmax(torch.cat([ova_w, ova_s], 0), dim=-1)
        ent = -(ova_probs_u * ova_probs_u.clamp_min(1e-8).log()).sum(-1).mean()
        loss_oem = ent

        loss = (loss_sup + self.lambda_u * loss_u
                + self.lambda_ova * (loss_ova_lab + loss_ova_cons)
                + self.lambda_oem * loss_oem)
        with torch.no_grad():
            acc_sup = (cls_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "loss_ova": loss_ova_lab.item() + loss_ova_cons.item(),
                      "acc_sup": acc_sup, "mask": mask.mean().item()}
