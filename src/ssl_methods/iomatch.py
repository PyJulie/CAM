"""IOMatch (Li et al., ICML 2023).

Jointly learn a (K+1)-way classifier where the extra class is "unknown".
FixMatch-style weak-to-strong consistency, but the pseudo-label can also be the
unknown class (when weak-aug confidence on ID classes is below threshold).

We implement this by swapping the PanDerm head from K to K+1 at construction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


def _expand_head(model: nn.Module, extra_classes: int = 1):
    """Expand model.head from K outputs to K+extra_classes, keeping old weights."""
    old = model.head
    if not isinstance(old, nn.Linear):
        raise TypeError("expected model.head to be nn.Linear")
    new = nn.Linear(old.in_features, old.out_features + extra_classes,
                    bias=old.bias is not None).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        new.weight[:old.out_features].copy_(old.weight)
        if old.bias is not None:
            new.bias[:old.out_features].copy_(old.bias)
            nn.init.zeros_(new.bias[old.out_features:])
    model.head = new
    return model


class IOMatch(SSLMethod):
    def __init__(self, model: nn.Module, *, tau: float = 0.95, lambda_u: float = 1.0,
                 lambda_open: float = 0.5, label_smoothing: float = 0.0):
        super().__init__(_expand_head(model, 1))
        self.nc_id = model.head.out_features - 1  # original known-class count
        self.unk_idx = self.nc_id
        self.tau = tau
        self.lambda_u = lambda_u
        self.lambda_open = lambda_open
        self.label_smoothing = label_smoothing

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)
        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        logits = self.model(all_x)
        logits_lab = logits[:B]
        logits_w, logits_s = logits[B:].chunk(2, dim=0)

        # Supervised CE over K+1 classes (labeled samples never belong to unknown)
        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)   # (N, K+1)
            id_probs = probs_w[:, :self.nc_id]
            max_id, pseudo_id = id_probs.max(dim=-1)
            unk_prob = probs_w[:, self.unk_idx]
            mask_id  = (max_id >= self.tau).float()
            mask_unk = (unk_prob >= self.tau).float()
            pseudo_y = torch.where(mask_unk.bool(),
                                   torch.full_like(pseudo_id, self.unk_idx),
                                   pseudo_id)
            mask = torch.maximum(mask_id, mask_unk)

        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask).mean()

        # Open-set regulariser: encourage the model to put some OOD mass on
        # weak-confidence unlabeled (below thresh) via the unknown class.
        #   L_open = mean_{i: not confidently ID} -log p(unk | x_s)
        log_probs_s = F.log_softmax(logits_s, dim=-1)
        low_conf = (mask_id < 1.0).float()
        loss_open = -(log_probs_s[:, self.unk_idx] * low_conf).sum() / (low_conf.sum() + 1e-8)

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_open * loss_open
        with torch.no_grad():
            acc_sup = (logits_lab[:, :self.nc_id].argmax(1) == batch.lab_y).float().mean().item()
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "loss_open": loss_open.item(), "acc_sup": acc_sup,
                      "mask_id": mask_id.mean().item(),
                      "mask_unk": mask_unk.mean().item()}

    def eval_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return K-way logits (drop the unknown-class column) for evaluation,
        so downstream metrics are identical across methods."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x)
        return logits[:, :self.nc_id]
