"""OpenSSC (He et al., MICCAI 2024).

Open-Set Semi-Supervised Medical Image Classification with Learnable
Prototypes and Outlier Filter. Faithful re-implementation of the three
components described in their Sec 2:
  - Learnable per-class prototypes P in R^{C x d}
  - Multi-binary discriminator: C binary heads, each "is sample class c or not"
  - Outlier filter: score = sigmoid(p_proto) * sigmoid(p_binary), threshold sigma

Mean-Teacher framework is used as the backbone (their Sec 2.1). We keep the
backbone trainable rather than frozen because our skin/eye experiments use
domain-specific foundation backbones (PanDerm, RetFound) that benefit from
fine-tuning, unlike their CLIP-on-natural-images setup.
"""
from __future__ import annotations
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


class _OpenSSCHeads(nn.Module):
    """The three OpenSSC heads sitting on top of the backbone features."""

    def __init__(self, num_classes: int, feat_dim: int, proto_dim: int = 256):
        super().__init__()
        self.C = num_classes
        # Multi-binary discriminator: input = [feat ; closed-set logits]
        self.bin_mlp = nn.Sequential(
            nn.Linear(feat_dim + num_classes, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 2, num_classes),  # one logit per class
        )
        # Non-linear projection for prototype features
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, proto_dim),
            nn.ReLU(inplace=True),
        )
        # Learnable per-class prototypes
        self.prototypes = nn.Parameter(torch.randn(num_classes, proto_dim) * 0.02)

    def forward(self, feats, closed_logits):
        # feats: (B, D), closed_logits: (B, C)
        bin_logits = self.bin_mlp(torch.cat([feats, closed_logits], dim=-1))   # (B, C)
        proto_feat = F.normalize(self.proj(feats), dim=-1)                     # (B, d)
        proto_norm = F.normalize(self.prototypes, dim=-1)                      # (C, d)
        proto_logits = proto_feat @ proto_norm.T                               # (B, C)
        return bin_logits, proto_logits


def _split_backbone(model):
    """Try to split a model into backbone-features + classifier head.

    Returns (feat_fn, head_fn, feat_dim).
    Compatible with PanDerm (.forward_features+.head) and torchvision-style
    models with .fc.
    """
    if hasattr(model, "forward_features") and hasattr(model, "head"):
        head = model.head
        feat_dim = head.in_features if hasattr(head, "in_features") else 768
        return model.forward_features, head, feat_dim
    if hasattr(model, "forward_features") and hasattr(model, "fc"):
        head = model.fc
        feat_dim = head.in_features if hasattr(head, "in_features") else 1024
        return model.forward_features, head, feat_dim
    raise RuntimeError(
        "OpenSSC requires the backbone to expose forward_features() + a final "
        "linear head; received a model without that interface."
    )


class OpenSSC(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 ema_decay: float = 0.999,
                 lambda_max: float = 1.0,
                 ramp_iters: int | None = None,
                 sigma: float = 0.4,
                 proto_dim: int = 256,
                 num_classes: int = 4):
        super().__init__(model)
        self.ema_decay = ema_decay
        self.lambda_max = lambda_max
        self.ramp_iters = ramp_iters
        self.sigma = sigma
        self.num_classes = num_classes

        feat_fn, head, feat_dim = _split_backbone(model)
        self._feat_fn = feat_fn
        self._head    = head
        self._feat_dim = feat_dim

        self.heads = _OpenSSCHeads(num_classes, feat_dim, proto_dim)

        # Mean teacher: deep-copy the full student (model + heads)
        self.teacher = copy.deepcopy(model)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        feat_fn_t, head_t, _ = _split_backbone(self.teacher)
        self._feat_fn_t = feat_fn_t
        self._head_t    = head_t
        self.heads_t = copy.deepcopy(self.heads)
        for p in self.heads_t.parameters():
            p.requires_grad_(False)

    def _forward_student(self, x):
        feats = self._feat_fn(x)
        if isinstance(feats, tuple): feats = feats[0]
        if feats.dim() > 2: feats = feats.flatten(1)
        closed = self._head(feats)
        bin_l, proto_l = self.heads(feats, closed)
        return feats, closed, bin_l, proto_l

    @torch.no_grad()
    def _forward_teacher(self, x):
        feats = self._feat_fn_t(x)
        if isinstance(feats, tuple): feats = feats[0]
        if feats.dim() > 2: feats = feats.flatten(1)
        closed = self._head_t(feats)
        bin_l, proto_l = self.heads_t(feats, closed)
        return feats, closed, bin_l, proto_l

    @torch.no_grad()
    def _update_teacher(self):
        d = self.ema_decay
        for p_t, p_s in zip(self.teacher.parameters(), self.model.parameters()):
            p_t.mul_(d).add_(p_s.detach(), alpha=1 - d)
        for b_t, b_s in zip(self.teacher.buffers(), self.model.buffers()):
            b_t.copy_(b_s)
        for p_t, p_s in zip(self.heads_t.parameters(), self.heads.parameters()):
            p_t.mul_(d).add_(p_s.detach(), alpha=1 - d)

    def _ramp_lambda(self, it):
        if self.ramp_iters is None or self.ramp_iters <= 0:
            return self.lambda_max
        # Gaussian-ish ramp as in the OpenSSC paper: lambda_max * exp(-5(1 - i/imax)^2)
        import math
        t = min(1.0, it / self.ramp_iters)
        return self.lambda_max * math.exp(-5.0 * (1.0 - t) ** 2)

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train(); self.heads.train()
        self.teacher.eval(); self.heads_t.eval()

        # ---- supervised on labeled ----
        feats_l, closed_l, bin_l, proto_l = self._forward_student(batch.lab_x)
        y = batch.lab_y
        C = self.num_classes
        y_oh = F.one_hot(y, C).float()

        loss_ce = F.cross_entropy(closed_l, y)
        # Multi-binary BCE: sum over class dim
        loss_mb = F.binary_cross_entropy_with_logits(bin_l, y_oh)
        # Prototype CE (treat proto_logits as scores and target as the true class)
        loss_p  = F.cross_entropy(proto_l, y)
        loss_sup = loss_ce + loss_mb + loss_p

        loss_unsup = torch.zeros((), device=y.device)
        n_inlier = 0
        if batch.un_w is not None and batch.un_s is not None:
            # Teacher on weak; student on strong
            with torch.no_grad():
                feats_uw, closed_uw, bin_uw, proto_uw = self._forward_teacher(batch.un_w)
            feats_us, closed_us, bin_us, proto_us = self._forward_student(batch.un_s)

            # Outlier filter on teacher's weak-aug predictions
            p_proto = torch.softmax(proto_uw, dim=-1)
            p_bin   = torch.sigmoid(bin_uw)
            joint   = p_proto * p_bin
            score, pseudo_y = joint.max(dim=-1)
            inlier_mask = score > self.sigma

            # 1) Entropy minimisation on student strong predictions (all unlabeled)
            log_p_s = F.log_softmax(closed_us, dim=-1)
            p_s     = torch.softmax(closed_us, dim=-1)
            ent = -(p_s * log_p_s).sum(dim=-1).mean()

            # 2) Pseudo-label CE on inliers (closed-set + prototype)
            ce_pseudo = torch.zeros((), device=y.device)
            p_pseudo  = torch.zeros((), device=y.device)
            if inlier_mask.any():
                ce_pseudo = F.cross_entropy(closed_us[inlier_mask], pseudo_y[inlier_mask])
                p_pseudo  = F.cross_entropy(proto_us[inlier_mask],  pseudo_y[inlier_mask])
                n_inlier  = int(inlier_mask.sum().item())

            # 3) MSE consistency between student/teacher prototype scores (all unlabeled)
            mse = F.mse_loss(torch.softmax(proto_us, dim=-1),
                             torch.softmax(proto_uw, dim=-1))

            loss_unsup = ent + ce_pseudo + p_pseudo + mse

        lam = self._ramp_lambda(iter_idx)
        loss = loss_sup + lam * loss_unsup

        with torch.no_grad():
            acc = (closed_l.argmax(1) == y).float().mean().item()
        return loss, {
            "loss_sup": float(loss_sup),
            "loss_unsup": float(loss_unsup),
            "lambda": lam,
            "n_inlier": n_inlier,
            "acc_sup": acc,
        }

    def on_iter_end(self, iter_idx: int):
        self._update_teacher()

    def eval_logits(self, x: torch.Tensor) -> torch.Tensor:
        # Use teacher closed-set classifier for evaluation (consistent with MT eval)
        with torch.no_grad():
            feats = self._feat_fn_t(x)
            if isinstance(feats, tuple): feats = feats[0]
            if feats.dim() > 2: feats = feats.flatten(1)
            return self._head_t(feats)
