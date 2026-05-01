"""CAM++ — Confident-Aware Mixup, with three orthogonal upgrades.

Toggleable mechanisms (each disable-able for ablation):
  - proto_fallback (bool):  Low-confidence pseudo-target falls back to a
        prototype-distance soft distribution instead of uniform.
        target_low_conf[i, c] = softmax(-||feat - proto_c||^2 / temp)
  - dynamic_alpha (bool):   MixUp coefficient depends on confidence.
        High-conf  → small (1-λ)  (labeled dominates → preserve clean signal)
        Low-conf   → large (1-λ)  (let OOD contribute more)
        We sample λ ~ Beta(α_high * conf + α_low * (1-conf), same), and force
        λ = max(λ, 1-λ) so label still wins on average.
  - rec_aux_lambda (>0):    SimMIM-style per-patch reconstruction on
        unlabeled-weak. Backbone benefits from OOD textures even when their
        pseudo-label is unreliable.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _backbone_feats(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    feats = model.forward_features(x, is_train=False)
    if hasattr(model, "fc_norm") and model.fc_norm is not None:
        feats = model.fc_norm(feats)
    return feats


def _patch_features_keep_all(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """ViT forward but keep all patch tokens (no CLS pool)."""
    m = model
    x = m.patch_embed(x)
    if hasattr(m, "cls_token") and m.cls_token is not None:
        cls_tok = m.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls_tok, x), dim=1)
    if hasattr(m, "pos_embed") and m.pos_embed is not None:
        x = x + m.pos_embed
    x = m.pos_drop(x)
    rel_pos_bias = m.rel_pos_bias() if hasattr(m, "rel_pos_bias") and m.rel_pos_bias is not None else None
    for blk in m.blocks:
        x = blk(x, rel_pos_bias=rel_pos_bias) if rel_pos_bias is not None else blk(x)
    if hasattr(m, "cls_token") and m.cls_token is not None:
        x = x[:, 1:]
    return x  # (B, N_patches, D)


def _patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    B, C, H, W = x.shape
    x = x.unfold(2, p, p).unfold(3, p, p)
    x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
    return x.view(B, -1, C * p * p)


class CAMPlus(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 alpha: float = 0.75,
                 lambda_u: float = 1.0,
                 # toggles
                 proto_fallback: bool = False,
                 dynamic_alpha: bool = False,
                 rec_aux_lambda: float = 0.0,
                 # proto-fallback knobs
                 proto_temp: float = 1.0,
                 ema_proto: float = 0.99,
                 # dynamic-alpha knobs
                 alpha_high: float = 0.20,
                 alpha_low:  float = 1.50,
                 # recaux knobs
                 patch_size: int = 16,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        nc = model.head.out_features
        d  = model.head.in_features
        self.nc = nc
        self.alpha = alpha
        self.lambda_u = lambda_u
        self.proto_fallback = proto_fallback
        self.dynamic_alpha  = dynamic_alpha
        self.rec_aux_lambda = rec_aux_lambda
        self.proto_temp = proto_temp
        self.ema_proto  = ema_proto
        self.alpha_high = alpha_high
        self.alpha_low  = alpha_low
        self.patch_size = patch_size
        self.label_smoothing = label_smoothing
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))
        if rec_aux_lambda > 0:
            self.recon_head = nn.Linear(d, patch_size * patch_size * 3)

    @torch.no_grad()
    def _update_proto(self, feats: torch.Tensor, y: torch.Tensor):
        for c in range(self.nc):
            m = (y == c)
            if m.any():
                mean_c = feats[m].mean(dim=0)
                if self.proto_valid[c] == 0:
                    self.proto[c] = mean_c
                else:
                    self.proto[c].mul_(self.ema_proto).add_(mean_c, alpha=1 - self.ema_proto)
                self.proto_valid[c] = 1.0

    def _soft_fallback_target(self, feats: torch.Tensor) -> torch.Tensor:
        """Returns (N, C) soft distribution from negative L2 distance to protos."""
        # avoid using any uninitialised proto by zeroing their contribution
        valid = self.proto_valid.bool()
        if not valid.any():
            return torch.full((feats.size(0), self.nc), 1.0 / self.nc, device=feats.device)
        d2 = torch.cdist(feats, self.proto) ** 2          # (N, C)
        d2 = d2.masked_fill(~valid.unsqueeze(0), float("inf"))
        return F.softmax(-d2 / self.proto_temp, dim=-1)

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B  = batch.lab_x.size(0)
        nc = self.nc

        # ---- features and weak-aug pseudo + confidence ----
        with torch.no_grad():
            feats_lab_pre = _backbone_feats(self.model, batch.lab_x)
            feats_un_w    = _backbone_feats(self.model, batch.un_w)
            logits_w      = self.model.head(feats_un_w)
            probs_w       = torch.softmax(logits_w, dim=-1)
            conf, pseudo_y = probs_w.max(dim=-1)
            min_conf = 1.0 / nc
            soft_w   = ((conf - min_conf) / (1.0 - min_conf)).clamp(0, 1)
        # update proto with labeled features (used by fallback)
        self._update_proto(feats_lab_pre.detach(), batch.lab_y)

        # ---- soft target for unlabeled ----
        oh_pseudo = F.one_hot(pseudo_y, nc).float()
        if self.proto_fallback:
            with torch.no_grad():
                fallback = self._soft_fallback_target(feats_un_w.detach())
        else:
            fallback = torch.full_like(oh_pseudo, 1.0 / nc)
        y_un_soft = soft_w.unsqueeze(-1) * oh_pseudo + (1 - soft_w.unsqueeze(-1)) * fallback

        # ---- supervised CE on labeled (no mix) ----
        logits_lab = self.model(batch.lab_x)
        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        # ---- MixUp pair each strong unlabeled with a random labeled ----
        Nu = batch.un_s.size(0)
        idx = torch.randperm(B, device=batch.un_s.device)
        idx = idx.repeat((Nu // B) + 1)[:Nu]
        x_partner = batch.lab_x[idx]
        y_partner = F.one_hot(batch.lab_y[idx], nc).float()

        if self.dynamic_alpha:
            # per-sample alpha derived from conf; we sample one λ per sample
            a_eff = self.alpha_high * soft_w + self.alpha_low * (1 - soft_w)  # (Nu,)
            lam = torch.distributions.Beta(a_eff, a_eff).sample()              # (Nu,)
            lam = torch.maximum(lam, 1 - lam)
            lam = lam.view(-1, 1, 1, 1)
            x_mix = lam * x_partner + (1 - lam) * batch.un_s
            lam_y = lam.view(-1, 1)
            y_mix = lam_y * y_partner + (1 - lam_y) * y_un_soft
        else:
            lam = float(np.random.beta(self.alpha, self.alpha))
            lam = max(lam, 1 - lam)
            x_mix = lam * x_partner + (1 - lam) * batch.un_s
            y_mix = lam * y_partner + (1 - lam) * y_un_soft

        logits_mix = self.model(x_mix)
        loss_u = -(y_mix * F.log_softmax(logits_mix, dim=-1)).sum(-1).mean()

        # ---- optional reconstruction aux on unlabeled-weak ----
        loss_rec = torch.tensor(0.0, device=logits_lab.device)
        if self.rec_aux_lambda > 0:
            patch_tokens = _patch_features_keep_all(self.model, batch.un_w)
            rec = self.recon_head(patch_tokens)
            mean = IMAGENET_MEAN.to(batch.un_w.device)
            std  = IMAGENET_STD.to(batch.un_w.device)
            un_w_pix = batch.un_w * std + mean
            gt_patches = _patchify(un_w_pix, self.patch_size)
            loss_rec = F.mse_loss(rec, gt_patches)

        loss = (loss_sup + self.lambda_u * loss_u + self.rec_aux_lambda * loss_rec)
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup": loss_sup.item(),
            "loss_u":   loss_u.item(),
            "loss_rec": float(loss_rec),
            "acc_sup":  acc_sup,
            "soft_w_mean": soft_w.mean().item(),
        }
