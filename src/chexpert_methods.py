"""Multi-label SSL methods for CheXpert universal SSL.

Per-label sigmoid + masked BCE — every loss must respect a `mask` tensor that
zeros out (a) blank cells, (b) uncertain cells under U-Ignore, (c) the 5
dropped labels (low-positive in valid), and (d) UNKNOWN labels in *labeled*
supervision (the open-class setup).

Three methods:
  - SupervisedML : labeled-only baseline.
  - FixMatchML   : per-label hard pseudo, threshold gate, BCE on strong-aug.
  - CAMML        : per-label CAM — Confident-Aware Mixup adapted to multi-label.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- batch + base
@dataclass
class MLBatch:
    lab_x:    torch.Tensor                  # (B, 3, H, W)
    lab_y:    torch.Tensor                  # (B, L) float in {0, 0.5, 1}
    lab_mask: torch.Tensor                  # (B, L) 0/1
    un_w:     torch.Tensor | None = None    # (Bu, 3, H, W)
    un_s:     torch.Tensor | None = None    # (Bu, 3, H, W)


def _masked_bce_with_logits(logits: torch.Tensor, target: torch.Tensor,
                            mask: torch.Tensor) -> torch.Tensor:
    """Mean BCE over cells where mask==1. Returns 0 if mask is all zero."""
    per = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    denom = mask.sum().clamp_min(1.0)
    return (per * mask).sum() / denom


class MLMethod(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def step(self, batch: MLBatch, it: int): raise NotImplementedError

    @torch.no_grad()
    def eval_logits(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        return self.model(x)

    def on_iter_end(self, it: int): pass


# ---------------------------------------------------------------- supervised
class SupervisedML(MLMethod):
    def step(self, batch, it):
        self.model.train()
        logits = self.model(batch.lab_x)
        loss = _masked_bce_with_logits(logits, batch.lab_y, batch.lab_mask)
        with torch.no_grad():
            preds = (logits.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss.item(), "acc_sup": acc.item()}


# ---------------------------------------------------------------- FixMatch-ML
class FixMatchML(MLMethod):
    """Per-label FixMatch.

    For each unlabeled cell:
      p_w = sigmoid(weak_logit)
      pseudo = 1 if p_w >= tau_pos else 0 if p_w <= 1-tau_pos else IGNORE
      mask_u = 1 if pseudo not IGNORE else 0
      loss_u = BCE(strong_logit, pseudo) under mask_u
    """
    def __init__(self, model, *, tau: float = 0.95, lambda_u: float = 1.0):
        super().__init__(model)
        self.tau = tau
        self.lambda_u = lambda_u

    def step(self, batch, it):
        self.model.train()

        # weak forward (no grad) → pseudo + confidence mask
        with torch.no_grad():
            logits_w = self.model(batch.un_w)
            p_w = torch.sigmoid(logits_w)
            pos_mask = (p_w >= self.tau).float()
            neg_mask = (p_w <= (1.0 - self.tau)).float()
            mask_u = pos_mask + neg_mask                 # 1 where confident (either side)
            pseudo = pos_mask                            # 1 for confident-pos, else 0

        # supervised forward
        logits_lab = self.model(batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)

        # strong forward (with grad)
        logits_s = self.model(batch.un_s)
        loss_u = _masked_bce_with_logits(logits_s, pseudo, mask_u)

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(),
                      "loss_u":   loss_u.item(),
                      "mask_ratio": mask_u.mean().item(),
                      "acc_sup":  acc.item()}


# ---------------------------------------------------------------- CAM-ML
class CAMML(MLMethod):
    """Per-label CAM — Confident-Aware Mixup for multi-label.

    For each unlabeled cell j:
      p_w_j     = sigmoid(weak_logit_j)
      pseudo_j  = 1[p_w_j > 0.5]                     (binary)
      conf_j    = max(p_w_j, 1 - p_w_j) ∈ [0.5, 1]
      soft_w_j  = (conf_j - 0.5) / 0.5 ∈ [0, 1]      (rescaled — same shape as
                                                      single-label CAM uses)

    Soft target on unlabeled cells:
      y_un_soft_j = soft_w_j * pseudo_j + (1 - soft_w_j) * 0.5
                  = pseudo if confident, 0.5 (uniform) if uncertain.

    MixUp: pair each strong-aug unlabeled with a random labeled sample.
      lam ~ Beta(α, α);  lam = max(lam, 1-lam)
      x_mix = lam * x_lab_partner + (1 - lam) * x_un_strong
      y_mix = lam * y_lab_partner + (1 - lam) * y_un_soft
      mask_mix = lam * mask_lab_partner + (1 - lam) * 1   # un_soft is always defined
    Loss: BCE(logits_mix, y_mix) under mask_mix.

    NB: Unknown-label cells are masked-out in lab_mask, so the labeled side
    of the mix contributes 0 supervision on those cells. The unlabeled side
    DOES produce soft targets for those cells (model has never been told the
    truth, but pseudo-label can still propagate signal from the data) — this
    is exactly the universal SSL story: unknown labels are learned through
    the unlabeled pool's confidence signal.
    """
    def __init__(self, model, *, alpha: float = 0.75, lambda_u: float = 1.0,
                 lambda_u_rampup: int = 0,
                 fallback_prior: torch.Tensor | None = None):
        """
        fallback_prior: optional (L,) tensor giving per-label class prior used as
            the 'uncertain' fallback target in place of the uniform 0.5. In
            single-label CAM the fallback is uniform 1/C (data prior under
            uniform classes); for multi-label the natural generalisation is
            per-label positive frequency. If None, falls back to 0.5.
        """
        super().__init__(model)
        self.alpha = alpha
        self.lambda_u = lambda_u
        self.lambda_u_rampup = max(lambda_u_rampup, 0)
        if fallback_prior is not None:
            self.register_buffer("fallback_prior", fallback_prior.float())
        else:
            self.fallback_prior = None

    def _ramp(self, it: int) -> float:
        if self.lambda_u_rampup <= 0: return self.lambda_u
        return self.lambda_u * min(1.0, it / self.lambda_u_rampup)

    def step(self, batch, it):
        self.model.train()
        B  = batch.lab_x.size(0)
        Nu = batch.un_w.size(0)

        # 1) supervised on raw labeled
        logits_lab = self.model(batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)

        # 2) weak forward (no grad) → per-label soft target
        with torch.no_grad():
            logits_w = self.model(batch.un_w)
            p_w      = logits_w.sigmoid()                     # (Nu, L)
            pseudo   = (p_w > 0.5).float()
            conf     = torch.where(p_w > 0.5, p_w, 1.0 - p_w) # in [0.5, 1]
            soft_w   = ((conf - 0.5) / 0.5).clamp(0.0, 1.0)   # in [0, 1]
            if self.fallback_prior is not None:
                fb = self.fallback_prior.unsqueeze(0).expand_as(p_w)
            else:
                fb = torch.full_like(p_w, 0.5)
            y_un_soft = soft_w * pseudo + (1.0 - soft_w) * fb     # (Nu, L)

        # 3) MixUp pair: cycle labeled batch to size Nu
        idx = torch.randperm(B, device=batch.un_s.device)
        idx = idx.repeat((Nu // B) + 1)[:Nu]
        x_partner    = batch.lab_x[idx]
        y_partner    = batch.lab_y[idx]
        mask_partner = batch.lab_mask[idx]

        lam = float(np.random.beta(self.alpha, self.alpha))
        lam = max(lam, 1.0 - lam)
        x_mix    = lam * x_partner    + (1.0 - lam) * batch.un_s
        y_mix    = lam * y_partner    + (1.0 - lam) * y_un_soft
        mask_mix = lam * mask_partner + (1.0 - lam) * torch.ones_like(mask_partner)

        logits_mix = self.model(x_mix)
        loss_u = _masked_bce_with_logits(logits_mix, y_mix, mask_mix)

        w = self._ramp(it)
        loss = loss_sup + w * loss_u
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup":     loss_sup.item(),
                      "loss_u":       loss_u.item(),
                      "lambda_u":     w,
                      "soft_w_mean":  soft_w.mean().item(),
                      "lam":          lam,
                      "acc_sup":      acc.item()}


# ---------------------------------------------------------------- MeanTeacher
import copy

class MeanTeacherML(MLMethod):
    """EMA teacher; consistency = sigmoid-MSE between teacher(weak) and student(strong)."""
    def __init__(self, model, *, ema_decay: float = 0.999, lambda_u: float = 1.0):
        super().__init__(model)
        self.ema_decay = ema_decay
        self.lambda_u  = lambda_u
        self.teacher = copy.deepcopy(model)
        for p in self.teacher.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def _ema(self):
        d = self.ema_decay
        for pt, ps in zip(self.teacher.parameters(), self.model.parameters()):
            pt.mul_(d).add_(ps.detach(), alpha=1 - d)
        for bt, bs in zip(self.teacher.buffers(), self.model.buffers()):
            bt.copy_(bs)

    def on_iter_end(self, it): self._ema()

    def step(self, batch, it):
        self.model.train(); self.teacher.eval()
        logits_lab = self.model(batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)

        logits_s = self.model(batch.un_s)
        with torch.no_grad():
            logits_t = self.teacher(batch.un_w)
            p_t = torch.sigmoid(logits_t)
        p_s = torch.sigmoid(logits_s)
        loss_u = (p_s - p_t).pow(2).mean()

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "acc_sup": acc.item()}

    @torch.no_grad()
    def eval_logits(self, x):
        self.teacher.eval()
        return self.teacher(x)


# ---------------------------------------------------------------- Pi-Model
class PiML(MLMethod):
    """Π-model: sigmoid-MSE between weak-aug and strong-aug forwards (same model)."""
    def __init__(self, model, *, lambda_u: float = 1.0):
        super().__init__(model)
        self.lambda_u = lambda_u

    def step(self, batch, it):
        self.model.train()
        logits_lab = self.model(batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)

        logits_w = self.model(batch.un_w)        # with grad — both branches updated
        logits_s = self.model(batch.un_s)
        loss_u = (logits_w.sigmoid() - logits_s.sigmoid()).pow(2).mean()

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "acc_sup": acc.item()}


# ---------------------------------------------------------------- Pseudo-Label
class PseudoLabelML(MLMethod):
    """Hard per-label pseudo-label at threshold 0.5, no confidence gating.

    Contrast with FixMatch (gated by tau) and CAM (soft-weighted): this is the
    'no threshold, no soft weighting' baseline — every unlabeled cell contributes
    BCE against its argmax-style hard label.
    """
    def __init__(self, model, *, lambda_u: float = 1.0):
        super().__init__(model)
        self.lambda_u = lambda_u

    def step(self, batch, it):
        self.model.train()
        logits_lab = self.model(batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)

        with torch.no_grad():
            p_w = torch.sigmoid(self.model(batch.un_w))
            pseudo = (p_w > 0.5).float()

        logits_s = self.model(batch.un_s)
        ones_mask = torch.ones_like(pseudo)
        loss_u = _masked_bce_with_logits(logits_s, pseudo, ones_mask)

        loss = loss_sup + self.lambda_u * loss_u
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(), "loss_u": loss_u.item(),
                      "acc_sup": acc.item()}


# ============================================================================
# OOD-AWARE / OPEN-SET SSL METHODS (multi-label adaptations)
# ============================================================================

def _vit_feats(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled penultimate features from a timm ViT (B, D)."""
    feats = model.forward_features(x)
    return model.forward_head(feats, pre_logits=True)


def _vit_feat_and_logits(model: nn.Module, x: torch.Tensor):
    """One forward → (feats, logits). For methods that need both."""
    feats_full = model.forward_features(x)
    feats = model.forward_head(feats_full, pre_logits=True)
    # apply the head's classifier to feats
    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        logits = model.head(feats)
    else:
        # fallback: re-run head fully (still cheaper than 2 forwards)
        logits = model.forward_head(feats_full)
    return feats, logits


def _vit_feat_dim(model: nn.Module) -> int:
    """Get feature dim without doing a forward pass."""
    for attr in ("embed_dim", "num_features"):
        if hasattr(model, attr):
            v = getattr(model, attr)
            if isinstance(v, int) and v > 0:
                return v
    if hasattr(model, "head") and hasattr(model.head, "in_features"):
        return model.head.in_features
    return 768  # ViT-B/16 default


# ---------------------------------------------------------------- OpenMatch-ML
class OpenMatchML(MLMethod):
    """OpenMatch (Saito et al. NeurIPS 2022) adapted to multi-label.

    For each label j we add a 2-way OVA head: P(ID_j) vs P(OOD_j) — a binary
    classifier that says 'is this image's prediction for label j trustworthy?'.
    OVA loss on labeled: positive examples push P(ID|j) up; for the j's where
    label is missing/uncertain, push P(OOD|j) up as soft hard-negative
    (only on dropped/unknown positions where label is masked).

    Pseudo gate per cell: BCE fires only when (sigmoid(logits_w_j) past tau)
    AND OVA says ID for that cell.

    Plus OEM (outlier entropy max) on OVA softmax for unlabeled — pushes
    confidence either way.
    """
    def __init__(self, model: nn.Module, *, tau: float = 0.95,
                 lambda_u: float = 1.0, lambda_ova: float = 0.5,
                 lambda_oem: float = 0.1):
        super().__init__(model)
        d  = _vit_feat_dim(model)
        nc = model.num_classes if hasattr(model, "num_classes") else 14
        self.nc = nc
        self.ova = nn.Linear(d, 2 * nc)
        self.tau = tau
        self.lambda_u = lambda_u
        self.lambda_ova = lambda_ova
        self.lambda_oem = lambda_oem

    def step(self, batch, it):
        self.model.train()
        B = batch.lab_x.size(0)

        # ONE forward per batch — extract feats + logits together
        feats_lab, logits_lab = _vit_feat_and_logits(self.model, batch.lab_x)
        ova_lab = self.ova(feats_lab).view(B, self.nc, 2)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)

        ova_log_p = F.log_softmax(ova_lab, dim=-1)              # (B, C, 2): [ID, OOD]
        loss_ova_lab = -(ova_log_p[..., 0] * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)

        # Weak path (no grad)
        with torch.no_grad():
            feats_w, logits_w = _vit_feat_and_logits(self.model, batch.un_w)
            ova_w_p = F.softmax(self.ova(feats_w).view(-1, self.nc, 2), dim=-1)
            p_w = logits_w.sigmoid()
            pos_mask = (p_w >= self.tau).float()
            neg_mask = (p_w <= 1 - self.tau).float()
            mask_conf = pos_mask + neg_mask
            mask_id   = (ova_w_p[..., 0] > ova_w_p[..., 1]).float()
            mask_u    = mask_conf * mask_id
            pseudo    = pos_mask

        # Strong path
        feats_s, logits_s = _vit_feat_and_logits(self.model, batch.un_s)
        loss_u = _masked_bce_with_logits(logits_s, pseudo, mask_u)
        ova_s_p = F.softmax(self.ova(feats_s).view(-1, self.nc, 2), dim=-1)
        loss_ova_cons = (ova_s_p - ova_w_p).pow(2).mean()

        # Outlier-entropy maximisation: push OVA distribution away from 0.5/0.5
        ova_u_p = torch.cat([ova_w_p, ova_s_p], dim=0)
        ent = -(ova_u_p * ova_u_p.clamp_min(1e-8).log()).sum(-1).mean()
        loss_oem = ent

        loss = (loss_sup + self.lambda_u * loss_u
                + self.lambda_ova * (loss_ova_lab + loss_ova_cons)
                + self.lambda_oem * loss_oem)
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(),
                      "loss_u":   loss_u.item(),
                      "loss_ova": (loss_ova_lab + loss_ova_cons).item(),
                      "mask_u":   mask_u.mean().item(),
                      "acc_sup":  acc.item()}


# ---------------------------------------------------------------- USSL4MIC-ML
class USSL4MICML(MLMethod):
    """USSL4MIC (Ju et al. MICCAI 2024) adapted to multi-label.

    Per-LABEL outlier scoring:
      ukc_j = (1 - max(p_w_j, 1-p_w_j))                # low-confidence per cell
    Per-IMAGE prototype distance (UKD): cosine distance from feature-space
    nearest labeled-positive-image prototype averaged across all labels.

    id_weight = (1 - ukc) * (1 - ukd)         (Bu, L) and (Bu, 1)
    BCE loss on strong-aug pseudo (>0.5 hard) gated by confidence AND scaled by id_weight.

    Plus per-cell entropy MAX on high-ukc cells (push to 0.5).
    """
    def __init__(self, model: nn.Module, *,
                 tau: float = 0.8, lambda_u: float = 1.0,
                 lambda_ent: float = 0.05, ema_proto: float = 0.9):
        super().__init__(model)
        d  = _vit_feat_dim(model)
        nc = model.num_classes if hasattr(model, "num_classes") else 14
        self.nc = nc
        self.tau = tau
        self.lambda_u = lambda_u
        self.lambda_ent = lambda_ent
        self.ema_proto = ema_proto
        # per-label POSITIVE prototype (avg feature where y_j == 1, mask==1)
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))

    @torch.no_grad()
    def _update_protos(self, feats: torch.Tensor, y: torch.Tensor, m: torch.Tensor):
        # for each label j, pick rows where m[:,j]==1 and y[:,j]==1
        for j in range(self.nc):
            sel = (m[:, j] > 0) & (y[:, j] > 0.5)
            if sel.any():
                mean_j = feats[sel].mean(dim=0)
                if self.proto_valid[j] == 0:
                    self.proto[j] = mean_j
                else:
                    self.proto[j].mul_(self.ema_proto).add_(mean_j, alpha=1 - self.ema_proto)
                self.proto_valid[j] = 1.0

    def step(self, batch, it):
        self.model.train()
        # labeled forward
        logits_lab = self.model(batch.lab_x)
        feats_lab  = _vit_feats(self.model, batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)
        self._update_protos(feats_lab.detach(), batch.lab_y, batch.lab_mask)

        # unlabeled scoring
        with torch.no_grad():
            logits_w = self.model(batch.un_w)
            feats_w  = _vit_feats(self.model, batch.un_w)
            p_w  = logits_w.sigmoid()
            conf = torch.where(p_w > 0.5, p_w, 1.0 - p_w)        # (Bu, L)
            ukc  = (1.0 - conf).clamp(0, 1)                       # per-cell

            # UKD: feature-space cos sim to nearest VALID label prototype
            f_n = F.normalize(feats_w, dim=-1)
            valid_protos = self.proto[self.proto_valid > 0]
            if valid_protos.numel() > 0:
                p_n = F.normalize(valid_protos, dim=-1)
                sim = f_n @ p_n.T                                # (Bu, n_valid)
                max_sim, _ = sim.max(dim=-1)
                ukd = (1.0 - max_sim).clamp(0, 1)                # (Bu,)
            else:
                ukd = torch.zeros(p_w.size(0), device=p_w.device)

            id_weight = (1.0 - ukc) * (1.0 - ukd).unsqueeze(1)   # (Bu, L)
            pos_mask = (p_w >= self.tau).float()
            neg_mask = (p_w <= 1 - self.tau).float()
            conf_mask = pos_mask + neg_mask
            u_weight = conf_mask * id_weight
            pseudo = pos_mask

        logits_s = self.model(batch.un_s)
        loss_u = _masked_bce_with_logits(logits_s, pseudo, u_weight)

        # entropy MAX on high-ukc cells: encourage flat (=0.5) sigmoid there
        # Compute in fp32 to avoid log overflow under autocast.
        p_s = logits_s.sigmoid().float().clamp(1e-6, 1 - 1e-6)
        ent = -(p_s * p_s.log() + (1 - p_s) * (1 - p_s).log())   # binary entropy per cell
        loss_ent = -(ent * ukc.float()).mean()                    # negative → minimise = maximise ent

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_ent * loss_ent
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(),
                      "loss_u":   loss_u.item(),
                      "loss_ent": loss_ent.item(),
                      "ukc_mean": ukc.mean().item(),
                      "ukd_mean": ukd.mean().item() if valid_protos.numel() > 0 else 0.0,
                      "mask":     u_weight.mean().item(),
                      "acc_sup":  acc.item()}


# ---------------------------------------------------------------- RealisticSSL-ML
class RealisticSSLML(MLMethod):
    """RealisticSSL (Li, Ju et al. AAAI 2025) adapted to multi-label.

    Three pieces:
      (1) Informative cell selection: BCE-confident AND feature close to per-label
          POSITIVE prototype (cos sim ≥ sim_thr).
      (2) Compact semantic clustering: pull image feature toward the prototype of
          its top-confident pseudo-label.
      (3) Dual-balanced classifier: weight per-label loss by inverse selection
          frequency × similarity score (soft pseudo-label regulariser).
    """
    def __init__(self, model: nn.Module, *,
                 tau: float = 0.95, sim_thr: float = 0.4,
                 lambda_u: float = 1.0, lambda_cluster: float = 0.05,
                 ema_proto: float = 0.9):
        super().__init__(model)
        d  = _vit_feat_dim(model)
        nc = model.num_classes if hasattr(model, "num_classes") else 14
        self.nc = nc
        self.tau = tau
        self.sim_thr = sim_thr
        self.lambda_u = lambda_u
        self.lambda_cluster = lambda_cluster
        self.ema_proto = ema_proto
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))
        self.register_buffer("cell_select_count", torch.ones(nc))

    @torch.no_grad()
    def _update_protos(self, feats, y, m):
        for j in range(self.nc):
            sel = (m[:, j] > 0) & (y[:, j] > 0.5)
            if sel.any():
                mean_j = feats[sel].mean(0)
                if self.proto_valid[j] == 0:
                    self.proto[j] = mean_j
                else:
                    self.proto[j].mul_(self.ema_proto).add_(mean_j, alpha=1 - self.ema_proto)
                self.proto_valid[j] = 1.0

    def step(self, batch, it):
        self.model.train()
        feats_lab, logits_lab = _vit_feat_and_logits(self.model, batch.lab_x)
        loss_sup = _masked_bce_with_logits(logits_lab, batch.lab_y, batch.lab_mask)
        self._update_protos(feats_lab.detach(), batch.lab_y, batch.lab_mask)

        # ONE weak-aug forward WITH grad — feats_w used in cluster loss must keep grad
        feats_w, logits_w = _vit_feat_and_logits(self.model, batch.un_w)
        with torch.no_grad():
            p_w = logits_w.sigmoid()
            f_n = F.normalize(feats_w.detach(), dim=-1)
            p_n = F.normalize(self.proto, dim=-1)
            sim_to_proto = f_n @ p_n.T                              # (Bu, L) per-label cos sim
            valid = self.proto_valid > 0
            sim_to_proto = sim_to_proto * valid.float()

            pos_mask = (p_w >= self.tau).float()
            neg_mask = (p_w <= 1 - self.tau).float()
            conf_mask = pos_mask + neg_mask
            close_mask = (sim_to_proto >= self.sim_thr).float()
            info_mask = conf_mask * close_mask                      # (Bu, L)
            self.cell_select_count += info_mask.sum(dim=0)
            inv_w = 1.0 / (self.cell_select_count + 1e-6)
            inv_w = inv_w / inv_w.mean()
            bal_w = inv_w.unsqueeze(0).expand_as(info_mask)
            pseudo = pos_mask
            u_weight = info_mask * bal_w * sim_to_proto.clamp_min(0)
            best_j = (p_w * info_mask).argmax(dim=1)
            tgt = self.proto[best_j]
            has_target = (info_mask.sum(1) > 0).float()

        logits_s = self.model(batch.un_s)
        loss_u = _masked_bce_with_logits(logits_s, pseudo, u_weight)

        # Cluster loss uses feats_w (grad-bearing)
        cluster_per = 1.0 - F.cosine_similarity(feats_w, tgt.detach(), dim=-1)
        loss_cluster = (cluster_per * has_target).sum() / has_target.sum().clamp_min(1.0)

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_cluster * loss_cluster
        with torch.no_grad():
            preds = (logits_lab.sigmoid() > 0.5).float()
            acc = ((preds == batch.lab_y).float() * batch.lab_mask).sum() / batch.lab_mask.sum().clamp_min(1.0)
        return loss, {"loss_sup": loss_sup.item(),
                      "loss_u":   loss_u.item(),
                      "loss_cluster": loss_cluster.item(),
                      "sel_ratio": info_mask.mean().item(),
                      "sim_mean":  sim_to_proto.mean().item(),
                      "acc_sup":  acc.item()}


# ---------------------------------------------------------------- registry
METHOD_REGISTRY = {
    "supervised":     SupervisedML,
    "fixmatch":       FixMatchML,
    "cam":            CAMML,
    "mean_teacher":   MeanTeacherML,
    "pi_model":       PiML,
    "pseudo_label":   PseudoLabelML,
    "openmatch":      OpenMatchML,
    "ussl4mic":       USSL4MICML,
    "realistic_ssl":  RealisticSSLML,
}


def build_ml_method(name: str, model: nn.Module, **kw) -> MLMethod:
    if name not in METHOD_REGISTRY:
        raise ValueError(f"unknown method {name}; choose from {list(METHOD_REGISTRY)}")
    return METHOD_REGISTRY[name](model, **kw)
