"""Realistic SSL (Li, Ju, et al. — AAAI 2025).

"Towards Realistic Semi-supervised Medical Image Classification". The paper
proposes a self-recalibrated semantic training framework with three pieces:

  1. Informative sample selection — confident *and* prototype-close unlabeled
     samples are treated as additional labeled-quality pseudo-samples.
  2. Compact semantic clustering — feature-space pull toward own-class
     prototype for confident samples; managed via EMA prototypes.
  3. Dual-balanced classifier — similarity-based pseudo-label regularisation +
     per-class (category-customised) loss re-weighting to mitigate imbalance
     induced by open-set rejection.

Paper code is not yet public; this is a pragmatic port preserving the three
mechanisms above. Values for the mixing weights follow the paper's reported
defaults where given; others left at conservative SSL defaults.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod


def _backbone_feats(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    feats = model.forward_features(x, is_train=False)
    if hasattr(model, "fc_norm") and model.fc_norm is not None:
        feats = model.fc_norm(feats)
    return feats


class RealisticSSL(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 tau: float = 0.95, sim_thr: float = 0.5,
                 lambda_u: float = 1.0, lambda_cluster: float = 0.1,
                 lambda_balance: float = 0.5,
                 ema_proto: float = 0.9,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        nc = model.head.out_features
        d  = model.head.in_features
        self.nc = nc
        self.tau = tau
        self.sim_thr = sim_thr
        self.lambda_u = lambda_u
        self.lambda_cluster = lambda_cluster
        self.lambda_balance = lambda_balance
        self.ema_proto = ema_proto
        self.label_smoothing = label_smoothing
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))
        # running per-class selection count, used for dual-balanced weighting
        self.register_buffer("cls_select_count", torch.ones(nc))

    @torch.no_grad()
    def _update_prototypes(self, feats: torch.Tensor, y: torch.Tensor):
        for c in range(self.nc):
            m = (y == c)
            if m.any():
                mean_c = feats[m].mean(dim=0)
                if self.proto_valid[c] == 0:
                    self.proto[c] = mean_c
                else:
                    self.proto[c].mul_(self.ema_proto).add_(mean_c, alpha=1 - self.ema_proto)
                self.proto_valid[c] = 1.0

    def _class_balance_weight(self, pseudo_y: torch.Tensor) -> torch.Tensor:
        """Per-sample weight = inverse of running per-class select frequency."""
        inv = 1.0 / (self.cls_select_count + 1e-6)
        inv = inv / inv.mean()                        # normalised to mean-1
        return inv[pseudo_y]                          # (N,)

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)
        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        feats = _backbone_feats(self.model, all_x)
        logits = self.model.head(feats)
        feats_lab, feats_w, feats_s = feats[:B], *feats[B:].chunk(2, dim=0)
        logits_lab, logits_w, logits_s = logits[:B], *logits[B:].chunk(2, dim=0)

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)
        self._update_prototypes(feats_lab.detach(), batch.lab_y)

        # (1) Informative sample selection: confident classifier AND close-to-
        # pseudo-class prototype in feature space.
        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            f_n = F.normalize(feats_w, dim=-1)
            p_n = F.normalize(self.proto, dim=-1)
            sim_to_pseudo = (f_n * p_n[pseudo_y]).sum(dim=-1)   # cos sim to pseudo-class proto
            info_mask = ((max_p >= self.tau) & (sim_to_pseudo >= self.sim_thr)).float()
            # update selection counters for balance weighting
            for c in range(self.nc):
                self.cls_select_count[c] += ((pseudo_y == c) & (info_mask > 0)).sum()
            bal_w = self._class_balance_weight(pseudo_y)

        # (2) Compact semantic clustering on SELECTED samples — pull features
        # of selected samples toward their pseudo-class prototype.
        tgt_proto = self.proto[pseudo_y].detach()
        feat_cluster = feats_w  # use weak-aug features for clustering target
        cluster_per  = 1.0 - F.cosine_similarity(feat_cluster, tgt_proto, dim=-1)
        loss_cluster = (cluster_per * info_mask).mean()

        # (3) Dual-balanced classifier: CE on strong-aug pseudo-labels, weighted
        # by (info_mask × balance_weight × similarity score). Similarity score
        # acts as a soft pseudo-label regulariser.
        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        u_weight   = info_mask * bal_w * sim_to_pseudo.clamp_min(0)
        loss_u     = (loss_u_per * u_weight).mean()

        loss = (loss_sup
                + self.lambda_u       * loss_u
                + self.lambda_cluster * loss_cluster
                + self.lambda_balance * 0.0)        # balance enters via bal_w, no extra term
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup":     loss_sup.item(),
            "loss_u":       loss_u.item(),
            "loss_cluster": loss_cluster.item(),
            "acc_sup":      acc_sup,
            "sel_ratio":    info_mask.mean().item(),
            "sim_mean":     sim_to_pseudo.mean().item(),
        }
