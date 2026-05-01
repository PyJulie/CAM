"""CCC — Cross-Cluster Contrastive.

Maintain TWO sets of prototypes:
  - K positive prototypes from labeled features (one per known class), EMA.
  - K' anti-prototypes (default K' = K) discovered ONLINE by mini-batch k-means
    on the OOD-pool features (low classifier confidence + far from positives).
    EMA-updated across iterations.

Loss on labeled batch (supervised contrastive with structured negatives):
  L = -log [ exp(sim(z, proto_y)/T) /
             ( exp(sim(z, proto_y)/T)
             + Σ_c'≠y exp(sim(z, proto_c')/T)
             + Σ_a    exp(sim(z, antiproto_a)/T) ) ]

OOD samples thus shape *where the labeled classes can live* in feature space —
they push class clusters away from regions populated by OOD examples.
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


class CCC(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 tau_unk:   float = 0.5,
                 K_anti:    int   = 4,
                 lambda_u:       float = 1.0,
                 lambda_supcon:  float = 0.3,
                 ema_proto:      float = 0.99,
                 ema_anti:       float = 0.99,
                 temp:           float = 0.1,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        nc = model.head.out_features
        d  = model.head.in_features
        self.nc = nc
        self.K_anti   = K_anti
        self.tau_unk  = tau_unk
        self.lambda_u = lambda_u
        self.lambda_supcon = lambda_supcon
        self.ema_proto = ema_proto
        self.ema_anti  = ema_anti
        self.temp      = temp
        self.label_smoothing = label_smoothing
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))
        self.register_buffer("anti",        torch.randn(K_anti, d))
        self.register_buffer("anti_valid",  torch.zeros(1))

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

    @torch.no_grad()
    def _update_anti(self, ood_feats: torch.Tensor):
        if ood_feats.size(0) == 0:
            return
        # mini-batch k-means: 1 step (assign + recompute) on OOD features
        a = F.normalize(self.anti, dim=-1)
        z = F.normalize(ood_feats, dim=-1)
        sim = z @ a.T                                           # (N, K')
        cluster = sim.argmax(dim=-1)
        new_anti = self.anti.clone()
        for k in range(self.K_anti):
            m = (cluster == k)
            if m.any():
                centroid = ood_feats[m].mean(dim=0)
                if self.anti_valid[0] == 0:
                    new_anti[k] = centroid
                else:
                    new_anti[k] = self.ema_anti * self.anti[k] + (1 - self.ema_anti) * centroid
        self.anti.copy_(new_anti)
        self.anti_valid[0] = 1.0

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
        self._update_proto(feats_lab.detach(), batch.lab_y)

        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            mask_known = (max_p >= 0.95).float()
            mask_unk   = (max_p <= self.tau_unk).float()
            ood_feats  = feats_w[mask_unk.bool()].detach()
        self._update_anti(ood_feats)

        # FixMatch consistency on KNOWN unlabeled
        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask_known).mean()

        # supervised contrastive with proto + anti-proto negatives
        zL = F.normalize(feats_lab, dim=-1)
        zP = F.normalize(self.proto, dim=-1)        # (C, D)
        zA = F.normalize(self.anti,  dim=-1)        # (K', D)
        sim_P = (zL @ zP.T) / self.temp             # (B, C)
        sim_A = (zL @ zA.T) / self.temp             # (B, K')
        all_logits = torch.cat([sim_P, sim_A], dim=-1)  # (B, C + K')
        loss_supcon = F.cross_entropy(all_logits, batch.lab_y,
                                       label_smoothing=self.label_smoothing)

        loss = (loss_sup
                + self.lambda_u      * loss_u
                + self.lambda_supcon * loss_supcon)
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup":     loss_sup.item(),
            "loss_u":       loss_u.item(),
            "loss_supcon":  loss_supcon.item(),
            "acc_sup":      acc_sup,
            "known_ratio":  mask_known.mean().item(),
            "unk_ratio":    mask_unk.mean().item(),
        }
