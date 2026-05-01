"""DPSO — Dual-Pathway Self-Sup for Outliers.

Architecturally route in-distribution and out-of-distribution unlabeled
samples to different objectives that share the backbone:

  - In-dist (high classifier confidence + close to a class proto):
        FixMatch-style consistency CE on strong-aug pseudo-label.
  - Out-of-dist (low classifier confidence OR far from every proto):
        SimSiam-style self-supervised consistency between the (weak, strong)
        views — predictor head + stop-grad on target.

The self-supervised path teaches the BACKBONE about OOD textures and
geometries even though the classifier never tries to label them.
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


class _Projector(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 512, d_out: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )
    def forward(self, x): return self.net(x)


class DPSO(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 tau_known: float = 0.95,
                 ukc_thr:   float = 0.5,
                 lambda_u: float = 1.0,
                 lambda_ssl: float = 0.5,
                 ema_proto: float = 0.99,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        nc = model.head.out_features
        d  = model.head.in_features
        self.nc = nc
        self.tau_known = tau_known
        self.ukc_thr   = ukc_thr
        self.lambda_u  = lambda_u
        self.lambda_ssl = lambda_ssl
        self.ema_proto = ema_proto
        self.label_smoothing = label_smoothing
        # SimSiam projection + prediction heads
        self.projector = _Projector(d, d_hidden=512, d_out=128)
        self.predictor = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, 128),
        )
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))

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

        # routing
        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            zW = F.normalize(feats_w, dim=-1)
            zP = F.normalize(self.proto, dim=-1)
            ukc = 1.0 - (zW @ zP.T).max(dim=-1).values
            id_mask = ((max_p >= self.tau_known) & (ukc <= self.ukc_thr)).float()
            ood_mask = ((max_p < self.tau_known) | (ukc > self.ukc_thr)).float()

        # in-dist consistency CE
        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * id_mask).mean()

        # OOD self-sup (SimSiam: maximise cosine sim between predictor(weak) and stop_grad(strong))
        z_w = self.projector(feats_w)
        z_s = self.projector(feats_s)
        p_w = self.predictor(z_w)
        p_s = self.predictor(z_s)
        sim1 = -F.cosine_similarity(p_w, z_s.detach(), dim=-1)
        sim2 = -F.cosine_similarity(p_s, z_w.detach(), dim=-1)
        ssl_per = 0.5 * (sim1 + sim2)
        loss_ssl = (ssl_per * ood_mask).sum() / (ood_mask.sum() + 1e-8)

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_ssl * loss_ssl
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup":  loss_sup.item(),
            "loss_u":    loss_u.item(),
            "loss_ssl":  loss_ssl.item(),
            "acc_sup":   acc_sup,
            "id_ratio":  id_mask.mean().item(),
            "ood_ratio": ood_mask.mean().item(),
        }
