"""USSL4MIC (Ju et al., MICCAI 2024).

Faithful port of the paper's core ideas to our PanDerm pipeline:

  1. **Dual-path outlier estimation (UKC — unknown class)** using:
     (a) max-softmax confidence on weak-aug logits
     (b) cosine similarity to EMA class prototypes in feature space
     → UKC score = normalised "low conf AND low proto-sim".

  2. **Domain-gap score (UKD — unknown domain)** — the paper uses a small
     ConvVAE trained on labeled images, with reconstruction error acting as the
     UKD score. We approximate the same behavior more cheaply by measuring the
     L2 distance between each unlabeled feature and the nearest labeled-class
     prototype — a feature-space analogue of the VAE recon gap. (Swap in a
     proper ConvVAE later if needed; interface is unchanged.)

  3. **Weighted consistency + entropy regularisation**:
       - FixMatch-style CE(strong, pseudo_from_weak) on unlabeled samples
         *down-weighted* by (1 - UKC) × (1 - UKD), so outliers do not corrupt
         the pseudo-label training signal.
       - Entropy *maximisation* (encourages uncertain softmax) on high-UKC
         samples, so the model confidently *flags* unknowns rather than
         assigning them to known classes.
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


class USSL4MIC(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 tau: float = 0.8, lambda_u: float = 1.0,
                 lambda_ent: float = 0.1,
                 ema_proto: float = 0.9,
                 conf_thr: float = 0.8,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        nc = model.head.out_features
        d  = model.head.in_features
        self.nc = nc
        self.tau = tau
        self.lambda_u = lambda_u
        self.lambda_ent = lambda_ent
        self.ema_proto = ema_proto
        self.conf_thr = conf_thr
        self.label_smoothing = label_smoothing
        # per-class feature prototypes (EMA) + valid mask
        self.register_buffer("proto",       torch.zeros(nc, d))
        self.register_buffer("proto_valid", torch.zeros(nc))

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

    def _outlier_scores(self, feats: torch.Tensor, logits_w: torch.Tensor):
        """Return (ukc, ukd) each in [0, 1]."""
        probs = F.softmax(logits_w, dim=-1)
        conf, pred = probs.max(dim=-1)
        # (a) low confidence → high UKC
        ukc_conf = (1.0 - conf).clamp(0, 1)
        # (b) low similarity to NEAREST prototype → high UKC (and UKD too)
        # use cosine sim
        f_n  = F.normalize(feats, dim=-1)
        p_n  = F.normalize(self.proto, dim=-1)
        sim  = f_n @ p_n.T                    # (N, C)
        max_sim, _ = sim.max(dim=-1)
        ukc_proto = (1.0 - max_sim).clamp(0, 1)
        # UKC combines both paths (average — paper uses geometric-mean-like combine)
        ukc = 0.5 * ukc_conf + 0.5 * ukc_proto
        # UKD proxy: normalised L2 distance to nearest class prototype
        dist = torch.cdist(feats, self.proto)
        min_d, _ = dist.min(dim=-1)
        ukd = (min_d / (min_d.max() + 1e-6)).clamp(0, 1)
        return ukc.detach(), ukd.detach()

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)
        # one fused forward
        all_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        feats = _backbone_feats(self.model, all_x)
        logits = self.model.head(feats)
        feats_lab, feats_w, feats_s = feats[:B], *feats[B:].chunk(2, dim=0)
        logits_lab, logits_w, logits_s = logits[:B], *logits[B:].chunk(2, dim=0)

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)
        self._update_prototypes(feats_lab.detach(), batch.lab_y)

        # outlier scoring
        ukc, ukd = self._outlier_scores(feats_w.detach(), logits_w.detach())
        id_weight = (1.0 - ukc) * (1.0 - ukd)       # (N_u,)
        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            conf_mask = (max_p >= self.tau).float()
            u_weight = conf_mask * id_weight        # gate by confidence AND ID-ness

        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * u_weight).mean()

        # Entropy regulariser on HIGH-UKC samples (push them to flat softmax)
        probs_s = torch.softmax(logits_s, dim=-1)
        ent = -(probs_s * probs_s.clamp_min(1e-8).log()).sum(-1)
        # we want to INCREASE entropy on outliers → minimise (-ent · ukc)
        loss_ent = -(ent * ukc).mean()

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_ent * loss_ent
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup":   loss_sup.item(),
            "loss_u":     loss_u.item(),
            "loss_ent":   loss_ent.item(),
            "acc_sup":    acc_sup,
            "ukc_mean":   ukc.mean().item(),
            "ukd_mean":   ukd.mean().item(),
            "mask":       u_weight.mean().item(),
        }
