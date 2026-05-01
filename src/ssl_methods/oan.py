"""OAN — OOD-as-Negative SupCon.

Soft-cluster the unlabeled batch by classifier confidence:
  - HIGH confidence (max softmax >= tau_known)  → likely in-distribution
  - LOW  confidence (max softmax <= tau_unk  )  → likely OOD/outlier

Treat the LOW group as a *generic negative pool* in a supervised contrastive
loss whose anchors are the per-class EMA prototypes:

  L_supcon = - log [ exp(sim(z_lab, proto_y) / T) /
      ( exp(sim(z_lab, proto_y)/T) + Σ_neg exp(sim(z_lab, neg)/T) ) ]

where negatives are (a) other-class prototypes and (b) projected feature
vectors of the OOD-pool unlabeled samples in this minibatch. OOD samples
become hard negatives that compress class clusters and sharpen boundaries.

In addition we keep a FixMatch-style consistency CE on the HIGH-confidence
unlabeled group only.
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


class OAN(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 tau_known: float = 0.95,
                 tau_unk:   float = 0.5,
                 lambda_u:       float = 1.0,
                 lambda_supcon:  float = 0.3,
                 ema_proto:      float = 0.99,
                 temp:           float = 0.1,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        nc = model.head.out_features
        d  = model.head.in_features
        self.nc = nc
        self.tau_known = tau_known
        self.tau_unk   = tau_unk
        self.lambda_u  = lambda_u
        self.lambda_supcon = lambda_supcon
        self.ema_proto = ema_proto
        self.temp      = temp
        self.label_smoothing = label_smoothing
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

        # cluster unlabeled by confidence
        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            mask_known = (max_p >= self.tau_known).float()
            mask_unk   = (max_p <= self.tau_unk  ).float()

        # FixMatch-style consistency on KNOWN group
        loss_u_per = F.cross_entropy(logits_s, pseudo_y, reduction="none")
        loss_u = (loss_u_per * mask_known).mean()

        # supervised contrastive: anchors = labeled feats, positives = own-class proto,
        # negatives = (a) other class protos + (b) OOD-pool weak features
        zL = F.normalize(feats_lab, dim=-1)
        zP = F.normalize(self.proto, dim=-1)                 # (C, D)
        zU_unk = F.normalize(feats_w, dim=-1)               # (Nu, D)
        # build negatives matrix of shape (B, C-1+#unk)
        sim_to_proto = (zL @ zP.T) / self.temp               # (B, C)
        sim_to_unk   = (zL @ zU_unk.T) / self.temp           # (B, Nu)
        # mask of which Nu cols are OOD (broadcast to (B, Nu))
        unk_cols = mask_unk.unsqueeze(0).expand(B, -1)
        # for numerical stability we set non-OOD cols to -inf so they drop out
        sim_to_unk = sim_to_unk.masked_fill(unk_cols < 0.5, float("-inf"))
        all_logits = torch.cat([sim_to_proto, sim_to_unk], dim=-1)  # (B, C + Nu)
        # target index = labeled class index (positive is own-class proto)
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
