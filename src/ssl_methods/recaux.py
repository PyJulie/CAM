"""RecAux — Reconstruction Auxiliary on unlabeled (especially OOD).

Add a lightweight per-patch reconstruction head on top of PanDerm's frozen
patch grid. For every unlabeled image (regardless of in/out-of-distribution),
the model is trained to reconstruct the original RGB pixel patches from the
ViT features — a SimMIM-style auxiliary signal that benefits *all* unlabeled
samples, with OOD textures contributing extra diversity.

Note this RecAux is intentionally minimal:
  - Decoder = single linear  (D_feat -> patch_size**2 * 3)  per patch token
  - Loss    = MSE on UN-NORMALIZED RGB, mask-free (whole image reconstruction)

Combine with FixMatch-style consistency on confident unlabeled to keep a
strong direct supervision signal.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import SSLBatch, SSLMethod

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(B, 3, H, W) -> (B, num_patches, p*p*3)"""
    B, C, H, W = x.shape
    x = x.unfold(2, p, p).unfold(3, p, p)        # (B, 3, nH, nW, p, p)
    x = x.permute(0, 2, 3, 1, 4, 5).contiguous() # (B, nH, nW, 3, p, p)
    return x.view(B, -1, C * p * p)              # (B, N, p*p*3)


class RecAux(SSLMethod):
    def __init__(self, model: nn.Module, *,
                 tau_known: float = 0.95,
                 patch_size: int = 16,
                 lambda_u:   float = 1.0,
                 lambda_rec: float = 1.0,
                 label_smoothing: float = 0.0):
        super().__init__(model)
        d = model.head.in_features
        self.tau_known = tau_known
        self.patch_size = patch_size
        self.lambda_u  = lambda_u
        self.lambda_rec = lambda_rec
        self.label_smoothing = label_smoothing
        self.recon_head = nn.Linear(d, patch_size * patch_size * 3)

    def _patch_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run model.forward_features but keep ALL tokens (no CLS pool)."""
        # PanDerm's VisionTransformer.forward_features returns pooled token
        # via use_mean_pooling. We need patch tokens, so re-implement quickly:
        m = self.model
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
        # drop CLS
        if hasattr(m, "cls_token") and m.cls_token is not None:
            x = x[:, 1:]
        return x  # (B, N_patches, D)

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        B = batch.lab_x.size(0)

        # standard supervised CE + FixMatch consistency
        all_cls_x = torch.cat([batch.lab_x, batch.un_w, batch.un_s], dim=0)
        logits_all = self.model(all_cls_x)
        logits_lab = logits_all[:B]
        logits_w, logits_s = logits_all[B:].chunk(2, dim=0)

        loss_sup = F.cross_entropy(logits_lab, batch.lab_y,
                                   label_smoothing=self.label_smoothing)

        with torch.no_grad():
            probs_w = torch.softmax(logits_w, dim=-1)
            max_p, pseudo_y = probs_w.max(dim=-1)
            mask = (max_p >= self.tau_known).float()
        loss_u = (F.cross_entropy(logits_s, pseudo_y, reduction="none") * mask).mean()

        # reconstruction on UNLABELED weak view (cheap: only ~mu*B images)
        un_w = batch.un_w
        patch_tokens = self._patch_features(un_w)             # (Nu, N, D)
        rec = self.recon_head(patch_tokens)                   # (Nu, N, p*p*3)
        # ground-truth: un-normalize the input back to [0,1]
        mean = IMAGENET_MEAN.to(un_w.device)
        std  = IMAGENET_STD .to(un_w.device)
        un_w_pix = un_w * std + mean
        gt_patches = _patchify(un_w_pix, self.patch_size)     # (Nu, N, p*p*3)
        loss_rec = F.mse_loss(rec, gt_patches)

        loss = loss_sup + self.lambda_u * loss_u + self.lambda_rec * loss_rec
        with torch.no_grad():
            acc_sup = (logits_lab.argmax(1) == batch.lab_y).float().mean().item()
        return loss, {
            "loss_sup": loss_sup.item(),
            "loss_u":   loss_u.item(),
            "loss_rec": loss_rec.item(),
            "acc_sup":  acc_sup,
            "mask":     mask.mean().item(),
        }
