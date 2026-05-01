"""RetFound (DINOv2-MEH variant) backbone wrapper.

Loads weights from `RETFound_dinov2_meh.pth` ("teacher" key, DINOv2 EMA), uses
timm ViT-L/14 as the base, interpolates position embeddings down to 224x224,
and exposes the same interface our SSL methods use on PanDerm:

    - model(x)                          -> logits
    - model.head                        -> nn.Linear (replaceable in IOMatch)
    - model.head.in_features            -> int (1024)
    - model.head.out_features           -> int (num_classes)
    - model.forward_features(x, is_train=False) -> (B, D) pooled feature

Internally the wrapper holds the timm ViT in `.vit`. We intentionally pull the
classifier head out so SSL methods can swap it (e.g. IOMatch K+1, expand_head).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _interpolate_pos_embed(pos_embed: torch.Tensor, num_extra: int, new_grid: int) -> torch.Tensor:
    N = pos_embed.shape[1] - num_extra
    old_grid = int(math.sqrt(N))
    if old_grid == new_grid:
        return pos_embed
    extra = pos_embed[:, :num_extra]
    grid = pos_embed[:, num_extra:]
    D = grid.shape[-1]
    grid = grid.reshape(1, old_grid, old_grid, D).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, D)
    return torch.cat([extra, grid], dim=1)


class RetFoundViT(nn.Module):
    def __init__(self, vit: nn.Module, embed_dim: int, num_classes: int):
        super().__init__()
        self.vit = vit                                 # timm ViT-L/14 with num_classes=0
        self.head = nn.Linear(embed_dim, num_classes)
        self.embed_dim = embed_dim

    def forward_features(self, x: torch.Tensor, is_train: bool = False) -> torch.Tensor:
        feat = self.vit.forward_features(x)            # timm: (B, N, D) typically
        if feat.ndim == 3:
            return feat[:, 0]                          # CLS token (DINOv2 default)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def load_retfound_dinov2(ckpt_path: Path, num_classes: int = 5,
                         img_size: int = 224,
                         drop_path_rate: float = 0.2) -> RetFoundViT:
    import timm
    vit = timm.create_model(
        "vit_large_patch14_dinov2",
        img_size=img_size,
        patch_size=14,
        num_classes=0,                                # we add our own head
        drop_path_rate=drop_path_rate,
        pretrained=False,
    )

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["teacher"] if isinstance(ck, dict) and "teacher" in ck else ck
    bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    new_grid = img_size // 14
    if "pos_embed" in bb:
        bb["pos_embed"] = _interpolate_pos_embed(bb["pos_embed"], num_extra=1, new_grid=new_grid)
    bb.pop("mask_token", None)

    missing, unexpected = vit.load_state_dict(bb, strict=False)
    other_missing = [k for k in missing if not k.startswith("head.")]
    print(f"[RetFound] loaded | other_missing={len(other_missing)} unexpected={len(unexpected)}")
    if other_missing:
        print(f"[RetFound]  warn missing: {other_missing[:5]}")

    return RetFoundViT(vit, embed_dim=1024, num_classes=num_classes)
