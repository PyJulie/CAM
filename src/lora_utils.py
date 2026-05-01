"""Tiny LoRA injector targeting nn.Linear modules inside PanDerm's ViT.

We target `attn.proj`, `mlp.fc1`, `mlp.fc2` per block (the three nn.Linear
layers whose forward goes through self.proj(x) / self.fc1(x) / self.fc2(x),
so a Module replacement works. The fused `attn.qkv` is skipped because its
forward uses F.linear(x, self.qkv.weight, ...) directly — hooks/swaps on the
Module don't fire. LoRA on proj+fc1+fc2 is the PEFT default target set and
is sufficient for a full-FT vs LoRA baseline comparison.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """nn.Linear + low-rank delta (B @ A). Base is frozen; only A, B learn."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return out + self.scaling * delta


TARGETS = ("attn.proj", "mlp.fc1", "mlp.fc2")


def inject_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0,
                dropout: float = 0.0, verbose: bool = True) -> int:
    """Freeze all params, then replace target nn.Linear modules with LoRALinear.

    Keeps the classifier head (`head`) and fc_norm trainable too, so the model
    can actually adapt to 4-class ISIC output. Returns #LoRA-injected sites.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    n = 0
    for name, module in list(model.named_modules()):
        for tgt in TARGETS:
            if name.endswith(tgt) and isinstance(module, nn.Linear):
                parent_name, _, attr = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, attr, wrapped)
                n += 1
                break

    # keep head + final norm trainable
    for mod_name in ("head", "fc_norm"):
        if hasattr(model, mod_name):
            for p in getattr(model, mod_name).parameters():
                p.requires_grad_(True)

    if verbose:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"[LoRA] injected {n} sites; trainable {trainable:,} / total {total:,} "
              f"({100*trainable/total:.2f}%)")
    return n
