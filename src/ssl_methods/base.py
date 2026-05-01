"""Abstract SSL method interface.

All methods take the PanDerm model at construction. On each training step,
`step(labeled, unlabeled, iter)` returns a scalar loss tensor and a dict of
diagnostics to log. `eval_logits(batch)` is used at val/test time.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class SSLBatch:
    lab_x: torch.Tensor  # (B, 3, H, W)
    lab_y: torch.Tensor  # (B,)
    un_w:  torch.Tensor | None = None  # (B*mu, 3, H, W) — weak-augmented unlabeled
    un_s:  torch.Tensor | None = None  # (B*mu, 3, H, W) — strong-augmented


class SSLMethod(ABC, nn.Module):
    """Each subclass implements `step` and `eval_logits`."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    @abstractmethod
    def step(self, batch: SSLBatch, iter_idx: int) -> tuple[torch.Tensor, dict]:
        """Return (loss, log_dict). Must NOT call .backward()."""

    def eval_logits(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(x)

    # optional hooks
    def on_iter_end(self, iter_idx: int): pass
    def on_epoch_end(self, epoch: int): pass
