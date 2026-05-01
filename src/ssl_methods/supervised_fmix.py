"""Supervised + FMix [Harris et al., 2020].

Sample a binary mask via thresholding low-frequency noise (a 2D Fourier
sample), then mix two images by the mask. Provides irregular,
high-curvature mixing regions distinct from CutMix's rectangles or
MixUp's pixel blend.

Implementation note: minimal stand-alone reproduction of FMix's mask
sampler; sufficient for our supervised baseline. Not a wrapper around
the official package.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .base import SSLBatch, SSLMethod


def _fftfreq2d(H, W, device):
    fy = torch.fft.fftfreq(H, d=1.0).to(device)[:, None]
    fx = torch.fft.fftfreq(W, d=1.0).to(device)[None, :]
    return torch.sqrt(fx ** 2 + fy ** 2)


def _fmix_mask(shape, lam, decay_power=3.0, device="cpu"):
    """Generate a 2D FMix binary mask covering area lam."""
    H, W = shape
    freqs = _fftfreq2d(H, W, device)
    freqs[0, 0] = 1e-6
    spectrum = freqs ** (-decay_power)
    real = torch.randn(H, W, device=device) * spectrum
    imag = torch.randn(H, W, device=device) * spectrum
    field_freq = torch.complex(real, imag)
    field = torch.fft.ifft2(field_freq).real
    flat = field.flatten()
    n_pixels = H * W
    n_keep = int(round(lam * n_pixels))
    if n_keep <= 0:
        return torch.zeros(H, W, device=device)
    if n_keep >= n_pixels:
        return torch.ones(H, W, device=device)
    threshold = flat.kthvalue(n_pixels - n_keep).values
    mask = (field >= threshold).float()
    return mask


class SupervisedFmix(SSLMethod):
    def __init__(self, model: nn.Module, *, alpha: float = 1.0,
                 decay_power: float = 3.0):
        super().__init__(model)
        self.alpha = alpha
        self.decay_power = decay_power

    def step(self, batch: SSLBatch, iter_idx: int):
        self.model.train()
        x, y = batch.lab_x, batch.lab_y
        B = x.size(0)
        idx = torch.randperm(B, device=x.device)
        x2, y2 = x[idx], y[idx]

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().item()
        mask = _fmix_mask(x.shape[-2:], lam, self.decay_power, device=x.device)
        # broadcast over channel + batch
        m = mask[None, None]  # (1, 1, H, W)
        x_mix = m * x + (1.0 - m) * x2
        lam_actual = float(mask.mean())

        logits = self.model(x_mix)
        loss = lam_actual * F.cross_entropy(logits, y) \
             + (1.0 - lam_actual) * F.cross_entropy(logits, y2)
        with torch.no_grad():
            acc = (logits.argmax(1) == y).float().mean().item()
        return loss, {"loss_sup": loss.item(), "acc_sup": acc, "lam": lam_actual}
