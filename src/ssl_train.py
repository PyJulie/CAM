"""Training loop for SSL methods.

Design:
- step budget, not epoch budget (standard in SSL literature)
- mixed precision (fp16) via torch.cuda.amp
- AdamW + cosine schedule + linear warmup
- validate every `val_every` steps; early-stop via best val BAcc
- Final test on best checkpoint, no TTA (consistent with our prior 5090 runs)

Returns path to best checkpoint + final test metrics dict.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, accuracy_score
from torch.cuda.amp import GradScaler, autocast

from ssl_data import KNOWN_CLS
from ssl_methods.base import SSLBatch, SSLMethod


def _cycle(loader):
    while True:
        for b in loader:
            yield b


def _cosine_with_warmup(step, total, warmup, base_lr, min_lr=1e-6):
    if step < warmup:
        return min_lr + (base_lr - min_lr) * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


def evaluate(method: SSLMethod, loader, device) -> dict:
    all_logits, all_y = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = method.eval_logits(x)
        all_logits.append(logits.detach().float().cpu())
        all_y.append(y)
    logits = torch.cat(all_logits); y = torch.cat(all_y)
    probs  = torch.softmax(logits, dim=-1).numpy()
    pred   = logits.argmax(-1).numpy()
    y_np   = y.numpy()
    out = {
        "acc":  accuracy_score(y_np, pred),
        "bacc": balanced_accuracy_score(y_np, pred),
        "f1":   f1_score(y_np, pred, average="weighted"),
    }
    try:
        out["auc"] = roc_auc_score(y_np, probs, multi_class="ovr", average="macro",
                                   labels=list(range(probs.shape[-1])))
    except ValueError:
        out["auc"] = float("nan")
    return out


def train(method: SSLMethod,
          loaders,
          *,
          total_iters: int = 5000,
          warmup_iters: int = 500,
          base_lr: float = 5e-4,
          weight_decay: float = 0.05,
          val_every: int = 500,
          use_amp: bool = True,
          device: str = "cuda",
          out_dir: Path | str = "runs/ssl_tmp",
          method_name: str = "ssl",
          log_every: int = 50) -> dict:

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    loader_lab, loader_un, loader_val, loader_tst = loaders

    params = [p for p in method.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=base_lr, weight_decay=weight_decay,
                              betas=(0.9, 0.999))
    scaler = GradScaler(enabled=use_amp)

    lab_iter = _cycle(loader_lab)
    un_iter  = _cycle(loader_un)

    log_path  = out_dir / "train.log"
    best_ckpt = out_dir / "best.pth"
    best_bacc = -1.0
    hist: list[dict] = []
    t0 = time.time()

    for step in range(1, total_iters + 1):
        lr = _cosine_with_warmup(step, total_iters, warmup_iters, base_lr)
        for g in optim.param_groups:
            g["lr"] = lr

        lab_x, lab_y, _ = next(lab_iter)
        un_w, un_s, _   = next(un_iter)
        batch = SSLBatch(
            lab_x = lab_x.to(device, non_blocking=True),
            lab_y = lab_y.to(device, non_blocking=True),
            un_w  = un_w.to(device, non_blocking=True),
            un_s  = un_s.to(device, non_blocking=True),
        )

        optim.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            loss, log = method.step(batch, step)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        method.on_iter_end(step)

        if step % log_every == 0:
            msg = (f"[{method_name}] iter {step}/{total_iters}  lr={lr:.2e}  "
                   + "  ".join(f"{k}={v:.4f}" for k, v in log.items()))
            print(msg, flush=True)
            with open(log_path, "a") as f:
                f.write(msg + "\n")

        if step % val_every == 0 or step == total_iters:
            v = evaluate(method, loader_val, device)
            v["step"] = step
            hist.append({"phase": "val", **v})
            print(f"[{method_name}] val@{step}  " +
                  " ".join(f"{k}={v[k]:.4f}" for k in ["bacc","acc","f1","auc"]),
                  flush=True)
            if v["bacc"] > best_bacc:
                best_bacc = v["bacc"]
                torch.save({"model": method.model.state_dict(),
                            "step":  step,
                            "val":   v},
                           best_ckpt)

    # final test on best checkpoint
    if best_ckpt.exists():
        sd = torch.load(best_ckpt, map_location=device, weights_only=False)
        method.model.load_state_dict(sd["model"])
    test = evaluate(method, loader_tst, device)
    test["best_val_bacc"] = best_bacc
    test["wall_time_sec"] = time.time() - t0
    test["method"] = method_name
    with open(out_dir / "test.json", "w") as f:
        json.dump(test, f, indent=2)
    with open(out_dir / "history.json", "w") as f:
        json.dump(hist, f, indent=2)
    print(f"[{method_name}] FINAL  " +
          " ".join(f"{k}={test[k]:.4f}" for k in ["bacc","acc","f1","auc"]))
    return test
