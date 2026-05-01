"""Train one multi-label SSL method on CheXpert (universal setup).

Usage:
  python src/run_chexpert.py --method cam --out_dir runs/chex_cam_s42 --seed 42

Reports per-label AUC + mean-AUC on the 9 evaluable labels, broken into
`mean_known_auc` (6) and `mean_unknown_auc` (3) for the universal SSL story.
"""
from __future__ import annotations
import os

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chexpert_data import (build_chexpert_loaders, NUM_LABELS,
                           ALL_LABELS, KNOWN_IDX, UNKNOWN_IDX, EVAL_IDX)
from chexpert_methods import MLBatch, build_ml_method


# ---------------------------------------------------------------- model
def build_vit_b16_ml(num_labels: int = NUM_LABELS, drop_path_rate: float = 0.1) -> nn.Module:
    """ImageNet ViT-B/16 (timm) with a num_labels-d sigmoid head."""
    import timm
    m = timm.create_model("vit_base_patch16_224", pretrained=True,
                          num_classes=num_labels, drop_path_rate=drop_path_rate)
    return m


# ---------------------------------------------------------------- helpers
def _cycle(loader):
    while True:
        for b in loader: yield b


def _cosine_warmup(step, total, warm, base_lr, min_lr=1e-6):
    if step < warm: return min_lr + (base_lr - min_lr) * step / max(1, warm)
    t = (step - warm) / max(1, total - warm)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(method, loader, device) -> dict:
    method.model.eval()
    all_logits, all_y, all_m = [], [], []
    for x, y, m, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = method.eval_logits(x)
        all_logits.append(logits.detach().float().cpu())
        all_y.append(y); all_m.append(m)
    logits = torch.cat(all_logits)
    y      = torch.cat(all_y)
    m      = torch.cat(all_m)
    probs  = logits.sigmoid().numpy()
    y      = y.numpy(); m = m.numpy()

    out = {}
    aucs_known, aucs_unknown = [], []
    for j in EVAL_IDX:
        sel = m[:, j] > 0
        if sel.sum() == 0 or len(np.unique(y[sel, j])) < 2:
            out[f"auc_{ALL_LABELS[j]}"] = float("nan")
            continue
        auc = roc_auc_score(y[sel, j], probs[sel, j])
        out[f"auc_{ALL_LABELS[j]}"] = auc
        if j in KNOWN_IDX:   aucs_known.append(auc)
        if j in UNKNOWN_IDX: aucs_unknown.append(auc)

    out["mean_auc"]         = float(np.mean(aucs_known + aucs_unknown))
    out["mean_known_auc"]   = float(np.mean(aucs_known))   if aucs_known   else float("nan")
    out["mean_unknown_auc"] = float(np.mean(aucs_unknown)) if aucs_unknown else float("nan")
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method",      required=True,
                    choices=["supervised", "fixmatch", "cam",
                             "mean_teacher", "pi_model", "pseudo_label",
                             "openmatch", "ussl4mic", "realistic_ssl"])
    ap.add_argument("--out_dir",     required=True)
    ap.add_argument("--data_root",   default=os.environ.get("CHEXPERT_ROOT", "datasets/CheXpert-v1.0-small"))
    ap.add_argument("--total_iters", type=int, default=8000)
    ap.add_argument("--warmup_iters",type=int, default=400)
    ap.add_argument("--val_every",   type=int, default=500)
    ap.add_argument("--bs_labeled",  type=int, default=32)
    ap.add_argument("--mu",          type=int, default=4)
    ap.add_argument("--lr",          type=float, default=3e-4)
    ap.add_argument("--weight_decay",type=float, default=0.05)
    ap.add_argument("--lambda_u",    type=float, default=1.0)
    ap.add_argument("--tau",         type=float, default=0.95)
    ap.add_argument("--alpha",       type=float, default=0.75)
    ap.add_argument("--labeled_n",   type=int, default=2000)
    ap.add_argument("--seed",        type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--uncertain",   default="ignore",
                    choices=["ignore", "zeros", "ones", "soft"])
    ap.add_argument("--lambda_u_rampup", type=int, default=0,
                    help="(CAM only) iters to linearly ramp lambda_u from 0 to its target")
    ap.add_argument("--cam_prior_fallback", action="store_true",
                    help="(CAM only) replace 0.5 uniform fallback with per-label class prior "
                         "(positive frequency on labeled set)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(out / "args.json", "w") as f: json.dump(vars(args), f, indent=2)

    # --- data ---
    loader_lab, loader_un, loader_tst = build_chexpert_loaders(
        Path(args.data_root),
        labeled_n=args.labeled_n, seed=args.seed,
        uncertain=args.uncertain,
        bs_labeled=args.bs_labeled, mu=args.mu,
        num_workers=args.num_workers,
    )

    # --- compute per-label positive prior on labeled set (for CAM prior fallback) ---
    fallback_prior = None
    if args.method == "cam" and args.cam_prior_fallback:
        # accumulate (sum_y, sum_mask) over labeled loader
        sum_y = torch.zeros(NUM_LABELS); sum_m = torch.zeros(NUM_LABELS)
        for _, y, m, _ in loader_lab:
            sum_y += (y * m).sum(0); sum_m += m.sum(0)
        fallback_prior = (sum_y / sum_m.clamp_min(1.0)).clamp(0.01, 0.99)
        print(f"[CAM] class prior fallback = {fallback_prior.tolist()}")

    # --- model + method ---
    model = build_vit_b16_ml(num_labels=NUM_LABELS).to(device)
    cam_kw = {"alpha": args.alpha, "lambda_u": args.lambda_u,
              "lambda_u_rampup": args.lambda_u_rampup,
              "fallback_prior": fallback_prior}
    kw = {"supervised":     {},
          "fixmatch":       {"tau": args.tau, "lambda_u": args.lambda_u},
          "cam":            cam_kw,
          "mean_teacher":   {"ema_decay": 0.999, "lambda_u": args.lambda_u},
          "pi_model":       {"lambda_u": args.lambda_u},
          "pseudo_label":   {"lambda_u": args.lambda_u},
          "openmatch":      {"tau": args.tau, "lambda_u": args.lambda_u},
          "ussl4mic":       {"tau": 0.8, "lambda_u": args.lambda_u},
          "realistic_ssl":  {"tau": args.tau, "lambda_u": args.lambda_u}}[args.method]
    method = build_ml_method(args.method, model, **kw).to(device)

    # --- opt ---
    params = [p for p in method.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    lab_iter = _cycle(loader_lab); un_iter = _cycle(loader_un)
    log_path = out / "train.log"; best_ckpt = out / "best.pth"
    best_auc = -1.0; hist = []
    t0 = time.time()

    for step in range(1, args.total_iters + 1):
        lr = _cosine_warmup(step, args.total_iters, args.warmup_iters, args.lr)
        for g in optim.param_groups: g["lr"] = lr

        lab_x, lab_y, lab_m, _ = next(lab_iter)
        lab_x = lab_x.to(device, non_blocking=True)
        lab_y = lab_y.to(device, non_blocking=True)
        lab_m = lab_m.to(device, non_blocking=True)

        un_w = un_s = None
        if args.method != "supervised":
            uw, us, _ = next(un_iter)
            un_w = uw.to(device, non_blocking=True)
            un_s = us.to(device, non_blocking=True)

        batch = MLBatch(lab_x=lab_x, lab_y=lab_y, lab_mask=lab_m,
                        un_w=un_w, un_s=un_s)
        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            loss, log = method.step(batch, step)
        scaler.scale(loss).backward()
        scaler.step(optim); scaler.update()
        method.on_iter_end(step)

        if step % 50 == 0:
            msg = f"[{args.method}] iter {step}/{args.total_iters}  lr={lr:.2e}  " + \
                  "  ".join(f"{k}={v:.4f}" for k, v in log.items())
            print(msg, flush=True)
            with open(log_path, "a") as f: f.write(msg + "\n")

        if step % args.val_every == 0 or step == args.total_iters:
            v = evaluate(method, loader_tst, device)
            v["step"] = step
            hist.append({"phase": "test", **v})
            print(f"[{args.method}] test@{step}  mean={v['mean_auc']:.4f}  "
                  f"known={v['mean_known_auc']:.4f}  unknown={v['mean_unknown_auc']:.4f}",
                  flush=True)
            if v["mean_auc"] > best_auc:
                best_auc = v["mean_auc"]
                torch.save({"model": method.model.state_dict(),
                            "step": step, "metrics": v}, best_ckpt)

    # final
    if best_ckpt.exists():
        sd = torch.load(best_ckpt, map_location=device, weights_only=False)
        method.model.load_state_dict(sd["model"])
    final = evaluate(method, loader_tst, device)
    final["wall_time_sec"] = time.time() - t0
    final["best_auc_during"] = best_auc
    final["method"] = args.method
    final["seed"]   = args.seed
    final["labeled_n"] = args.labeled_n
    with open(out / "test.json", "w") as f: json.dump(final, f, indent=2)
    with open(out / "history.json", "w") as f: json.dump(hist, f, indent=2)
    print(f"[{args.method}] FINAL  mean={final['mean_auc']:.4f}  "
          f"known={final['mean_known_auc']:.4f}  unknown={final['mean_unknown_auc']:.4f}  "
          f"wall={final['wall_time_sec']:.0f}s")


if __name__ == "__main__":
    main()
