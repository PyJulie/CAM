"""CLI entry: train one SSL method on one split.

Usage:
  python src/run_ssl.py \
      --split n200_r0.250_dermnet \
      --method fixmatch \
      --total_iters 5000 \
      --out_dir runs/fixmatch_n200_r0.250_dermnet_s42
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

# add PanDerm classification to path so we can reuse its model factory
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "third_party" / "PanDerm" / "classification"))

from models.modeling_finetune import panderm_base_patch16_224_finetune  # noqa: E402

from ssl_data import build_loaders  # noqa: E402
from ssl_methods import build_method  # noqa: E402
from ssl_train import train  # noqa: E402
from retfound_backbone import load_retfound_dinov2  # noqa: E402


def load_panderm_base(ckpt_path: Path, num_classes: int = 4,
                      drop_path: float = 0.2) -> torch.nn.Module:
    model = panderm_base_patch16_224_finetune(
        pretrained=False, num_classes=num_classes, drop_rate=0.0,
        drop_path_rate=drop_path, attn_drop_rate=0.0, drop_block_rate=None,
        use_mean_pooling=True, init_scale=0.001,
        use_rel_pos_bias=False, init_values=0.1, lin_probe=False,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # PanDerm checkpoint is flat; only rename norm.* -> fc_norm.*
    new_ck = {}
    for k, v in ck.items():
        if k.startswith("norm."):
            new_ck["fc_norm." + k[len("norm."):]] = v
        else:
            new_ck[k] = v
    missing, unexpected = model.load_state_dict(new_ck, strict=False)
    assert all(k.startswith("head.") for k in missing), f"unexpected missing: {missing}"
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split",      required=True, help="split name (no .json)")
    ap.add_argument("--method",     required=True, help="one of {supervised, fixmatch, mean_teacher}")
    ap.add_argument("--ckpt",       default=None, help="PanDerm checkpoint (default: checkpoints/panderm_base.pth)")
    ap.add_argument("--splits_dir", default=None)
    ap.add_argument("--data_root",  default=None)
    ap.add_argument("--out_dir",    required=True)
    ap.add_argument("--total_iters",  type=int, default=5000)
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--bs_labeled",   type=int, default=32)
    ap.add_argument("--mu",           type=int, default=4, help="unlabeled/labeled ratio")
    ap.add_argument("--base_lr",      type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--val_every",    type=int, default=500)
    ap.add_argument("--seed",         type=int, default=42)
    ap.add_argument("--num_workers",  type=int, default=8)
    ap.add_argument("--gpu",          type=int, default=0)
    # method-specific
    ap.add_argument("--fixmatch_tau",      type=float, default=0.95)
    ap.add_argument("--fixmatch_lambda_u", type=float, default=1.0)
    ap.add_argument("--mt_ema_decay",      type=float, default=0.999)
    ap.add_argument("--mt_lambda_u",       type=float, default=1.0)
    # USSL4MIC — defaults set to tuned values (variant C)
    ap.add_argument("--ussl_tau",          type=float, default=0.8)
    ap.add_argument("--ussl_lambda_ent",   type=float, default=0.5)
    ap.add_argument("--ussl_ema_proto",    type=float, default=0.99)
    # Realistic — defaults set to tuned values (variant F)
    ap.add_argument("--real_sim_thr",      type=float, default=0.8)
    ap.add_argument("--real_lambda_cluster", type=float, default=0.3)
    # CAM family
    ap.add_argument("--cam_alpha",  type=float, default=0.75, help="MixUp Beta(α,α) param for cam/cam_plus")
    ap.add_argument("--cam_lambda_u", type=float, default=None, help="overrides lambda_u for cam/cam_plus (default = fixmatch_lambda_u)")
    # CAM++
    ap.add_argument("--camp_proto", action="store_true")
    ap.add_argument("--camp_dyn",   action="store_true")
    ap.add_argument("--camp_rec",   type=float, default=0.0)
    # backbone
    ap.add_argument("--backbone", choices=["panderm", "retfound"], default="panderm")
    ap.add_argument("--num_classes", type=int, default=4)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    torch.manual_seed(args.seed)

    if args.backbone == "panderm":
        default_ckpt = _ROOT / "checkpoints" / "panderm_base.pth"
        default_data = _ROOT / "datasets"
        default_splits = _ROOT / "data" / "splits"
    else:  # retfound
        default_ckpt = _ROOT / "checkpoints" / "RETFound_dinov2_meh.pth"
        default_data = _ROOT / "datasets_eye"
        default_splits = _ROOT / "data" / "splits_eye"

    ckpt = Path(args.ckpt) if args.ckpt else default_ckpt
    splits_dir = Path(args.splits_dir) if args.splits_dir else default_splits
    data_root  = Path(args.data_root)  if args.data_root  else default_data
    split_json = splits_dir / f"{args.split}.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.backbone == "panderm":
        model = load_panderm_base(ckpt, num_classes=args.num_classes).to(device)
    else:
        model = load_retfound_dinov2(ckpt, num_classes=args.num_classes).to(device)

    method_kwargs = {
        "supervised":   {},
        "supervised_mixup": {"alpha": args.cam_alpha},
        "raw_softmax_mixup": {"alpha": args.cam_alpha, "lambda_u": args.cam_lambda_u if args.cam_lambda_u is not None else args.fixmatch_lambda_u},
        "supervised_manifold_mixup": {"alpha": args.cam_alpha},
        "supervised_fmix": {"alpha": args.cam_alpha},
        "supervised_cutmix": {"alpha": args.cam_alpha},
        "pseudo_label": {"tau": 0.7, "lambda_u": args.mt_lambda_u},
        "pi_model":     {"lambda_u": args.mt_lambda_u},
        "mean_teacher": {"ema_decay": args.mt_ema_decay, "lambda_u": args.mt_lambda_u},
        "vat":          {"lambda_u": args.mt_lambda_u},
        "mixmatch":     {"lambda_u": 75.0, "rampup_iters": max(1, args.total_iters // 5)},
        "uda":          {"tau": 0.8, "lambda_u": args.mt_lambda_u, "T": 0.4},
        "fixmatch":     {"tau": args.fixmatch_tau, "lambda_u": args.fixmatch_lambda_u},
        "flexmatch":    {"tau": args.fixmatch_tau, "lambda_u": args.fixmatch_lambda_u},
        "freematch":    {"lambda_u": args.fixmatch_lambda_u, "lambda_saf": 1.0},
        "iomatch":      {"tau": args.fixmatch_tau, "lambda_u": args.fixmatch_lambda_u,
                         "lambda_open": 0.5},
        "openmatch":    {"tau": args.fixmatch_tau, "lambda_u": args.fixmatch_lambda_u,
                         "lambda_ova": 0.5, "lambda_oem": 0.1},
        "ussl4mic":     {"tau": args.ussl_tau, "lambda_u": args.fixmatch_lambda_u,
                         "lambda_ent": args.ussl_lambda_ent, "ema_proto": args.ussl_ema_proto},
        "realistic":    {"tau": args.fixmatch_tau, "lambda_u": args.fixmatch_lambda_u,
                         "sim_thr": args.real_sim_thr,
                         "lambda_cluster": args.real_lambda_cluster, "lambda_balance": 0.5},
        # proposed
        "cam":          {"alpha": args.cam_alpha,
                         "lambda_u": args.cam_lambda_u if args.cam_lambda_u is not None else args.fixmatch_lambda_u},
        "cam_plus":     {"alpha": args.cam_alpha,
                         "lambda_u": args.cam_lambda_u if args.cam_lambda_u is not None else args.fixmatch_lambda_u,
                         "proto_fallback": getattr(args, "camp_proto", False),
                         "dynamic_alpha":  getattr(args, "camp_dyn", False),
                         "rec_aux_lambda": getattr(args, "camp_rec",  0.0)},
        "oan":          {"tau_known": args.fixmatch_tau, "tau_unk": 0.5,
                         "lambda_u": args.fixmatch_lambda_u, "lambda_supcon": 0.3},
        "dpso":         {"tau_known": args.fixmatch_tau, "ukc_thr": 0.5,
                         "lambda_u": args.fixmatch_lambda_u, "lambda_ssl": 0.5},
        "ccc":          {"tau_unk": 0.5, "K_anti": 4,
                         "lambda_u": args.fixmatch_lambda_u, "lambda_supcon": 0.3},
        "recaux":       {"tau_known": args.fixmatch_tau,
                         "lambda_u": args.fixmatch_lambda_u, "lambda_rec": 1.0},
    }
    method = build_method(args.method, model, **method_kwargs[args.method]).to(device)

    loaders, split_info = build_loaders(
        split_json, data_root,
        bs_labeled=args.bs_labeled, mu=args.mu, num_workers=args.num_workers,
    )
    print(f"[run_ssl] split={args.split}  labeled={len(split_info['labeled'])}  "
          f"unlabeled={len(split_info['unlabeled'])}  val={len(split_info['val'])}  "
          f"test={len(split_info['test'])}")

    out = train(method, loaders,
                total_iters=args.total_iters,
                warmup_iters=args.warmup_iters,
                base_lr=args.base_lr,
                weight_decay=args.weight_decay,
                val_every=args.val_every,
                device=device,
                out_dir=args.out_dir,
                method_name=f"{args.method}_{args.split}_s{args.seed}")
    print(f"[run_ssl] DONE {args.out_dir}")
    return out


if __name__ == "__main__":
    main()
