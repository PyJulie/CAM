"""Datasets + transforms for SSL training on UniSSL splits.

Reads a split JSON (data/splits/<name>.json). Exposes:

- LabeledDataset    — (img, label) · deterministic val/test transform
- TrainLabeled      — (img, label) · weak aug
- UnlabeledDataset  — (weak, strong) · two augs per item

Labels are integers in [0..3] mapping to KNOWN_CLS order.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

KNOWN_CLS = ["NV", "MEL", "BCC", "BKL"]    # default (skin); split JSON overrides
LABEL2ID  = {c: i for i, c in enumerate(KNOWN_CLS)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def weak_transform(size: int = 224):
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def strong_transform(size: int = 224):
    # FixMatch-style strong aug: RandAugment + random crop + flip + normalize + cutout.
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.RandomCrop(size, padding=8, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.25), value="random"),
    ])


def eval_transform(size: int = 224):
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _open_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


class LabeledDataset(Dataset):
    """Labeled / val / test set. Returns (image_tensor, label_int, rel_path).

    `label2id` may be passed explicitly per-split (e.g. for the eye benchmark
    where classes are ["0","1","2","3","4"]). Defaults to the skin mapping."""

    def __init__(self, records, data_root: Path, transform, label2id: dict | None = None):
        self.records   = records
        self.data_root = Path(data_root)
        self.transform = transform
        self.label2id  = label2id if label2id is not None else LABEL2ID

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = _open_rgb(str(self.data_root / r["rel_path"]))
        y   = self.label2id[r["label"]]
        return self.transform(img), y, r["rel_path"]


class UnlabeledDataset(Dataset):
    """Unlabeled pool (ISIC + optional external). Returns (weak, strong, rel_path)."""

    def __init__(self, records, data_root: Path,
                 t_weak=None, t_strong=None, size: int = 224):
        self.records   = records
        self.data_root = Path(data_root)
        self.t_weak    = t_weak   or weak_transform(size)
        self.t_strong  = t_strong or strong_transform(size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = _open_rgb(str(self.data_root / r["rel_path"]))
        return self.t_weak(img), self.t_strong(img), r["rel_path"]


def load_split(split_json: Path):
    """Return dict with: labeled/val/test/unlabeled records + setting meta.

    Supports both skin (`unlabeled_isic`) and eye (`unlabeled_id`) JSONs."""
    with open(split_json) as f:
        s = json.load(f)
    if "unlabeled_isic" in s:                  # skin schema
        unlab = list(s["unlabeled_isic"]) + list(s.get("unlabeled_external", []))
        test_records = s["test_known"]
    else:                                      # eye schema
        unlab = list(s.get("unlabeled_id", [])) + list(s.get("unlabeled_external", []))
        test_records = s["test"]
    classes = s.get("known_classes", KNOWN_CLS)
    return {
        "setting":  s["setting"],
        "labeled":  s["labeled"],
        "val":      s["val"],
        "test":     test_records,
        "unlabeled": unlab,
        "classes":  classes,
        "label2id": {c: i for i, c in enumerate(classes)},
        "n_known": len(classes),
    }


def build_loaders(split_json: Path, data_root: Path,
                  bs_labeled: int = 32, mu: int = 4,
                  num_workers: int = 8, size: int = 224):
    """Return (loader_labeled, loader_unlabeled, loader_val, loader_test).

    mu = ratio of unlabeled to labeled batch size (FixMatch default 7, reduce
    to 4 here given PanDerm ViT-B memory footprint)."""
    from torch.utils.data import DataLoader

    s = load_split(split_json)

    l2i = s["label2id"]
    ds_lab = LabeledDataset(s["labeled"], data_root, weak_transform(size), l2i)
    ds_val = LabeledDataset(s["val"],     data_root, eval_transform(size), l2i)
    ds_tst = LabeledDataset(s["test"],    data_root, eval_transform(size), l2i)
    ds_un  = UnlabeledDataset(s["unlabeled"], data_root,
                              weak_transform(size), strong_transform(size))

    kw = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    return (
        DataLoader(ds_lab, batch_size=bs_labeled,       shuffle=True,  drop_last=True,  **kw),
        DataLoader(ds_un,  batch_size=bs_labeled * mu,  shuffle=True,  drop_last=True,  **kw),
        DataLoader(ds_val, batch_size=bs_labeled * 2,   shuffle=False, drop_last=False, **kw),
        DataLoader(ds_tst, batch_size=bs_labeled * 2,   shuffle=False, drop_last=False, **kw),
    ), s
