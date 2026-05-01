"""CheXpert multi-label SSL dataloader (universal SSL setting).

Design (Split A, decided after data inspection):
  - 14 labels in CheXpert; only 9 are evaluable (valid pos >= 30).
  - The other 5 (Pneumothorax, Pneumonia, Lung Lesion, Pleural Other, Fracture)
    are masked out everywhere — neither known nor unknown.
  - Among the 9 evaluable labels:
      KNOWN   (6): No Finding, Cardiomediastinum, Lung Opacity,
                   Support Devices, Edema, Consolidation
      UNKNOWN (3): Cardiomegaly, Atelectasis, Pleural Effusion
    Unknown labels are masked in *labeled* supervision — model never sees
    direct labels for them. Unlabeled images are unlabeled (no label info
    used). Test-time evaluation uses ALL 9 labels' true labels in valid.csv.

Patient-level split:
  - labeled_n patients sampled (default 2000) for the "labeled" set.
  - all remaining train patients form the "unlabeled" pool.
  - valid.csv (200 patients, 234 images, fully expert-annotated) = test.

Uncertain (-1.0) handling:
  - U-Ignore (default): -1.0 → mask out (no loss on that cell).
  - U-Zeros / U-Ones / U-Soft can be selected via `uncertain_strategy`.
  - In ALL cases, *blank* cells are also treated as masked (no loss).

Returned label tensor is shape (14,) but only positions in label_idx are
populated; all others are 0 with mask=0. For labeled supervision we mask
unknown-label positions to 0 too.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# ----------------------------------------------------------------- label config
ALL_LABELS = [
    "No Finding",                    # 0
    "Enlarged Cardiomediastinum",    # 1
    "Cardiomegaly",                  # 2
    "Lung Opacity",                  # 3
    "Lung Lesion",                   # 4   (drop: valid pos=1)
    "Edema",                         # 5
    "Consolidation",                 # 6
    "Pneumonia",                     # 7   (drop: valid pos=8)
    "Atelectasis",                   # 8
    "Pneumothorax",                  # 9   (drop: valid pos=8)
    "Pleural Effusion",              # 10
    "Pleural Other",                 # 11  (drop: valid pos=1)
    "Fracture",                      # 12  (drop: valid pos=0)
    "Support Devices",               # 13
]

# Indices into ALL_LABELS. Designed Split A (decided in conversation):
KNOWN_IDX   = (0, 1, 3, 13, 5, 6)        # 6 known
UNKNOWN_IDX = (2, 8, 10)                  # 3 unknown
DROP_IDX    = (4, 7, 9, 11, 12)           # 5 dropped (low valid pos)
EVAL_IDX    = tuple(sorted(KNOWN_IDX + UNKNOWN_IDX))   # 9 evaluable labels

NUM_LABELS = len(ALL_LABELS)              # 14 (model always outputs 14)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


# -------------------------------------------------------------------- transforms
def weak_transform(size: int = 224):
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def strong_transform(size: int = 224):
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


# ----------------------------------------------------------------- label parsing
def _parse_label_row(row: pd.Series, *, uncertain: str = "ignore",
                     mask_idx: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Return (y, mask) both shape (14,), float32 / float32.

    uncertain ∈ {"ignore", "zeros", "ones", "soft"}:
      - "ignore": -1 → mask=0 (no loss on this cell)
      - "zeros":  -1 → 0
      - "ones":   -1 → 1
      - "soft":   -1 → 0.5, mask=1 (soft target; CE/BCE handles 0.5 fine)

    Blank (NaN) cells are ALWAYS masked (mask=0).
    `mask_idx` additionally forces mask=0 on those indices (used to mask
    unknown labels in the labeled supervision).
    """
    y    = np.zeros(NUM_LABELS, dtype=np.float32)
    mask = np.zeros(NUM_LABELS, dtype=np.float32)
    for j, name in enumerate(ALL_LABELS):
        v = row[name]
        if pd.isna(v):
            continue          # blank → mask stays 0
        v = float(v)
        if v == 1.0:
            y[j] = 1.0; mask[j] = 1.0
        elif v == 0.0:
            y[j] = 0.0; mask[j] = 1.0
        elif v == -1.0:
            if uncertain == "ignore":
                continue
            elif uncertain == "zeros":
                y[j] = 0.0; mask[j] = 1.0
            elif uncertain == "ones":
                y[j] = 1.0; mask[j] = 1.0
            elif uncertain == "soft":
                y[j] = 0.5; mask[j] = 1.0
            else:
                raise ValueError(uncertain)
    for idx in mask_idx:
        mask[idx] = 0.0
        y[idx]    = 0.0
    return y, mask


def _patient_id(rel_path: str) -> str:
    """CheXpert path: '.../patientXXXXX/study.../viewN_{frontal,lateral}.jpg'"""
    parts = rel_path.split("/")
    for p in parts:
        if p.startswith("patient"):
            return p
    return rel_path


# ----------------------------------------------------------------- datasets
class CheXpertLabeled(Dataset):
    """Labeled set. Returns (img, y, mask, name).

    mask has 0 on (a) blank cells, (b) -1 cells if uncertain='ignore',
    (c) DROP_IDX positions, and (d) UNKNOWN_IDX positions if hide_unknown=True.
    """
    def __init__(self, df: pd.DataFrame, root: Path, *, transform,
                 uncertain: str = "ignore",
                 hide_unknown: bool = True):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.uncertain = uncertain
        # In labeled set: mask out DROP labels + (optionally) UNKNOWN labels.
        mask_idx = tuple(DROP_IDX) + (tuple(UNKNOWN_IDX) if hide_unknown else ())
        self.mask_idx = mask_idx

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        rel = row["Path"]
        # Path in csv starts with "CheXpert-v1.0-small/..." — root should be parent of that.
        img_path = self.root / rel
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        y, m = _parse_label_row(row, uncertain=self.uncertain, mask_idx=self.mask_idx)
        return img, torch.from_numpy(y), torch.from_numpy(m), rel


class CheXpertUnlabeled(Dataset):
    """Unlabeled set. Returns (weak, strong, name)."""
    def __init__(self, df: pd.DataFrame, root: Path, *,
                 weak_t, strong_t):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.weak_t = weak_t
        self.strong_t = strong_t

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        rel = row["Path"]
        img_path = self.root / rel
        img = Image.open(img_path).convert("RGB")
        return self.weak_t(img), self.strong_t(img), rel


class CheXpertEval(Dataset):
    """Eval (valid). Returns (img, y, mask, name).

    For evaluation, mask = 1 only on EVAL_IDX (9 evaluable labels), 0 elsewhere.
    Uncertain values cannot occur in valid.csv (0 -1's confirmed in data).
    """
    def __init__(self, df: pd.DataFrame, root: Path, *, transform):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        rel = row["Path"]
        img_path = self.root / rel
        img = self.transform(Image.open(img_path).convert("RGB"))
        y    = np.zeros(NUM_LABELS, dtype=np.float32)
        mask = np.zeros(NUM_LABELS, dtype=np.float32)
        for j, name in enumerate(ALL_LABELS):
            v = row[name]
            if pd.isna(v): continue
            y[j] = float(v)
        for j in EVAL_IDX:
            mask[j] = 1.0
        return img, torch.from_numpy(y), torch.from_numpy(mask), rel


# ----------------------------------------------------------------- builder
def build_chexpert_loaders(root: Path, *,
                           labeled_n: int = 2000,
                           seed: int = 42,
                           uncertain: str = "ignore",
                           bs_labeled: int = 32, mu: int = 4,
                           num_workers: int = 8,
                           size: int = 224,
                           frontal_only: bool = True):
    """Patient-level split: pick `labeled_n` train patients as labeled,
    rest are unlabeled. Valid.csv = test set (no separate val for POC; we
    evaluate on valid throughout training and at the end).

    Default frontal_only=True drops Lateral views (cleaner, ~191k frontal).
    """
    root = Path(root)
    train_csv = root / "train.csv"
    valid_csv = root / "valid.csv"
    df_tr = pd.read_csv(train_csv)
    df_va = pd.read_csv(valid_csv)

    # data_root: root is .../radiology, the csv Path strings start with
    # 'CheXpert-v1.0-small/...'. We need root to be the directory whose
    # join-with(rel_path) gives a valid file.
    # Default points to a local datasets/ folder; override with --data_root or CHEXPERT_ROOT env.
    # The csv 'Path' starts with 'CheXpert-v1.0-small/...', so the join base
    # must be 'radiology'. Detect:
    sample_path = df_tr["Path"].iloc[0]
    if (root / sample_path).exists():
        data_root = root
    elif (root.parent / sample_path).exists():
        data_root = root.parent
    else:
        raise FileNotFoundError(f"Cannot resolve data root for {sample_path}; tried {root} and {root.parent}")

    if frontal_only:
        df_tr = df_tr[df_tr["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
        df_va = df_va[df_va["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)

    df_tr["pat"] = df_tr["Path"].map(_patient_id)
    df_va["pat"] = df_va["Path"].map(_patient_id)
    pats = sorted(df_tr["pat"].unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(pats)
    lab_pats = set(pats[:labeled_n])
    df_lab = df_tr[df_tr["pat"].isin(lab_pats)].reset_index(drop=True)
    df_un  = df_tr[~df_tr["pat"].isin(lab_pats)].reset_index(drop=True)

    n_known_pos = int(df_lab[[ALL_LABELS[i] for i in KNOWN_IDX]].fillna(0).eq(1).any(axis=1).sum())
    print(f"[CheXpert] root={data_root}")
    print(f"[CheXpert] labeled patients={len(lab_pats)}  labeled images={len(df_lab)}  "
          f"unlab images={len(df_un)}  test images={len(df_va)}")
    print(f"[CheXpert] known={[ALL_LABELS[i] for i in KNOWN_IDX]}")
    print(f"[CheXpert] unknown={[ALL_LABELS[i] for i in UNKNOWN_IDX]}")
    print(f"[CheXpert] dropped(masked everywhere)={[ALL_LABELS[i] for i in DROP_IDX]}")
    print(f"[CheXpert] uncertain={uncertain}  frontal_only={frontal_only}")

    weak_t   = weak_transform(size)
    strong_t = strong_transform(size)
    eval_t   = eval_transform(size)

    ds_lab = CheXpertLabeled(df_lab, data_root, transform=weak_t,
                             uncertain=uncertain, hide_unknown=True)
    ds_un  = CheXpertUnlabeled(df_un, data_root, weak_t=weak_t, strong_t=strong_t)
    ds_tst = CheXpertEval(df_va, data_root, transform=eval_t)

    kw = dict(num_workers=num_workers, pin_memory=True,
              persistent_workers=num_workers > 0)
    return (
        DataLoader(ds_lab, batch_size=bs_labeled, shuffle=True, drop_last=True, **kw),
        DataLoader(ds_un,  batch_size=bs_labeled * mu, shuffle=True, drop_last=True, **kw),
        DataLoader(ds_tst, batch_size=bs_labeled * 2, shuffle=False, drop_last=False, **kw),
    )
