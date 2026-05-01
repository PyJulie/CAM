"""Build per-setting split JSONs for the UniSSL benchmark.

Cross design:
  anchor  = (n_labeled=200, r_class=0.25, external=DermNet)
  scans   = external pool / n_labeled / r_class
  -> 9 unique settings

Output: data/splits/<setting_name>.json
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "datasets"
OUT_DIR = ROOT / "data" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
KNOWN_CLS = ["NV", "MEL", "BCC", "BKL"]
UNKNOWN_CLS = ["AK", "SCC", "VASC", "DF"]
ALL_ISIC_CLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]

LABELED_PER_CLS = 500  # superset; 100/200 are prefixes
VAL_PER_CLS = 100
U_ISIC = 4000


def load_isic_train():
    df = pd.read_csv(DATA_ROOT / "isic2019" / "ISIC_2019_Training_GroundTruth.csv")
    labels = df[ALL_ISIC_CLS].values.argmax(axis=1)
    df["label"] = [ALL_ISIC_CLS[i] for i in labels]
    df["rel_path"] = "isic2019/ISIC_2019_Training_Input/" + df["image"] + ".jpg"
    return df[["image", "label", "rel_path"]]


def load_isic_test():
    df = pd.read_csv(DATA_ROOT / "isic2019" / "ISIC_2019_Test_GroundTruth.csv")
    labels = df[ALL_ISIC_CLS].values.argmax(axis=1)
    df["label"] = [ALL_ISIC_CLS[i] for i in labels]
    df["rel_path"] = "isic2019/ISIC_2019_Test_Input/" + df["image"] + ".jpg"
    return df[["image", "label", "rel_path"]]


def build_isic_pools(train: pd.DataFrame, rng: random.Random):
    """Per-class fixed shuffles, carve labeled(500)/val(100)/unlabeled-known-remaining."""
    pools = {}
    for c in KNOWN_CLS:
        ids = train.index[train.label == c].tolist()
        rng.shuffle(ids)
        pools[c] = {
            "labeled_500": ids[:LABELED_PER_CLS],
            "val": ids[LABELED_PER_CLS:LABELED_PER_CLS + VAL_PER_CLS],
            "unlab_known": ids[LABELED_PER_CLS + VAL_PER_CLS:],
        }
    for c in UNKNOWN_CLS:
        ids = train.index[train.label == c].tolist()
        rng.shuffle(ids)
        pools[c] = {"unlab_unknown": ids}
    return pools


def sample_isic_unlabeled(pools, r_class: float, rng: random.Random):
    """Return list of train-df indices for ISIC unlabeled pool at given r_class."""
    n_unk_target = round(U_ISIC * r_class)
    unk_available = {c: len(pools[c]["unlab_unknown"]) for c in UNKNOWN_CLS}
    total_unk = sum(unk_available.values())
    n_unk = min(n_unk_target, total_unk)
    n_known = U_ISIC - n_unk
    per_known = n_known // len(KNOWN_CLS)

    selected = []
    for c in KNOWN_CLS:
        selected.extend(pools[c]["unlab_known"][:per_known])

    if n_unk > 0:
        # proportional sampling without replacement, preserving order
        shares = {c: round(n_unk * unk_available[c] / total_unk) for c in UNKNOWN_CLS}
        # fix rounding drift
        diff = n_unk - sum(shares.values())
        for c in sorted(UNKNOWN_CLS, key=lambda x: -unk_available[x]):
            if diff == 0:
                break
            if diff > 0 and shares[c] < unk_available[c]:
                shares[c] += 1; diff -= 1
            elif diff < 0 and shares[c] > 0:
                shares[c] -= 1; diff += 1
        for c in UNKNOWN_CLS:
            selected.extend(pools[c]["unlab_unknown"][:shares[c]])
    return selected


# --------- external pools ---------

DERM7PT_MAP = {
    "clark nevus": "NV", "blue nevus": "NV", "combined nevus": "NV",
    "congenital nevus": "NV", "dermal nevus": "NV", "recurrent nevus": "NV",
    "reed or spitz nevus": "NV",
    "melanoma": "MEL", "melanoma (in situ)": "MEL",
    "melanoma (less than 0.76 mm)": "MEL", "melanoma (0.76 to 1.5 mm)": "MEL",
    "melanoma (more than 1.5 mm)": "MEL", "melanoma metastasis": "MEL",
    "basal cell carcinoma": "BCC",
    "seborrheic keratosis": "BKL", "lentigo": "BKL",
    "vascular lesion": "VASC",
    "dermatofibroma": "DF",
    "melanosis": "outlier", "miscellaneous": "outlier",
}

PAD_MAP = {"NEV": "NV", "MEL": "MEL", "BCC": "BCC",
           "SEK": "BKL", "ACK": "AK", "SCC": "SCC"}


def load_derm7pt():
    meta = pd.read_csv(DATA_ROOT / "derm7pt" / "release_v0" / "meta" / "meta.csv")
    meta = meta[meta["derm"].notna() & (meta["derm"] != "")].copy()
    meta["rel_path"] = "derm7pt/release_v0/images/" + meta["derm"].astype(str)
    meta["mapped"] = meta["diagnosis"].map(DERM7PT_MAP).fillna("outlier")
    meta["image"] = meta["derm"].astype(str)
    return meta[["image", "rel_path", "diagnosis", "mapped"]].reset_index(drop=True)


def load_pad():
    meta = pd.read_csv(DATA_ROOT / "pad_ufes_20" / "metadata.csv")
    # build img_id -> path index
    idx = {}
    for part in ["imgs_part_1", "imgs_part_2", "imgs_part_3"]:
        inner = DATA_ROOT / "pad_ufes_20" / part / part
        if inner.exists():
            for f in os.listdir(inner):
                idx[f] = f"pad_ufes_20/{part}/{part}/{f}"
    meta = meta[meta["img_id"].isin(idx)].copy()
    meta["rel_path"] = meta["img_id"].map(idx)
    meta["mapped"] = meta["diagnostic"].map(PAD_MAP).fillna("outlier")
    meta["image"] = meta["img_id"]
    meta = meta.rename(columns={"diagnostic": "diagnosis"})
    return meta[["image", "rel_path", "diagnosis", "mapped"]].reset_index(drop=True)


def load_dermnet():
    root = DATA_ROOT / "dermnet"
    rows = []
    for cls_dir in sorted(root.iterdir()):
        if cls_dir.is_dir():
            for f in os.listdir(cls_dir):
                rows.append({
                    "image": f,
                    "rel_path": f"dermnet/{cls_dir.name}/{f}",
                    "diagnosis": cls_dir.name,
                    "mapped": "outlier",  # conservative
                })
    return pd.DataFrame(rows)


def df_to_records(df, label_col=None):
    recs = []
    for _, r in df.iterrows():
        rec = {"image": r["image"], "rel_path": r["rel_path"]}
        if label_col and label_col in r:
            rec["label"] = r[label_col]
        recs.append(rec)
    return recs


# --------- main build ---------

def build():
    rng = random.Random(SEED)
    train = load_isic_train()
    test = load_isic_test()
    pools = build_isic_pools(train, rng)

    # ---- shared fixed splits (labeled_{100,200,500}, val, test) ----
    labeled_idx = {n: [] for n in (100, 200, 500)}
    val_idx = []
    for c in KNOWN_CLS:
        p = pools[c]
        for n in (100, 200, 500):
            labeled_idx[n].extend(p["labeled_500"][:n])
        val_idx.extend(p["val"])

    test_known = test[test.label.isin(KNOWN_CLS)].copy()
    test_probe = test[~test.label.isin(KNOWN_CLS)].copy()

    # ---- external pools (all full) ----
    ext = {
        "derm7pt": load_derm7pt(),
        "pad_ufes_20": load_pad(),
        "dermnet": load_dermnet(),
    }

    # ---- 9 cross settings ----
    settings = []
    # main sweep
    for ex in ["none", "derm7pt", "pad_ufes_20", "dermnet"]:
        settings.append(("main", 200, 0.25, ex))
    # labeled ablation (ext=dermnet, r=0.25)
    for n in (100, 500):
        settings.append(("ablA", n, 0.25, "dermnet"))
    # r_class ablation (n=200, ext=dermnet)
    for r in (0.00, 0.10, 0.498):
        settings.append(("ablB", 200, r, "dermnet"))

    manifest = []
    for group, n_lab, r_cls, ex in settings:
        name = f"n{n_lab}_r{r_cls:.3f}_{ex}"
        # deterministic rng per setting (seeded) for unlabeled sampling
        # pools are already shuffled once with master seed → sampling is deterministic
        unlab_ids = sample_isic_unlabeled(pools, r_cls, rng)
        unlab_df = train.loc[unlab_ids]

        out = {
            "setting": {"group": group, "n_labeled_per_cls": n_lab,
                        "r_class": r_cls, "external": ex},
            "known_classes": KNOWN_CLS,
            "unknown_classes": UNKNOWN_CLS,
            "labeled": df_to_records(train.loc[labeled_idx[n_lab]], "label"),
            "val": df_to_records(train.loc[val_idx], "label"),
            "test_known": df_to_records(test_known, "label"),
            "test_unknown_probe": df_to_records(test_probe, "label"),
            "unlabeled_isic": [
                {**rec, "is_unknown": rec["label"] in UNKNOWN_CLS}
                for rec in df_to_records(unlab_df, "label")
            ],
            "unlabeled_external": (
                [] if ex == "none" else
                [{"image": r["image"], "rel_path": r["rel_path"],
                  "diagnosis": r["diagnosis"], "mapped_to": r["mapped"]}
                 for _, r in ext[ex].iterrows()]
            ),
        }
        path = OUT_DIR / f"{name}.json"
        with open(path, "w") as f:
            json.dump(out, f)

        # audit
        lab_counter = Counter(rec["label"] for rec in out["labeled"])
        unlab_counter = Counter(rec["label"] for rec in out["unlabeled_isic"])
        manifest.append({
            "name": name,
            "group": group,
            "n_labeled_per_cls": n_lab,
            "r_class": r_cls,
            "external": ex,
            "labeled_total": len(out["labeled"]),
            "labeled_per_cls": dict(lab_counter),
            "val_total": len(out["val"]),
            "test_known_total": len(out["test_known"]),
            "test_probe_total": len(out["test_unknown_probe"]),
            "unlab_isic_total": len(out["unlabeled_isic"]),
            "unlab_isic_per_cls": dict(unlab_counter),
            "unlab_external_total": len(out["unlabeled_external"]),
        })
        print(f"[write] {path.name}")

    with open(OUT_DIR / "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[done] {len(manifest)} settings -> {OUT_DIR}")


if __name__ == "__main__":
    build()
