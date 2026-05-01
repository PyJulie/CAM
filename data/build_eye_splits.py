"""Build per-setting split JSONs for the OPHTHALMOLOGY benchmark.

Settings (3, mirrors the skin Main external sweep):
  - eye_n100_none:     APTOS labeled+val+test only, no external pool
  - eye_n100_amdnet23: + AMDNet23 unlabeled pool (different diseases)
  - eye_n100_odir:     + ODIR unlabeled pool (multi-disease, broad open-class)

ID  = APTOS2019 (preprocessed) DR grading (5 classes, all known)
Val = APTOS2019/val   (full)
Test = APTOS2019/test (full)
Labeled = stratified 100 per class from APTOS2019/train (seed 42)
Unlabeled-ID = remaining train (after labeled removed)
External = full image pool from AMDNet23 / ODIR (no labels needed)
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
EYE_ROOT  = ROOT / "datasets_eye"          # remote prefix; we only encode rel_paths
OUT_DIR   = ROOT / "data" / "splits_eye"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# APTOS folder -> integer-string label
APTOS_FOLDERS = {
    "anodr":           "0",
    "bmilddr":         "1",
    "cmoderatedr":     "2",
    "dseveredr":       "3",
    "eproliferativedr":"4",
}
KNOWN_CLASSES = ["0", "1", "2", "3", "4"]

SEED = 42
N_PER_CLASS = 100


def list_aptos_split(split: str) -> list[dict]:
    """Return all images in datasets_eye/aptos2019/{split}/ as records."""
    base = EYE_ROOT / "aptos2019" / split
    out = []
    for fold, lab in APTOS_FOLDERS.items():
        d = base / fold
        if not d.exists():
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                rel = f"aptos2019/{split}/{fold}/{f}"
                out.append({"image": f, "rel_path": rel, "label": lab})
    return out


def list_external(name: str) -> list[dict]:
    """Walk datasets_eye/<name>/ for all image files (no class labels needed)."""
    base = EYE_ROOT / name
    out = []
    if not base.exists():
        # We're building locally; the actual dir may only exist on 4090. Don't
        # fail — just leave the pool empty here. The remote builder handles it.
        return out
    for root, _, files in os.walk(base):
        for f in files:
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                rel = f"{name}/{os.path.relpath(os.path.join(root, f), base)}"
                # use forward slashes
                rel = rel.replace(os.sep, "/")
                out.append({"image": f, "rel_path": rel})
    return out


def build():
    rng = random.Random(SEED)

    # APTOS
    aptos_train = list_aptos_split("train")
    aptos_val   = list_aptos_split("val")
    aptos_test  = list_aptos_split("test")
    print(f"APTOS  train={len(aptos_train)}  val={len(aptos_val)}  test={len(aptos_test)}")

    # Stratified labeled sampling
    by_class = {c: [] for c in KNOWN_CLASSES}
    for r in aptos_train:
        by_class[r["label"]].append(r)
    for c in KNOWN_CLASSES:
        rng.shuffle(by_class[c])
    labeled = []
    unlab_id = []
    for c in KNOWN_CLASSES:
        ids = by_class[c]
        n = min(N_PER_CLASS, len(ids))
        labeled.extend(ids[:n])
        unlab_id.extend(ids[n:])
    print(f"Labeled total: {len(labeled)} (per-class: {[sum(1 for r in labeled if r['label']==c) for c in KNOWN_CLASSES]})")
    print(f"Unlabeled-ID:  {len(unlab_id)}")

    # External pools (best-effort: may be empty when running locally)
    ext = {
        "none":     [],
        "amdnet23": list_external("amdnet23"),
        "odir":     list_external("odir"),
    }
    for k, v in ext.items():
        print(f"  ext {k}: {len(v)} images")

    # Test (use full APTOS test for evaluation)
    test_known = aptos_test

    for ext_name, ext_records in ext.items():
        out = {
            "setting": {"benchmark": "eye", "n_per_class": N_PER_CLASS,
                        "external": ext_name},
            "known_classes": KNOWN_CLASSES,
            "labeled": labeled,
            "val":     aptos_val,
            "test":    test_known,
            "unlabeled_id":       unlab_id,
            "unlabeled_external": ext_records,
        }
        path = OUT_DIR / f"eye_n{N_PER_CLASS}_{ext_name}.json"
        with open(path, "w") as f:
            json.dump(out, f)
        print(f"[write] {path.name}  unlab_id={len(unlab_id)} unlab_ext={len(ext_records)}")


if __name__ == "__main__":
    build()
