"""Fix Derm7pt path case-sensitivity issues in split JSONs.

The derm7pt meta.csv has paths like 'FCl/Fcl068.jpg' but the actual filesystem
on Linux ext4 has 'FCL/Fcl068.jpg' (case-mismatch in directory). This script
walks the actual filesystem to build a case-correct lookup and rewrites every
external-pool rel_path in any split JSON whose external == 'derm7pt'.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA    = PROJECT / "datasets" / "derm7pt" / "release_v0" / "images"
SPLITS  = PROJECT / "data" / "splits"


def build_case_map(root: Path) -> dict[str, str]:
    """Map lowercase 'subdir/file' -> actual 'subdir/file' (relative to root)."""
    m: dict[str, str] = {}
    for sub in os.listdir(root):
        sub_path = root / sub
        if not sub_path.is_dir():
            continue
        for f in os.listdir(sub_path):
            rel = f"{sub}/{f}"
            m[rel.lower()] = rel
    return m


def fix_split(split_path: Path, case_map: dict[str, str]) -> int:
    with open(split_path) as fp:
        s = json.load(fp)
    if s["setting"].get("external") != "derm7pt":
        return 0

    fixed = 0
    for rec in s.get("unlabeled_external", []):
        # rel_path is "derm7pt/release_v0/images/<sub>/<file>"
        prefix = "derm7pt/release_v0/images/"
        if not rec["rel_path"].startswith(prefix):
            continue
        sub_file = rec["rel_path"][len(prefix):]
        actual = case_map.get(sub_file.lower())
        if actual is None:
            continue  # truly missing
        if actual != sub_file:
            rec["rel_path"] = prefix + actual
            fixed += 1
    if fixed:
        with open(split_path, "w") as fp:
            json.dump(s, fp)
    return fixed


def main():
    case_map = build_case_map(DATA)
    print(f"[case-map] {len(case_map)} derm7pt files indexed")

    total = 0
    for jp in sorted(SPLITS.glob("*.json")):
        if jp.stem == "_manifest":
            continue
        n = fix_split(jp, case_map)
        if n:
            print(f"[fix] {jp.name}: corrected {n} paths")
        total += n
    print(f"[done] total corrected: {total}")


if __name__ == "__main__":
    main()
