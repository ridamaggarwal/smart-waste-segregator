"""
prepare_dataset.py — remap the Kaggle "Garbage Classification" dataset into the
GREEN / BLUE / RED / BACKGROUND scheme used by this project.

The public dataset splits recyclables into cardboard/glass/metal/paper/plastic/
trash. Per the spec, all of those recyclable categories map to the BLUE bin.
GREEN (wet/organic), RED (hazardous stand-ins) and BACKGROUND are self-captured
by you and are NOT touched by this script.

Usage:
    py tools/prepare_dataset.py --src "C:/path/to/Garbage classification" --dst dataset

    # then add your own photos into:
    #   dataset/green/       (40-60 fruit peels, food scraps, tea bags, leaves)
    #   dataset/red/         (40-60 SAFE stand-ins: empty battery/med-strip packs)
    #   dataset/background/  (30-50 empty camera views, varied lighting)
"""

import argparse
import os
import shutil

# Kaggle recyclable categories -> BLUE bin.
BLUE_SOURCES = ["cardboard", "glass", "metal", "paper", "plastic"]
# "trash" is genuinely mixed/ambiguous; skip by default (see README edge-case note).
SKIP = ["trash"]


def find_class_dir(src, name):
    """Kaggle mirrors vary in nesting; find the subfolder named `name`."""
    for root, dirs, _ in os.walk(src):
        for d in dirs:
            if d.lower() == name:
                return os.path.join(root, d)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="Kaggle garbage dataset root")
    p.add_argument("--dst", default="dataset")
    p.add_argument("--copy", action="store_true", default=True)
    args = p.parse_args()

    blue_dst = os.path.join(args.dst, "blue")
    os.makedirs(blue_dst, exist_ok=True)
    for sub in ("green", "red", "background"):
        os.makedirs(os.path.join(args.dst, sub), exist_ok=True)

    total = 0
    for cat in BLUE_SOURCES:
        cdir = find_class_dir(args.src, cat)
        if not cdir:
            print(f"  ! '{cat}' not found under {args.src} — skipping")
            continue
        n = 0
        for fn in os.listdir(cdir):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            dst = os.path.join(blue_dst, f"{cat}_{fn}")
            shutil.copy2(os.path.join(cdir, fn), dst)
            n += 1
        total += n
        print(f"  {cat:>9} -> blue : {n} images")

    print(f"\nCopied {total} images into {blue_dst}")
    print("Skipped:", ", ".join(SKIP))
    print("\nNow add your own GREEN, RED and BACKGROUND photos (see README).")


if __name__ == "__main__":
    main()
