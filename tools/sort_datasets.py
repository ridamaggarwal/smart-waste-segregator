"""
sort_datasets.py — consolidate the 3 Kaggle archives into a balanced,
de-duplicated ITEM-LEVEL training set. The app classifies the specific item
(plastic, paper, glass, metal, cardboard, battery, food/organic) and DERIVES the
bin from it, so the UI can show "what it is" + which bin.

Item classes -> bin:
  biological  -> green   (wet / biodegradable)
  cardboard   -> blue    (dry / recyclable)
  glass       -> blue
  metal       -> blue
  paper       -> blue
  plastic     -> blue
  battery     -> red     (hazardous)
  background  -> (none)  (empty view — synthesised here)

Excluded: clothes, shoes, trash (not held-to-camera / ambiguous).

De-dup: archive (1) and archive (2) are the same photos re-encoded -> perceptual
hash (dHash) drops duplicates so no image leaks across the train/val split.
Balance: every class capped to the smallest real class.

Output: dataset/<item>/  (consumed by train_model.py)
"""

import os
import random
import shutil

import numpy as np
from PIL import Image, ImageFilter

random.seed(42)
np.random.seed(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "dataset")
IMG_EXT = (".jpg", ".jpeg", ".png")

# Perceptual hashes of bad/mislabeled images found by tools/clean_dataset.py.
# These are skipped when building the dataset, so the cleaning is durable across
# re-sorts.
EXCLUDE = set()
_exf = os.path.join(ROOT, "exclude_hashes.json")
if os.path.exists(_exf):
    import json as _json
    with open(_exf) as _f:
        EXCLUDE = {bytes.fromhex(x) for x in _json.load(_f)}

A0 = r"archive\Garbage classification\Garbage classification"
A1 = r"archive (1)\garbage_classification"
A2 = r"archive (2)\standardized_256"
A3 = r"archive (3)\Garbage classification"      # has train/test/val splits
A4 = r"archive (4)\dataset-resized"
E  = r"ewaste\Dataset-Asli"                      # Indonesian real-world waste set
EA = os.path.join(E, "Anorganik")
EO = os.path.join(E, "Organik")
TB = r"TrashBox-main\TrashBox-main\TrashBox_train_dataset_subfolders"  # nested subfolders

# archive (3) mirrors TrashNet across train/test/val — include all splits (dedup
# drops the copies). archive (4) is TrashNet resized (no cardboard).
def a3(material):
    return [os.path.join(A3, split, material) for split in ("train", "val", "test")]

# item -> list of source folders (relative to ROOT). NEW: ewaste + TrashBox add a
# real hazardous stream (electronics + medical -> RED) and lots of real-world food
# and recyclables (closes the studio->live gap). list_images() is recursive so
# TrashBox's nested subfolders (e-waste/laptops, medical/syringe, ...) are picked up.
SOURCES = {
    "biological": [os.path.join(A1, "biological"), os.path.join(A2, "biological"),
                   os.path.join(EO, "Sisa Buah"), os.path.join(EO, "Sisa makanan"),
                   os.path.join(EO, "Sisa Teh Kopi"), os.path.join(EO, "Tumbuhan"),
                   os.path.join(EO, "Cangkang Telur"), os.path.join(EO, "Kayu")],
    "battery":    [os.path.join(A1, "battery"),    os.path.join(A2, "battery")],
    "cardboard":  [os.path.join(A0, "cardboard"),  os.path.join(A1, "cardboard"),  os.path.join(A2, "cardboard")]
                  + a3("cardboard") + [os.path.join(EA, "Kardus"), os.path.join(TB, "cardboard")],
    "glass":      [os.path.join(A0, "glass"), os.path.join(A1, "brown-glass"),
                   os.path.join(A1, "green-glass"), os.path.join(A1, "white-glass"), os.path.join(A2, "glass"),
                   os.path.join(A4, "glass")] + a3("glass") + [os.path.join(EA, "Kaca"), os.path.join(TB, "glass")],
    "metal":      [os.path.join(A0, "metal"),   os.path.join(A1, "metal"),   os.path.join(A2, "metal"),   os.path.join(A4, "metal")]
                  + a3("metal") + [os.path.join(EA, "Logam"), os.path.join(TB, "metal")],
    "paper":      [os.path.join(A0, "paper"),   os.path.join(A1, "paper"),   os.path.join(A2, "paper"),   os.path.join(A4, "paper")]
                  + a3("paper") + [os.path.join(EA, "Kertas"), os.path.join(TB, "paper")],
    "plastic":    [os.path.join(A0, "plastic"), os.path.join(A1, "plastic"), os.path.join(A2, "plastic"), os.path.join(A4, "plastic")]
                  + a3("plastic") + [os.path.join(EA, "Plastik"), os.path.join(TB, "plastic")],
    # NOTE: electronics + medical were RED classes but caused too many FALSE REDS
    # — everyday plastic (pens/markers/glue) resembles syringes/medicine, and 3 red
    # classes give a novel object 3 chances to land in RED. RED = battery only is
    # far more reliable. The ewaste/TrashBox recyclables + food above still enrich
    # BLUE/GREEN. (To re-enable e-waste later, add these back WITH hard-negative
    # everyday-plastic examples.)
    # "electronics": [os.path.join(EA, "Elektronik"), os.path.join(TB, "e-waste")],
    # "medical":     [os.path.join(TB, "medical")],
}
LEGACY = ["green", "blue", "red", "electronics", "medical"]  # stale folders to remove


def dhash(path, size=8):
    try:
        img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    except Exception:
        return None
    a = np.asarray(img, dtype=np.int16)
    diff = a[:, 1:] > a[:, :-1]
    return np.packbits(diff.flatten()).tobytes()


def list_images(rel_dir):
    d = os.path.join(ROOT, rel_dir)
    if not os.path.isdir(d):
        print(f"  ! missing source: {rel_dir}")
        return []
    out = []                                   # recursive: handles nested subfolders (TrashBox)
    for root, _, files in os.walk(d):
        out += [os.path.join(root, f) for f in files if f.lower().endswith(IMG_EXT)]
    return out


def collect_unique(rel_dirs, seen):
    picked, dup = [], 0
    for rel in rel_dirs:
        for p in list_images(rel):
            h = dhash(p)
            if h is None:
                continue
            if h in seen or h in EXCLUDE:   # skip duplicates AND cleaned-out bad images
                dup += 1
                continue
            seen.add(h)
            picked.append(p)
    return picked, dup


def make_background(path, size=256):
    kind = random.choice(["solid", "gradient", "noise", "blobs"])
    lo, hi = 40, 215
    if kind == "solid":
        c = np.random.randint(lo, hi, 3)
        arr = np.tile(c, (size, size, 1)).astype(np.float32) + np.random.normal(0, 6, (size, size, 3))
    elif kind == "gradient":
        c1 = np.random.randint(lo, hi, 3).astype(np.float32)
        c2 = np.random.randint(lo, hi, 3).astype(np.float32)
        t = np.linspace(0, 1, size)[:, None, None]
        if random.random() < 0.5:
            t = t.transpose(1, 0, 2)
        arr = c1 * (1 - t) + c2 * t + np.random.normal(0, 5, (size, size, 3))
    elif kind == "noise":
        m = np.random.randint(70, 190)
        arr = np.random.normal(m, random.uniform(15, 45), (size, size, 3))
    else:
        arr = np.random.randint(lo, hi, (size, size, 3)).astype(np.float32)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        img = img.resize((max(4, size // 32),) * 2).resize((size, size)).filter(
            ImageFilter.GaussianBlur(random.uniform(4, 10)))
        img.save(path, quality=88)
        return
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path, quality=88)


def reset_dir(cls):
    d = os.path.join(OUT, cls)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    return d


def copy_sample(paths, dst, n, prefix):
    random.shuffle(paths)
    for i, p in enumerate(paths[:n]):
        ext = os.path.splitext(p)[1].lower()
        shutil.copy2(p, os.path.join(dst, f"{prefix}_{i:05d}{ext}"))
    return min(n, len(paths))


def add_real_batteries(bat_dir):
    """Battery = real WhatsApp demo photos + composites (cutouts on varied neutral
    backgrounds) for a robust, BALANCED battery cluster. No hand-held captures
    (they injected an "object-in-hand -> battery" bias). We can fully represent
    battery again because the OOD gate — not class starvation — is what now keeps
    everyday cylinders (pens/markers) out of RED."""
    from battery_composites import find_wa_images, generate, _default_bgpool

    reals = find_wa_images()
    if not reals:
        print("  (no WhatsApp battery photos found — skipping real-battery boost)")
        return 0
    k = 0
    for src in reals:
        for _ in range(6):
            shutil.copy2(src, os.path.join(bat_dir, f"real_{k:05d}.jpg"))
            k += 1
    n_comp = generate(bat_dir, 773, prefix="wacomp", bgpool=_default_bgpool())
    print(f"  Real batteries: {len(reals)} photos -> {k} plain + {n_comp} composites")
    return k + n_comp


def add_captures():
    """Copy webcam captures from captures/<class>/ into each dataset class.
    Battery captures are the exact demo items from every angle -> oversample."""
    cap_root = os.path.join(ROOT, "captures")
    added = {}
    if not os.path.isdir(cap_root):
        return added
    for cls in list(SOURCES) + ["background"]:
        # Battery captures are EXCLUDED: full-scene hand-held frames bake in the
        # user's shirt/room/hand (and some frames have no battery at all) ->
        # they were the direct cause of everything reading RED. The reticle crop
        # + clean object-centred battery images replace them.
        if cls == "battery":
            continue
        d = os.path.join(cap_root, cls)
        if not os.path.isdir(d):
            continue
        imgs = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]
        if not imgs:
            continue
        reps = 1                                   # captures already cover angles; no oversample
        dst = os.path.join(OUT, cls)
        k = 0
        for src in imgs:
            for _ in range(reps):
                shutil.copy2(src, os.path.join(dst, f"cap_{k:05d}.jpg"))
                k += 1
        added[cls] = k
        print(f"  Captures: {cls} {len(imgs)} frames x{reps} -> {k}")
    return added


def main():
    # remove old bin-level folders so training only sees item classes
    for lg in LEGACY:
        d = os.path.join(OUT, lg)
        if os.path.isdir(d):
            shutil.rmtree(d)
            print(f"removed legacy folder dataset/{lg}")

    seen = set()
    print("\nCollecting + de-duplicating (perceptual hash)...")
    pools = {}
    for item, dirs in SOURCES.items():
        paths, dup = collect_unique(dirs, seen)
        pools[item] = paths
        print(f"  {item:>11}: {len(paths)} unique (dropped {dup} dups)")

    target = min(len(v) for v in pools.values())
    print(f"\nBalancing every class to {target} images.")

    # Battery gets a SMALLER Kaggle base (its class is then filled mostly by the
    # real captures + composites below). Keeps the battery class from dwarfing
    # the others, which caused everything to be predicted RED.
    BAT_KAGGLE = 500
    counts = {}
    for item, paths in pools.items():
        n = BAT_KAGGLE if item == "battery" else target
        counts[item] = copy_sample(paths, reset_dir(item), n, item)

    bg = reset_dir("background")
    for i in range(target):
        make_background(os.path.join(bg, f"bg_{i:05d}.jpg"))
    counts["background"] = target

    # Add REAL demo batteries (WhatsApp photos of the exact lithium/9V/LG cells)
    # ON TOP of the balanced battery class, oversampled — Kaggle's battery class
    # is AA-heavy and misses these, so the model confuses them with metal.
    real_added = add_real_batteries(os.path.join(OUT, "battery"))
    counts["battery"] += real_added

    # Fold in webcam captures from captures/<class>/ (persistent — this is where
    # multi-angle battery footage lives). Battery captures are oversampled since
    # they're the exact demo items in the exact demo condition.
    for cls, added in add_captures().items():
        counts[cls] = counts.get(cls, 0) + added

    print("\nFinal dataset/ counts:")
    for c in sorted(counts):
        print(f"  {c:>11}: {counts[c]}")
    print(f"  TOTAL      : {sum(counts.values())}")
    print("\nNOTE: 'background' is SYNTHETIC. Add REAL webcam frames for a")
    print("reliable live demo:  py tools/capture_photos.py background")


if __name__ == "__main__":
    main()
