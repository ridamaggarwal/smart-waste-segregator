"""
battery_composites.py — copy-paste augmentation for the battery class.

The real battery photos (WhatsApp) sit on a plain tile floor, but at demo time
the battery is hand-held against a shirt/desk. A whole-image classifier keys on
background, so it wavers. This segments the battery out of each photo and pastes
it onto MANY varied backgrounds (synthetic + random real dataset images), so the
model learns "this object = battery, regardless of what's behind it".

Used by tools/sort_datasets.py; can also run standalone:
    py tools/battery_composites.py --out _preview --n 24 --preview
"""

import argparse
import glob
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXT = (".jpg", ".jpeg", ".png")
random.seed(7)
np.random.seed(7)


def find_wa_images():
    out = []
    for d in os.listdir(ROOT):
        p = os.path.join(ROOT, d)
        if d.lower().startswith("whatsapp") and os.path.isdir(p):
            out += [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMG_EXT)]
    return out


def segment(path):
    """Cut the object off its uniform floor with GrabCut -> RGBA PIL image.

    A rough colour-distance mask seeds probable-foreground; the image border is
    forced background (it's floor). GrabCut then models floor vs object colour
    and cleanly drops the beige floor/shadow that a plain threshold keeps."""
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    b = max(6, min(h, w) // 40)
    border = np.concatenate([
        img[:b, :].reshape(-1, 3), img[-b:, :].reshape(-1, 3),
        img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)])
    bgc = np.median(border, axis=0)
    dist = np.clip(np.abs(img.astype(np.int32) - bgc).sum(2), 0, 255).astype(np.uint8)
    _, rough = cv2.threshold(dist, 42, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    rough = cv2.morphologyEx(rough, cv2.MORPH_CLOSE, k, iterations=3)
    if rough.sum() < 255 * 0.005 * h * w:
        return None

    # GrabCut, seeded: border = sure background, rough mask = probable foreground.
    gm = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gm[rough > 0] = cv2.GC_PR_FGD
    gm[:b, :] = gm[-b:, :] = gm[:, :b] = gm[:, -b:] = cv2.GC_BGD
    try:
        cv2.grabCut(img, gm, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return None
    m = np.where((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < 0.008 * h * w:
        return None
    m = (lbl == largest).astype(np.uint8) * 255
    m = cv2.medianBlur(m, 5)
    x, y, ww, hh = (stats[largest, cv2.CC_STAT_LEFT], stats[largest, cv2.CC_STAT_TOP],
                    stats[largest, cv2.CC_STAT_WIDTH], stats[largest, cv2.CC_STAT_HEIGHT])
    crop = cv2.cvtColor(img[y:y + hh, x:x + ww], cv2.COLOR_BGR2RGB)
    alpha = m[y:y + hh, x:x + ww]
    return Image.fromarray(np.dstack([crop, alpha]), "RGBA")


def rand_bg(size, bgpool):
    """A varied background: sometimes a real dataset image, else synthetic."""
    if bgpool and random.random() < 0.55:
        try:
            im = Image.open(random.choice(bgpool)).convert("RGB")
            # random crop-ish resize
            return im.resize((size, size))
        except Exception:
            pass
    kind = random.choice(["solid", "grad", "warm", "noise"])
    if kind == "warm":                            # skin/shirt-ish tones
        c = np.array([random.randint(120, 220), random.randint(40, 120), random.randint(40, 110)], float)
        arr = np.tile(c, (size, size, 1)) + np.random.normal(0, 12, (size, size, 3))
    elif kind == "solid":
        c = np.random.randint(30, 220, 3).astype(float)
        arr = np.tile(c, (size, size, 1)) + np.random.normal(0, 8, (size, size, 3))
    elif kind == "grad":
        c1 = np.random.randint(30, 220, 3).astype(float)
        c2 = np.random.randint(30, 220, 3).astype(float)
        t = np.linspace(0, 1, size)[:, None, None]
        if random.random() < 0.5:
            t = t.transpose(1, 0, 2)
        arr = c1 * (1 - t) + c2 * t + np.random.normal(0, 6, (size, size, 3))
    else:
        m = np.random.randint(60, 190)
        arr = np.random.normal(m, random.uniform(15, 40), (size, size, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_composite(cutout, size, bgpool):
    bg = rand_bg(size, bgpool)
    scale = random.uniform(0.42, 0.9) * size / max(cutout.size)
    cw, ch = max(8, int(cutout.width * scale)), max(8, int(cutout.height * scale))
    co = cutout.resize((cw, ch)).rotate(random.uniform(-45, 45), expand=True)
    if random.random() < 0.5:
        co = co.transpose(Image.FLIP_LEFT_RIGHT)
    px = random.randint(0, max(0, size - co.width))
    py = random.randint(0, max(0, size - co.height))
    bg.paste(co, (px, py), co)
    if random.random() < 0.3:
        bg = bg.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    return bg


def generate(out_dir, n, size=256, prefix="wacomp", bgpool=None):
    """Segment the WhatsApp batteries and write `n` composites. Returns count."""
    os.makedirs(out_dir, exist_ok=True)
    cutouts = [c for c in (segment(p) for p in find_wa_images()) if c is not None]
    if not cutouts:
        print("  (no battery cutouts segmented)")
        return 0
    for i in range(n):
        make_composite(random.choice(cutouts), size, bgpool).save(
            os.path.join(out_dir, f"{prefix}_{i:05d}.jpg"), quality=90)
    print(f"  Composites: {len(cutouts)} cutouts -> {n} background-varied battery images")
    return n


def _default_bgpool():
    # ONLY object-free backgrounds (the synthetic 'background' class). Using
    # recyclable-item photos here taught "recyclable scene + object = battery",
    # which caused false REDs on recyclables. rand_bg also adds synthetic/warm.
    pool = glob.glob(os.path.join(ROOT, "dataset", "background", "*.jpg"))
    random.shuffle(pool)
    return pool[:1500]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="_preview")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--preview", action="store_true", help="also dump raw cutouts")
    args = ap.parse_args()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if args.preview:
        cut_dir = os.path.join(out, "cutouts")
        os.makedirs(cut_dir, exist_ok=True)
        for i, p in enumerate(find_wa_images()):
            c = segment(p)
            if c is not None:
                bg = Image.new("RGB", c.size, (20, 200, 20))   # green backing to judge alpha
                bg.paste(c, (0, 0), c)
                bg.save(os.path.join(cut_dir, f"cut_{i:02d}.jpg"))
    res = generate(out, args.n, bgpool=_default_bgpool())
    print("generated:", res, "->", out)
