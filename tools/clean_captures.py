"""
clean_captures.py — salvage the hand-held battery captures.

The raw captures/battery frames are full-scene (shirt/room/hand, some with no
battery) which poisoned the model. This:
  1. CROPS each to the reticle box (0.62 centre) — same crop the app classifies,
     which removes most of the shirt/room.
  2. DROPS junk crops: too blurry (motion), mostly skin (hand only, no battery),
     or near-blank (empty box).
Survivors = clean battery-in-hand shots from real angles -> written to
captures_clean/battery/ for sort_datasets to fold into the battery class.

    py tools/clean_captures.py            # process captures/battery
    py tools/clean_captures.py --preview  # also dump a few kept/dropped to inspect
"""

import argparse
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "captures", "battery")
DST = os.path.join(ROOT, "captures_clean", "battery")

BLUR_MIN = 55.0     # Laplacian variance; below = too blurry
SKIN_MAX = 0.55     # fraction of skin-coloured pixels; above = hand-dominant
EDGE_MIN = 0.03     # fraction of edge pixels; below = near-blank box


def crop_box(img):
    h, w = img.shape[:2]
    S = min(h, w)
    side = int(0.62 * S)
    cx, cy = w // 2, h // 2
    return img[cy - side // 2:cy + side // 2, cx - side // 2:cx + side // 2]


def skin_fraction(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 30, 60), (25, 170, 255)) | \
        cv2.inRange(hsv, (160, 30, 60), (180, 170, 255))
    return float(m.mean()) / 255.0


def edge_fraction(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)
    return float((mag > 60).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(SRC):
        print("No captures/battery folder — nothing to clean.")
        return
    if os.path.isdir(DST):
        shutil.rmtree(DST)
    os.makedirs(DST, exist_ok=True)
    prev = os.path.join(ROOT, "captures_clean", "_preview")
    if args.preview:
        os.makedirs(os.path.join(prev, "kept"), exist_ok=True)
        os.makedirs(os.path.join(prev, "dropped"), exist_ok=True)

    files = [f for f in os.listdir(SRC) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    kept = dropped = 0
    reasons = {"blur": 0, "skin": 0, "blank": 0}
    for i, f in enumerate(files):
        img = cv2.imread(os.path.join(SRC, f))
        if img is None:
            continue
        crop = crop_box(img)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        skin = skin_fraction(crop)
        edge = edge_fraction(gray)

        reason = None
        if blur < BLUR_MIN:
            reason = "blur"
        elif skin > SKIN_MAX:
            reason = "skin"
        elif edge < EDGE_MIN:
            reason = "blank"

        if reason:
            dropped += 1
            reasons[reason] += 1
            if args.preview and dropped <= 12:
                cv2.imwrite(os.path.join(prev, "dropped", f"{reason}_{f}"), crop)
        else:
            cv2.imwrite(os.path.join(DST, f"clean_{kept:05d}.jpg"), crop)
            if args.preview and kept <= 12:
                cv2.imwrite(os.path.join(prev, "kept", f"k_{f}"), crop)
            kept += 1

    print(f"Processed {len(files)}  ->  kept {kept}  dropped {dropped} {reasons}")
    print(f"Clean battery crops -> {DST}")


if __name__ == "__main__":
    main()
