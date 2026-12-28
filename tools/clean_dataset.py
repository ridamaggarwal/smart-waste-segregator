"""
clean_dataset.py — find genuinely bad / mislabeled images in the training data.

Data-centric cleaning: often a bigger accuracy win than more data or model tweaks.
Method (a light "confident learning"):
  1. Embed every REAL (Kaggle-sourced) image with the trained model's features.
  2. Get OUT-OF-FOLD predictions with a fast sklearn classifier (so the model
     isn't just memorising) via cross_val_predict(predict_proba).
  3. Flag an image as a label error when the out-of-fold prediction lands in a
     DIFFERENT BIN than its label, with high confidence — those are the ones that
     actually hurt sorting (glass<->plastic within the blue bin is NOT flagged).
  4. Also flag corrupt / very blurry images (quality).
Writes:
  exclude_hashes.json   perceptual hashes of flagged images (sort_datasets skips them)
  quarantine/<class>/   copies of flagged images, for you to eyeball
  prints a per-class report.

Only touches REAL images (Kaggle-sourced, named "<class>_*"). Our synthetic /
composite / capture images (bg_/wacomp_/real_/clean_*) are trusted and skipped.

    py tools/clean_dataset.py
"""

import json
import os

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import torch
from torchvision import transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from sort_datasets import dhash, collect_unique, SOURCES   # reuse dedup + source pools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")
CLASSES = ["biological", "cardboard", "glass", "metal", "paper", "plastic",
           "battery", "electronics", "medical", "background"]
ITEM_TO_BIN = {
    "biological": "green", "cardboard": "blue", "glass": "blue", "metal": "blue",
    "paper": "blue", "plastic": "blue",
    "battery": "red", "electronics": "red", "medical": "red", "background": "background",
}
CROSS_BIN_THRESH = 0.80    # flag if OOF says a different BIN this confidently
BLUR_MIN = 30.0            # Laplacian variance below this = too blurry
# RED classes are NEVER flagged for label errors: a genuine battery/laptop/syringe
# that looks metallic or plastic must be KEPT, or we recreate the RED problem.
PROTECT = {"battery", "electronics", "medical"}


_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use the TASK-TRAINED model's features (they separate waste classes far
    # better than generic ImageNet features, which over-flag food as recyclable).
    mp = os.path.join(ROOT, "waste_model.pt")
    net = mobilenet_v2(weights=None if os.path.exists(mp) else MobileNet_V2_Weights.IMAGENET1K_V1)
    if os.path.exists(mp):
        ck = torch.load(mp, map_location=device)
        net.classifier[1] = torch.nn.Linear(net.last_channel, len(ck["class_names"]))
        net.load_state_dict(ck["state_dict"])
        print(f"Feature extractor: TRAINED model ({len(ck['class_names'])} classes) on {device}")
    else:
        print(f"Feature extractor: ImageNet MobileNetV2 on {device} (no trained model yet)")
    feat = torch.nn.Sequential(net.features, torch.nn.AdaptiveAvgPool2d(1),
                               torch.nn.Flatten()).eval().to(device)

    # Clean the ASSEMBLED dataset/ directly (fast) — only REAL images, named
    # "<class>_*"; skips our synthetic background (bg_) and battery composites/
    # captures (wacomp_/real_/clean_) which are trusted.
    import shutil
    src_classes = [c for c in CLASSES if c != "background"]
    paths, labels, blurry, bad_read = [], [], [], []
    for ci, cls in enumerate(src_classes):
        d = os.path.join(DATA, cls)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")) or not f.startswith(cls + "_"):
                continue
            p = os.path.join(d, f)
            img = cv2.imread(p)
            if img is None:
                bad_read.append((p, cls)); continue
            if cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < BLUR_MIN:
                blurry.append((p, cls))
            paths.append(p); labels.append(ci)

    bins_of = [ITEM_TO_BIN[c] for c in src_classes]
    print(f"Real images in dataset/ to check: {len(paths)}  (blurry: {len(blurry)}, unreadable: {len(bad_read)})")

    # ---- embed in batches on GPU ----
    print("Extracting features (GPU)...")
    feats = np.zeros((len(paths), 1280), np.float32)
    B = 128
    for i in range(0, len(paths), B):
        imgs = []
        for p in paths[i:i + B]:
            try:
                imgs.append(_TFM(Image.open(p).convert("RGB")))
            except Exception:
                imgs.append(torch.zeros(3, 224, 224))
        batch = torch.stack(imgs).to(device)
        with torch.no_grad():
            feats[i:i + B] = feat(batch).cpu().numpy()
        if (i // B) % 20 == 0:
            print(f"  {i}/{len(paths)}")

    y = np.array(labels)
    print("Out-of-fold classification (cross-validation)...")
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1))
    oof = cross_val_predict(clf, feats, y, cv=4, method="predict_proba", n_jobs=-1)

    flagged = {}          # path -> reason
    per_class = {c: {"n": 0, "label_err": 0, "blur": 0} for c in src_classes}
    for i, p in enumerate(paths):
        cls = src_classes[y[i]]
        per_class[cls]["n"] += 1
        pred = int(np.argmax(oof[i]))
        if (cls not in PROTECT and bins_of[pred] != bins_of[y[i]]
                and oof[i, pred] >= CROSS_BIN_THRESH):
            flagged[p] = f"looks like {src_classes[pred]} ({bins_of[pred]}) @ {oof[i,pred]:.2f}"
            per_class[cls]["label_err"] += 1
    for p, cls in blurry:
        flagged.setdefault(p, "blurry")
        per_class[cls]["blur"] += 1
    for p, cls in bad_read:
        flagged[p] = "unreadable"

    # ---- outputs: MOVE flagged out of dataset/ (retrain uses the cleaned set)
    # and record hashes so future re-sorts stay clean. ----
    quar = os.path.join(ROOT, "quarantine")
    exclude = []
    for p, reason in flagged.items():
        cls = os.path.basename(os.path.dirname(p))
        os.makedirs(os.path.join(quar, cls), exist_ok=True)
        h = dhash(p)
        if h is not None:
            exclude.append(h.hex())
        try:
            shutil.move(p, os.path.join(quar, cls, os.path.basename(p)))
        except Exception:
            pass
    # merge with any existing exclusions so cleaning accumulates across runs
    exf = os.path.join(ROOT, "exclude_hashes.json")
    if os.path.exists(exf):
        with open(exf) as fj:
            exclude += json.load(fj)
    with open(exf, "w") as fjson:
        json.dump(sorted(set(exclude)), fjson)

    print("\n================ CLEANING REPORT ================")
    print(f"{'class':>11}  checked  label-err  blurry")
    for c in src_classes:
        pc = per_class[c]
        note = "  (protected)" if c in PROTECT else ""
        print(f"{c:>11}  {pc['n']:>7}  {pc['label_err']:>9}  {pc['blur']:>6}{note}")
    print(f"\nTotal flagged: {len(flagged)}  -> quarantine/  + exclude_hashes.json")
    print("Examples:")
    for p, r in list(flagged.items())[:12]:
        print(f"  {os.path.basename(os.path.dirname(p))}/{os.path.basename(p)} : {r}")


if __name__ == "__main__":
    main()
