"""
evaluate.py — measure accuracy + confusion matrices (PyTorch / GPU).

Reproduces train_model.py's validation split (same seed) and evaluates on it.
Reports ITEM accuracy and — the number that matters — BIN accuracy.

    py evaluate.py
    py evaluate.py --test-dir my_test   # my_test/<class>/*  (your own held-out photos)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2

ITEM_TO_BIN = {
    "biological": "green",
    "cardboard": "blue", "glass": "blue", "metal": "blue", "paper": "blue", "plastic": "blue",
    "battery": "red", "electronics": "red", "medical": "red", "background": "background",
}
BINS = ["green", "blue", "red", "background"]
EVAL_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="waste_model.pt")
    ap.add_argument("--data-dir", default="dataset")
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.model, map_location=device)
    class_names = ckpt["class_names"]
    n = len(class_names)
    model = mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, n)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    if args.test_dir:
        ds = datasets.ImageFolder(args.test_dir, transform=EVAL_TFM)
        source = f"held-out test dir '{args.test_dir}'"
    else:
        full = datasets.ImageFolder(args.data_dir, transform=EVAL_TFM)
        n_val = int(len(full) * args.val_split)
        g = torch.Generator().manual_seed(args.seed)
        _, val_idx = random_split(range(len(full)), [len(full) - n_val, n_val], generator=g)
        ds = Subset(full, list(val_idx))
        source = "validation split (held out from training)"
        class_names = full.classes

    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            y_pred.extend(out.argmax(1).cpu().numpy())
            y_true.extend(y.numpy())
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = float(np.mean(y_true == y_pred))
    cm = np.zeros((n, n), int)
    for t, pr in zip(y_true, y_pred):
        cm[t, pr] += 1

    print(f"\nEvaluated on: {source}\nSamples: {len(y_true)}")
    print("=" * 46 + f"\n  ITEM ACCURACY: {acc*100:.2f}%\n" + "=" * 46)
    print("\nPer-class precision / recall / F1:")
    print(f"  {'class':>11}  prec   recall  f1     support")
    for i, c in enumerate(class_names):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        print(f"  {c:>11}  {prec:.3f}  {rec:.3f}  {f1:.3f}  {cm[i,:].sum():>5}")

    # ---- BIN-level ----
    bidx = {b: k for k, b in enumerate(BINS)}
    bt = np.array([bidx[ITEM_TO_BIN[class_names[t]]] for t in y_true])
    bp = np.array([bidx[ITEM_TO_BIN[class_names[p]]] for p in y_pred])
    bin_acc = float(np.mean(bt == bp))
    bcm = np.zeros((len(BINS), len(BINS)), int)
    for t, pr in zip(bt, bp):
        bcm[t, pr] += 1
    print("\n" + "=" * 46 + f"\n  BIN ACCURACY (correct bin): {bin_acc*100:.2f}%\n" + "=" * 46)
    print("Bin confusion (rows=true, cols=pred):")
    print("            " + " ".join(f"{b[:5]:>7}" for b in BINS))
    for i, b in enumerate(BINS):
        print(f"  {b:>9} " + " ".join(f"{bcm[i,j]:>7}" for j in range(len(BINS))))

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — item {acc*100:.1f}% / bin {bin_acc*100:.1f}%")
    thr = cm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=7)
    fig.tight_layout(); fig.savefig("confusion_matrix.png", dpi=120)
    print("\nSaved confusion_matrix.png")


if __name__ == "__main__":
    main()
