"""
build_ood.py — build the open-set / OOD detector bank from the trained model.

Open-set idea: a softmax classifier is over-confident on objects it never saw
(a pen -> "battery 90%"). So instead of trusting softmax, we check whether the
item's FEATURE fingerprint is similar to any real training example. We store a
bank of L2-normalised training embeddings; at inference the app scores a crop by
its cosine similarity to that bank. Low similarity => "unknown" => don't sort.

Outputs ood_bank.pt = { bank: [N,1280] float16 (normalised), threshold, topk }.
Run AFTER training:  py tools/build_ood.py
"""

import os
import random

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")
IMG_EXT = (".jpg", ".jpeg", ".png")
PER_CLASS_BANK = 150      # embeddings kept per class
PER_CLASS_CALIB = 100     # different images used to calibrate the threshold
TOPK = 5                  # score = mean cosine sim to K nearest bank vectors
ACCEPT_PCTL = 5           # accept an item if its score >= this percentile of real items
random.seed(0)

_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_feature_model(device):
    ck = torch.load(os.path.join(ROOT, "waste_model.pt"), map_location=device, weights_only=False)
    net = mobilenet_v2(weights=None)
    net.classifier[1] = torch.nn.Linear(net.last_channel, len(ck["class_names"]))
    net.load_state_dict(ck["state_dict"])
    feat = torch.nn.Sequential(net.features, torch.nn.AdaptiveAvgPool2d(1),
                               torch.nn.Flatten()).eval().to(device)
    return feat, ck["class_names"]


def embed(feat, paths, device):
    out = np.zeros((len(paths), 1280), np.float32)
    B = 128
    for i in range(0, len(paths), B):
        imgs = []
        for p in paths[i:i + B]:
            try:
                imgs.append(_TFM(Image.open(p).convert("RGB")))
            except Exception:
                imgs.append(torch.zeros(3, 224, 224))
        with torch.no_grad():
            out[i:i + B] = feat(torch.stack(imgs).to(device)).cpu().numpy()
    v = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    return v.astype(np.float32)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat, class_names = load_feature_model(device)
    print(f"OOD bank from trained features on {device}")

    bank, calib = [], []
    for cls in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, cls)
        if not os.path.isdir(d):
            continue
        files = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]
        random.shuffle(files)
        bank_files = files[:PER_CLASS_BANK]
        calib_files = files[PER_CLASS_BANK:PER_CLASS_BANK + PER_CLASS_CALIB]
        bank.append(embed(feat, bank_files, device))
        if calib_files:
            calib.append(embed(feat, calib_files, device))
        print(f"  {cls:>11}: bank {len(bank_files)}  calib {len(calib_files)}")

    bank = torch.tensor(np.concatenate(bank))                 # [N,1280] normalised
    calib = np.concatenate(calib)

    # calibrate: score each held-out real item by top-K cosine sim to the bank
    sims = calib @ bank.numpy().T                             # [C, N]
    topk = np.sort(sims, axis=1)[:, -TOPK:].mean(axis=1)      # [C]
    threshold = float(np.percentile(topk, ACCEPT_PCTL))
    print(f"\nIn-distribution top-{TOPK} sim: min {topk.min():.3f}  "
          f"p5 {np.percentile(topk,5):.3f}  median {np.median(topk):.3f}")
    print(f"OOD accept threshold (p{ACCEPT_PCTL}) = {threshold:.3f}")

    torch.save({"bank": bank.half(), "threshold": threshold, "topk": TOPK},
               os.path.join(ROOT, "ood_bank.pt"))
    print(f"Saved ood_bank.pt  ({bank.shape[0]} vectors)")


if __name__ == "__main__":
    main()
