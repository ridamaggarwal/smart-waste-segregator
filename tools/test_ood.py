"""
test_ood.py — verify the open-set detector separates known waste from unknowns.

Scores IN-DISTRIBUTION items (dataset/ classes, should be ACCEPTED) against
OUT-OF-DISTRIBUTION proxies (clothes / shoes / trash — real objects NOT in our 8
classes, should be REJECTED). Good separation => a pen-like unknown gets 'unsure'.

    py tools/test_ood.py
"""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from build_ood import load_feature_model, embed, ROOT, DATA, IMG_EXT

random.seed(1)
OOD_DIRS = [
    r"archive (1)\garbage_classification\clothes",
    r"archive (1)\garbage_classification\shoes",
    r"archive (1)\garbage_classification\trash",
]


def sample_images(d, n):
    if not os.path.isdir(d):
        return []
    fs = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]
    random.shuffle(fs)
    return fs[:n]


def score(feat, paths, bank, k, device):
    v = torch.tensor(embed(feat, paths, device)).to(device)     # already normalised
    sims = v @ bank.T
    return sims.topk(min(k, bank.shape[0]), dim=1).values.mean(1).cpu().numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat, classes = load_feature_model(device)
    ob = torch.load(os.path.join(ROOT, "ood_bank.pt"), map_location=device, weights_only=False)
    bank = ob["bank"].float().to(device)
    thr, k = float(ob["threshold"]), int(ob["topk"])
    print(f"threshold (accept >=) = {thr:.3f}\n")

    # in-distribution: sample per class
    ind = []
    for c in classes:
        ind += sample_images(os.path.join(DATA, c), 40)
    ind_scores = score(feat, ind, bank, k, device)
    ind_acc = float((ind_scores >= thr).mean())
    print(f"IN-DIST real waste   : accepted {ind_acc*100:5.1f}%  "
          f"(mean sim {ind_scores.mean():.3f})   [want HIGH]")

    # OOD proxies
    for d in OOD_DIRS:
        paths = sample_images(os.path.join(ROOT, d), 120)
        if not paths:
            continue
        s = score(feat, paths, bank, k, device)
        rej = float((s < thr).mean())
        name = os.path.basename(d)
        print(f"OOD '{name:>7}'      : rejected {rej*100:5.1f}%  "
              f"(mean sim {s.mean():.3f})   [want HIGH rejection]")


if __name__ == "__main__":
    main()
