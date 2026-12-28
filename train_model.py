"""
train_model.py — Smart Waste Segregator training (PyTorch / GPU).

Transfer learning on MobileNetV2 with two-phase training:
  Phase A: freeze the feature extractor, train the new classifier head.
  Phase B: unfreeze the last few blocks, fine-tune at a low LR.

Runs on the GPU (CUDA) automatically if available — much faster than CPU TF.

Dataset layout (ImageFolder):
    dataset/<class>/*.jpg   (classes auto-detected, sorted alphabetically)

Outputs:
    waste_model.pt       {state_dict, class_names}  (consumed by app.py)
    class_names.json     e.g. ["background","battery","biological",...]
    training_curve.png   accuracy curve

Usage:
    py train_model.py --data-dir dataset --epochs-head 8 --epochs-finetune 5
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TRAIN_TFM = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TFM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(num_classes, pretrained=True):
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = mobilenet_v2(weights=weights)
    m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    return m


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    torch.set_grad_enabled(train)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="dataset")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--epochs-head", type=int, default=8)
    p.add_argument("--epochs-finetune", type=int, default=5)
    p.add_argument("--finetune-blocks", type=int, default=4, help="last N feature blocks to unfreeze")
    p.add_argument("--ft-lr", type=float, default=1e-5, help="fine-tune learning rate (phase B)")
    p.add_argument("--battery-weight", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out-model", default="waste_model.pt")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # ---- data ----
    full_train = datasets.ImageFolder(args.data_dir, transform=TRAIN_TFM)
    full_eval = datasets.ImageFolder(args.data_dir, transform=EVAL_TFM)
    class_names = full_train.classes
    print("Classes:", class_names)

    n_val = int(len(full_train) * args.val_split)
    n_train = len(full_train) - n_val
    g = torch.Generator().manual_seed(args.seed)
    train_idx, val_idx = random_split(range(len(full_train)), [n_train, n_val], generator=g)
    train_ds = torch.utils.data.Subset(full_train, list(train_idx))
    val_ds = torch.utils.data.Subset(full_eval, list(val_idx))  # eval transforms, no aug

    dl_args = dict(batch_size=args.batch_size, num_workers=args.workers,
                   pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **dl_args)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_args)

    model = build_model(len(class_names)).to(device)

    # optional class weighting (battery is the safety-critical RED item)
    weights = torch.ones(len(class_names), device=device)
    if args.battery_weight != 1.0 and "battery" in class_names:
        weights[class_names.index("battery")] = args.battery_weight
        print(f"Class weighting: battery x{args.battery_weight}")
    criterion = nn.CrossEntropyLoss(weight=weights)

    hist = {"val_acc": [], "train_acc": []}
    best_acc, best_state = 0.0, None

    def evaluate_and_log(tag):
        nonlocal best_acc, best_state
        vloss, vacc = run_epoch(model, val_loader, device, criterion)
        hist["val_acc"].append(vacc)
        star = ""
        if vacc > best_acc:
            best_acc = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = "  <-- best, saved"
            torch.save({"state_dict": best_state, "class_names": class_names},
                       os.path.join(os.path.dirname(os.path.abspath(args.out_model)) or ".", args.out_model))
        print(f"  {tag}: val_acc {vacc:.4f}{star}")

    # ---- Phase A: train head, features frozen ----
    for param in model.features.parameters():
        param.requires_grad = False
    opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    print("\n=== Phase A: training classifier head (features frozen) ===")
    for e in range(args.epochs_head):
        tl, ta = run_epoch(model, train_loader, device, criterion, opt)
        hist["train_acc"].append(ta)
        print(f"Epoch {e+1}/{args.epochs_head}  train_acc {ta:.4f}  loss {tl:.4f}")
        evaluate_and_log(f"A{e+1}")

    # ---- Phase B: unfreeze last N blocks, fine-tune ----
    blocks = list(model.features.children())
    for blk in blocks[-args.finetune_blocks:]:
        for param in blk.parameters():
            param.requires_grad = True
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.ft_lr)
    print(f"\n=== Phase B: fine-tuning last {args.finetune_blocks} blocks (LR={args.ft_lr}) ===")
    for e in range(args.epochs_finetune):
        tl, ta = run_epoch(model, train_loader, device, criterion, opt)
        hist["train_acc"].append(ta)
        print(f"Epoch {e+1}/{args.epochs_finetune}  train_acc {ta:.4f}  loss {tl:.4f}")
        evaluate_and_log(f"B{e+1}")

    with open("class_names.json", "w") as f:
        json.dump(class_names, f)

    plt.figure(figsize=(8, 4.5))
    plt.plot(hist["train_acc"], label="train acc")
    plt.plot(hist["val_acc"], label="val acc")
    plt.axvline(args.epochs_head - 0.5, color="gray", ls="--", label="start fine-tune")
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Training")
    plt.tight_layout(); plt.savefig("training_curve.png", dpi=120)

    print("\n" + "=" * 48)
    print(f"  BEST VALIDATION ACCURACY: {best_acc * 100:.2f}%")
    print(f"  Saved {args.out_model} + class_names.json")
    print("=" * 48)


if __name__ == "__main__":
    main()
