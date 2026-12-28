"""
export_onnx.py — export the trained PyTorch model to ONNX + the OOD bank to .npz,
so the app can run inference with onnxruntime + numpy only (no torch/torchvision).
This is what makes the portable, no-prerequisites build small and reliable.

    py tools/export_onnx.py

Outputs: waste_model.onnx, ood_bank.npz
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import mobilenet_v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Wrapped(torch.nn.Module):
    """Returns (logits, penultimate-embedding) in one forward pass — the app
    needs logits for the class and the 1280-d embedding for OOD scoring."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.features(x)
        emb = torch.flatten(F.adaptive_avg_pool2d(f, 1), 1)   # [B,1280]
        return self.m.classifier(emb), emb


def main():
    ck = torch.load(os.path.join(ROOT, "waste_model.pt"), map_location="cpu", weights_only=False)
    class_names = ck["class_names"]
    m = mobilenet_v2(weights=None)
    m.classifier[1] = torch.nn.Linear(m.last_channel, len(class_names))
    m.load_state_dict(ck["state_dict"])
    m.eval()

    dummy = torch.zeros(1, 3, 224, 224)
    out = os.path.join(ROOT, "waste_model.onnx")
    torch.onnx.export(
        Wrapped(m), dummy, out,
        input_names=["input"], output_names=["logits", "embedding"],
        dynamic_axes={"input": {0: "b"}, "logits": {0: "b"}, "embedding": {0: "b"}},
        opset_version=17,
    )
    print(f"Exported {out}  (classes: {class_names})")

    # OOD bank -> npz
    ob = torch.load(os.path.join(ROOT, "ood_bank.pt"), map_location="cpu", weights_only=False)
    np.savez(os.path.join(ROOT, "ood_bank.npz"),
             bank=ob["bank"].cpu().numpy().astype(np.float32),
             threshold=np.float32(ob["threshold"]),
             topk=np.int64(ob.get("topk", 5)))
    print(f"Saved ood_bank.npz  ({ob['bank'].shape[0]} vectors, threshold {float(ob['threshold']):.3f})")


if __name__ == "__main__":
    main()
