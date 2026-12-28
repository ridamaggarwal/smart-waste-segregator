"""
app.py — Smart Waste Segregator backend (Phase 1: software only).

Endpoints:
    GET  /              serves the frontend
    GET  /status        {mode, classes} — tells the UI if it's mock or model
    POST /predict       {image: <base64 data-url>} -> {class, confidence, all_class_confidences}
    POST /trigger-sort  {class} -> logs the (stub) servo rotation
    POST /confirm-drop  {} -> resets server-side state to idle

Model vs mock mode:
    If waste_model.keras exists, real MobileNetV2 inference is used.
    Otherwise the backend runs in MOCK mode: a dominant-colour heuristic so you
    can test the full webcam/state-machine/servo pipeline before the model is
    trained (hold up green / blue / red paper or objects).
"""

import base64
import io
import json
import logging
import os
import sys
import threading

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

from hardware import HardwareController

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

# Resolve resources relative to the bundle when frozen by PyInstaller, else the
# source dir — so templates/static/model files are found in every launch mode.
if getattr(sys, "frozen", False):
    BASE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    BASE = os.path.dirname(os.path.abspath(__file__))


def _res(name):
    return os.path.join(BASE, name)


DEFAULT_CLASSES = ["biological", "cardboard", "glass", "metal", "paper", "plastic",
                   "battery", "electronics", "medical", "background"]
IMG_SIZE = (224, 224)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# The model predicts the ITEM; the sorting BIN is derived from it.
ITEM_TO_BIN = {
    "biological": "green",
    "cardboard": "blue", "glass": "blue", "metal": "blue", "paper": "blue", "plastic": "blue",
    "battery": "red", "electronics": "red", "medical": "red",   # RED = hazardous / e-waste / sanitary
    "background": "background",
}


def bin_of(item):
    return ITEM_TO_BIN.get(item, "background")

app = Flask(__name__, template_folder=_res("templates"), static_folder=_res("static"))

# Phase 2: Auto-detect Arduino serial port (set WASTE_PORT, e.g. COM5, to choose one)
hardware = HardwareController(port=os.environ.get("WASTE_PORT") or "AUTO")

# ---------------------------------------------------------------------------
# Model loading. Prefers ONNX (onnxruntime, no torch) for the portable build;
# falls back to a PyTorch checkpoint on a dev machine; else a mock colour model.
# ---------------------------------------------------------------------------
BACKEND = None            # "onnx" | "torch" | None(mock)
ONNX_SESS = None
_torch_model = None
_torch_tfm = None
DEVICE = "cpu"
OOD_BANK = None           # [N,1280] L2-normalised
OOD_THRESH = 0.0
OOD_TOPK = 5
CLASS_NAMES = DEFAULT_CLASSES
MODE = "mock"


def _load_classes():
    if os.path.exists(_res("class_names.json")):
        with open(_res("class_names.json")) as f:
            return json.load(f)
    return DEFAULT_CLASSES


def _load_ood_npz():
    global OOD_BANK, OOD_THRESH, OOD_TOPK
    p = _res("ood_bank.npz")
    if not os.path.exists(p):
        log.warning("No ood_bank.npz — OOD rejection disabled.")
        return
    d = np.load(p)
    bank = d["bank"].astype(np.float32)
    bank /= (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-9)   # ensure normalised
    OOD_BANK = bank
    OOD_TOPK = int(d["topk"])
    base = float(d["threshold"])
    # Bank is built from dataset images; LIVE webcam items score lower (domain gap),
    # so lower the studio-calibrated threshold. Tune with WASTE_OOD (0 = off).
    OOD_THRESH = float(os.environ.get("WASTE_OOD", base - 0.22))
    log.info("OOD bank: %d vectors, accept>=%.3f (bank p5=%.3f; WASTE_OOD to tune, 0=off)",
             OOD_BANK.shape[0], OOD_THRESH, base)


try:
    if os.path.exists(_res("waste_model.onnx")):
        import onnxruntime as ort
        ONNX_SESS = ort.InferenceSession(_res("waste_model.onnx"),
                                         providers=["CPUExecutionProvider"])
        CLASS_NAMES = _load_classes()
        _load_ood_npz()
        BACKEND, MODE = "onnx", "model"
        log.info("Loaded waste_model.onnx (onnxruntime, CPU) | classes=%s", CLASS_NAMES)
    elif os.path.exists(_res("waste_model.pt")):
        import torch
        from torchvision import transforms
        from torchvision.models import mobilenet_v2
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(_res("waste_model.pt"), map_location=DEVICE, weights_only=False)
        CLASS_NAMES = ckpt["class_names"]
        _torch_model = mobilenet_v2(weights=None)
        _torch_model.classifier[1] = torch.nn.Linear(_torch_model.last_channel, len(CLASS_NAMES))
        _torch_model.load_state_dict(ckpt["state_dict"])
        _torch_model.eval().to(DEVICE)
        _torch_tfm = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(list(MEAN), list(STD)),
        ])
        if os.path.exists(_res("ood_bank.pt")):
            ob = torch.load(_res("ood_bank.pt"), map_location="cpu", weights_only=False)
            OOD_BANK = ob["bank"].cpu().numpy().astype(np.float32)
            OOD_BANK /= (np.linalg.norm(OOD_BANK, axis=1, keepdims=True) + 1e-9)
            OOD_TOPK = int(ob.get("topk", 5))
            OOD_THRESH = float(os.environ.get("WASTE_OOD", float(ob["threshold"]) - 0.22))
        BACKEND, MODE = "torch", "model"
        log.info("Loaded waste_model.pt (torch on %s) | classes=%s", DEVICE, CLASS_NAMES)
    else:
        log.warning("No model found -> MOCK mode (colour heuristic).")
except Exception as e:  # noqa: BLE001
    log.exception("Model load failed, falling back to MOCK mode: %s", e)
    BACKEND, MODE = None, "mock"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def decode_image(data_url: str) -> Image.Image:
    """Decode a base64 data URL (or bare base64) into an RGB PIL image."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _build_result(item_conf: dict):
    """Given per-ITEM confidences, build the full response: top item + its bin.

    The bin follows the single most-confident ITEM (not the summed bin score).
    Summing biased results toward BLUE, which has 5 items (cardboard/glass/metal/
    paper/plastic) vs 1 each for RED (battery) and GREEN (biological) — so a
    battery could lose to blue's combined materials. Following the top item is
    unbiased, and blue still stays stable when glass<->plastic flicker because
    whichever is on top still maps to blue."""
    top_item = max(item_conf, key=item_conf.get)
    bin_conf = {"green": 0.0, "blue": 0.0, "red": 0.0, "background": 0.0}
    for name, p in item_conf.items():
        bin_conf[bin_of(name)] += p
    top_bin = bin_of(top_item)
    return {
        "item": top_item,
        "item_confidence": float(item_conf[top_item]),
        # 'class'/'confidence' are the BIN — the frontend stability logic keys on these.
        "class": top_bin,
        "confidence": float(bin_conf[top_bin]),
        "all_class_confidences": {k: float(v) for k, v in item_conf.items()},
        "bin_confidences": bin_conf,
        "ood_score": 1.0,
        "is_known": True,     # predict_model overrides with the real OOD verdict
    }


# Serialise GPU inference; the dev server is threaded and a judge + presenter
# could overlap requests.
_infer_lock = threading.Lock()


def _preprocess_np(img: Image.Image):
    a = np.asarray(img.resize((224, 224)), np.float32) / 255.0   # HWC
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1)[None].astype(np.float32)          # [1,3,224,224]


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _ood_score(emb):
    """emb: 1-D numpy embedding. Returns (score, is_known)."""
    if OOD_BANK is None:
        return 1.0, True
    e = emb / (np.linalg.norm(emb) + 1e-9)
    sims = OOD_BANK @ e
    k = min(OOD_TOPK, sims.shape[0])
    score = float(np.sort(sims)[-k:].mean())
    return score, bool(score >= OOD_THRESH)


def predict_model(img: Image.Image):
    with _infer_lock:
        if BACKEND == "onnx":
            logits, emb = ONNX_SESS.run(None, {"input": _preprocess_np(img)})
            probs = _softmax(logits[0])
            ood_score, is_known = _ood_score(emb[0])
        else:  # torch (dev machine)
            import torch
            import torch.nn.functional as F
            x = _torch_tfm(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                feats = torch.flatten(F.adaptive_avg_pool2d(_torch_model.features(x), 1), 1)
                probs = torch.softmax(_torch_model.classifier(feats), dim=1)[0].cpu().numpy()
            ood_score, is_known = _ood_score(feats[0].cpu().numpy())
    item_conf = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    result = _build_result(item_conf)
    result["ood_score"] = ood_score
    result["is_known"] = bool(is_known)
    return result


def predict_mock(img: Image.Image):
    """Dominant-colour heuristic so the pipeline is testable without a model.
    Maps colour -> a representative item so the response shape matches the model."""
    small = np.asarray(img.resize((64, 64)), dtype=np.float32)
    r, g, b = (small[..., c].mean() for c in range(3))
    total = r + g + b + 1e-6
    scores = {"biological": g / total, "plastic": b / total, "battery": r / total}
    dominant = max(scores, key=scores.get)
    dom_share = scores[dominant]
    channel_spread = max(r, g, b) - min(r, g, b)

    item_conf = {k: 0.0 for k in DEFAULT_CLASSES}
    if channel_spread < 25 or dom_share < 0.38:
        item_conf["background"] = float(min(0.99, 0.6 + (25 - min(channel_spread, 25)) / 60.0))
    else:
        conf = float(np.clip((dom_share - 0.33) / (0.55 - 0.33), 0, 1) * 0.49 + 0.5)
        item_conf[dominant] = conf
        item_conf["background"] = 1.0 - conf
    return _build_result(item_conf)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", mode=MODE, classes=CLASS_NAMES, item_to_bin=ITEM_TO_BIN)


@app.route("/status")
def status():
    return jsonify({"mode": MODE, "classes": CLASS_NAMES, "item_to_bin": ITEM_TO_BIN})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    if not image_data:
        return jsonify({"error": "missing 'image'"}), 400
    try:
        img = decode_image(image_data)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"bad image: {e}"}), 400

    result = predict_model(img) if MODE == "model" else predict_mock(img)
    return jsonify(result)


@app.route("/trigger-sort", methods=["POST"])
def trigger_sort():
    data = request.get_json(silent=True) or {}
    cls = (data.get("class") or "").lower()
    if cls not in ("green", "blue", "red"):
        return jsonify({"ok": False, "error": f"invalid class '{cls}'"}), 400
    result = hardware.open_bin(cls)
    return jsonify(result)


@app.route("/confirm-drop", methods=["POST"])
def confirm_drop():
    result = hardware.close_all()
    log.info("Confirm-drop received -> closing bin, resetting to idle.")
    result["ok"] = True
    result["idle"] = True
    return jsonify(result)


if __name__ == "__main__":
    # Debugger OFF by default: clean single model load, faster start, no debugger
    # exposed during the demo. Set WASTE_DEBUG=1 only for development.
    debug = os.environ.get("WASTE_DEBUG", "0") == "1"
    url = "http://127.0.0.1:5000"
    log.info("=" * 56)
    log.info("  Smart Waste Segregator ready in %s mode.", MODE.upper())
    log.info("  Opening  %s  in your browser…", url)
    log.info("  (keep this window open; close it to stop the app)")
    log.info("=" * 56)
    # Auto-open the browser a moment after the server starts (so double-clicking
    # the packaged .exe "just works"). Skipped in debug to avoid the reloader
    # opening it twice.
    if not debug:
        import threading
        import webbrowser
        threading.Timer(1.8, lambda: webbrowser.open(url)).start()
    # threaded=True so /predict polls don't block each other.
    app.run(host="127.0.0.1", port=5000, debug=debug, threaded=True, use_reloader=debug)
