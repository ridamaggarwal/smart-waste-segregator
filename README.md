# Smart Waste Segregator

Hold a piece of waste up to a webcam. The app works out what it is and opens the right bin, following India's green, blue and red system. It can drive real bin lids through an Arduino, or run on its own as an on-screen demo.

<img src="docs/result.png" width="420" alt="The app identifying an item and opening the blue bin">

| Bin | For | What it recognises |
|---|---|---|
| Green | Wet waste | Food and other organic waste |
| Blue | Dry, recyclable waste | Cardboard, glass, metal, paper, plastic |
| Red | Hazardous waste | Batteries |

## Run it

You need Python 3.10 or newer and a webcam. The trained model is included.

```bash
git clone https://github.com/ridamaggarwal/smart-waste-segregator.git
cd smart-waste-segregator
pip install flask==3.0.2 numpy pillow onnxruntime pyserial
python app.py
```

Your browser opens at http://127.0.0.1:5000. Fill the box on screen with the item and hold it still for about 1.5 seconds.

Camera images are processed on your own computer and are not saved.

## How it decides

1. The browser crops the picture to the box on screen and sends it to the app twice a second.
2. A MobileNetV2 neural network identifies the item, and the item decides the bin.
3. The app compares the item with examples from its training data. If it looks too unfamiliar, it shows "Unrecognised" and does not sort it.
4. A bin opens only after three confident matches in a row, then closes by itself after four seconds.

## Accuracy

Measured on 2,209 images that were kept out of training:

| Measure | Result |
|---|---|
| Correct bin | 97% |
| Correct item | 89% |
| Batteries sent to the red bin (104 ordinary photos) | 93% |

Most mistakes are between materials that share the blue bin, such as cardboard and paper, so the item still ends up in the right place. The chart below comes from the original training version of the model, so its figures differ slightly.

![Table of actual items against the model's predictions](confusion_matrix.png)

These are dataset photos, so expect lower accuracy on a live webcam, especially with poor lighting or a small item. The best version of the model was also chosen using these same images, which makes the figures slightly optimistic.

## Connecting the bins

Upload `sketch_jul13a/sketch_jul13a.ino` to an Arduino and connect one servo per bin:

| Servo | Pin |
|---|---|
| Green | 9 |
| Blue | 10 |
| Red | 11 |

Plug the Arduino in before starting the app, which finds it automatically. Without one, it runs as an on-screen demo.

If your board isn't found, set `WASTE_PORT` to its port before starting the app. In PowerShell:

```powershell
$env:WASTE_PORT = "COM5"
python app.py
```

## Training your own model

The training images are not included. Put your own in `dataset/<item>/`, with one folder for each item, then run:

```bash
pip install -r requirements.txt
python train_model.py
python evaluate.py
python tools/build_ood.py
python tools/export_onnx.py
```

The included model was trained on about 11,000 images from public waste datasets, including TrashNet, TrashBox and Garbage Classification, plus photos of real batteries.
