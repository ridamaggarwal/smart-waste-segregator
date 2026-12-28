"""
capture_photos.py — capture REAL webcam frames of an item from ALL angles.

This is the fix for "works from some angles, fails from others": the model can
only recognise viewpoints it has seen. Hold the item in the box and SLOWLY
rotate/tilt it through every side while frames auto-capture.

Saves to  captures/<class>/  (persistent — survives re-running sort_datasets,
which pulls this folder back in and oversamples battery captures).

Usage:
    py tools/capture_photos.py battery            # then rotate ALL your batteries
    py tools/capture_photos.py battery --count 200
    py tools/capture_photos.py background         # your empty demo view

Controls:  SPACE pause/resume auto-capture · Q/Esc quit (auto-stops at --count)
"""

import argparse
import os
import time

import cv2

VALID = {"biological", "cardboard", "glass", "metal", "paper", "plastic", "battery", "background"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cls", choices=sorted(VALID))
    ap.add_argument("--count", type=int, default=150, help="frames to grab, then stop")
    ap.add_argument("--interval", type=float, default=0.15, help="seconds between auto-captures")
    args = ap.parse_args()

    out = os.path.join(ROOT, "captures", args.cls)
    os.makedirs(out, exist_ok=True)
    start = len([f for f in os.listdir(out) if f.startswith("cap_")])

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("ERROR: cannot open webcam.")
        return

    n = start
    target = start + args.count
    auto = True
    last = 0.0
    print(f"Capturing '{args.cls}' -> {out}")
    print("SLOWLY rotate/tilt the item to show ALL sides. SPACE=pause, Q=quit.")

    while n < target:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        view = frame.copy()
        # centre guide box (align the item here)
        s = int(min(h, w) * 0.55)
        x0, y0 = (w - s) // 2, (h - s) // 2
        cv2.rectangle(view, (x0, y0), (x0 + s, y0 + s), (0, 220, 120), 2)
        done = n - start
        cv2.putText(view, f"{args.cls}  {done}/{args.count}  {'AUTO' if auto else 'PAUSED'}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 120), 2)
        cv2.putText(view, "rotate the item slowly - show every side/end",
                    (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        # progress bar
        pw = int((w - 24) * min(1.0, done / max(1, args.count)))
        cv2.rectangle(view, (12, h - 40), (12 + pw, h - 32), (0, 220, 120), -1)
        cv2.imshow("capture — rotate the item — SPACE/Q", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == ord(" "):
            auto = not auto

        if auto and time.time() - last >= args.interval:
            # Save ONLY the box region (matches the app's 0.62 reticle crop) so the
            # training image is the object, not the room/shirt behind it.
            cs = int(min(h, w) * 0.62)
            cx, cy = w // 2, h // 2
            crop = frame[cy - cs // 2:cy + cs // 2, cx - cs // 2:cx + cs // 2]
            cv2.imwrite(os.path.join(out, f"cap_{n:05d}.jpg"), crop)
            n += 1
            last = time.time()

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {n - start} frames to {out}  (total now {n})")
    print("Next:  py tools/sort_datasets.py   then   py train_model.py --battery-weight 2.5")


if __name__ == "__main__":
    main()
