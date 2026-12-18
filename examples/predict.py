#!/usr/bin/env python3
"""Make a mask from a flat with the small 4.4 MB model. Needs only: pip install numpy opencv-python ai-edge-litert

    python examples/predict.py examples/de000y_flat.bmp
    python examples/predict.py my_flat.bmp other_flat.bmp --out my_masks
    python examples/predict.py examples/de000y_flat.bmp --truth examples/de000y_true_mask.bmp     # also prints the IoU

For every flat it writes <name>_mask.bmp (black = object, white = sky, the RMS convention) and <name>_overlay.png
(the flat with the object painted red) into the folder --out (default: examples/output).
The model is models/unet_v2_small_4.4MB.tflite of this repository. A mask is a first draft: always check it by eye.
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rms"))
import AutoMask  # noqa: E402  (rms/AutoMask.py: builds the input, runs the TFLite model)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("flats", nargs="+", help="flat image(s): flat.bmp of a night, or any grayscale picture")
ap.add_argument("--out", default=os.path.join(HERE, "output"), help="folder for the results")
ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "unet_v2_small_4.4MB.tflite"))
ap.add_argument("--truth", help="a hand-made mask.bmp for the (first) flat: prints the IoU")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
for path in args.flats:
    flat = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if flat is None:
        sys.exit("cannot read the picture: " + path)
    mask = AutoMask.predictMask(flat, model_path=args.model)          # 0 = object, 255 = sky
    name = os.path.splitext(os.path.basename(path))[0]
    cv2.imwrite(os.path.join(args.out, name + "_mask.bmp"), mask)

    lo, hi = np.percentile(flat, 1), np.percentile(flat, 99.7)
    view = np.clip((flat.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    over = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    over[mask == 0] = (0.5 * over[mask == 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(os.path.join(args.out, name + "_overlay.png"), over)

    line = "{}: {:.1f}% of the picture is object".format(path, 100 * (mask == 0).mean())
    if args.truth and path == args.flats[0]:
        truth = cv2.imread(args.truth, cv2.IMREAD_GRAYSCALE) < 128
        pred = mask == 0
        line += ", IoU with the hand-made mask: {:.2f}".format((pred & truth).sum() / max((pred | truth).sum(), 1))
    print(line)
print("results in", os.path.abspath(args.out))
