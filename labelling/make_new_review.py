#!/usr/bin/env python3
"""Prepares the mask editor for the new-camera flats (test_sets/new_flats_dec17, one flat per new camera).

    python make_new_review.py

The flats are NOT copied: the editor opens test_sets/new_flats_dec17 directly and never changes it.
Only a small new folder is written, results_new_review_dec17/:
  masks_clean/<camera>/<night>/mask.bmp   the mask that came with the archive (if it has an object in it), so "Verified" (Enter) works
  label_priority.json                     the cameras that HAVE a mask to review come first (marked with a star), then the ones you draw
Cameras with no mask, or with an empty mask (all sky), are not pre-filled: the editor starts them blank and you draw the mask.
Nothing is started from a model's output, so the finished masks are fair to use as a test for any model.
It stops if results_new_review_dec17 already exists.
"""
import json
import os
import sys

import cv2
import numpy as np

ML = "/home/asharma/Desktop/ml_models"
SRC = f"{ML}/test_sets/new_flats_dec17"
STATE = "/home/asharma/source/gmn_auto_mask/results_new_review_dec17"
if os.path.exists(STATE):
    sys.exit(f"{STATE} already exists: remove it first if you want to rebuild")

review, draw, problems = [], [], []
for cam in sorted(d for d in os.listdir(SRC) if os.path.isdir(f"{SRC}/{d}")):
    for night in sorted(os.listdir(f"{SRC}/{cam}")):
        rel = f"{cam}/{night}"
        fp, mp = f"{SRC}/{rel}/flat.bmp", f"{SRC}/{rel}/mask.bmp"
        if not os.path.exists(fp):
            continue
        flat = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if os.path.exists(mp) else None
        if flat is None:
            problems.append((rel, "flat.bmp can not be read"))
            continue
        if mask is None or mask.shape != flat.shape:
            if mask is not None:
                problems.append((rel, f"mask {mask.shape} does not fit flat {flat.shape}: ignored"))
            draw.append(rel)
            continue
        if (mask < 128).sum() == 0:                       # empty mask (all sky): nothing to verify, draw it
            draw.append(rel)
            continue
        os.makedirs(f"{STATE}/masks_clean/{rel}")
        cv2.imwrite(f"{STATE}/masks_clean/{rel}/mask.bmp", np.where(mask >= 128, 255, 0).astype(np.uint8))   # strict 0 / 255
        review.append(rel)

os.makedirs(STATE, exist_ok=True)
json.dump({"order": review}, open(f"{STATE}/label_priority.json", "w"))
print(f"{len(review) + len(draw)} flats: {len(review)} with a mask to review (they come first, starred), {len(draw)} to draw")
print("to draw:", ", ".join(d.split("/")[0] for d in draw))
print("problems:", problems or "none")
print(f"written: {STATE}")
