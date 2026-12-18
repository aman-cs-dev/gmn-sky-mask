#!/usr/bin/env python3
"""Builds the folder for reviewing the week-of-flats test cameras in the mask editor.

    .venv/bin/python make_week_review.py

For every camera in test_sets/week_flats it makes  week_review/<camera>/<night>/{flat.bmp, mask.bmp}  for each night,
plus  week_review/<camera>/00_median/  whose flat is the pixel-wise median of the camera's nights (it sorts first).
The mask starts as the camera's existing mask (your reviewed one, Denis's one for au004w-z / gl0011, or none = draw it).
It also pre-fills results_week_review/masks_clean/ so "Verified" (Enter) works without pressing S first.
Only these two new folders are written; nothing existing is changed or overwritten (it stops if they already exist).
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np

ML = "/home/asharma/Desktop/ml_models"
PROJ = "/home/asharma/source/gmn_auto_mask"
WEEK = f"{ML}/test_sets/week_flats"
REVIEWED = f"{PROJ}/results_test_unseen/final_dataset"      # your reviewed masks: <camera>_<date>/mask.bmp
EXTRA = {"au004w": f"{ML}/test_sets/au004_candidates/au004w", "au004x": f"{ML}/test_sets/au004_candidates/au004x",
         "au004y": f"{ML}/test_sets/au004_candidates/au004y", "au004z": f"{ML}/test_sets/au004_candidates/au004z",
         "gl0011": f"{ML}/test_candidates/gl0011_20261112"}    # Denis's masks, still to review
OUT = f"{ML}/test_sets/week_review"
STATE = f"{PROJ}/results_week_review"
FIRST = ["au004w", "au004x", "au004y", "au004z", "gl0011"]    # the cameras that still need a real review come first in the editor

for p in (OUT, STATE):
    if os.path.exists(p):
        sys.exit(f"{p} already exists: remove it first if you want to rebuild")

reviewed = {n.split("_")[0]: f"{REVIEWED}/{n}" for n in os.listdir(REVIEWED) if os.path.isdir(f"{REVIEWED}/{n}")}
mask_src = {}
for cam in sorted(os.listdir(WEEK)):
    for src in (reviewed.get(cam), EXTRA.get(cam)):
        if src and os.path.exists(f"{src}/mask.bmp"):
            mask_src[cam] = f"{src}/mask.bmp"
            break

cams = sorted(c for c in os.listdir(WEEK) if os.path.isdir(f"{WEEK}/{c}"))
entries, no_mask, bad = [], [], []
for cam in cams:
    nights = sorted(n for n in os.listdir(f"{WEEK}/{cam}") if os.path.exists(f"{WEEK}/{cam}/{n}/flat.bmp"))
    flats = {n: cv2.imread(f"{WEEK}/{cam}/{n}/flat.bmp", cv2.IMREAD_GRAYSCALE) for n in nights}
    shapes = {f.shape for f in flats.values()}
    if len(shapes) != 1:
        bad.append((cam, shapes))
        continue
    shape = shapes.pop()
    mask = None
    if cam in mask_src:
        mask = cv2.imread(mask_src[cam], cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != shape:
            bad.append((cam, f"mask {None if mask is None else mask.shape} vs flat {shape}"))
            mask = None
    if mask is None:
        no_mask.append(cam)
    items = {"00_median": np.median(np.stack(list(flats.values())), axis=0).astype(np.uint8)}
    items.update(flats)
    for name, flat in items.items():
        rel = f"{cam}/{name}"
        os.makedirs(f"{OUT}/{rel}")
        cv2.imwrite(f"{OUT}/{rel}/flat.bmp", flat)
        if mask is not None:
            cv2.imwrite(f"{OUT}/{rel}/mask.bmp", mask)
            os.makedirs(f"{STATE}/masks_clean/{rel}")
            cv2.imwrite(f"{STATE}/masks_clean/{rel}/mask.bmp", mask)
        entries.append(rel)

order = [e for c in FIRST for e in entries if e.startswith(c + "/")]
os.makedirs(STATE, exist_ok=True)
json.dump({"order": order}, open(f"{STATE}/label_priority.json", "w"))
print(f"{len(cams)} cameras, {len(entries)} entries (each camera: 00_median + its nights) in {OUT}")
print("cameras with NO mask to start from (you draw it):", no_mask or "none")
print("skipped / problems:", bad or "none")
