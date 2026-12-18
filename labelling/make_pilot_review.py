#!/usr/bin/env python3
"""Builds the review folder for the pilot flats (extra nights of cameras the models were trained on).

    .venv/bin/python make_pilot_review.py

For every camera/night in test_sets/pilot_nights it makes  test_sets/pilot_review/<camera>/<night>/{flat.bmp, mask.bmp}
where mask.bmp is the camera's existing training mask (the camera is fixed, so the same mask should fit).
It also writes, in results_pilot_review/:
  masks_clean/...        the same masks, so "Verified" (Enter) works without pressing S first
  label_priority.json    the pictures where the old mask fits worst come first in the editor
  heldout.json           one night per camera kept aside as a TEST night (chosen at random, fixed seed)
  pilot_checks.csv       per picture: how different the new flat is from the training flat, and how well the old mask fits (U-Net 1531)
Only these new folders are written; nothing existing is changed or overwritten (it stops if they already exist).
"""
import csv
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

ML = "/home/asharma/Desktop/ml_models"
PROJ = "/home/asharma/source/gmn_auto_mask"
R = os.environ.get("PILOT_ROUND", "")          # "" = round 1, "2" = round 2
NIGHTS = f"{ML}/test_sets/pilot_nights{R}"
TRAIN = f"{ML}/u_net/1531_images/final_dataset"     # the camera's original training flat + mask (all pilot cameras are in the 1531 set)
MODEL = f"{ML}/u_net/1531_images/ml_unet_1531/results_pretrained_s0/unet_1531_pretrained_s0.pt"
OUT = f"{ML}/test_sets/pilot_review{R}"
STATE = f"{PROJ}/results_pilot_review{R}"
CUT = 0.2
W, H = 512, 288

for p in (OUT, STATE):
    if os.path.exists(p):
        sys.exit(f"{p} already exists: remove it first if you want to rebuild")


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Dropout2d(0.0))


class ResNetUNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet34(weights=None)
        r.conv1 = nn.Conv2d(2, 64, 7, 2, 3, bias=False)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2); self.d4 = block(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.d3 = block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2);  self.d2 = block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2);   self.d1 = block(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2);   self.d0 = block(32, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        x = self.d4(torch.cat([self.up4(s4), s3], 1)); x = self.d3(torch.cat([self.up3(x), s2], 1))
        x = self.d2(torch.cat([self.up2(x), s1], 1)); x = self.d1(torch.cat([self.up1(x), s0], 1))
        return self.out(self.d0(self.up0(x)))


def make_input(f_small):
    x = f_small.astype(np.float32)
    return np.stack([x / 255 - 0.5, np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2])


net = ResNetUNet()
net.load_state_dict(torch.load(MODEL, map_location="cpu"))
net.eval()


def predict(flat):
    x = torch.from_numpy(make_input(cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)))[None]
    with torch.no_grad():
        p = torch.sigmoid(net(x))[0, 0].numpy()
    return cv2.resize(p, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR) >= CUT


cams = sorted(c for c in os.listdir(NIGHTS) if os.path.isdir(f"{NIGHTS}/{c}"))
rng = random.Random(7)
heldout, rows, entries = {}, [], []
for cam in cams:
    mpath, fpath = f"{TRAIN}/{cam}/mask.bmp", f"{TRAIN}/{cam}/flat.bmp"
    if not (os.path.exists(mpath) and os.path.exists(fpath)):
        print("no training folder for", cam, "- skipped"); continue
    mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
    train_flat = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    nights = sorted(n for n in os.listdir(f"{NIGHTS}/{cam}") if os.path.exists(f"{NIGHTS}/{cam}/{n}/flat.bmp"))
    heldout[cam] = rng.choice(nights)
    for n in nights:
        flat = cv2.imread(f"{NIGHTS}/{cam}/{n}/flat.bmp", cv2.IMREAD_GRAYSCALE)
        if flat.shape != mask.shape:
            print(f"{cam}/{n}: flat {flat.shape} differs from the mask {mask.shape} - skipped"); continue
        truth = mask < 128
        pred = predict(flat)
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        iou = tp / (tp + fp + fn) if (tp + fn) > 0 else None
        diff = float(np.abs(flat.astype(np.float32) - train_flat.astype(np.float32)).mean())
        corr = float(np.corrcoef(flat.ravel().astype(np.float32), train_flat.ravel().astype(np.float32))[0, 1])
        rel = f"{cam}/{n}"
        os.makedirs(f"{OUT}/{rel}"); os.makedirs(f"{STATE}/masks_clean/{rel}")
        shutil.copyfile(f"{NIGHTS}/{cam}/{n}/flat.bmp", f"{OUT}/{rel}/flat.bmp")
        shutil.copyfile(mpath, f"{OUT}/{rel}/mask.bmp")
        shutil.copyfile(mpath, f"{STATE}/masks_clean/{rel}/mask.bmp")
        rows.append([rel, cam, n, int(n == heldout[cam]), round(100 * truth.mean(), 2), round(diff, 2), round(corr, 4),
                     "" if iou is None else round(iou, 3)])
        entries.append((1.5 if iou is None else iou, rel))

entries.sort()
os.makedirs(STATE, exist_ok=True)
json.dump({"order": [e for _, e in entries]}, open(f"{STATE}/label_priority.json", "w"))
json.dump(heldout, open(f"{STATE}/heldout.json", "w"), indent=1, sort_keys=True)
with open(f"{STATE}/pilot_checks.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["picture", "camera", "night", "heldout_test_night", "object_percent", "mean_abs_diff_vs_training_flat", "correlation_vs_training_flat", "iou_old_mask_vs_unet1531"])
    w.writerows(rows)

d = np.array([r[5] for r in rows]); c = np.array([r[6] for r in rows])
print(f"{len(cams)} cameras, {len(rows)} pictures in {OUT}")
print(f"difference from the training flat: mean abs diff {d.min():.1f} .. {d.max():.1f} (median {np.median(d):.1f}); correlation {c.min():.3f} .. {c.max():.3f}")
print("pictures that look almost identical to the training flat (mean abs diff < 1.0):", [r[0] for r in rows if r[5] < 1.0] or "none")
ious = [r[7] for r in rows if r[7] != ""]
print(f"old mask vs U-Net 1531 on the new flats: median IoU {np.median(ious):.2f}; {sum(1 for x in ious if x < 0.5)} pictures under 0.5 (they come first in the editor)")
