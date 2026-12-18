#!/usr/bin/env python3
"""Score every TFLite version of the U-Net 1764 against the ground truth and against PyTorch, on all the test pictures.
Run in the conversion environment (tfconv).

    python check_tflite.py                    # all .tflite files in ml_unet_1764/tflite, cutoff 0.10
    python check_tflite.py --cutoff 0.05

For each test set and each model it prints: pooled IoU, mean IoU per picture, precision, recall (against the camera's mask),
and how well its mask agrees with the PyTorch mask (mean IoU between the two masks, share of pixels that differ).
Test sets (pictures with an object in the mask are scored):
  known cameras = the 117 held-out nights, unseen cameras = big4_nov3 (38 pictures), older = the 144 older pictures.
The mask is made the same way as in RMS: probability picture scaled up to the flat's size (bilinear), then cutoff.

NOTE: not tested yet.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

W, H = 512, 288
HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, "..", ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", type=float, default=0.10)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

WEIGHTS = f"{HERE}/ml_unet_1764/results_pretrained_s{args.seed}/unet_1764_pretrained_s{args.seed}.pt"
TFLITES = sorted(glob.glob(f"{HERE}/ml_unet_1764/tflite/unet_1764_pretrained_s{args.seed}_*.tflite"))
assert TFLITES, "no .tflite files found: run export_tflite.py first"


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


def make_input(flat):
    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.stack([small / 255 - 0.5, np.clip((small - small.mean()) / max(float(small.std()), 8.0), -4, 4) / 2])


net = ResNetUNet()
net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
net.eval()

from ai_edge_litert.interpreter import Interpreter          # noqa: E402


class Lite:
    def __init__(self, path):
        self.interp = Interpreter(model_path=path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.nchw = tuple(self.inp["shape"]) == (1, 2, H, W)

    def __call__(self, x):
        data = x[None] if self.nchw else np.transpose(x, (1, 2, 0))[None]
        self.interp.set_tensor(self.inp["index"], data.astype(self.inp["dtype"]))
        self.interp.invoke()
        return np.squeeze(self.interp.get_tensor(self.out["index"])).astype(np.float32)


models = {"PyTorch": None}
for p in TFLITES:
    models[os.path.basename(p).replace(f"unet_1764_pretrained_s{args.seed}_", "").replace(".tflite", "")] = Lite(p)

# ---- the pictures
sets = {"known cameras (117 nights)": [], "unseen cameras (38 pictures)": [], "older 144 pictures": []}
for d in (f"{ML}/test_sets/pilot_heldout", f"{ML}/test_sets/pilot_heldout2"):
    sets["known cameras (117 nights)"] += [f"{d}/{n}" for n in sorted(os.listdir(d)) if os.path.exists(f"{d}/{n}/flat.bmp")]
u = f"{ML}/test_sets/big4_nov3"
for cam in sorted(os.listdir(u)):
    for night in sorted(os.listdir(f"{u}/{cam}")):
        if os.path.exists(f"{u}/{cam}/{night}/flat.bmp") and os.path.exists(f"{u}/{cam}/{night}/mask.bmp"):
            sets["unseen cameras (38 pictures)"].append(f"{u}/{cam}/{night}")
d = f"{ML}/test_sets/recent_144_reviewed"
sets["older 144 pictures"] = [f"{d}/{n}" for n in sorted(os.listdir(d)) if os.path.exists(f"{d}/{n}/flat.bmp")]

print(f"cutoff {args.cutoff} | models: {list(models)}")
t0 = time.time()
for sname, folders in sets.items():
    counts = {m: [] for m in models}          # per picture: (correct, extra, missed)
    agree = {m: [] for m in models}           # per picture: (IoU with the PyTorch mask, share of pixels that differ)
    for f in folders:
        flat = cv2.imread(f"{f}/flat.bmp", cv2.IMREAD_GRAYSCALE)
        truth = cv2.imread(f"{f}/mask.bmp", cv2.IMREAD_GRAYSCALE) < 128
        x = make_input(flat)
        masks = {}
        for m, lite in models.items():
            if lite is None:
                with torch.no_grad():
                    prob = torch.sigmoid(net(torch.from_numpy(x)[None]))[0, 0].numpy()
            else:
                prob = lite(x)
            prob = cv2.resize(prob, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR)
            masks[m] = prob >= args.cutoff
        for m, pred in masks.items():
            counts[m].append((int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())))
            ref = masks["PyTorch"]
            union = (pred | ref).sum()
            agree[m].append((1.0 if union == 0 else (pred & ref).sum() / union, (pred != ref).mean()))      # both masks empty = identical
    use = [i for i, c in enumerate(counts["PyTorch"]) if c[0] + c[2] > 0]            # pictures with an object
    print(f"\n{sname}: {len(folders)} pictures, {len(use)} with an object")
    print(f"  {'model':10s}{'pooled IoU':>11s}{'mean/picture':>13s}{'precision':>10s}{'recall':>8s}{'mask IoU vs PyTorch':>21s}{'pixels that differ':>20s}")
    for m in models:
        t = np.sum([counts[m][i] for i in use], axis=0)
        mean_iou = np.mean([counts[m][i][0] / (counts[m][i][0] + counts[m][i][1] + counts[m][i][2]) for i in use])
        a = np.array(agree[m])
        print(f"  {m:10s}{t[0] / t.sum():11.4f}{mean_iou:13.4f}{t[0] / max(t[0] + t[1], 1):10.4f}{t[0] / max(t[0] + t[2], 1):8.4f}"
              f"{a[:, 0].mean():21.4f}{100 * a[:, 1].mean():19.4f}%")
print(f"\ndone in {time.time() - t0:.0f} s")
