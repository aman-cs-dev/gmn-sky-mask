#!/usr/bin/env python3
"""Score the small plain U-Nets (base 8, 16, 24, 32) and the current pretrained ResNet34 U-Net on all test pictures.
Runs with PyTorch on the CPU (the rms or tfconv environment). Nothing is converted here.

    python score_plain_models.py                 # cutoff 0.10
    python score_plain_models.py --cutoff 0.05

Looks for   ml_unet_1764/results_pretrained_s0/unet_1764_pretrained_s0.pt          (the current model, the reference)
            ml_unet_1764/results_plain<B>_s0/unet_1764_plain<B>_s0.pt  for B = 8, 16, 24, 32   (those that exist)
For each test set it prints: weights, approximate int8 size, pooled IoU, mean IoU per picture, precision, recall,
and the change in pooled IoU compared with the current model (the noise between two runs is about 0.01).
Test sets (pictures with an object in the mask are scored): known cameras = 117 held-out nights,
unseen cameras = big4_nov3 (38 pictures), older = the 144 older pictures. Same pictures and same mask rule as check_tflite.py.

NOTE: not tested yet (the small models were still training when this was written).
"""
import argparse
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
R = f"{HERE}/ml_unet_1764"

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", type=float, default=0.10)
args = ap.parse_args()


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Dropout2d(0.0))


class UNet(nn.Module):
    """the plain U-Net learned from scratch (same layout as in train_unet_1764.py)"""
    def __init__(self, cin=2, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([block(cin, c[0])] + [block(c[i], c[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([block(c[i] * 2, c[i]) for i in range(4)])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < 4:
                skips.append(x)
                x = nn.functional.max_pool2d(x, 2)
        for i in (3, 2, 1, 0):
            x = self.up[i](x)
            x = torch.cat([x, skips[i]], 1)
            x = self.dec[i](x)
        return self.out(x)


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


# ---- load every model that exists
models = {}
ref = f"{R}/results_pretrained_s0/unet_1764_pretrained_s0.pt"
assert os.path.exists(ref), f"reference model not found: {ref}"
net = ResNetUNet(); net.load_state_dict(torch.load(ref, map_location="cpu", weights_only=True)); models["current (ResNet34)"] = net.eval()
for b in (8, 16, 24, 32):
    p = f"{R}/results_plain{b}_s0/unet_1764_plain{b}_s0.pt"
    if os.path.exists(p):
        net = UNet(2, b); net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); models[f"plain base {b}"] = net.eval()
    else:
        print(f"(plain base {b}: {p} not found, skipped)")
for b in (16, 24):                                   # the distilled ones (trained to copy the current model), if they exist
    p = f"{R}/results_plain{b}_distill_s0/unet_1764_plain{b}_distill_s0.pt"
    if os.path.exists(p):
        net = UNet(2, b); net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); models[f"base {b} distilled"] = net.eval()
size = {m: sum(p.numel() for p in n.parameters()) for m, n in models.items()}
print(f"cutoff {args.cutoff} | models: {list(models)}")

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

t0 = time.time()
for sname, folders in sets.items():
    counts = {m: [] for m in models}
    for f in folders:
        flat = cv2.imread(f"{f}/flat.bmp", cv2.IMREAD_GRAYSCALE)
        truth = cv2.imread(f"{f}/mask.bmp", cv2.IMREAD_GRAYSCALE) < 128
        x = torch.from_numpy(make_input(flat))[None]
        for m, net in models.items():
            with torch.no_grad():
                prob = torch.sigmoid(net(x))[0, 0].numpy()
            pred = cv2.resize(prob, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR) >= args.cutoff
            counts[m].append((int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())))
    ref_name = "current (ResNet34)"
    use = [i for i, c in enumerate(counts[ref_name]) if c[0] + c[2] > 0]          # pictures with an object
    pooled = {}
    print(f"\n{sname}: {len(folders)} pictures, {len(use)} with an object")
    print(f"  {'model':20s}{'weights':>9s}{'int8 MB':>9s}{'pooled IoU':>11s}{'mean/picture':>13s}{'precision':>10s}{'recall':>8s}{'vs current':>12s}")
    for m in models:
        t = np.sum([counts[m][i] for i in use], axis=0)
        pooled[m] = t[0] / t.sum()
        mean_iou = np.mean([counts[m][i][0] / (counts[m][i][0] + counts[m][i][1] + counts[m][i][2]) for i in use])
        diff = "" if m == ref_name else f"{pooled[m] - pooled[ref_name]:+.4f}"
        print(f"  {m:20s}{size[m] / 1e6:8.2f}M{size[m] / 1e6 * 1.01:9.1f}{pooled[m]:11.4f}{mean_iou:13.4f}{t[0] / max(t[0] + t[1], 1):10.4f}{t[0] / max(t[0] + t[2], 1):8.4f}{diff:>12s}")
print(f"\ndone in {time.time() - t0:.0f} s")
