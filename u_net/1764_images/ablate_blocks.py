#!/usr/bin/env python3
"""Which blocks of the current U-Net (ResNet34 encoder) matter least? No training: blocks are skipped and the masks are re-scored.

    python ablate_blocks.py                 # cutoff 0.10

1) SINGLE: skip one residual block at a time (13 blocks can be skipped without changing any shape) and print the IoU.
2) CUMULATIVE: skip the blocks in order of least harm (from 1), one more each step, and print the weights left and the IoU.
Scored on the known cameras (117 held-out nights) and the unseen cameras (38 pictures), pooled IoU of the pictures that have an object.
Nothing is saved or changed. Run it in the rms or the .venv environment (PyTorch on the CPU, about 10 minutes).

NOTE: not tested yet. A model with blocks skipped is not retrained here; fine-tuning would normally win back part of the loss.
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

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", type=float, default=0.10)
args = ap.parse_args()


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


ref = f"{HERE}/ml_unet_1764/results_pretrained_s0/unet_1764_pretrained_s0.pt"
state = torch.load(ref, map_location="cpu", weights_only=True)

# the blocks that can be skipped: every block except the first of layer2, layer3 and layer4 (those change the number of channels)
SKIPPABLE = [("l1", 0), ("l1", 1), ("l1", 2), ("l2", 1), ("l2", 2), ("l2", 3)] + [("l3", i) for i in range(1, 6)] + [("l4", 1), ("l4", 2)]


def build(skipped):
    net = ResNetUNet()
    net.load_state_dict(state)
    for layer, i in skipped:
        getattr(net, layer)[i] = nn.Identity()
    return net.eval()


def n_weights(net):
    return sum(p.numel() for p in net.parameters())


# ---- the pictures (inputs and masks are prepared once)
pics = []
for d in (f"{ML}/test_sets/pilot_heldout", f"{ML}/test_sets/pilot_heldout2"):
    pics += [("known", f"{d}/{n}") for n in sorted(os.listdir(d)) if os.path.exists(f"{d}/{n}/flat.bmp")]
u = f"{ML}/test_sets/big4_nov3"
for cam in sorted(os.listdir(u)):
    for night in sorted(os.listdir(f"{u}/{cam}")):
        if os.path.exists(f"{u}/{cam}/{night}/flat.bmp") and os.path.exists(f"{u}/{cam}/{night}/mask.bmp"):
            pics.append(("unseen", f"{u}/{cam}/{night}"))
data = []
for s, f in pics:
    flat = cv2.imread(f"{f}/flat.bmp", cv2.IMREAD_GRAYSCALE)
    truth = cv2.imread(f"{f}/mask.bmp", cv2.IMREAD_GRAYSCALE) < 128
    if truth.sum() > 0:                                   # pictures with an object in the mask
        data.append((s, torch.from_numpy(make_input(flat))[None], truth))
print(f"{sum(s == 'known' for s, _, _ in data)} known + {sum(s == 'unseen' for s, _, _ in data)} unseen pictures with an object | cutoff {args.cutoff}")


def score(net):
    """pooled IoU on the known and on the unseen pictures"""
    t = {"known": np.zeros(3), "unseen": np.zeros(3)}
    for s, x, truth in data:
        with torch.no_grad():
            p = torch.sigmoid(net(x))[0, 0].numpy()
        pred = cv2.resize(p, (truth.shape[1], truth.shape[0]), interpolation=cv2.INTER_LINEAR) >= args.cutoff
        t[s] += (int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum()))
    return {s: v[0] / v.sum() for s, v in t.items()}


t0 = time.time()
full = build([])
base = score(full)
W0 = n_weights(full)
print(f"\nFULL model: {W0 / 1e6:.2f} M weights | known {base['known']:.4f} | unseen {base['unseen']:.4f}   ({time.time() - t0:.0f} s)")

print("\n1) SINGLE: skip one block at a time")
print(f"  {'block':10s}{'weights removed':>16s}{'known IoU':>11s}{'change':>9s}{'unseen IoU':>11s}{'change':>9s}")
single = {}
for blk in SKIPPABLE:
    net = build([blk])
    sc = score(net)
    single[blk] = sc
    print(f"  {blk[0] + '[' + str(blk[1]) + ']':10s}{(W0 - n_weights(net)) / 1e6:15.2f}M{sc['known']:11.4f}{sc['known'] - base['known']:+9.4f}{sc['unseen']:11.4f}{sc['unseen'] - base['unseen']:+9.4f}")

# order: the block whose removal hurts least first (known and unseen change added up)
order = sorted(SKIPPABLE, key=lambda b: -((single[b]['known'] - base['known']) + (single[b]['unseen'] - base['unseen'])))
print("\n2) CUMULATIVE: skip the blocks in order of least harm, one more each step")
print(f"  {'step':>4s} {'skipped now':12s}{'weights left':>13s}{'int8 MB~':>9s}{'known IoU':>11s}{'change':>9s}{'unseen IoU':>11s}{'change':>9s}")
skipped = []
for k, blk in enumerate(order, 1):
    skipped.append(blk)
    net = build(skipped)
    sc = score(net)
    w = n_weights(net)
    print(f"  {k:4d} {blk[0] + '[' + str(blk[1]) + ']':12s}{w / 1e6:12.2f}M{w / 1e6:9.1f}{sc['known']:11.4f}{sc['known'] - base['known']:+9.4f}{sc['unseen']:11.4f}{sc['unseen'] - base['unseen']:+9.4f}")
print(f"\ndone in {time.time() - t0:.0f} s")
