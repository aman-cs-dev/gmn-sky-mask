#!/usr/bin/env python3
"""Score the input-channel experiment: base 24 distilled with different input channels, at many cutoffs, on all test pictures.
Runs with PyTorch on the CPU (rms environment), about 3 minutes. Nothing is converted or saved.

    python score_channels.py                    # all cutoffs
    python score_channels.py --limit 10         # quick test: 10 pictures per test set

Models (each one is used only if its file exists):
  current          = the ResNet34 U-Net (24.7 MB), the reference
  12 s0 / 12 s1    = base 24 distilled, input: brightness + standardized brightness   (today's input; the baseline)
  2X s0 / 2X s1    = base 24 distilled, input: standardized brightness + X
  X s0 / X s1      = base 24 distilled, input: X only
X = black top-hat = (closing of the picture with a 121 x 121 square window) - picture, divided by 128, clipped to 0 .. 1.5.
Test sets (pictures with an object in the mask are scored): known cameras = 117 held-out nights, unseen cameras = big4_nov3 (38 pictures),
older = the 144 older pictures. Pooled IoU = all dots of all pictures together. Run-to-run noise between two seeds is about 0.01.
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
K_WIN = 121
CUTS = [0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, "..", ".."))
R = f"{HERE}/ml_unet_1764"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0, help="only the first N pictures of each test set (quick test)")
ap.add_argument("--only", choices=["all", "new"], default="all", help="'new' = only the 79 new cameras of December (test_sets/new_cameras_dec17)")
args = ap.parse_args()


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Dropout2d(0.0))


class UNet(nn.Module):
    def __init__(self, cin=2, base=24):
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


_SE = cv2.getStructuringElement(cv2.MORPH_RECT, (K_WIN, K_WIN))


def channels(small_u8):
    """the three channels of one picture (small_u8 = the flat resized to 512 x 288, uint8); same formulas as in the training script"""
    x = small_u8.astype(np.float32)
    ch1 = x / 255 - 0.5
    ch2 = np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2
    chx = np.clip((cv2.morphologyEx(x, cv2.MORPH_CLOSE, _SE) - x) / 128, 0, 1.5)
    return ch1, ch2, chx


def model_input(kind, ch):
    ch1, ch2, chx = ch
    return {"12": [ch1, ch2], "2X": [ch2, chx], "X": [chx], "teacher": [ch1, ch2]}[kind]


# ---- the models that exist
models = {}                                            # name -> (net, input kind)
ref = f"{R}/results_pretrained_s0/unet_1764_pretrained_s0.pt"
assert os.path.exists(ref), f"reference model not found: {ref}"
net = ResNetUNet(); net.load_state_dict(torch.load(ref, map_location="cpu", weights_only=True)); models["current"] = (net.eval(), "teacher")
for kind in ("12", "2X", "X"):
    for seed in (0, 1):
        tag = f"plain24_distill_{kind}_s{seed}"
        p = f"{R}/results_{tag}/unet_1764_{tag}.pt"
        if kind == "12" and seed == 0:                 # the baseline seed 0 was trained with the older script
            p = f"{R}/results_plain24_distill_s0/unet_1764_plain24_distill_s0.pt"
        if os.path.exists(p):
            net = UNet(1 if kind == "X" else 2, 24); net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            models[f"{kind} s{seed}"] = (net.eval(), kind)
        else:
            print(f"(not found, skipped: {kind} s{seed}: {p})")
print("models:", list(models), "| cutoffs:", CUTS)

# ---- the pictures
sets = {"known cameras (117 nights)": [], "unseen cameras (38 pictures)": [], "older 144 pictures": []}
for d in (f"{ML}/test_sets/pilot_heldout", f"{ML}/test_sets/pilot_heldout2"):
    sets["known cameras (117 nights)"] += [f"{d}/{n}" for n in sorted(os.listdir(d)) if os.path.exists(f"{d}/{n}/flat.bmp") and os.path.exists(f"{d}/{n}/mask.bmp")]
u = f"{ML}/test_sets/big4_nov3"
for cam in sorted(os.listdir(u)):
    for night in sorted(os.listdir(f"{u}/{cam}")):
        if os.path.exists(f"{u}/{cam}/{night}/flat.bmp") and os.path.exists(f"{u}/{cam}/{night}/mask.bmp"):
            sets["unseen cameras (38 pictures)"].append(f"{u}/{cam}/{night}")
d = f"{ML}/test_sets/recent_144_reviewed"
sets["older 144 pictures"] = [f"{d}/{n}" for n in sorted(os.listdir(d)) if os.path.exists(f"{d}/{n}/flat.bmp") and os.path.exists(f"{d}/{n}/mask.bmp")]
d = f"{ML}/test_sets/new_cameras_dec17"             # one flat of each of 79 new cameras (folders <camera>/<night>), masks drawn / reviewed by hand
sets["new cameras Dec (79 pictures)"] = [f"{d}/{c}/{n}" for c in sorted(os.listdir(d)) for n in sorted(os.listdir(f"{d}/{c}")) if os.path.exists(f"{d}/{c}/{n}/flat.bmp") and os.path.exists(f"{d}/{c}/{n}/mask.bmp")]
if args.only == "new":
    sets = {k: v for k, v in sets.items() if k.startswith("new cameras")}

t0 = time.time()
for sname, folders in sets.items():
    if args.limit:
        folders = folders[:args.limit]
    cnt = {m: {c: [] for c in CUTS} for m in models}          # model -> cutoff -> per picture (correct, extra, missed)
    n_dots = []                                                # dots in each picture
    for f in folders:
        flat = cv2.imread(f"{f}/flat.bmp", cv2.IMREAD_GRAYSCALE)
        truth = cv2.imread(f"{f}/mask.bmp", cv2.IMREAD_GRAYSCALE) < 128
        n_dots.append(truth.size)
        small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)
        ch = channels(small)
        for m, (net, kind) in models.items():
            x = torch.from_numpy(np.stack(model_input(kind, ch)).astype(np.float32))[None]
            with torch.no_grad():
                prob = torch.sigmoid(net(x))[0, 0].numpy()
            prob = cv2.resize(prob, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR)
            for c in CUTS:
                pred = prob >= c
                cnt[m][c].append((int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())))
    use = [i for i, t in enumerate(cnt["current"][0.10]) if t[0] + t[2] > 0]          # pictures with an object
    empty = [i for i, t in enumerate(cnt["current"][0.10]) if t[0] + t[2] == 0]       # clear-sky pictures (no object in the mask)
    pooled = {m: {} for m in models}
    for m in models:
        for c in CUTS:
            t = np.sum([cnt[m][c][i] for i in use], axis=0)
            pooled[m][c] = t[0] / t.sum()
    print(f"\n{sname}: {len(folders)} pictures, {len(use)} with an object   ({time.time() - t0:.0f} s)")
    print("  pooled IoU at each cutoff")
    print(f"  {'model':10s}" + "".join(f"{c:>8.2f}" for c in CUTS) + f"{'best':>8s}{'at':>6s}")
    for m in models:
        b = max(CUTS, key=lambda c: pooled[m][c])
        print(f"  {m:10s}" + "".join(f"{pooled[m][c]:8.4f}" for c in CUTS) + f"{pooled[m][b]:8.4f}{b:6.2f}")
    # the two seeds of one input together: mean of the two pooled IoUs, and the change against the baseline "12"
    print("  mean of the two seeds, and change against the baseline 12")
    base = {c: np.mean([pooled[f"12 s{s}"][c] for s in (0, 1) if f"12 s{s}" in pooled]) for c in CUTS} if any(k.startswith("12 ") for k in models) else None
    for kind in ("12", "2X", "X"):
        ms = [f"{kind} s{s}" for s in (0, 1) if f"{kind} s{s}" in models]
        if not ms:
            continue
        mean = {c: np.mean([pooled[m][c] for m in ms]) for c in CUTS}
        line = f"  {kind + ' (' + str(len(ms)) + ' seeds)':10s}" + "".join(f"{mean[c]:8.4f}" for c in CUTS)
        print(line)
        if base and kind != "12":
            print(f"  {'  change':10s}" + "".join(f"{mean[c] - base[c]:+8.4f}" for c in CUTS))
    # detail at cutoff 0.10
    print("  detail at cutoff 0.10: mean IoU per picture, precision, recall")
    for m in models:
        t = np.sum([cnt[m][0.10][i] for i in use], axis=0)
        mi = np.mean([cnt[m][0.10][i][0] / sum(cnt[m][0.10][i]) for i in use])
        print(f"  {m:10s} mean/picture {mi:.4f}   precision {t[0] / max(t[0] + t[1], 1):.4f}   recall {t[0] / max(t[0] + t[2], 1):.4f}")
    if empty:
        print(f"  clear-sky pictures (no object in the mask): {len(empty)}; extra paint at cutoff 0.10 = mean % of the picture | pictures with more than 0.5%")
        for m in models:
            ex = [100 * cnt[m][0.10][i][1] / n_dots[i] for i in empty]
            print(f"  {m:10s} {np.mean(ex):7.3f} % | {sum(x > 0.5 for x in ex)} of {len(empty)}")
print(f"\ndone in {time.time() - t0:.0f} s")
