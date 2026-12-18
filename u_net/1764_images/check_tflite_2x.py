#!/usr/bin/env python3
"""Score the small TFLite model (2X, 4.4 MB) on the four test sets and compare it with PyTorch and with the current model.
Run in the conversion environment:   conda activate tfconv

    python check_tflite_2x.py                  # cutoff 0.10, 2X seed 1
    python check_tflite_2x.py --cutoff 0.05
    python check_tflite_2x.py --limit 10       # quick test: first 10 pictures of each set

Models compared (all with the same masking as in RMS: probability picture scaled up to the flat's size with bilinear, then the cutoff):
  PyTorch 2X   the 2X seed-s model in PyTorch (the reference)
  2X wi8       ml_unet_1764/tflite/unet_1764_plain24_distill_2X_s<seed>_wi8.tflite   (4.4 MB, the file that would go into RMS)
  current wi8  ml_unet_1764/tflite/unet_1764_pretrained_s0_wi8.tflite                (24.7 MB, the model that is in RMS now)
Test sets: known cameras (117 nights), unseen cameras (big4_nov3, corrected masks), older 144 pictures, new cameras Dec (79).
Only pictures with an object in the mask are scored (the clear-sky pictures are listed separately: how much is painted by mistake).
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

W, H = 512, 288
K_WIN = 121
HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, "..", ".."))
D = f"{HERE}/ml_unet_1764"

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", type=float, default=0.10)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

TAG = f"plain24_distill_2X_s{args.seed}"
PT = f"{D}/results_{TAG}/unet_1764_{TAG}.pt"
WI8_2X = f"{D}/tflite/unet_1764_{TAG}_wi8.tflite"
WI8_CUR = f"{D}/tflite/unet_1764_pretrained_s0_wi8.tflite"
for p in (PT, WI8_2X, WI8_CUR):
    assert os.path.exists(p), f"not found: {p}"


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


_SE = cv2.getStructuringElement(cv2.MORPH_RECT, (K_WIN, K_WIN))


def small_of(flat):
    return cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


def input_2x(flat):
    """[standardized brightness, black top-hat]  (same formulas as in the training script)"""
    x = small_of(flat)
    return np.stack([np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2,
                     np.clip((cv2.morphologyEx(x, cv2.MORPH_CLOSE, _SE) - x) / 128, 0, 1.5)]).astype(np.float32)


def input_current(flat):
    """[plain brightness, standardized brightness]  (the current model)"""
    x = small_of(flat)
    return np.stack([x / 255 - 0.5, np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2]).astype(np.float32)


net = UNet(2, 24)
net.load_state_dict(torch.load(PT, map_location="cpu", weights_only=True))
net.eval()

from ai_edge_litert.interpreter import Interpreter          # noqa: E402


class Lite:
    def __init__(self, path):
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.nchw = tuple(self.inp["shape"]) == (1, 2, H, W)

    def __call__(self, x):
        self.it.set_tensor(self.inp["index"], (x[None] if self.nchw else np.transpose(x, (1, 2, 0))[None]).astype(self.inp["dtype"]))
        self.it.invoke()
        return np.squeeze(self.it.get_tensor(self.out["index"])).astype(np.float32)


lite_2x, lite_cur = Lite(WI8_2X), Lite(WI8_CUR)


def run_pt(x):
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(x)[None]))[0, 0].numpy()


MODELS = {"PyTorch 2X": (input_2x, run_pt), "2X wi8": (input_2x, lite_2x), "current wi8": (input_current, lite_cur)}
REF = "PyTorch 2X"

# ---- the pictures
def with_files(root, two_levels=False):
    out = []
    for a in sorted(os.listdir(root)):
        subs = [f"{root}/{a}/{b}" for b in sorted(os.listdir(f"{root}/{a}"))] if two_levels else [f"{root}/{a}"]
        out += [s for s in subs if os.path.exists(f"{s}/flat.bmp") and os.path.exists(f"{s}/mask.bmp")]
    return out


sets = {"known cameras (117 nights)": with_files(f"{ML}/test_sets/pilot_heldout") + with_files(f"{ML}/test_sets/pilot_heldout2"),
        "unseen cameras (corrected masks)": with_files(f"{ML}/test_sets/big4_nov3", True),
        "older 144 pictures": with_files(f"{ML}/test_sets/recent_144_reviewed"),
        "new cameras Dec (79 pictures)": with_files(f"{ML}/test_sets/new_cameras_dec17", True)}
if args.limit:
    sets = {k: v[:args.limit] for k, v in sets.items()}

print(f"cutoff {args.cutoff} | models: {list(MODELS)} | 2X file: {os.path.basename(WI8_2X)} ({os.path.getsize(WI8_2X) / 1e6:.2f} MB)")
t0 = time.time()
for sname, folders in sets.items():
    counts = {m: [] for m in MODELS}           # per picture: (correct, extra, missed, picture size)
    agree = {m: [] for m in MODELS}            # per picture: (IoU with the PyTorch 2X mask, share of pixels that differ)
    for f in folders:
        flat = cv2.imread(f"{f}/flat.bmp", cv2.IMREAD_GRAYSCALE)
        truth = cv2.imread(f"{f}/mask.bmp", cv2.IMREAD_GRAYSCALE) < 128
        masks = {}
        for m, (make, run) in MODELS.items():
            prob = cv2.resize(run(make(flat)), (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR)
            masks[m] = prob >= args.cutoff
        for m, pred in masks.items():
            counts[m].append((int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum()), truth.size))
            ref = masks[REF]
            union = (pred | ref).sum()
            agree[m].append((1.0 if union == 0 else (pred & ref).sum() / union, (pred != ref).mean()))
    use = [i for i, c in enumerate(counts[REF]) if c[0] + c[2] > 0]            # pictures with an object
    clear = [i for i, c in enumerate(counts[REF]) if c[0] + c[2] == 0]         # clear-sky pictures
    print(f"\n{sname}: {len(folders)} pictures, {len(use)} with an object, {len(clear)} clear sky")
    print(f"  {'model':12s}{'pooled IoU':>11s}{'mean/picture':>13s}{'precision':>10s}{'recall':>8s}{'clear-sky extra %':>19s}{'mask IoU vs PyTorch 2X':>24s}{'pixels differ':>15s}")
    for m in MODELS:
        t = np.sum([counts[m][i][:3] for i in use], axis=0)
        mean_iou = np.mean([counts[m][i][0] / (counts[m][i][0] + counts[m][i][1] + counts[m][i][2]) for i in use])
        ex = np.mean([100 * counts[m][i][1] / counts[m][i][3] for i in clear]) if clear else float("nan")
        a = np.array(agree[m])
        print(f"  {m:12s}{t[0] / t.sum():11.4f}{mean_iou:13.4f}{t[0] / max(t[0] + t[1], 1):10.4f}{t[0] / max(t[0] + t[2], 1):8.4f}{ex:19.3f}{a[:, 0].mean():24.4f}{100 * a[:, 1].mean():14.4f}%")
print(f"\ndone in {time.time() - t0:.0f} s")
