#!/usr/bin/env python3
"""Convert the U-Net 1764 (PyTorch) to a TFLite file and check that it gives the same masks as PyTorch.

    python export_tflite.py            # seed 0 model
    python export_tflite.py --seed 1

Run it in the separate CONVERSION environment (litert-torch + PyTorch), not in the RMS environment.
Reads   ml_unet_1764/results_pretrained_s<seed>/unet_1764_pretrained_s<seed>.pt
Writes  ml_unet_1764/tflite/unet_1764_pretrained_s<seed>_fp32.tflite
Then runs a few held-out flats through PyTorch and through the .tflite file (with the same TFLite interpreter that RMS uses)
and prints how far apart the two outputs are. The sigmoid is part of the exported model, so it returns probabilities (0..1).

NOTE: written from the litert-torch README; not tested yet. If a name is different in the installed version, the error message
will say which one.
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
CUTOFF = 0.10
N_CHECK = 8          # how many held-out flats to compare

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, "..", ".."))        # .../ml_models

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

WEIGHTS = f"{HERE}/ml_unet_1764/results_pretrained_s{args.seed}/unet_1764_pretrained_s{args.seed}.pt"
OUT_DIR = f"{HERE}/ml_unet_1764/tflite"
OUT = f"{OUT_DIR}/unet_1764_pretrained_s{args.seed}_fp32.tflite"
FLATS = f"{ML}/test_sets/pilot_heldout"
assert os.path.exists(WEIGHTS), f"model not found: {WEIGHTS}"
os.makedirs(OUT_DIR, exist_ok=True)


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


class WithSigmoid(nn.Module):
    """the exported model returns probabilities, so the code that uses it only has to apply the cutoff"""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def make_input(flat):
    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.stack([small / 255 - 0.5, np.clip((small - small.mean()) / max(float(small.std()), 8.0), -4, 4) / 2])


# ---------- 1. load the PyTorch model ----------
net = ResNetUNet()
net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
model = WithSigmoid(net).eval()
print("PyTorch", torch.__version__, "| loaded", WEIGHTS)

# ---------- 2. convert ----------
import litert_torch                                    # noqa: E402  (only needed in the conversion environment)

t0 = time.time()
with torch.no_grad():
    sample = (torch.randn(1, 2, H, W),)
    edge_model = litert_torch.convert(model, sample)
edge_model.export(OUT)
print(f"converted in {time.time() - t0:.0f} s -> {OUT}  ({os.path.getsize(OUT) / 1e6:.1f} MB)")

# ---------- 3. check it with the same kind of interpreter RMS uses ----------
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

interp = Interpreter(model_path=OUT)
interp.allocate_tensors()
inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
print("TFLite input", inp["shape"], inp["dtype"].__name__, "| output", outp["shape"], outp["dtype"].__name__)


def run_tflite(x):
    """x: (2, H, W) float32 -> (H, W) probabilities"""
    shape = tuple(inp["shape"])
    data = x[None] if shape == (1, 2, H, W) else np.transpose(x, (1, 2, 0))[None]       # NCHW or NHWC
    interp.set_tensor(inp["index"], data.astype(inp["dtype"]))
    interp.invoke()
    return np.squeeze(interp.get_tensor(outp["index"]))


names = sorted(d for d in os.listdir(FLATS) if os.path.exists(f"{FLATS}/{d}/flat.bmp"))
names = names[::max(1, len(names) // N_CHECK)][:N_CHECK]
print(f"\n{'picture':>4s}  {'max |diff|':>10s}  {'mean |diff|':>11s}  {'mask pixels that differ at cutoff ' + str(CUTOFF):>38s}  {'IoU torch vs tflite':>20s}  {'tflite s':>8s}")
worst = 0.0
for i, n in enumerate(names, 1):
    flat = cv2.imread(f"{FLATS}/{n}/flat.bmp", cv2.IMREAD_GRAYSCALE)
    x = make_input(flat)
    with torch.no_grad():
        p_t = model(torch.from_numpy(x)[None])[0, 0].numpy()
    t1 = time.time()
    p_l = run_tflite(x)
    dt = time.time() - t1
    d = np.abs(p_t - p_l)
    a, b = p_t >= CUTOFF, p_l >= CUTOFF
    iou = (a & b).sum() / max((a | b).sum(), 1)
    worst = max(worst, float(d.max()))
    print(f"{i:>7d}  {d.max():10.5f}  {d.mean():11.6f}  {100 * (a != b).mean():37.4f}%  {iou:20.4f}  {dt:8.2f}")

print(f"\nlargest difference over all checked pictures: {worst:.5f}")
print("An fp32 conversion should be very close to PyTorch (differences of about 1e-4 or less, masks differing in a handful of pixels).")
