#!/usr/bin/env python3
"""Convert the small U-Net (base 24, distilled, input "2X") to TFLite, make the int8 version, and check both against PyTorch.

    python export_tflite_2x.py              # seed 1 (the one chosen)
    python export_tflite_2x.py --seed 0

Run it in the separate CONVERSION environment (conda activate tfconv: litert-torch + PyTorch), not in the RMS environment.
Reads   ml_unet_1764/results_plain24_distill_2X_s<seed>/unet_1764_plain24_distill_2X_s<seed>.pt
Writes  ml_unet_1764/tflite/unet_1764_plain24_distill_2X_s<seed>_fp32.tflite   float32, sigmoid inside (returns probabilities 0..1)
        ml_unet_1764/tflite/unet_1764_plain24_distill_2X_s<seed>_wi8.tflite    weights stored as int8, maths in float (this is the one to ship)
Then runs 8 held-out flats through PyTorch and through each .tflite file (the same kind of TFLite interpreter RMS uses)
and prints how far apart the outputs are, and the speed.

The two input channels (same formulas as in the training script):
  channel 1 = (x - mean) / max(std, 8), clipped to -4..4, divided by 2         (the "standardized brightness", X_2)
  channel 2 = clip((closing(x, 121 x 121 square) - x) / 128, 0, 1.5)           (the black top-hat, X_3)
with x = the flat resized to 512 x 288 (INTER_AREA), as float 0..255.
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
CUTOFF = 0.10
N_CHECK = 8          # how many held-out flats to compare

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, "..", ".."))        # .../ml_models

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

TAG = f"plain24_distill_2X_s{args.seed}"
WEIGHTS = f"{HERE}/ml_unet_1764/results_{TAG}/unet_1764_{TAG}.pt"
OUT_DIR = f"{HERE}/ml_unet_1764/tflite"
FP32 = f"{OUT_DIR}/unet_1764_{TAG}_fp32.tflite"
WI8 = f"{OUT_DIR}/unet_1764_{TAG}_wi8.tflite"
FLATS = f"{ML}/test_sets/pilot_heldout"
assert os.path.exists(WEIGHTS), f"model not found: {WEIGHTS}"
os.makedirs(OUT_DIR, exist_ok=True)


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


class WithSigmoid(nn.Module):
    """the exported model returns probabilities, so the code that uses it only has to apply the cutoff"""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


_SE = cv2.getStructuringElement(cv2.MORPH_RECT, (K_WIN, K_WIN))


def make_input(flat):
    """flat: uint8 picture -> (2, H, W) float32 = [standardized brightness, black top-hat]"""
    x = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    ch2 = np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2
    chx = np.clip((cv2.morphologyEx(x, cv2.MORPH_CLOSE, _SE) - x) / 128, 0, 1.5)
    return np.stack([ch2, chx]).astype(np.float32)


# ---------- 1. load the PyTorch model ----------
net = UNet(2, 24)
net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
model = WithSigmoid(net).eval()
print("PyTorch", torch.__version__, "| loaded", WEIGHTS, f"| {sum(p.numel() for p in net.parameters()):,} weights")

# ---------- 2. convert to fp32 TFLite ----------
import litert_torch                                    # noqa: E402  (only needed in the conversion environment)

t0 = time.time()
with torch.no_grad():
    edge_model = litert_torch.convert(model, (torch.randn(1, 2, H, W),))
edge_model.export(FP32)
print(f"converted in {time.time() - t0:.0f} s -> {FP32}  ({os.path.getsize(FP32) / 1e6:.2f} MB)")

# ---------- 3. int8 weights (weight-only) ----------
from ai_edge_quantizer import quantizer, recipe        # noqa: E402

q = quantizer.Quantizer(float_model=FP32, quantization_recipe=recipe.weight_only_wi8_afp32())
q.quantize().export_model(WI8, overwrite=True)
print(f"int8 weights -> {WI8}  ({os.path.getsize(WI8) / 1e6:.2f} MB)")

# ---------- 4. check both with the same kind of interpreter RMS uses ----------
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


def load(path):
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    return it, it.get_input_details()[0], it.get_output_details()[0]


def run(tf, x):
    it, inp, outp = tf
    data = x[None] if tuple(inp["shape"]) == (1, 2, H, W) else np.transpose(x, (1, 2, 0))[None]       # NCHW or NHWC
    it.set_tensor(inp["index"], data.astype(inp["dtype"]))
    it.invoke()
    return np.squeeze(it.get_tensor(outp["index"]))


models = {"fp32": load(FP32), "wi8": load(WI8)}
for k, (_, inp, outp) in models.items():
    print(f"{k}: input {inp['shape']} {inp['dtype'].__name__} | output {outp['shape']} {outp['dtype'].__name__}")

names = sorted(d for d in os.listdir(FLATS) if os.path.exists(f"{FLATS}/{d}/flat.bmp"))
names = names[::max(1, len(names) // N_CHECK)][:N_CHECK]
print(f"\ncompared with PyTorch on {len(names)} held-out flats, cutoff {CUTOFF}")
print(f"{'':>4s}  " + "".join(f"| {k:>4s}: {'max|diff|':>9s} {'pixels differ':>14s} {'mask IoU':>9s} {'sec':>6s} " for k in models))
worst = {k: 0.0 for k in models}
mean_iou = {k: [] for k in models}
for i, n in enumerate(names, 1):
    flat = cv2.imread(f"{FLATS}/{n}/flat.bmp", cv2.IMREAD_GRAYSCALE)
    x = make_input(flat)
    with torch.no_grad():
        p_t = model(torch.from_numpy(x)[None])[0, 0].numpy()
    line = f"{i:>4d}  "
    for k, tf in models.items():
        t1 = time.time()
        p_l = run(tf, x)
        dt = time.time() - t1
        a, b = p_t >= CUTOFF, p_l >= CUTOFF
        iou = (a & b).sum() / max((a | b).sum(), 1)
        mean_iou[k].append(iou)
        worst[k] = max(worst[k], float(np.abs(p_t - p_l).max()))
        line += f"| {k:>4s}: {np.abs(p_t - p_l).max():9.5f} {100 * (a != b).mean():13.4f}% {iou:9.4f} {dt:6.2f} "
    print(line)

print()
for k in models:
    print(f"{k}: largest probability difference {worst[k]:.5f} | mean mask IoU with PyTorch {np.mean(mean_iou[k]):.4f} | file {os.path.getsize(FP32 if k == 'fp32' else WI8) / 1e6:.2f} MB")
print("fp32 should be almost identical to PyTorch (differences about 1e-4, mask IoU about 1.000). wi8 may differ a little more.")
print(f"\nNext: score the wi8 file on the test sets (it is the file that would go into RMS): {WI8}")
