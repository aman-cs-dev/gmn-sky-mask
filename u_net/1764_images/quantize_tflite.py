#!/usr/bin/env python3
"""Make smaller versions of the fp32 TFLite model (int8 weights). Run in the conversion environment (tfconv).

    python quantize_tflite.py            # seed 0

Reads   ml_unet_1764/tflite/unet_1764_pretrained_s<seed>_fp32.tflite   (made by export_tflite.py)
Writes  ml_unet_1764/tflite/unet_1764_pretrained_s<seed>_wi8.tflite    weight-only int8: weights stored as int8, maths still in float
        ml_unet_1764/tflite/unet_1764_pretrained_s<seed>_dyn8.tflite   dynamic int8: int8 weights, activations quantized while running
and prints the sizes. Whether the smaller files are still accurate is checked by check_tflite.py (do not use a version before that).

NOTE: not tested yet. The quantizer library (ai-edge-quantizer) is marked deprecated by its authors but is installed with litert-torch.
"""
import argparse
import os

from ai_edge_quantizer import quantizer, recipe

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
D = f"{HERE}/ml_unet_1764/tflite"
SRC = f"{D}/unet_1764_pretrained_s{args.seed}_fp32.tflite"
assert os.path.exists(SRC), f"run export_tflite.py first: {SRC} not found"

VARIANTS = {"wi8": recipe.weight_only_wi8_afp32, "dyn8": recipe.dynamic_wi8_afp32,
            "wi4": recipe.weight_only_wi4_afp32}      # wi4: 4-bit weights, maths still in float (about half the size of wi8)

print(f"fp32: {os.path.getsize(SRC) / 1e6:.1f} MB")
for name, make_recipe in VARIANTS.items():
    out = f"{D}/unet_1764_pretrained_s{args.seed}_{name}.tflite"
    try:
        q = quantizer.Quantizer(float_model=SRC, quantization_recipe=make_recipe())
        result = q.quantize()                      # these two recipes need no calibration data
        result.export_model(out, overwrite=True)
        print(f"{name}: {os.path.getsize(out) / 1e6:.1f} MB -> {out}")
    except Exception as e:
        print(f"{name}: FAILED  {type(e).__name__}: {str(e)[:400]}")
