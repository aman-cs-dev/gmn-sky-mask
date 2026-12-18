#!/usr/bin/env python3
"""Train and compare two U-Nets on the same data/split/seed/schedule: the plain U-Net from unet_train.py vs a DeepUNet
(residual units, 2 per level by default, so roughly twice as many conv layers).

    .venv/bin/python compare_two_unets.py --data results/final_dataset --out models/compare_unets --epochs 60
    .venv/bin/python compare_two_unets.py --out models/compare_unets --eval-only                    # re-evaluate saved models
    .venv/bin/python compare_two_unets.py --plain-ckpt models/unet_v1 --epochs 60                  # reuse the already-trained plain U-Net, train only DeepUNet
    .venv/bin/python compare_two_unets.py --limit 40 --epochs 2                                    # smoke test

Both models use the same split (unet_train.split), the same augmentation, loss, optimiser, LR schedule, epoch count and seed, and
the model after the LAST epoch is evaluated (no best-epoch picking), so the comparison is like for like. Accuracy is measured at
the original image resolution, exactly as in unet_train.py.
Writes to --out: plain/{model.pt,train_log.csv}, deep/{model.pt,train_log.csv}, split.json, compare.json, compare_predictions.png
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import unet_train as ut
from unet_train import W, H


# ----------------------------------------------------------------------------- DeepUNet
class ResUnit(nn.Module):
    """conv-BN-ReLU-conv-BN + shortcut (1x1 conv when channels change), then ReLU."""

    def __init__(self, i, o):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                  nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o))
        self.short = nn.Identity() if i == o else nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.body(x) + self.short(x), inplace=True)


def res_block(i, o, units):
    return nn.Sequential(ResUnit(i, o), *[ResUnit(o, o) for _ in range(units - 1)])


class DeepUNet(nn.Module):
    """Same 5-level layout and skip connections as unet_train.UNet, but every block is a stack of residual units."""

    def __init__(self, cin=2, base=16, units=2):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([res_block(cin, c[0], units)] + [res_block(c[i], c[i + 1], units) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([res_block(c[i] * 2, c[i], units) for i in range(4)])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < 4:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for i in (3, 2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)


def build(arch, base, units, seed):
    torch.manual_seed(seed)  # same RNG state before each construction -> reproducible init
    return ut.UNet(2, base) if arch == "plain" else DeepUNet(2, base, units)


def count_convs(model):
    return sum(isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) for m in model.modules())


def save_ckpt(model, arch, base, units, epochs, path):
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "arch": arch, "base": base, "units": units,
                "size": [W, H], "epochs": epochs}, path)


def load_ckpt(path, device, seed):
    ck = torch.load(path, map_location="cpu")
    model = build(ck.get("arch", "plain"), ck["base"], ck.get("units", 2), seed)  # unet_v1 checkpoints have no "arch" -> plain
    model.load_state_dict(ck["state"])
    return model.to(device), ck


# ----------------------------------------------------------------------------- training (same recipe as unet_train.main)
def train(model, tsmall, vsmall, a, device, out_dir, tag):
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tsmall) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    log = open(os.path.join(out_dir, "train_log.csv"), "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["epoch", "train_loss", "val_iou_512x288", "seconds"])
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(tsmall))
        tot, nb = 0.0, 0
        for b in range(0, len(order), a.batch):
            xs, ys = [], []
            for k in order[b:b + a.batch]:
                f, m = ut.augment(*tsmall[k], rng)
                xs.append(ut.make_input(f))
                ys.append(m[None].astype(np.float32))
            x, y = torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)
            if x.shape[0] < 2:  # BatchNorm needs more than one sample
                continue
            opt.zero_grad()
            loss = ut.loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        vi = ut.quick_val_iou(model, vsmall, device) if (ep % 5 == 0 or ep == a.epochs) else None
        lw.writerow([ep, round(tot / max(nb, 1), 4), "" if vi is None else round(vi, 4), round(time.time() - t0)])
        log.flush()
        print(f"[{tag}] epoch {ep:3d}/{a.epochs}  loss {tot / max(nb, 1):.4f}" + (f"  val IoU {vi:.3f}" if vi is not None else "") + f"  [{time.time() - t0:.0f}s]", flush=True)
    log.close()
    return time.time() - t0


# ----------------------------------------------------------------------------- comparison output
def montage2(val, probs_a, probs_b, per_a, per_b, path, n=12):
    """green = your mask, red = plain U-Net, cyan = DeepUNet."""
    idx = np.linspace(0, len(val) - 1, min(n, len(val))).astype(int)
    tiles = []
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    for i in idx:
        it = val[i]
        g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.resize(it["flat"], (480, 270), interpolation=cv2.INTER_AREA))
        t = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for arr, col in ((it["masked"], (0, 255, 0)), (probs_a[i] >= 0.5, (0, 0, 255)), (probs_b[i] >= 0.5, (255, 255, 0))):
            c, _ = cv2.findContours(cv2.resize(arr.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, c, -1, col, 1)
        cv2.putText(t, f"{it['name']}  plain {fmt(per_a[i]['iou'])}  deep {fmt(per_b[i]['iou'])}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


def evaluate_model(model, val, sample, a, device):
    pooled, per, probs = ut.evaluate(model, val, device)
    lat = ({"gpu": ut.latency(model, sample, a.threads, device)} if device == "cuda"
           else {f"{t}_threads": ut.latency(model, sample, t) for t in sorted({1, a.threads})})
    return pooled, per, probs, lat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/final_dataset")
    ap.add_argument("--out", default="models/compare_unets")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16, help="width (channels in the first level), used for both models")
    ap.add_argument("--units", type=int, default=2, help="residual units per level in DeepUNet (2 convs each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only use the first N folders (smoke test)")
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    ap.add_argument("--eval-only", action="store_true", help="load plain/model.pt and deep/model.pt from --out and just evaluate")
    ap.add_argument("--plain-ckpt", default=None, help="dir with an already-trained plain U-Net model.pt (e.g. models/unet_v1); skips training it")
    a = ap.parse_args()

    device = "cuda" if (torch.cuda.is_available() and not a.cpu) else "cpu"
    torch.set_num_threads(a.threads)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    dirs = {"plain": os.path.join(a.out, "plain"), "deep": os.path.join(a.out, "deep")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    items = ut.load_items(a.data, a.limit)
    train_set, val = ut.split(items)
    print(f"{len(items)} images -> {len(train_set)} train / {len(val)} validation  (torch {torch.__version__}, device: {device}"
          f"{' - ' + torch.cuda.get_device_name(0) if device == 'cuda' else f', {a.threads} threads'})")
    json.dump({"train": [i["name"] for i in train_set], "val": [i["name"] for i in val]}, open(os.path.join(a.out, "split.json"), "w"), indent=1)

    # ---- get both models (train or load)
    models, train_secs, epochs_used = {}, {}, {}
    tsmall = vsmall = None
    for arch in ("plain", "deep"):
        ckpt_dir = a.plain_ckpt if (arch == "plain" and a.plain_ckpt) else dirs[arch]
        ckpt = os.path.join(ckpt_dir, "model.pt")
        if a.eval_only or (arch == "plain" and a.plain_ckpt):
            model, ck = load_ckpt(ckpt, device, a.seed)
            epochs_used[arch] = ck.get("epochs")
            if epochs_used[arch] != a.epochs and not a.eval_only:
                print(f"WARNING: {ckpt} was trained for {epochs_used[arch]} epochs but --epochs is {a.epochs}; the comparison is not like for like")
            print(f"[{arch}] loaded {ckpt}")
        else:
            if tsmall is None:
                tsmall = [(ut.small_flat(i["flat"]), ut.small_mask(i["masked"])) for i in train_set]
                vsmall = [(ut.small_flat(i["flat"]), ut.small_mask(i["masked"])) for i in val]
            model = build(arch, a.base, a.units, a.seed).to(device)
            print(f"[{arch}] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {count_convs(model)} conv layers - training {a.epochs} epochs")
            train_secs[arch] = train(model, tsmall, vsmall, a, device, dirs[arch], arch)
            save_ckpt(model, arch, a.base, a.units, a.epochs, ckpt)
            epochs_used[arch] = a.epochs
        models[arch] = model

    # ---- evaluate both on the same validation images at original resolution
    print("\nevaluating both models on the validation images at original resolution ...")
    sample = val[len(val) // 2]["flat"]
    res = {}
    for arch, model in models.items():
        pooled, per, probs, lat = evaluate_model(model, val, sample, a, device)
        res[arch] = {"parameters": sum(p.numel() for p in model.parameters()), "conv_layers": count_convs(model),
                     "epochs": epochs_used[arch], "train_seconds": train_secs.get(arch), "accuracy": pooled, "per_image": per,
                     "latency": lat, "_probs": probs}

    # ---- paired per-image comparison (images that contain masked pixels)
    pa, pb = res["plain"]["per_image"], res["deep"]["per_image"]
    pairs = [(x["iou"], y["iou"]) for x, y in zip(pa, pb) if x["iou"] is not None and y["iou"] is not None]
    deep_wins = sum(1 for x, y in pairs if y > x + 1e-4)
    plain_wins = sum(1 for x, y in pairs if x > y + 1e-4)
    paired = {"images_compared": len(pairs), "deep_better": deep_wins, "plain_better": plain_wins, "ties": len(pairs) - deep_wins - plain_wins,
              "mean_iou_delta_deep_minus_plain": float(np.mean([y - x for x, y in pairs])) if pairs else None}

    # ---- report
    A, B = res["plain"], res["deep"]
    ma, mb = A["accuracy"], B["accuracy"]
    lat_key = "gpu" if device == "cuda" else f"{a.threads}_threads"
    fwd = lambda r: r["latency"][lat_key]["model_forward_512x288"]["median_ms"]
    pipe = lambda r: r["latency"][lat_key]["full_pipeline_resize_to_fullres_mask"]["median_ms"]
    na = lambda v, f: "n/a" if v is None else f.format(v)
    rows = [("conv layers", A["conv_layers"], B["conv_layers"], "{}"),
            ("parameters (M)", A["parameters"] / 1e6, B["parameters"] / 1e6, "{:.2f}"),
            ("IoU (pooled)", ma["iou"], mb["iou"], "{:.4f}"),
            ("Dice", ma["dice"], mb["dice"], "{:.4f}"),
            ("precision", ma["precision"], mb["precision"], "{:.4f}"),
            ("recall", ma["recall"], mb["recall"], "{:.4f}"),
            ("pixel accuracy", ma["pixel_accuracy"], mb["pixel_accuracy"], "{:.4f}"),
            ("mean per-image IoU", ma["mean_per_image_iou"], mb["mean_per_image_iou"], "{:.4f}"),
            ("median per-image IoU", ma["median_per_image_iou"], mb["median_per_image_iou"], "{:.4f}"),
            ("empty-sky false mask %", ma["empty_sky_false_masked_pct_mean"], mb["empty_sky_false_masked_pct_mean"], "{:.3f}"),
            (f"forward ms ({lat_key.replace('_', ' ')})", fwd(A), fwd(B), "{:.1f}"),
            (f"full pipeline ms ({lat_key.replace('_', ' ')})", pipe(A), pipe(B), "{:.1f}")]
    print(f"\nCOMPARISON on {len(val)} validation images (masked class, full resolution, last-epoch models)")
    print(f"  {'':28s}{'plain U-Net':>14s}{'DeepUNet':>14s}{'delta':>12s}")
    for name, x, y, f in rows:
        d = "n/a" if (x is None or y is None) else ("{:+.4f}" if abs(y - x) < 100 and f != "{}" else "{:+.0f}").format(y - x)
        print(f"  {name:28s}{na(x, f):>14s}{na(y, f):>14s}{d:>12s}")
    print(f"\nPAIRED per-image IoU ({paired['images_compared']} images with masked pixels): DeepUNet better on {deep_wins}, plain better on {plain_wins}, "
          f"ties {paired['ties']}; mean delta {na(paired['mean_iou_delta_deep_minus_plain'], '{:+.4f}')}")
    print("  (the validation set is small: differences of a point or two of IoU are within noise; a single seed was used)")

    probs_a, probs_b = A.pop("_probs"), B.pop("_probs")
    json.dump({"n_train": len(train_set), "n_val": len(val), "device": device, "seed": a.seed, "base": a.base, "deep_units": a.units,
               "plain": A, "deep": B, "paired_per_image": paired,
               "note": "Same split, augmentation, loss, optimiser, schedule and seed for both. Validation set is small; single seed."},
              open(os.path.join(a.out, "compare.json"), "w"), indent=1)
    montage2(val, probs_a, probs_b, pa, pb, os.path.join(a.out, "compare_predictions.png"))
    print(f"\nresults in {a.out}/  (compare.json, compare_predictions.png: green = your mask, red = plain, cyan = DeepUNet)")


if __name__ == "__main__":
    main()
