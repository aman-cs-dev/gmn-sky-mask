#!/usr/bin/env python3
"""Train a small U-Net to predict the sky mask from a flat image, then report accuracy and latency.

    .venv/bin/python unet_train.py --data results/final_dataset --out models/unet_v1 --epochs 60
    .venv/bin/python unet_train.py --data results/final_dataset --out models/unet_v1 --eval-only      # re-evaluate a saved model

Input : flat.bmp (grayscale sky image)         Output: probability that each pixel is MASKED (non-sky)
Data  : <data>/<folder>/{flat.bmp,mask.bmp}    (mask: 0 = masked, 255 = sky), split 80/20 by folder, stratified by coverage.
The network works at 512x288. Accuracy is measured at the ORIGINAL image resolution (predictions are upsampled), so it
includes the loss from running at lower resolution. The model after the last epoch is evaluated (no best-epoch picking on
the validation set), so the numbers are not flattered by selection.
Writes to --out: model.pt, metrics.json, split.json, train_log.csv, val_predictions.png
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

import maskcore as mc

W, H = 512, 288
cv2.setNumThreads(1)


# ----------------------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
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
                x = F.max_pool2d(x, 2)
        for i in (3, 2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)


# ----------------------------------------------------------------------------- data
def make_input(f_small):
    """(H,W) uint8 -> (2,H,W) float32: absolute brightness, and per-image standardised (std floor stops noise amplification)."""
    x = f_small.astype(np.float32)
    return np.stack([x / 255 - 0.5, np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2]).astype(np.float32)


def small_flat(flat):
    return cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)


def small_mask(masked):  # masked: bool full-res -> uint8 {0,1} at network res
    return (cv2.resize(masked.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)


def augment(f, m, rng):
    if rng.random() < 0.5:  # horizontal flip only: vertical flip would put the ground at the top
        f, m = np.ascontiguousarray(f[:, ::-1]), np.ascontiguousarray(m[:, ::-1])
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3), rng.uniform(0.9, 1.1))
    M[:, 2] += (rng.uniform(-0.05, 0.05) * W, rng.uniform(-0.05, 0.05) * H)
    f = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    x = np.clip(f.astype(np.float32) / 255, 0, 1) ** rng.uniform(0.7, 1.4)
    x = np.clip((x - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
    x = x + rng.normal(0, rng.uniform(0, 0.02), x.shape)
    return np.clip(x * 255, 0, 255).astype(np.uint8), m


def load_items(data, limit=0):
    items = []
    for d in sorted(os.listdir(data)):
        fp, mp = os.path.join(data, d, "flat.bmp"), os.path.join(data, d, "mask.bmp")
        if not (os.path.exists(fp) and os.path.exists(mp)):
            continue
        flat, g = mc.read_gray(fp), mc.read_gray(mp)
        if flat.shape != g.shape:
            continue
        masked = g < 128
        items.append({"name": d, "flat": flat, "masked": masked, "frac": float(masked.mean())})
        if limit and len(items) >= limit:
            break
    return items


def split(items):
    """Deterministic 80/20 split by folder, stratified by how much of the image is masked."""
    key = lambda it: (0 if it["frac"] < 0.001 else 1 if it["frac"] < 0.05 else 2 if it["frac"] < 0.25 else 3, it["frac"], it["name"])
    order = sorted(items, key=key)
    val = [it for i, it in enumerate(order) if i % 5 == 2]
    vn = {it["name"] for it in val}
    return [it for it in items if it["name"] not in vn], val


# ----------------------------------------------------------------------------- inference / metrics
def predict_probs(model, flats, bs=8, device='cpu'):
    """List of full-res uint8 flats -> list of full-res float32 probability maps (masked)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(flats), bs):
            chunk = flats[i:i + bs]
            x = torch.from_numpy(np.stack([make_input(small_flat(f)) for f in chunk])).to(device)
            p = torch.sigmoid(model(x))[:, 0].cpu().numpy()
            for f, pp in zip(chunk, p):
                out.append(cv2.resize(pp, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR))
    return out


def seg_metrics(tp, fp, fn, tn):
    return {"iou": tp / max(tp + fp + fn, 1), "dice": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "pixel_accuracy": (tp + tn) / max(tp + fp + fn + tn, 1)}


def evaluate(model, val, device='cpu'):
    probs = predict_probs(model, [it["flat"] for it in val], device=device)
    TP = FP = FN = TN = 0
    per = []
    for it, p in zip(val, probs):
        pred, gt = p >= 0.5, it["masked"]
        tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        tn = gt.size - tp - fp - fn
        TP, FP, FN, TN = TP + tp, FP + fp, FN + fn, TN + tn
        row = {"name": it["name"], "gt_masked_pct": round(100 * it["frac"], 2), "pred_masked_pct": round(100 * float(pred.mean()), 2),
               "false_masked_pct_of_image": round(100 * fp / gt.size, 3), "missed_pct_of_image": round(100 * fn / gt.size, 3)}
        row["iou"] = round(tp / max(tp + fp + fn, 1), 4) if tp + fn > 0 else None  # undefined when nothing is masked
        per.append(row)
    pooled = seg_metrics(TP, FP, FN, TN)
    with_obj = [r["iou"] for r in per if r["iou"] is not None]
    empty = [r for r in per if r["gt_masked_pct"] < 0.1]
    pooled.update({"mean_per_image_iou": float(np.mean(with_obj)) if with_obj else None,
                   "median_per_image_iou": float(np.median(with_obj)) if with_obj else None,
                   "images_with_objects": len(with_obj), "empty_sky_images": len(empty),
                   "empty_sky_false_masked_pct_mean": float(np.mean([r["false_masked_pct_of_image"] for r in empty])) if empty else None})
    return pooled, per, probs


def latency(model, flat, threads, device='cpu'):
    if device == "cpu":
        torch.set_num_threads(threads)
    sync = (lambda: torch.cuda.synchronize()) if device != "cpu" else (lambda: None)
    model.eval()
    x = torch.from_numpy(make_input(small_flat(flat)))[None].to(device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        sync()
        t = []
        for _ in range(60):
            s0 = time.perf_counter()
            model(x)
            sync()
            t.append((time.perf_counter() - s0) * 1000)
        pipe = []
        for _ in range(30):
            s0 = time.perf_counter()
            xi = torch.from_numpy(make_input(small_flat(flat)))[None].to(device)
            p = torch.sigmoid(model(xi))[0, 0].cpu().numpy()
            _ = cv2.resize(p, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR) >= 0.5
            pipe.append((time.perf_counter() - s0) * 1000)
    q = lambda a: {"mean_ms": round(float(np.mean(a)), 1), "median_ms": round(float(np.median(a)), 1), "p95_ms": round(float(np.percentile(a, 95)), 1)}
    return {"device": device, "threads": threads if device == "cpu" else None, "model_forward_512x288": q(t), "full_pipeline_resize_to_fullres_mask": q(pipe)}


def montage(val, probs, per, path, n=12):
    idx = np.linspace(0, len(val) - 1, min(n, len(val))).astype(int)
    tiles = []
    for i in idx:
        it, p = val[i], probs[i]
        g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.resize(it["flat"], (480, 270), interpolation=cv2.INTER_AREA))
        t = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for arr, col in ((it["masked"], (0, 255, 0)), (p >= 0.5, (0, 0, 255))):  # green = your mask, red = model
            c, _ = cv2.findContours(cv2.resize(arr.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, c, -1, col, 1)
        iou = per[i]["iou"]
        cv2.putText(t, f"{it['name']} IoU={'n/a' if iou is None else f'{iou:.2f}'}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


# ----------------------------------------------------------------------------- training
def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y)
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def quick_val_iou(model, vsmall, device='cpu'):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for i in range(0, len(vsmall), 8):
            ch = vsmall[i:i + 8]
            x = torch.from_numpy(np.stack([make_input(f) for f, _ in ch])).to(device)
            pred = (torch.sigmoid(model(x))[:, 0].cpu().numpy() >= 0.5)
            for (_, m), pr in zip(ch, pred):
                g = m > 0
                tp, fp, fn = tp + int((pr & g).sum()), fp + int((pr & ~g).sum()), fn + int((~pr & g).sum())
    return tp / max(tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/final_dataset")
    ap.add_argument("--out", default="models/unet_v1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16, help="U-Net width (channels in the first level)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only use the first N folders (smoke test)")
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    device = "cuda" if (torch.cuda.is_available() and not a.cpu) else "cpu"
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    items = load_items(a.data, a.limit)
    train, val = split(items)
    print(f"{len(items)} images -> {len(train)} train / {len(val)} validation  (torch {torch.__version__}, device: {device}{' - ' + torch.cuda.get_device_name(0) if device == 'cuda' else f', {a.threads} threads'})")
    json.dump({"train": [i["name"] for i in train], "val": [i["name"] for i in val]}, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    model = UNet(2, a.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"U-Net base={a.base}: {n_params / 1e6:.2f} M parameters, input {W}x{H}")

    if not a.eval_only:
        tsmall = [(small_flat(i["flat"]), small_mask(i["masked"])) for i in train]
        vsmall = [(small_flat(i["flat"]), small_mask(i["masked"])) for i in val]
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
        log = open(os.path.join(a.out, "train_log.csv"), "w", newline="")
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
                    f, m = augment(*tsmall[k], rng)
                    xs.append(make_input(f))
                    ys.append(m[None].astype(np.float32))
                x, y = torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)
                if x.shape[0] < 2:  # BatchNorm needs more than one sample
                    continue
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                sched.step()
                tot, nb = tot + loss.item(), nb + 1
            vi = quick_val_iou(model, vsmall, device) if (ep % 5 == 0 or ep == a.epochs) else None
            lw.writerow([ep, round(tot / max(nb, 1), 4), "" if vi is None else round(vi, 4), round(time.time() - t0)])
            log.flush()
            print(f"epoch {ep:3d}/{a.epochs}  loss {tot / max(nb, 1):.4f}" + (f"  val IoU {vi:.3f}" if vi is not None else "") + f"  [{time.time() - t0:.0f}s]", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "base": a.base, "size": [W, H], "epochs": a.epochs}, os.path.join(a.out, "model.pt"))
    else:
        ck = torch.load(os.path.join(a.out, "model.pt"), map_location="cpu")
        model = UNet(2, ck["base"])
        model.load_state_dict(ck["state"])
        model.to(device)

    print("\nevaluating on the validation images at original resolution ...")
    pooled, per, probs = evaluate(model, val, device)
    sample = val[len(val) // 2]["flat"]
    lat = ({"gpu": latency(model, sample, a.threads, device)} if device == "cuda"
           else {f"{t}_threads": latency(model, sample, t) for t in sorted({1, a.threads})})
    size_mb = os.path.getsize(os.path.join(a.out, "model.pt")) / 1e6
    res = {"n_train": len(train), "n_val": len(val), "parameters": n_params, "model_file_mb": round(size_mb, 2),
           "accuracy_on_validation_at_original_resolution": pooled, "per_image": per, "latency": lat,
           "device": device, "note": "Validation set is small, so treat the numbers as rough."}
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    montage(val, probs, per, os.path.join(a.out, "val_predictions.png"))
    m = pooled
    print(f"\nACCURACY (masked class, pooled over {len(val)} validation images, full resolution)")
    print(f"  IoU {m['iou']:.3f} | Dice {m['dice']:.3f} | precision {m['precision']:.3f} | recall {m['recall']:.3f} | pixel accuracy {m['pixel_accuracy']:.4f}")
    if m["mean_per_image_iou"] is not None:
        print(f"  per-image IoU on the {m['images_with_objects']} images with objects: mean {m['mean_per_image_iou']:.3f}, median {m['median_per_image_iou']:.3f}")
    if m["empty_sky_false_masked_pct_mean"] is not None:
        print(f"  on {m['empty_sky_images']} empty-sky images, the model wrongly masks {m['empty_sky_false_masked_pct_mean']:.2f}% of the image on average")
    print(f"LATENCY ({device.upper()})")
    for k, v in lat.items():
        print(f"  {k}: forward {v['model_forward_512x288']['median_ms']} ms (p95 {v['model_forward_512x288']['p95_ms']}) | "
              f"full pipeline to full-res mask {v['full_pipeline_resize_to_fullres_mask']['median_ms']} ms")
    print(f"model file {size_mb:.1f} MB, {n_params / 1e6:.2f} M parameters -> results in {a.out}/")


if __name__ == "__main__":
    main()
