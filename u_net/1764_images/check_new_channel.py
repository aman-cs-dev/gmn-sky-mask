#!/usr/bin/env python3
"""Does a new input channel make the object and the sky easier to tell apart? No model and no training: only the flats and your masks.

    python check_new_channel.py                      # local normalization with blur widths 24 and 48 pixels
    python check_new_channel.py --sigmas 16 32
    python check_new_channel.py --limit 10           # quick test: 10 pictures per test set

Channels compared (all at 512 x 288, the size the models see):
  brightness = flat / 255 - 0.5   (what the models get now; the "standardized" channel has the same order of values, so it scores the same)
  N<sigma>   = (flat - blurred flat) / (local spread + 8), clipped to +-4, divided by 2   (local normalization; sigma = blur width in pixels)
  gauss2 / median5 / bilateral = the flat smoothed (noise removed; the bilateral one keeps edges)
  open<k> / close<k> = grayscale opening / closing with a k x k disc: opening fills small bright gaps inside dark objects, closing removes small dark spots in bright sky
  (a change that keeps the brightness order of the dots, such as contrast stretch, gamma or equalization, gives exactly the same AUC and oracle IoU as brightness)
For every picture that has an object in the mask, the object dots and the sky dots are compared:
  AUC    = chance that a random object dot and a random sky dot are put in the right order by the channel
           (1.0 = perfect, 0.5 = no information; the direction is chosen per picture, so "dark object" and "bright object" both count)
  oracle = the best IoU one single cutoff on this channel alone could give on that picture (the cutoff is chosen using the real mask, so it is an upper limit, not a result)
Mean over the pictures of each object-share group (object dots / all dots). Pictures without an object are skipped. Nothing is written.
Needs only numpy and cv2 (the rms environment is fine); takes about 2 minutes on the CPU.
"""
import argparse
import os
import time

import cv2
import numpy as np

W, H = 512, 288
HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, "..", ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--sigmas", type=float, nargs="+", default=[24, 48])
ap.add_argument("--limit", type=int, default=0, help="only the first N pictures of each test set (quick test)")
args = ap.parse_args()
rng = np.random.default_rng(0)


def brightness(small):
    return small / 255 - 0.5


def new_channel(small, sigma):
    mu = cv2.GaussianBlur(small, (0, 0), sigma)
    spread = np.sqrt(np.maximum(cv2.GaussianBlur((small - mu) ** 2, (0, 0), sigma), 0))
    return np.clip((small - mu) / (spread + 8.0), -4, 4) / 2


def auc(ch, truth, n=20000):
    """chance that an object dot and a sky dot are ordered correctly by the channel (direction-free: 0.5 .. 1)"""
    o, s = ch[truth], ch[~truth]
    o = o[rng.integers(0, len(o), min(n, len(o)))]
    s = np.sort(s[rng.integers(0, len(s), min(n, len(s)))])
    a = np.mean((np.searchsorted(s, o, "left") + np.searchsorted(s, o, "right")) / (2 * len(s)))
    return max(a, 1 - a)


def oracle_iou(ch, truth):
    """best IoU of one cutoff on this channel (either direction), found exactly by sorting all dots"""
    v, t = ch.ravel(), truth.ravel()
    order = np.argsort(v, kind="stable")
    best = 0.0
    total = t.sum()
    for o in (order, order[::-1]):
        tp = np.cumsum(t[o])                       # dots painted so far that are really object
        k = np.arange(1, len(o) + 1)
        best = max(best, float(np.max(tp / (k + total - tp))))     # IoU = tp / (painted + object - tp)
    return best


def pictures():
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
    return sets


bin_of = lambda share: "0-1%" if share < 0.01 else "1-5%" if share < 0.05 else "5-15%" if share < 0.15 else "15%+"
GROUPS = ["0-1%", "1-5%", "5-15%", "15%+"]
def candidates(small):
    u8 = np.clip(small, 0, 255).astype(np.uint8)
    out = {"brightness": brightness(small)}
    for sg in args.sigmas:
        out[f"N{int(sg) if sg == int(sg) else sg}"] = new_channel(small, sg)
    out["gauss2"] = brightness(cv2.GaussianBlur(small, (0, 0), 2))
    out["median5"] = brightness(cv2.medianBlur(u8, 5).astype(np.float32))
    out["bilateral"] = brightness(cv2.bilateralFilter(small, 9, 25, 7))
    for k in (7, 15):
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out[f"open{k}"] = brightness(cv2.morphologyEx(small, cv2.MORPH_OPEN, se))
        out[f"close{k}"] = brightness(cv2.morphologyEx(small, cv2.MORPH_CLOSE, se))
    return out


def table(title, rows, names, which):
    print(f"  {title}")
    print(f"  {'object share':13s}{'pics':>5s} |" + "".join(f"{n:>11s}" for n in names))
    for g in GROUPS + ["all"]:
        sel = [r for r in rows if g == "all" or r[0] == g]
        if sel:
            print(f"  {g:13s}{len(sel):5d} |" + "".join(f"{x:11.3f}" for x in np.mean([r[which] for r in sel], axis=0)))


t0 = time.time()
names = None
for sname, folders in pictures().items():
    if args.limit:
        folders = folders[:args.limit]
    rows = []                                          # (group, [auc per channel], [oracle per channel])
    for f in folders:
        flat = cv2.imread(f"{f}/flat.bmp", cv2.IMREAD_GRAYSCALE)
        truth_full = cv2.imread(f"{f}/mask.bmp", cv2.IMREAD_GRAYSCALE) < 128
        if truth_full.sum() == 0:
            continue
        small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        truth = cv2.resize(truth_full.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5
        if truth.sum() < 50 or (~truth).sum() < 50:        # object (or sky) too small to measure at this size
            continue
        chans = candidates(small)
        names = list(chans)
        rows.append((bin_of(truth_full.mean()), [auc(c, truth) for c in chans.values()], [oracle_iou(c, truth) for c in chans.values()]))
    print(f"\n{sname}: {len(rows)} pictures with a measurable object   ({time.time() - t0:.0f} s)")
    table("AUC (1.0 = perfect separation of object dots and sky dots)", rows, names, 1)
    table("best single-cutoff IoU (an upper limit, the cutoff is chosen with the real mask)", rows, names, 2)
print(f"\ndone in {time.time() - t0:.0f} s")
