#!/usr/bin/env python3
"""Tag reviewed masks by image type and write a manifest + summary. Run it any time, even mid-review.

    .venv/bin/python make_manifest.py /path/to/mask_data --out results
    .venv/bin/python make_manifest.py /path/to/mask_data --out results --subfolders results/by_category
    .venv/bin/python make_manifest.py /path/to/mask_data --out results --all      # also tag not-yet-reviewed folders (tentative)

Uses the masks you finished in the editor (edited_masks/ for edited folders, masks_clean/ for verified ones); excluded folders
are skipped. Writes OUT/dataset_manifest.csv and OUT/manifest_summary.txt. Nothing in the data folder is modified.

Tags (all computed from the mask / flat, no manual tagging):
    coverage    empty (<0.1% masked) | light (<5%) | medium (<25%) | heavy
    where       none | corners (only the lens corners) | bottom | top | sides | mixed   (+ bottom_pct/top_pct/side_pct columns)
    objects     none | single | few (2-4) | many (5+) separate masked blobs;   thin = has poles/wires/antennas
    brightness  dark | medium | bright  (mean of the flat image)
    size, country (first two letters of the folder name), n_components
--subfolders DIR additionally builds DIR/<tag>/<value>/<folder>/{flat.bmp,mask.bmp} as symlinks (no image data is copied).
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter

import cv2
import numpy as np

import maskcore as mc
from check_masks import find_folders

AW = 640            # analysis width
MIN_COMP = 150      # ignore blobs smaller than this (px at 640 wide)
DIMENSIONS = ("coverage", "where", "objects", "brightness", "size", "country")


def tag_one(flat, sky):
    """flat: uint8 gray, sky: bool (True = sky) at the same size."""
    H0, W0 = sky.shape
    h = max(1, round(H0 * AW / W0))
    m = cv2.resize((~sky).astype(np.uint8), (AW, h), interpolation=cv2.INTER_NEAREST)
    frac = float(m.mean())
    t = {"masked_pct": round(100 * frac, 2), "size": f"{W0}x{H0}", "n_components": 0,
         "bottom_pct": 0, "top_pct": 0, "side_pct": 0, "thin": False}
    t["coverage"] = "empty" if frac < 0.001 else "light" if frac < 0.05 else "medium" if frac < 0.25 else "heavy"
    mean = float(flat.mean())
    t["brightness"] = "dark" if mean < 45 else "medium" if mean < 120 else "bright"
    t["mean_brightness"] = round(mean, 1)

    # blobs
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_COMP]
    t["n_components"] = len(comps)
    if t["coverage"] == "empty" or not comps:
        t["where"], t["objects"] = "none", "none"
        return t

    # where: split the masked pixels that lie inside the inscribed ellipse (the usable circle of a fisheye) by direction
    yy, xx = np.mgrid[0:h, 0:AW]
    dx, dy = (xx - AW / 2) / (AW / 2), (yy - h / 2) / (h / 2)
    inside = dx ** 2 + dy ** 2 <= 1
    mi = (m > 0) & inside
    if mi.sum() < 0.005 * inside.sum():
        t["where"] = "corners"
    else:
        tot = float(mi.sum())
        bottom = float((mi & (dy > 0) & (np.abs(dy) >= np.abs(dx))).sum()) / tot
        top = float((mi & (dy < 0) & (np.abs(dy) >= np.abs(dx))).sum()) / tot
        side = 1 - bottom - top
        t["bottom_pct"], t["top_pct"], t["side_pct"] = round(100 * bottom), round(100 * top), round(100 * side)
        best = max((bottom, "bottom"), (top, "top"), (side, "sides"))
        t["where"] = best[1] if best[0] >= 0.70 else "mixed"

    # objects: how many separate masked blobs; thin: poles / wires / antennas (long and narrow)
    n_c = len(comps)
    t["objects"] = "single" if n_c == 1 else "few" if n_c <= 4 else "many"
    keep = np.isin(lab, comps).astype(np.uint8)
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        if min(a, b) <= 12 and max(a, b) >= 60:
            t["thin"] = True
    return t


def final_mask_path(out, rel, review, use_all):
    ed = os.path.join(out, "edited_masks", rel, "mask.bmp")
    cl = os.path.join(out, "masks_clean", rel, "mask.bmp")
    if review in ("edited", "verified") and os.path.exists(ed):
        return ed, "yes"  # your painted mask always wins
    if review == "verified" and os.path.exists(cl):
        return cl, "yes"
    if use_all and review not in ("exclude",):
        for p in (ed, cl):
            if os.path.exists(p):
                return p, "no"
    return None, ""


def build_subfolders(rows, root, dest):
    marker = os.path.join(dest, ".made_by_make_manifest")
    if os.path.exists(dest):
        if not os.path.exists(marker):
            sys.exit(f"{dest} exists and was not created by this script; choose a new --subfolders path")
        shutil.rmtree(dest)  # only removes symlinks/dirs we made; never follows links into the data
    os.makedirs(dest)
    open(marker, "w").close()
    for r in rows:
        for dim in DIMENSIONS:
            d = os.path.join(dest, dim, str(r[dim]), r["folder"])
            os.makedirs(d, exist_ok=True)
            os.symlink(os.path.join(root, r["folder"], mc.FLAT_NAME), os.path.join(d, mc.FLAT_NAME))
            os.symlink(r["_mask"], os.path.join(d, "mask.bmp"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default="results")
    ap.add_argument("--all", action="store_true", help="also tag folders you have not reviewed yet (marked reviewed=no)")
    ap.add_argument("--subfolders", metavar="DIR", help="also build category folders of symlinks in DIR")
    a = ap.parse_args()
    root, out = os.path.abspath(a.root), os.path.abspath(a.out)
    sp = os.path.join(out, "review_state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else {}
    review = {k: v["review"] for k, v in state.items()}

    rows = []
    for f in sorted(find_folders(root)):
        rel = os.path.relpath(f, root)
        mp, rv = final_mask_path(out, rel, review.get(rel, "todo"), a.all)
        if not mp:
            continue
        try:
            flat = mc.read_gray(os.path.join(f, mc.FLAT_NAME))
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape != flat.shape:
                print(f"skip {rel}: mask unreadable or wrong size")
                continue
            t = tag_one(flat, m >= 128)
        except mc.MaskError as e:
            print(f"skip {rel}: {e}")
            continue
        t.update({"folder": rel, "country": rel[:2], "reviewed": rv, "_mask": mp})
        rows.append(t)

    cols = ["folder", "reviewed", "country", "size", "coverage", "where", "objects", "thin", "brightness",
            "masked_pct", "bottom_pct", "top_pct", "side_pct", "n_components", "mean_brightness"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "dataset_manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lines = [f"{len(rows)} folders tagged ({sum(r['reviewed'] == 'yes' for r in rows)} reviewed"
             + (f", {sum(r['reviewed'] == 'no' for r in rows)} not reviewed yet - tentative)" if a.all else ")")]
    for dim in DIMENSIONS[:-1] + ("thin",):
        c = Counter(str(r[dim]) for r in rows)
        lines.append(f"\n{dim}:")
        lines += [f"  {k:12s} {v:5d}  {100 * v / len(rows):5.1f}%" for k, v in c.most_common()]
    cc = Counter(r["country"] for r in rows)
    lines.append(f"\ncountries: {len(cc)}  (top: {', '.join(f'{k}={v}' for k, v in cc.most_common(8))})")
    txt = "\n".join(lines)
    open(os.path.join(out, "manifest_summary.txt"), "w").write(txt + "\n")
    print(txt)
    if a.subfolders:
        build_subfolders(rows, root, os.path.abspath(a.subfolders))
        print(f"\ncategory folders (symlinks) built in {a.subfolders}")


if __name__ == "__main__":
    main()
