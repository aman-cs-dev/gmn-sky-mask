#!/usr/bin/env python3
"""Check (and clean) sky masks for a whole tree of folders.

Each folder is expected to hold  flat.bmp  (sky image)  and  mask.bmp  (or masked.bmp).
Convention: white (255) = sky / keep, black (0) = masked (non-movable objects).

    python check_masks.py /path/to/mask_data  [--out results] [--refine] [--workers 8]

Nothing in the input folder is ever modified. Results go to --out:
    report.csv          one row per folder: status, issues, metrics
    summary.txt         counts per status / issue
    trusted.txt         folders whose mask is clean enough to train on without a human look
    review.txt          folders a human should look at (see review/<folder>.png)
    masks_clean/<f>/mask.bmp   strict 0/255, single-channel, same size as flat.bmp
    review/<f>.png      flat | original mask + suspect edges | cleaned mask
    sheets/page_NNN.png contact sheets of EVERY folder (mask outlined in red), riskiest first - page
                        through these once to eyeball all masks; sheets/index.csv maps page -> folders
    refined/<f>/mask.bmp       (--refine only) boundary snapped to the image with GrabCut

Statuses
    OK      already a clean binary mask, nothing suspicious
    FIXED   format/noise problems repaired automatically (see `issues`); safe to use
    REVIEW  something that cannot be decided automatically - look at review/<f>.png
    ERROR   no usable mask at all (missing / empty / not an image / photo)
"""
import argparse
import csv
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import maskcore as mc

MISS_REVIEW = 0.06      # fraction of "sky" covered by strong edge structure -> likely missed object
MIN_MASKED_FOR_POLARITY = 0.05


# --------------------------------------------------------------------------- per-folder check
def check_folder(args):
    folder, rel, out, opts = args
    row = {"folder": rel, "status": "", "issues": "", "flat_wh": "", "mask_wh": "", "masked_pct": "",
           "miss_score": "", "detail": ""}
    issues, details = [], []
    status = "OK"

    def bump(s):
        nonlocal status
        order = {"OK": 0, "FIXED": 1, "REVIEW": 2, "ERROR": 3}
        if order[s] > order[status]:
            status = s

    try:
        # ---- load
        try:
            flat = mc.read_gray(os.path.join(folder, mc.FLAT_NAME))
        except mc.MaskError as e:
            issues.append("FLAT_" + e.code)
            details.append(f"flat.bmp: {e}")
            raise _Stop("ERROR")
        row["flat_wh"] = f"{flat.shape[1]}x{flat.shape[0]}"
        mpath = mc.find_mask_path(folder)
        try:
            g = mc.read_gray(mpath)
        except mc.MaskError as e:
            issues.append("MASK_" + e.code)
            details.append(f"{os.path.basename(mpath)}: {e}")
            # still make a review picture of the flat + edge structure so a mask can be drawn by hand
            _write_review(out, rel, flat, None, None, None, issues)
            raise _Stop("ERROR")
        row["mask_wh"] = f"{g.shape[1]}x{g.shape[0]}"
        fmt = mc.image_format(mpath)
        if fmt and fmt != "BMP":
            issues.append(f"WRONG_FORMAT_{fmt}")
            details.append(f"{os.path.basename(mpath)} is really a {fmt} (lossy: edge pixels are noisy)")
            bump("FIXED")

        # ---- interpret the mask file
        mid = float(((g > 8) & (g < 247)).mean())
        if mid > 0.03:
            sky, note = mc.derive_from_photo_mask(g)
            if sky is None:
                issues.append("MASK_IS_PHOTO")
                details.append(note)
                _write_review(out, rel, flat, None, None, None, issues)
                raise _Stop("ERROR")
            issues.append("MASK_IS_PHOTO_DERIVED")  # needs a human to confirm the derivation
            details.append(note)
            bump("REVIEW")
        else:
            sky = g >= 128
            if mid > 0 or len(np.unique(g)) > 2:
                issues.append("NON_BINARY_VALUES")
                bump("FIXED")

        orig_sky = sky.copy()  # for the review picture (at mask resolution)

        # ---- size
        if sky.shape != flat.shape:
            fh, fw = flat.shape
            mh, mw = sky.shape
            exact = abs(fw / fh - mw / mh) < 0.01 and abs(fw / mw - fh / mh) < 0.01
            sky = mc.resize_sky(sky, (fw, fh))
            if exact:
                issues.append("SIZE_RESCALED")
                details.append(f"mask {mw}x{mh} rescaled to flat {fw}x{fh}")
                bump("FIXED")
            else:
                issues.append("SIZE_MISMATCH")
                details.append(f"mask {mw}x{mh} stretched to flat {fw}x{fh}")
                bump("REVIEW")
            orig_sky = sky.copy()
        # ---- degenerate masks
        masked_frac = float((~sky).mean())
        if masked_frac >= 0.999:
            issues.append("ALL_BLACK")
            details.append("entire mask is masked (nothing usable) - or polarity inverted on an empty mask")
            bump("REVIEW")

        # ---- noise clean-up (deterministic)
        scale = (flat.shape[1] / 1280.0) ** 2
        sky_c, n_sp, n_ho = mc.clean_binary(sky, int(opts["min_speck"] * scale), int(opts["min_hole"] * scale))
        if n_sp or n_ho:
            issues.append("SPECKS_REMOVED")
            details.append(f"{n_sp} tiny masked specks removed, {n_ho} tiny sky holes filled")
            bump("FIXED")
        sky = sky_c
        masked_frac = float((~sky).mean())
        row["masked_pct"] = f"{100 * masked_frac:.1f}"

        # ---- content check against the image
        edges, g_small = mc.edge_map(flat)
        eh, ew = edges.shape
        s_small = cv2.resize(sky.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST) > 0
        er_sky = cv2.erode(s_small.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        dil = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        miss = float((dil & er_sky).sum() / max(er_sky.sum(), 1))
        row["miss_score"] = f"{miss:.3f}"
        suspect = dil & er_sky
        if miss >= MISS_REVIEW:
            issues.append("POSSIBLE_MISSED_OBJECT")
            details.append(f"strong edge structure covers {miss:.0%} of the sky area (yellow in review image)")
            bump("REVIEW")

        er_obj = cv2.erode((~s_small).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if er_obj.sum() > MIN_MASKED_FOR_POLARITY * er_obj.size and er_sky.sum() > 2000:
            dm, ds = float(edges[er_obj].mean()), float(edges[er_sky].mean())
            if ds > 0.02 and dm < 0.5 * ds and masked_frac < 0.6:
                issues.append("POSSIBLY_INVERTED")
                details.append(f"masked area has less structure ({dm:.2f}) than sky area ({ds:.2f})")
                bump("REVIEW")

        if masked_frac < 0.001 and miss < MISS_REVIEW:
            details.append("no masked pixels (clear sky, nothing to mask)")

        # ---- outputs
        clean_u8 = (sky.astype(np.uint8) * 255)
        _save_bmp(os.path.join(out, "masks_clean", rel, "mask.bmp"), clean_u8)
        if opts["refine"] and masked_frac > 0.001 and masked_frac < 0.999:
            ref = mc.refine_grabcut(flat, sky)
            _save_bmp(os.path.join(out, "refined", rel, "mask.bmp"), ref.astype(np.uint8) * 255)
            details.append(f"refined mask differs from clean mask in {100 * float((ref != sky).mean()):.2f}% of pixels")
        if status in ("REVIEW", "ERROR") or opts["all_review_images"]:
            _write_review(out, rel, flat, orig_sky, sky, (suspect, ew, eh), issues)

    except _Stop as st:
        status = st.status
    except Exception as e:  # noqa: BLE001  - one bad folder must not kill a 1300-folder run
        status = "ERROR"
        issues.append("EXCEPTION")
        details.append("".join(traceback.format_exception_only(type(e), e)).strip())

    row["status"] = status
    row["issues"] = ";".join(issues)
    row["detail"] = " | ".join(details)
    return row


class _Stop(Exception):
    def __init__(self, status):
        self.status = status


def _save_bmp(path, u8):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, u8)


def _write_review(out, rel, flat, orig_sky, new_sky, suspect, issues):
    """flat (contrast-stretched) | original mask outline + suspect edges | cleaned mask tinted."""
    W = 640
    h, w = flat.shape
    H = round(h * W / w)
    f = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)
    f = cv2.createCLAHE(3.0, (8, 8)).apply(f)
    base = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    p1, p2, p3 = base.copy(), base.copy(), base.copy()
    if suspect is not None:
        sm, ew, eh = suspect
        sm = cv2.resize(sm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        p2[sm] = (0, 255, 255)
    if orig_sky is not None:
        o = cv2.resize(orig_sky.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnt, _ = cv2.findContours(o, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(p2, cnt, -1, (0, 0, 255), 1)
    if new_sky is not None:
        n = cv2.resize(new_sky.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        tint = p3.copy()
        tint[~n] = (0, 0, 255)
        p3 = cv2.addWeighted(p3, 0.55, tint, 0.45, 0)
    panels = [p1, p2, p3]
    img = np.hstack(panels)
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, f"{rel}  [{', '.join(issues)}]", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    for i, t in enumerate(["flat", "orig mask outline (red) + suspect edges (yellow)", "cleaned mask (red = masked)"]):
        cv2.putText(img, t, (i * W + 6, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    path = os.path.join(out, "review", rel.replace(os.sep, "__") + ".png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)


# --------------------------------------------------------------------------- contact sheets
SHEET_COLS, SHEET_ROWS, TILE_W, TILE_H = 4, 3, 480, 270
_SEVERITY = {"ERROR": 0, "REVIEW": 1, "FIXED": 2, "OK": 3}


def render_sheet(args):
    """One page: SHEET_COLS x SHEET_ROWS tiles of contrast-stretched flat + cleaned mask (tinted, outlined)."""
    page, items, root, out = args
    canvas = np.zeros((SHEET_ROWS * TILE_H, SHEET_COLS * TILE_W, 3), np.uint8)
    for i, (rel, status, miss) in enumerate(items):
        tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        label = f"{page:03d}.{i + 1:02d} {rel} {status}" + (f" miss={miss}" if miss else "")
        try:
            flat = mc.read_gray(os.path.join(root, rel, mc.FLAT_NAME))
            f = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.resize(flat, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA))
            tile = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
            mp = os.path.join(out, "masks_clean", rel, "mask.bmp")
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if os.path.exists(mp) else None
            if m is None:
                label += " NO MASK"
                cv2.putText(tile, "NO MASK", (TILE_W // 2 - 60, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                sky = cv2.resize((m > 127).astype(np.uint8), (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
                tint = tile.copy()
                tint[sky == 0] = (0, 0, 255)
                tile = cv2.addWeighted(tile, 0.7, tint, 0.3, 0)
                cnt, _ = cv2.findContours(sky, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(tile, cnt, -1, (0, 255, 255), 1)
        except Exception as e:  # noqa: BLE001
            label += f" LOAD-FAIL {type(e).__name__}"
        cv2.rectangle(tile, (0, 0), (TILE_W, 18), (0, 0, 0), -1)
        cv2.putText(tile, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        r, c = divmod(i, SHEET_COLS)
        canvas[r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W] = tile
        cv2.rectangle(canvas, (c * TILE_W, r * TILE_H), ((c + 1) * TILE_W - 1, (r + 1) * TILE_H - 1), (60, 60, 60), 1)
    path = os.path.join(out, "sheets", f"page_{page:03d}.png")
    cv2.imwrite(path, canvas)
    return page


def make_sheets(rows, root, out, workers):
    """Riskiest first: ERROR, REVIEW, FIXED, OK; within a status, highest missed-structure score first."""
    order = sorted(rows, key=lambda r: (_SEVERITY[r["status"]], -(float(r["miss_score"]) if r["miss_score"] else 0.0), r["folder"]))
    per = SHEET_COLS * SHEET_ROWS
    os.makedirs(os.path.join(out, "sheets"), exist_ok=True)
    jobs, index = [], []
    for p in range(0, len(order), per):
        chunk = order[p:p + per]
        items = [(r["folder"], r["status"], r["miss_score"]) for r in chunk]
        jobs.append((p // per + 1, items, root, out))
        index += [(p // per + 1, i + 1, r["folder"], r["status"]) for i, r in enumerate(chunk)]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(render_sheet, jobs))
    with open(os.path.join(out, "sheets", "index.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "position", "folder", "status"])
        w.writerows(index)
    return len(jobs)


# --------------------------------------------------------------------------- driver
def find_folders(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if mc.FLAT_NAME in filenames or any(n in filenames for n in mc.MASK_NAMES):
            found.append(dirpath)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="parent folder containing one sub-folder per sample")
    ap.add_argument("--out", default="mask_check_results", help="output directory (default: %(default)s)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--refine", action="store_true", help="also write GrabCut boundary-snapped masks to refined/")
    ap.add_argument("--min-speck", type=int, default=30, help="masked blobs smaller than this many px (at 1280 wide) are removed")
    ap.add_argument("--min-hole", type=int, default=30, help="sky holes smaller than this many px (at 1280 wide) are filled")
    ap.add_argument("--all-review-images", action="store_true", help="write a review image for every folder, not just flagged ones")
    ap.add_argument("--no-sheets", action="store_true", help="skip the contact sheets")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N folders (for a quick test)")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")
    folders = find_folders(root)
    if a.limit:
        folders = folders[: a.limit]
    if not folders:
        sys.exit("no folders containing flat.bmp / mask.bmp found")
    out = os.path.abspath(a.out)
    if out == root or out.startswith(root + os.sep):
        sys.exit("--out must not be inside the input folder (inputs are never modified)")
    os.makedirs(out, exist_ok=True)
    opts = {"refine": a.refine, "min_speck": a.min_speck, "min_hole": a.min_hole, "all_review_images": a.all_review_images}
    jobs = [(f, os.path.relpath(f, root), out, opts) for f in folders]
    print(f"{len(jobs)} folders, {a.workers} workers -> {out}")

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(check_folder, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)

    cols = ["folder", "status", "issues", "flat_wh", "mask_wh", "masked_pct", "miss_score", "detail"]
    with open(os.path.join(out, "report.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    trusted = [r["folder"] for r in rows if r["status"] in ("OK", "FIXED")]
    review = [r["folder"] for r in rows if r["status"] in ("REVIEW", "ERROR")]
    open(os.path.join(out, "trusted.txt"), "w").write("\n".join(trusted) + "\n")
    open(os.path.join(out, "review.txt"), "w").write("\n".join(review) + "\n")

    st = Counter(r["status"] for r in rows)
    iss = Counter(i for r in rows for i in r["issues"].split(";") if i)
    lines = [f"folders checked: {len(rows)}", ""]
    lines += [f"  {k:7s} {st.get(k, 0):5d}" for k in ("OK", "FIXED", "REVIEW", "ERROR")]
    lines += ["", "issue counts:"] + [f"  {k:28s} {v:5d}" for k, v in iss.most_common()]
    lines += ["", f"trusted (OK+FIXED): {len(trusted)}   needs a human look (REVIEW+ERROR): {len(review)}"]
    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)
    if not a.no_sheets:
        n = make_sheets(rows, root, out, a.workers)
        print(f"\n{n} contact-sheet pages -> {os.path.join(out, 'sheets')}  (start at page_001.png: riskiest first)")


if __name__ == "__main__":
    main()
