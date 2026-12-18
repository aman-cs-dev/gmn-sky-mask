#!/usr/bin/env python3
"""Take ONE flat from each new camera that has flats. Run on Denis's server (centaurid) after count_new_flats.py has finished.

    python3 fetch_new_flats.py                      # reads ~/scan_new/new_cameras_flats.csv, writes ~/new_flats/<camera>/<night>/

For every camera with at least one flat, the archive of its newest night with a flat is opened
(/srv/meteor-ro/rms/<camera>/processed/*_<night>_*_metadata.tar.bz2) and only  flat.bmp  (and  mask.bmp  if the archive has one)
is copied out. The archives are only read. Nothing is changed or deleted. Existing output folders are skipped, so it can be run again.
Same folder layout as test_sets/big4_nov3, so the mask editor can open the result: ~/new_flats/<camera>/<night>/{flat.bmp, mask.bmp}.
"""
import csv
import glob
import os
import sys
import tarfile
import time

SRC = os.environ.get("SCAN_SRC", "/srv/meteor-ro/rms")
CSV = os.environ.get("SCAN_CSV", os.path.expanduser("~/scan_new/new_cameras_flats.csv"))
OUT = os.environ.get("FETCH_OUT", os.path.expanduser("~/new_flats"))

with open(CSV, newline="") as fh:
    rows = list(csv.reader(fh))[1:]
todo = [(r[0], r[5]) for r in rows if len(r) >= 6 and r[3] not in ("", "0") and r[5]]       # camera, newest night with a flat
print(f"{len(todo)} cameras with a flat; writing to {OUT}", flush=True)

n_ok = n_mask = 0
T0 = time.time()
for k, (cam, night) in enumerate(todo, 1):
    dest = f"{OUT}/{cam}/{night}"
    if os.path.exists(f"{dest}/flat.bmp"):
        print(f"{k:3d}/{len(todo)} {cam} {night} already there", flush=True)
        n_ok += 1
        continue
    found = sorted(glob.glob(f"{SRC}/{cam}/processed/*_{night}_*_metadata.tar.bz2"))
    if not found:
        print(f"{k:3d}/{len(todo)} {cam} {night} ARCHIVE NOT FOUND", flush=True)
        continue
    got = {}
    try:
        with tarfile.open(found[0], "r:bz2") as tf:
            for m in tf:
                name = os.path.basename(m.name)
                if name in ("flat.bmp", "mask.bmp") and m.isfile() and name not in got:
                    got[name] = tf.extractfile(m).read()
                if len(got) == 2:
                    break
    except Exception as e:
        print(f"{k:3d}/{len(todo)} {cam} {night} ERROR {type(e).__name__}: {e}", flush=True)
        continue
    if "flat.bmp" not in got:
        print(f"{k:3d}/{len(todo)} {cam} {night} no flat.bmp in the archive", flush=True)
        continue
    os.makedirs(dest, exist_ok=True)
    for name, data in got.items():                 # written under a fixed name inside our own folder
        with open(f"{dest}/{name}", "wb") as fh:
            fh.write(data)
    n_ok += 1
    n_mask += "mask.bmp" in got
    print(f"{k:3d}/{len(todo)} {cam} {night} flat {len(got['flat.bmp']) // 1024} KB  mask {'yes' if 'mask.bmp' in got else 'no'}   [{time.time() - T0:.0f} s]", flush=True)

print(f"\nSUMMARY: {n_ok} flats copied, {n_mask} of them with a mask.bmp in the archive")
print(f"folder: {OUT}")
print("finished")
