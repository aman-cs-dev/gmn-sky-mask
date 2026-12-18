#!/usr/bin/env python3
"""Which cameras are NEW, and how many have a flat (and a mask) in their recent archives? Run on Denis's server (centaurid).

    nohup nice python3 scan_new_flats.py known_cameras.txt 20261125 > scan_new.log 2>&1 &

known_cameras.txt = one camera name per line: every camera we already used for training or testing.
The second argument is the first night to look at (default 20261125).
READ-ONLY: it only lists the archives in /srv/meteor-ro/rms/<camera>/processed/ and looks at the file NAMES inside the newest
few of them. Nothing is extracted, copied or changed. Writes ~/scan_new/scan_new.csv and prints a summary at the end.
"""
import collections
import csv
import glob
import os
import sys
import tarfile
import time

SRC = os.environ.get("SCAN_SRC", "/srv/meteor-ro/rms")
OUT = os.environ.get("SCAN_OUT", os.path.expanduser("~/scan_new"))
CHECK_NEWEST = 3                       # how many of a camera's newest archives in the window are opened to look for flat.bmp / mask.bmp

known = set(open(sys.argv[1]).read().split())
FROM = sys.argv[2] if len(sys.argv) > 2 else "20261125"


def night_of(path):
    parts = os.path.basename(path).split("_")
    return parts[1] if len(parts) > 1 and parts[1].isdigit() and len(parts[1]) == 8 else None


def look_inside(archive):
    """(has flat.bmp, has mask.bmp): only member names are read"""
    flat = mask = False
    try:
        with tarfile.open(archive, "r:bz2") as tf:
            for m in tf:
                name = os.path.basename(m.name)
                flat = flat or name == "flat.bmp"
                mask = mask or name == "mask.bmp"
                if flat and mask:
                    break
    except Exception:
        pass
    return flat, mask


os.makedirs(OUT, exist_ok=True)
cams = sorted(d for d in os.listdir(SRC) if os.path.isdir(f"{SRC}/{d}"))
print(f"{len(cams)} camera folders in {SRC}; {len(known)} cameras already used; looking at nights from {FROM}", flush=True)

rows = []
T0 = time.time()
for k, cam in enumerate(cams, 1):
    archives = sorted(glob.glob(f"{SRC}/{cam}/processed/*_metadata.tar.bz2"))
    nights = [(night_of(a), a) for a in archives if night_of(a)]
    if not nights:
        print(f"{k:5d}/{len(cams)} {cam:9s} no archives            [{time.time() - T0:.0f} s]", flush=True)
        continue
    first_night = min(n for n, _ in nights)
    window = sorted((n, a) for n, a in nights if n >= FROM)
    if not window:
        print(f"{k:5d}/{len(cams)} {cam:9s} none since {FROM}        [{time.time() - T0:.0f} s]", flush=True)
        continue
    flat = mask = False
    flat_night = ""
    for n, a in reversed(window[-CHECK_NEWEST:]):          # newest first
        f, m = look_inside(a)
        if f and not flat:
            flat_night = n
        flat, mask = flat or f, mask or m
        if flat and mask:
            break
    rows.append([cam, cam[:2], "yes" if cam in known else "NEW", first_night, len(window), min(CHECK_NEWEST, len(window)),
                 "yes" if flat else "no", "yes" if mask else "no", flat_night])
    print(f"{k:5d}/{len(cams)} {cam:9s} {'NEW  ' if cam not in known else 'known'} nights {len(window):3d}  flat {'yes' if flat else 'no '}  mask {'yes' if mask else 'no '}  [{time.time() - T0:.0f} s]", flush=True)

with open(f"{OUT}/scan_new.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["camera", "country", "already_used", "first_archive_night", "nights_in_window", "archives_checked", "has_flat", "has_mask", "newest_flat_night"])
    w.writerows(rows)

active = rows
new = [r for r in rows if r[2] == "NEW"]
old = [r for r in rows if r[2] == "yes"]
print(f"\nSUMMARY (nights from {FROM})")
print(f"cameras with archives in the window:        {len(active)}")
print(f"  already used (known):                      {len(old)}   | with a flat: {sum(r[6] == 'yes' for r in old)}")
print(f"  NEW (never used by us):                    {len(new)}   | with a flat: {sum(r[6] == 'yes' for r in new)} | with flat AND mask: {sum(r[6] == 'yes' and r[7] == 'yes' for r in new)}")
print("NEW cameras with a flat, by country:", dict(collections.Counter(r[1] for r in new if r[6] == "yes").most_common()))
print("NEW cameras with a flat, by first archive night (do they really just start?):", sorted(r[3] for r in new if r[6] == "yes")[:10], "...")
print(f"\ndetails: {OUT}/scan_new.csv")
print("finished")
