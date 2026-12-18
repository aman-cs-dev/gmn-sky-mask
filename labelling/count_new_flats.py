#!/usr/bin/env python3
"""How many flats do the NEW cameras have? Run on Denis's server (centaurid). READ-ONLY.

    nohup nice python3 count_new_flats.py known_cameras.txt > count_new.log 2>&1 &
    tail -f count_new.log

known_cameras.txt = one camera name per line: every camera we already used for training or testing.
Only cameras that are NOT in that list are looked at. For each one, the nightly archives in
/srv/meteor-ro/rms/<camera>/processed/*_metadata.tar.bz2 are listed and the newest MAX_ARCHIVES of them are opened
(only the file names inside are read; set MAX_ARCHIVES=100 for more) to see whether they contain flat.bmp. Nothing is extracted, copied or changed.
One line is printed per camera as soon as it is done. At the end: a summary, and the table in ~/scan_new/new_cameras_flats.csv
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
MAX_ARCHIVES = int(os.environ.get("MAX_ARCHIVES", 20))     # newest archives opened per camera (the other nights are only counted, not opened)

known = set(open(sys.argv[1]).read().split())


def night_of(path):
    parts = os.path.basename(path).split("_")
    return parts[1] if len(parts) > 1 and parts[1].isdigit() and len(parts[1]) == 8 else None


def has_flat(archive):
    try:
        with tarfile.open(archive, "r:bz2") as tf:
            for m in tf:
                if os.path.basename(m.name) == "flat.bmp":
                    return True
    except Exception:
        pass
    return False


os.makedirs(OUT, exist_ok=True)
cams = sorted(d for d in os.listdir(SRC) if os.path.isdir(f"{SRC}/{d}") and len(d) == 6 and d not in known)    # camera folders have 6-character names
print(f"{len(cams)} NEW cameras (in {SRC} but not in {sys.argv[1]}); counting their flats", flush=True)

rows = []
T0 = time.time()
for k, cam in enumerate(cams, 1):
    archives = [(night_of(a), a) for a in glob.glob(f"{SRC}/{cam}/processed/*_metadata.tar.bz2")]
    archives = sorted((n, a) for n, a in archives if n)
    if not archives:
        rows.append([cam, cam[:2], 0, 0, "", ""])
        print(f"{k:4d}/{len(cams)} {cam:9s} empty (no nightly archives)            [{time.time() - T0:.0f} s]", flush=True)
        continue
    checked = archives[-MAX_ARCHIVES:]
    flat_nights = [n for n, a in checked if has_flat(a)]
    rows.append([cam, cam[:2], len(archives), len(flat_nights), archives[0][0], flat_nights[-1] if flat_nights else ""])
    print(f"{k:4d}/{len(cams)} {cam:9s} nights {len(archives):4d}  with a flat {len(flat_nights):3d} of the newest {len(checked)}  (first night {archives[0][0]}, newest flat {flat_nights[-1] if flat_nights else '-'})  [{time.time() - T0:.0f} s]", flush=True)

with open(f"{OUT}/new_cameras_flats.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["camera", "country", "nights_with_archive", "nights_with_flat_in_newest_%d" % MAX_ARCHIVES, "first_night", "newest_flat_night"])
    w.writerows(rows)

have = [r for r in rows if r[3] > 0]
print(f"\nSUMMARY: {len(rows)} new cameras")
print(f"  empty (no archives):            {sum(r[2] == 0 for r in rows)}")
print(f"  archives but no flat:           {sum(r[2] > 0 and r[3] == 0 for r in rows)}")
print(f"  with at least 1 flat:           {len(have)}   (total flats: {sum(r[3] for r in have)})")
print(f"    1-4 flats: {sum(1 <= r[3] <= 4 for r in rows)} | 5-9 flats: {sum(5 <= r[3] <= 9 for r in rows)} | 10+ flats: {sum(r[3] >= 10 for r in rows)}")
print("  cameras with a flat, by country:", dict(collections.Counter(r[1] for r in have).most_common()))
print(f"\ndetails: {OUT}/new_cameras_flats.csv")
print("finished")
