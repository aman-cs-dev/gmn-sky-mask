#!/usr/bin/env python3
"""Picks pilot cameras by quota and pulls extra flats for them (run this on Denis's server, centaurid).

    python3 pilot_pick.py pilot_cameras.csv

Goes through the cameras of pilot_cameras.csv in random order. A camera is kept when
  - its object-share group still has room (BIN_QUOTA),
  - its country is under its cap (COUNTRY_CAP / OTHER_CAP),
  - no camera of the same site was kept already (siblings have almost the same view),
  - and WANT flats can be found on nights FROM..TO that are at least MIN_GAP_DAYS apart (newest night first).
Flats go to  ~/pilot_nights/<camera>/<night>/flat.bmp ; the log is ~/pilot_nights/pilot_log.csv.
Nothing else is written or changed. Run it again to continue: cameras already done are counted, not repeated.
"""
import collections
import csv
import datetime
import glob
import os
import random
import sys
import tarfile

# ---------------- settings you may change ----------------
SRC = os.environ.get("PILOT_SRC", "/srv/meteor-ro/rms")
OUT = os.environ.get("PILOT_OUT", os.path.expanduser("~/pilot_nights"))
FROM = os.environ.get("PILOT_FROM", "20261022")    # nights allowed (after the original training flats and after the old test nights)
TO = os.environ.get("PILOT_TO", "20261109")
# cameras that must NOT be picked (one name per line), e.g. the cameras of an earlier round
EXCLUDE = set(open(os.environ["PILOT_EXCLUDE"]).read().split()) if os.environ.get("PILOT_EXCLUDE") else set()
# "camera_night" pairs that must NOT be used (nights that are already test pictures), one per line
SKIP_NIGHTS = set(open(os.environ["PILOT_SKIP"]).read().split()) if os.environ.get("PILOT_SKIP") else set()
WANT = 3                                # flats per camera
MIN_GAP_DAYS = 7                        # nights of one camera must be at least this far apart
MAX_MISS_FIRST = 6                      # give up on a camera if none of its first N archives in the window has a flat
SEED = 7
BIN_QUOTA = {"none": 6, "0-1%": 12, "1-5%": 18, "5-15%": 14, "15%+": 10}      # cameras wanted per object-share group (total 60)
COUNTRY_CAP = {"us": 10, "uk": 13, "nz": 8, "kr": 4, "au": 4, "ca": 3}        # at most this many cameras per country (= what round 1 got)
OTHER_CAP = 2                                                                  # ... for every other country
OTHER_TOTAL = 18                                                               # ... and at most this many cameras from all other countries together
# ----------------------------------------------------------


def day(night):
    return datetime.date(int(night[:4]), int(night[4:6]), int(night[6:8]))


def get_flat(archive):
    """the bytes of flat.bmp inside the archive, or None"""
    try:
        with tarfile.open(archive, "r:bz2") as tf:
            for m in tf:
                if m.isfile() and os.path.basename(m.name) == "flat.bmp":
                    return tf.extractfile(m).read()
    except Exception as e:                                  # a broken archive must not stop the run
        print(f"    could not read {os.path.basename(archive)}: {type(e).__name__}", flush=True)
    return None


def pull(camera):
    """up to WANT (night, archive, bytes) on nights FROM..TO, newest first, at least MIN_GAP_DAYS apart"""
    archives = sorted(glob.glob(f"{SRC}/{camera}/processed/*_metadata.tar.bz2"), reverse=True)
    window = []
    for a in archives:
        parts = os.path.basename(a).split("_")
        if len(parts) > 1 and parts[1].isdigit() and len(parts[1]) == 8 and FROM <= parts[1] <= TO and f"{camera}_{parts[1]}" not in SKIP_NIGHTS:
            window.append((parts[1], a))
    picked, tried, found_any = [], 0, False
    for night, a in window:
        if len(picked) >= WANT:
            break
        if any(abs((day(night) - day(p[0])).days) < MIN_GAP_DAYS for p in picked):
            continue
        data = get_flat(a)
        tried += 1
        if data:
            picked.append((night, os.path.basename(a), data)); found_any = True
        elif not found_any and tried >= MAX_MISS_FIRST:
            break
    return picked


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    random.Random(SEED).shuffle(rows)
    os.makedirs(OUT, exist_ok=True)
    log_path = f"{OUT}/pilot_log.csv"
    new_log = not os.path.exists(log_path)
    log = open(log_path, "a", newline="")
    wr = csv.writer(log)
    if new_log:
        wr.writerow(["camera", "country", "object_bin", "object_percent", "night", "archive"])

    got_bin, got_ctry, sites, chosen = collections.Counter(), collections.Counter(), set(), []
    by_cam = {r["camera"]: r for r in rows}
    for cam in sorted(os.listdir(OUT)):                     # continue an interrupted run
        d = f"{OUT}/{cam}"
        if cam in by_cam and os.path.isdir(d) and len([n for n in os.listdir(d) if os.path.exists(f"{d}/{n}/flat.bmp")]) >= WANT:
            r = by_cam[cam]
            got_bin[r["object_bin"]] += 1; got_ctry[r["country"]] += 1; sites.add(cam[:5]); chosen.append(cam)
    print(f"{len(chosen)} cameras already done from an earlier run", flush=True)

    full = lambda: all(got_bin[b] >= q for b, q in BIN_QUOTA.items())
    for r in rows:
        if full():
            break
        cam, ctry, b = r["camera"], r["country"], r["object_bin"]
        if cam in EXCLUDE or cam in chosen or b not in BIN_QUOTA or got_bin[b] >= BIN_QUOTA[b]:
            continue
        if got_ctry[ctry] >= COUNTRY_CAP.get(ctry, OTHER_CAP) or cam[:5] in sites:
            continue
        if ctry not in COUNTRY_CAP and sum(v for k, v in got_ctry.items() if k not in COUNTRY_CAP) >= OTHER_TOTAL:
            continue
        picked = pull(cam)
        if len(picked) < WANT:
            print(f"skip {cam} ({ctry}, {b}): only {len(picked)} usable nights", flush=True)
            continue
        for night, arch, data in picked:
            os.makedirs(f"{OUT}/{cam}/{night}", exist_ok=True)
            with open(f"{OUT}/{cam}/{night}/flat.bmp", "wb") as fh:
                fh.write(data)
            wr.writerow([cam, ctry, b, r["object_percent"], night, arch])
        log.flush()
        got_bin[b] += 1; got_ctry[ctry] += 1; sites.add(cam[:5]); chosen.append(cam)
        print(f"kept {cam} ({ctry}, {b}): nights {', '.join(p[0] for p in picked)}   [{len(chosen)} cameras]", flush=True)

    lines = ["", "SUMMARY"]
    lines.append("object share group:  " + ", ".join(f"{b} {got_bin[b]}/{q}" for b, q in BIN_QUOTA.items()))
    lines.append("by country:          " + ", ".join(f"{k} {v}" for k, v in got_ctry.most_common()))
    lines.append(f"total: {len(chosen)} cameras, {len(chosen) * WANT} flats" + ("" if full() else "   (some groups could not be filled)"))
    print("\n".join(lines), flush=True)
    open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
    print("finished")


if __name__ == "__main__":
    main()
