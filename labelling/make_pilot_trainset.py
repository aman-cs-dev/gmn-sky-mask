#!/usr/bin/env python3
"""Splits the reviewed pilot nights into EXTRA TRAINING nights and a HELD-OUT TEST night per camera.

    .venv/bin/python make_pilot_trainset.py --dry-run     # only prints the tables, writes nothing
    .venv/bin/python make_pilot_trainset.py               # builds the folders

Reads  results_pilot_review/ (review_state.json, pilot_checks.csv, final_dataset/) and pilot_cameras.csv.
For every camera, the TEST night is picked at random (fixed seed) among its approved nights that are NOT almost the same
picture as the camera's training flat (mean abs difference >= MIN_DIFF); all its other approved nights are extra training nights.
A camera with no such night has no test night (all its nights go to training).
Writes (new folders only, it stops if they exist):
  ml_models/u_net/1649_images/final_dataset/   the 1531 originals (hard links to u_net/1531_images/final_dataset: instant, no extra
                                               disk space, the 1531 folder is not touched) + the 118 extra nights <camera>_<night>/{flat.bmp, mask.bmp}
  ml_models/test_sets/pilot_heldout/<camera>_<night>/{flat.bmp, mask.bmp}           test pictures (never trained on)
  results_pilot_review/pilot_manifest.csv                                           one row per picture: split, country, object group
"""
import collections
import csv
import json
import os
import random
import shutil
import subprocess
import sys

ML = "/home/asharma/Desktop/ml_models"
PROJ = "/home/asharma/source/gmn_auto_mask"
R = os.environ.get("PILOT_ROUND", "")        # "" = round 1 (adds to the 1531 set), "2" = round 2 (adds to the 1649 set)
REV = f"{PROJ}/results_pilot_review{R}"
ORIG = f"{ML}/u_net/{'1649' if R else '1531'}_images/final_dataset"
HELD = f"{ML}/test_sets/pilot_heldout{R}"
MIN_DIFF = 5.0          # a night closer to the training flat than this (mean abs grey-level difference) is not a useful test
SEED = 7
BINS = ["none", "0-1%", "1-5%", "5-15%", "15%+"]
BIG4 = ("uk", "us", "nz", "kr")
dry = "--dry-run" in sys.argv

if not os.path.isdir(ORIG):
    sys.exit(f"{ORIG} not found")

state = json.load(open(f"{REV}/review_state.json"))
meta = {r["camera"]: r for r in csv.DictReader(open(f"{PROJ}/pilot_cameras.csv"))}
chk = {r["picture"]: r for r in csv.DictReader(open(f"{REV}/pilot_checks.csv"))}
approved = collections.defaultdict(list)
for k, v in sorted(state.items()):
    if v["review"] in ("edited", "verified"):
        cam, night = k.split("/")
        approved[cam].append(night)

rng = random.Random(SEED)
split = {}                                              # "camera/night" -> "train" | "test"
no_test = []
for cam in sorted(approved):
    nights = approved[cam]
    cands = [n for n in nights if float(chk[f"{cam}/{n}"]["mean_abs_diff_vs_training_flat"]) >= MIN_DIFF]
    test = rng.choice(cands) if cands and len(nights) >= 2 else None
    if test is None:
        no_test.append(cam)
    for n in nights:
        split[f"{cam}/{n}"] = "test" if n == test else "train"


def table(keys, title):
    t = collections.defaultdict(collections.Counter)
    for k in keys:
        m = meta[k.split("/")[0]]
        t[m["country"]][m["object_bin"]] += 1
    order = sorted(t, key=lambda c: (c not in BIG4, -sum(t[c].values()), c))
    print(f"\n{title}: {len(keys)} pictures from {len({k.split('/')[0] for k in keys})} cameras")
    print(f"{'country':9s}" + "".join(f"{b:>7s}" for b in BINS) + f"{'total':>7s}")
    for c in order[:9]:
        print(f"{c:9s}" + "".join(f"{t[c][b]:7d}" for b in BINS) + f"{sum(t[c].values()):7d}")
    rest = order[9:]
    if rest:
        print(f"{'others':9s}" + "".join(f"{sum(t[c][b] for c in rest):7d}" for b in BINS) + f"{sum(sum(t[c].values()) for c in rest):7d}")
    tot = collections.Counter(meta[k.split('/')[0]]["object_bin"] for k in keys)
    print(f"{'ALL':9s}" + "".join(f"{tot[b]:7d}" for b in BINS) + f"{len(keys):7d}")
    b4 = sum(1 for k in keys if meta[k.split("/")[0]]["country"] in BIG4)
    print(f"big four: {b4} of {len(keys)} = {100 * b4 / max(len(keys), 1):.0f}%   (the dataset has 55%)")


test_keys = [k for k, s in split.items() if s == "test"]
train_keys = [k for k, s in split.items() if s == "train"]
table(test_keys, "HELD-OUT TEST NIGHTS (never trained on)")
table(train_keys, "EXTRA TRAINING NIGHTS")
print("\ncameras without a test night:", no_test or "none")
print("test nights too close to the training flat (diff < MIN_DIFF): none, by construction")

n_orig = len([d for d in os.listdir(ORIG) if not d.startswith(".")])
ROOT1649 = f"{ML}/u_net/{n_orig + len(train_keys)}_images"      # named after the picture count, e.g. 1649 for round 1
EXTRA = f"{ROOT1649}/final_dataset"          # originals + extra nights end up together here
print(f"\nnew training set: {EXTRA}  ({n_orig} originals + {len(train_keys)} extra nights = {n_orig + len(train_keys)})")

if dry:
    print("\n(dry run: nothing written)")
    sys.exit(0)

for p in (EXTRA, HELD):
    if os.path.exists(p):
        sys.exit(f"{p} already exists: remove it first if you want to rebuild")
os.makedirs(ROOT1649, exist_ok=True)
subprocess.run(["cp", "-al", ORIG, EXTRA], check=True)       # hard-link copy of the 1531 originals: instant, uses no extra disk space
n_orig = len([d for d in os.listdir(EXTRA) if not d.startswith(".")])
print(f"1531 originals linked into {EXTRA}: {n_orig} folders")
os.makedirs(HELD)
rows = []
for k, s in sorted(split.items()):
    cam, night = k.split("/")
    src = f"{REV}/final_dataset/{cam}/{night}"
    dst = f"{HELD if s == 'test' else EXTRA}/{cam}_{night}"
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists: a camera_night folder clashes with an original folder name")
    os.makedirs(dst)
    for f in ("flat.bmp", "mask.bmp"):
        shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")
    m = meta[cam]
    rows.append([cam, night, s, m["country"], m["object_bin"], m["object_percent"], chk[k]["mean_abs_diff_vs_training_flat"], chk[k]["correlation_vs_training_flat"]])
with open(f"{REV}/pilot_manifest.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["camera", "night", "split", "country", "object_bin", "object_percent_of_training_mask", "mean_abs_diff_vs_training_flat", "correlation_vs_training_flat"])
    w.writerows(rows)
n_all = len([d for d in os.listdir(EXTRA) if not d.startswith(".")])
print(f"\nwritten: {EXTRA} now has {n_all} folders ({n_orig} originals + {len(train_keys)} extra nights); expected {n_orig + len(train_keys)}")
print(f"{len(test_keys)} test folders in {HELD}; manifest in {REV}/pilot_manifest.csv")
