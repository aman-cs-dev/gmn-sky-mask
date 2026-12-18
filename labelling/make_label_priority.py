#!/usr/bin/env python3
"""Pick a country-balanced set of cameras to label next, and write results/label_priority.json.

    .venv/bin/python make_label_priority.py

The editor (mask_editor.py) shows these cameras FIRST, marked with a star, interleaved so every country progresses evenly
(you can stop at any point and still have a balanced set). Only cameras that are not reviewed yet are picked; picks are random
within a country (fixed seed), so you don't just get the lowest camera numbers. Edit QUOTA to change how many per country.
"""
import json
import os
import random

ROOT = "/home/asharma/Desktop/mask_data"
RES = "/home/asharma/source/gmn_auto_mask/results"
SEED = 2026

# how many NEW pictures to label per country (round 2, about 175 in total): kr is finished, so the batch goes to the three countries with
# cameras left (us first: it scored lowest on the reviewed test pictures) plus the last few cameras of the small countries
QUOTA = {"us": 60, "uk": 60, "nz": 40,
         "pl": 4, "ru": 3, "ro": 2, "za": 2, "sk": 2, "ua": 1, "si": 1}


def main():
    names = sorted(n for n in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{n}"))
    state = json.load(open(f"{RES}/review_state.json")) if os.path.exists(f"{RES}/review_state.json") else {}
    rng = random.Random(SEED)
    items, chosen = [], {}
    for c, q in QUOTA.items():
        pool = [n for n in names if n[:2] == c and n not in state]       # not reviewed yet
        pick = sorted(rng.sample(pool, min(q, len(pool))))
        rng.shuffle(pick)
        chosen[c] = pick
        for k, n in enumerate(pick):
            items.append(((k + 0.5) / len(pick), c, n))                    # spreads each country evenly along the list
    items.sort()
    order = [n for _, _, n in items]
    json.dump({"seed": SEED, "quota": QUOTA, "order": order}, open(f"{RES}/label_priority.json", "w"), indent=1)
    print(f"{len(order)} cameras to label next (priority list saved to {RES}/label_priority.json)")
    for c, p in chosen.items():
        short = " (fewer available than the quota)" if len(p) < QUOTA[c] else ""
        print(f"  {c}: {len(p)}{short}")
    print("first 8 in the list:", order[:8])


if __name__ == "__main__":
    main()
