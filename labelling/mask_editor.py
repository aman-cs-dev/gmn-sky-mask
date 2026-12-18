#!/usr/bin/env python3
"""Local browser editor for reviewing / fixing sky masks.

    .venv/bin/python mask_editor.py /path/to/mask_data --out results          # then open http://127.0.0.1:8765
    .venv/bin/python mask_editor.py /path/to/mask_data --out results --export final_dataset

Run check_masks.py first: the editor starts each folder from its cleaned mask (masks_clean/). Folders are listed alphabetically, except the label_priority.json cameras, which come first (marked with a star).
The input folder is never modified. Everything is written under --out:
    edited_masks/<folder>/mask.bmp   masks you painted (strict 0/255, same size as flat.bmp)
    review_state.json                per-folder decision: verified / edited / exclude (no entry = still to do)

--export DIR writes the finished training set: DIR/<folder>/{flat.bmp,mask.bmp} for every folder you marked
verified or edited (your edit if there is one, otherwise the cleaned mask). Excluded / unreviewed folders are not copied.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import threading

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

import maskcore as mc
from check_masks import find_folders

HERE = os.path.dirname(os.path.abspath(__file__))


class Store:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.lock = threading.Lock()
        self.rows = {}
        rp = os.path.join(out, "report.csv")
        if os.path.exists(rp):
            with open(rp, newline="") as fh:
                self.rows = {r["folder"]: r for r in csv.DictReader(fh)}
        else:
            print("note: no report.csv in --out; run check_masks.py first for risk ordering and cleaned masks")
        # every mask needs a human look, so no risk ranking: plain alphabetical order
        self.rels = sorted(os.path.relpath(f, root) for f in find_folders(root))
        # cameras listed in results/label_priority.json (made by make_label_priority.py) come first, marked with a star
        self.priority = []
        pp = os.path.join(out, "label_priority.json")
        if os.path.exists(pp):
            have = set(self.rels)
            self.priority = [n for n in json.load(open(pp))["order"] if n in have]
            ps = set(self.priority)
            self.rels = self.priority + [r for r in self.rels if r not in ps]
        self.priority_set = set(self.priority)
        self.known = set(self.rels)
        self.final_dir = os.path.join(out, "final_dataset")
        self.state_path = os.path.join(out, "review_state.json")
        self.state = {}
        if os.path.exists(self.state_path):
            with open(self.state_path) as fh:
                self.state = json.load(fh)
        # "verified" means "use the existing mask file", so it is only valid if one exists. An older version of the
        # page could record it for folders that had no mask at all; drop those so they come back as to-do.
        bad = [r for r, st in self.state.items() if st["review"] == "verified" and not self.has_mask(r)]
        for r in bad:
            del self.state[r]
        promoted = [r for r, st in self.state.items() if st["review"] == "verified" and os.path.exists(self.edited_path(r))]
        for r in promoted:
            self.state[r]["review"] = "edited"
        if bad or promoted:
            if bad:
                print(f"reset {len(bad)} 'verified' folder(s) that have no mask file: {', '.join(bad)}")
            if promoted:
                print(f"marked {len(promoted)} folder(s) as edited (they have your painted mask): {', '.join(promoted)}")
            self._write_state()
        self.sync_all()

    # ---- paths
    def edited_path(self, rel):
        return os.path.join(self.out, "edited_masks", rel, "mask.bmp")

    def clean_path(self, rel):
        return os.path.join(self.out, "masks_clean", rel, "mask.bmp")

    def sync_final(self, rel):
        """Keep results/final_dataset/<rel>/{flat.bmp,mask.bmp} in step with the review decision: approved -> both files
        (your painted mask if there is one, else the cleaned mask); excluded / to-do -> removed."""
        d = os.path.join(self.final_dir, rel)
        review = self.state.get(rel, {}).get("review")
        if review not in ("edited", "verified"):
            if os.path.isdir(d):
                shutil.rmtree(d)
            return
        src = self.edited_path(rel) if os.path.exists(self.edited_path(rel)) else self.clean_path(rel)
        if not os.path.exists(src):
            return
        os.makedirs(d, exist_ok=True)
        open(os.path.join(self.final_dir, ".made_by_export"), "a").close()
        for srcf, name in ((src, "mask.bmp"), (os.path.join(self.root, rel, mc.FLAT_NAME), mc.FLAT_NAME)):
            tmp = os.path.join(d, name + ".tmp")
            shutil.copyfile(srcf, tmp)
            os.replace(tmp, os.path.join(d, name))

    def sync_all(self):
        for rel in self.state:
            self.sync_final(rel)
        if os.path.isdir(self.final_dir):  # drop folders that are no longer approved
            for name in os.listdir(self.final_dir):
                if name.startswith(".") or self.state.get(name, {}).get("review") in ("edited", "verified"):
                    continue
                shutil.rmtree(os.path.join(self.final_dir, name), ignore_errors=True)

    def has_mask(self, rel):
        return os.path.exists(self.edited_path(rel)) or os.path.exists(self.clean_path(rel))

    # ---- images
    def load_flat(self, rel):
        return mc.read_gray(os.path.join(self.root, rel, mc.FLAT_NAME))

    def load_mask(self, rel, shape):
        """Returns (sky_bool, source). source: edited | clean | raw | none."""
        for src, p in (("edited", self.edited_path(rel)), ("clean", self.clean_path(rel))):
            if os.path.exists(p):
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if m is not None and m.shape == shape:
                    return m >= 128, src
        if self.rows.get(rel, {}).get("status") == "ERROR":
            return np.ones(shape, bool), "none"  # checker found no usable mask: start blank, don't show junk
        try:
            g = mc.read_gray(mc.find_mask_path(os.path.join(self.root, rel)))
            sky = g >= 128
            if sky.shape != shape:
                sky = mc.resize_sky(sky, (shape[1], shape[0]))
            return sky, "raw"
        except mc.MaskError:
            return np.ones(shape, bool), "none"

    def save_mask(self, rel, sky):
        p = self.edited_path(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p[:-4] + ".tmp.bmp"
        cv2.imwrite(tmp, sky.astype(np.uint8) * 255)
        os.replace(tmp, p)
        self.set_state(rel, "edited")

    # ---- review state
    def set_state(self, rel, review, note=""):
        if review == "verified" and os.path.exists(self.edited_path(rel)):
            review = "edited"  # re-confirming a folder you already painted must not demote it
        with self.lock:
            if review == "todo":
                self.state.pop(rel, None)
            else:
                self.state[rel] = {"review": review, "note": note}
            self._write_state()
            self.sync_final(rel)

    def _write_state(self):
        tmp = self.state_path + ".tmp"
        os.makedirs(self.out, exist_ok=True)
        with open(tmp, "w") as fh:
            json.dump(self.state, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.state_path)


def png(arr):
    ok, buf = cv2.imencode(".png", arr)
    return Response(buf.tobytes(), mimetype="image/png")


def make_app(store):
    app = Flask(__name__)

    def check(rel):
        if rel not in store.known:
            abort(404)
        return rel

    @app.route("/")
    def index():
        return send_file(os.path.join(HERE, "mask_editor.html"))

    @app.route("/api/folders")
    def folders():
        out = []
        for rel in store.rels:
            out.append({"name": rel, "review": store.state.get(rel, {}).get("review", "todo"), "pri": rel in store.priority_set})
        return jsonify(out)

    @app.route("/api/flat/<path:rel>")
    def flat(rel):
        f = store.load_flat(check(rel))
        if request.args.get("enh"):
            f = cv2.createCLAHE(3.0, (8, 8)).apply(f)
        resp = png(f)
        resp.headers["Cache-Control"] = "max-age=3600"
        return resp

    @app.route("/api/mask/<path:rel>", methods=["GET", "POST"])
    def mask(rel):
        rel = check(rel)
        shape = store.load_flat(rel).shape
        if request.method == "GET":
            sky, src = store.load_mask(rel, shape)
            resp = png(sky.astype(np.uint8) * 255)
            resp.headers["X-Mask-Source"] = src
            resp.headers["Cache-Control"] = "no-store"
            return resp
        m = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != shape:
            return jsonify(error=f"bad mask image (got {None if m is None else m.shape}, need {shape})"), 400
        store.save_mask(rel, m >= 128)
        return jsonify(ok=True, review="edited")

    @app.route("/api/state/<path:rel>", methods=["POST"])
    def state(rel):
        rel = check(rel)
        d = request.get_json(force=True)
        if d.get("review") not in ("todo", "verified", "edited", "exclude"):
            return jsonify(error="bad review value"), 400
        if d["review"] == "verified" and not store.has_mask(rel):
            return jsonify(error="this folder has no mask file to verify - save a mask first (S, or Enter on a blank folder)"), 400
        store.set_state(rel, d["review"], d.get("note", ""))
        return jsonify(ok=True)

    return app


def export(store, dest):
    if os.path.abspath(dest).startswith(os.path.abspath(store.root) + os.sep):
        sys.exit("--export must not be inside the input folder")
    marker = os.path.join(dest, ".made_by_export")
    if os.path.exists(dest):
        if not os.path.exists(marker):
            sys.exit(f"{dest} already exists and was not made by --export; pick a new folder name")
        shutil.rmtree(dest)  # rebuilt from scratch every time, so a folder you later exclude never lingers
    os.makedirs(dest)
    open(marker, "w").close()
    n = 0
    counts = {"verified": 0, "edited": 0, "exclude": 0}
    for rel, s in store.state.items():
        counts[s["review"]] = counts.get(s["review"], 0) + 1
    for rel in store.rels:
        s = store.state.get(rel, {}).get("review")
        if s not in ("verified", "edited"):
            continue
        src = store.edited_path(rel) if os.path.exists(store.edited_path(rel)) else store.clean_path(rel)
        if not os.path.exists(src):
            print(f"skip {rel}: no mask file at {src}")
            continue
        d = os.path.join(dest, rel)
        os.makedirs(d, exist_ok=True)
        shutil.copyfile(src, os.path.join(d, "mask.bmp"))
        shutil.copyfile(os.path.join(store.root, rel, mc.FLAT_NAME), os.path.join(d, mc.FLAT_NAME))
        n += 1
    todo = len(store.rels) - sum(counts.values())
    print(f"exported {n} folders to {dest}")
    print(f"  verified {counts['verified']}, edited {counts['edited']}, excluded {counts['exclude']}, still to review {todo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default="results")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--export", metavar="DIR", help="write the finished dataset to DIR and exit")
    a = ap.parse_args()
    root, out = os.path.abspath(a.root), os.path.abspath(a.out)
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")
    if out == root or out.startswith(root + os.sep):
        sys.exit("--out must not be inside the input folder")
    store = Store(root, out)
    if a.export:
        export(store, os.path.abspath(a.export))
        return
    print(f"{len(store.rels)} folders. Open http://127.0.0.1:{a.port}")
    make_app(store).run(host="127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
