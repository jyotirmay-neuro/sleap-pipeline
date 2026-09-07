#!/usr/bin/env python3
"""Sweep skeleton_weight, scored on coverage *and* pose shape.

Why this exists
---------------
A 2x2x2 factorial over max_cells x segment_size x include_skeleton ranked
variants on detection coverage, identity continuity and step-size outliers, and
concluded the skeleton prior was harmful. It was measuring the wrong thing:
none of those axes describe whether one animal's parts sit sensibly relative to
each other, which is what a skeleton prior is for. Scoring pose shape as well
reversed the conclusion in all four pairs, and also inverted the coverage
argument -- skeleton-off buys some of its coverage with anatomically impossible
frames that still count as detections.

So this sweep reports both axes side by side, and any future tuning decision
should be made on both.

What is swept
-------------
skeleton_weight is barely explored. Everything measured so far:

    0      (off)   implausible segment lengths ~0.25, folded bodies ~0.11
    0.01           implausible ~0.03, folded ~0.003  <- the only interior point
    0.05           harmful on coverage (bodies/frame 3.99 -> 2.18, OFAT)
    0.1    (DIPLOMAT default) untested here

One interior sample is not enough to claim 0.01 is optimal, and the effect may
well be non-monotonic -- a weak prior could fix shape at little cost while a
strong one starts suppressing correct candidates. So three new weights are
crossed with segment_size, since the factorial already showed those two
interact (skeleton changed fragment count in opposite directions at the two
segment sizes).

max_cells is held at 500. The factorial's cap2000 cells cost 4.7-9.9 hours
each; crossing them in would dominate the runtime for a factor already
characterised. Use --include-cap2000 to add a single confirmation cell at the
best weight once one is chosen.

Reusing the previous sweep
--------------------------
weight 0 and 0.01 at both segment sizes were already measured by the factorial.
Only the three new weights need running, giving a 5-level x 2 design for the
cost of 6 runs (~3.7 h) rather than 10.

    python skeleton_sweep.py --clip <video> --out <dir> [--include-cap2000]
"""
import argparse
import copy
import csv
import itertools
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_plausibility import pose_plausibility  # noqa: E402

WF = Path("/home/jyotirmay/Documents/scripts/sleap/workflow_scripts")
CENTROID = Path("/home/jyotirmay/Documents/cockroach_in_sleap/models/centroid/trial4")
INSTANCE = Path("/home/jyotirmay/Documents/cockroach_in_sleap/models/centered_instance/trial4")
PY = "/home/jyotirmay/miniconda3/envs/diplomat-pipeline/bin/python"

# Already measured by the earlier factorial at cap500; not re-run.
KNOWN_WEIGHTS = (0.0, 0.01)
NEW_WEIGHTS = (0.003, 0.02, 0.05)
SEGMENTS = (200, 1000)
BASE_CAP = 500
CONFIRM_CAP = 2000

FIELDS = [
    "variant", "max_cells", "segment_size", "skeleton_weight", "status",
    "runtime_s",
    # coverage / continuity
    "bodies_per_frame", "slot_coverage", "frac_frames_all", "fragments",
    "median_step_px", "p95_step_px", "frac_jumps_gt100px",
    # pose shape
    "complete_frames", "seg_cv_head_thorax", "seg_cv_thorax_cercal",
    "frac_length_outlier", "median_bend_deg", "frac_folded", "frac_axis_flip",
    # combined
    "usable_coverage",
]


def set_pass_setting(cfg, group, pass_name, key, value):
    """Set one setting inside a named frame pass, leaving the rest alone."""
    for entry in cfg["diplomat"]["predictor_settings"][group]:
        if isinstance(entry, list) and entry[0] == pass_name:
            if len(entry) < 2 or not isinstance(entry[1], dict):
                entry.append({})
            entry[1][key] = value
            return
    raise KeyError(f"{pass_name} not found in {group}")


def build_cells(include_cap2000: bool):
    cells = [
        {"name": f"cap{BASE_CAP}_seg{seg}_w{w}",
         "cap": BASE_CAP, "segment_size": seg, "weight": w}
        for w, seg in itertools.product(NEW_WEIGHTS, SEGMENTS)
    ]
    if include_cap2000:
        # One spot check that the weight effect survives a bigger candidate
        # pool; the factorial showed skeleton hurt coverage *more* at cap2000,
        # so this is where a non-linear interaction would show up.
        cells.append({
            "name": f"cap{CONFIRM_CAP}_seg1000_w0.01",
            "cap": CONFIRM_CAP, "segment_size": 1000, "weight": 0.01,
        })
    return cells


def apply_cell(cfg, cell):
    ps = cfg["diplomat"]["predictor_settings"]
    ps["max_cells_per_frame"] = cell["cap"]
    ps["segment_size"] = cell["segment_size"]
    weight = cell["weight"]
    set_pass_setting(cfg, "segmented_passes", "MITViterbi",
                     "include_skeleton", weight > 0)
    if weight > 0:
        set_pass_setting(cfg, "segmented_passes", "MITViterbi",
                         "skeleton_weight", weight)


def coverage_metrics(csv_path: Path, n_expected: int) -> dict:
    """Detection and continuity, as the earlier sweep measured them."""
    import numpy as np
    import pandas as pd

    df = pd.read_csv(csv_path, header=[0, 1, 2])
    if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    tracks = list(dict.fromkeys(c[0] for c in df.columns))
    nodes = list(dict.fromkeys(c[1] for c in df.columns))

    lh = np.stack([[df[(t, n, "likelihood")].values for n in nodes]
                   for t in tracks], 1).transpose(2, 1, 0)
    valid = lh > 0.1
    per_frame = valid.any(axis=2).sum(axis=1)

    anchor = nodes[1] if len(nodes) > 1 else nodes[0]
    X = np.stack([df[(t, anchor, "x")].values for t in tracks], 1)
    Y = np.stack([df[(t, anchor, "y")].values for t in tracks], 1)
    ok = valid[:, :, nodes.index(anchor)]
    X, Y = np.where(ok, X, np.nan), np.where(ok, Y, np.nan)

    frags, steps = 0, []
    for t in range(X.shape[1]):
        present = np.isfinite(X[:, t])
        frags += int(np.sum(present[1:] & ~present[:-1])) + int(present[0])
        idx = np.flatnonzero(present)
        if len(idx) > 1:
            steps.append(np.sqrt(np.diff(X[idx, t]) ** 2 + np.diff(Y[idx, t]) ** 2))
    allsteps = np.concatenate(steps) if steps else np.array([np.nan])

    return {
        "bodies_per_frame": round(float(per_frame.mean()), 3),
        "slot_coverage": round(float(valid.mean()), 4),
        "frac_frames_all": round(float((per_frame >= n_expected).mean()), 4),
        "fragments": int(frags),
        "median_step_px": round(float(np.nanmedian(allsteps)), 2),
        "p95_step_px": round(float(np.nanpercentile(allsteps, 95)), 2),
        "frac_jumps_gt100px": round(float(np.mean(allsteps > 100)), 5),
    }


def score(csv_path: Path, n_expected: int) -> dict:
    """Both axes, plus the combined figure that matters.

    usable_coverage discounts raw coverage by the plausible fraction. A frame
    whose head sits at an impossible distance from its thorax counts toward
    slot_coverage but is not usable data, and ranking on raw coverage alone is
    what made the skeleton prior look harmful.
    """
    row = coverage_metrics(csv_path, n_expected)
    row.update(pose_plausibility(csv_path))
    row.pop("variant", None)
    row["usable_coverage"] = round(
        row["slot_coverage"] * (1.0 - row["frac_length_outlier"]), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-animals", type=int, default=6)
    ap.add_argument("--include-cap2000", action="store_true",
                    help="add one ~10h confirmation cell at cap 2000")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cells and exit without tracking")
    args = ap.parse_args()

    cells = build_cells(args.include_cap2000)
    if args.only:
        cells = [c for c in cells if c["name"] in args.only]

    if args.dry_run:
        print(f"{len(cells)} cells to run "
              f"(weights already measured: {KNOWN_WEIGHTS}):")
        for c in cells:
            est = "~10 h" if c["cap"] == CONFIRM_CAP else "~40 min"
            print(f"  {c['name']:<28} cap={c['cap']:<5} "
                  f"seg={c['segment_size']:<5} w={c['weight']:<6} {est}")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((WF / "workflow_config.yaml").read_text())
    base["skip_labelled_video"] = True
    base["diplomat"]["predictor_settings"]["storage_mode"] = "memory"

    results_path = args.out / "results.csv"
    done = set()
    if results_path.exists():
        done = {r["variant"] for r in csv.DictReader(results_path.open())}
        print(f"resuming, {len(done)} already done", flush=True)

    for i, cell in enumerate(cells, 1):
        name = cell["name"]
        if name in done:
            print(f"[{i}/{len(cells)}] {name}: already done", flush=True)
            continue
        print(f"\n[{i}/{len(cells)}] === {name} === {time.strftime('%H:%M:%S')}",
              flush=True)

        cfg = copy.deepcopy(base)
        apply_cell(cfg, cell)

        sess = args.out / name
        (sess / "motion_chunks").mkdir(parents=True, exist_ok=True)
        target = sess / "motion_chunks" / "motion_shortened_000.avi"
        # A real copy, not a symlink: DIPLOMAT resolves the video path before
        # choosing where to write its CSV, so linked runs all write back into
        # the shared source directory and clobber each other.
        if not target.exists():
            shutil.copy2(args.clip, target)
        cfg_path = sess / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

        t0 = time.time()
        proc = subprocess.run(
            [PY, str(WF / "02_diplomat_track.py"), str(sess),
             "--config", str(cfg_path),
             "--centroid-model", str(CENTROID),
             "--instance-model", str(INSTANCE),
             "--num-animals", str(args.num_animals), "--batch-size", "4"],
            capture_output=True, text=True, cwd=str(WF),
        )
        elapsed = time.time() - t0

        out_csv = sess / "diplomat_predictions" / "motion_shortened_000.csv"
        row = {"variant": name, "max_cells": cell["cap"],
               "segment_size": cell["segment_size"],
               "skeleton_weight": cell["weight"], "runtime_s": round(elapsed)}
        if proc.returncode != 0 or not out_csv.exists():
            print(f"  FAILED rc={proc.returncode}", flush=True)
            print("  " + proc.stdout.strip()[-400:], flush=True)
            row["status"] = "failed"
        else:
            row["status"] = "ok"
            row.update(score(out_csv, args.num_animals))
            print("  " + json.dumps(
                {k: v for k, v in row.items() if k != "variant"}), flush=True)

        write_header = not results_path.exists()
        with results_path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if write_header:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in FIELDS})

        for pattern in ("diplomat_predictions/*.dipui", "motion_chunks/*.avi",
                        "motion_chunks/*.dipui"):
            for stale in sess.glob(pattern):
                stale.unlink(missing_ok=True)

    print(f"\nAll done. Results: {results_path}", flush=True)
    if results_path.exists():
        rows = [r for r in csv.DictReader(results_path.open())
                if r["status"] == "ok"]
        rows.sort(key=lambda r: -float(r["usable_coverage"] or 0))
        print(f"\n{'variant':<28}{'w':>7}{'seg':>6}{'usable':>9}"
              f"{'len_out':>9}{'folded':>8}{'frags':>7}{'runtime':>9}")
        for r in rows:
            print(f"{r['variant']:<28}{r['skeleton_weight']:>7}"
                  f"{r['segment_size']:>6}{r['usable_coverage']:>9}"
                  f"{r['frac_length_outlier']:>9}{r['frac_folded']:>8}"
                  f"{r['fragments']:>7}{r['runtime_s']:>9}")


if __name__ == "__main__":
    main()
