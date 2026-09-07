#!/usr/bin/env python3
"""Score how anatomically plausible the tracked poses are.

The parameter sweep in this directory ranks variants on detection coverage,
identity continuity and step-size outliers. None of those measure what a
skeleton prior is actually for: whether the parts of one animal sit in a
sensible arrangement relative to each other. A run can score badly on coverage
while producing better-shaped animals, and the sweep would call that a pure
loss.

This measures the shape directly, from the same CSVs, so `include_skeleton`
can be judged on the axis it was designed to affect.

What is measured, per animal, over frames where every part was actually
detected:

  segment length consistency
      An animal is near-rigid at these scales, so head-thorax and
      thorax-cercal distances should barely vary. Reported as coefficient of
      variation, and as the fraction of frames whose length is more than half
      a median away from that animal's own median.

  body bend
      head-thorax-cercal should be roughly straight. The interior angle at
      the thorax is reported as a median, plus the fraction of frames folded
      past a threshold, which is anatomically impossible for a cockroach.

  axis flips
      A head/tail swap shows up as the body axis reversing between
      consecutive frames. Counted as the fraction of consecutive detected
      pairs whose axis turns more than 150 degrees.

Crucially, only frames where all parts are *detected* are used. DIPLOMAT emits
a held position with likelihood 0 for an occluded part, and those held
positions are frozen -- including them would make segment lengths look
perfectly constant and would reward whichever variant occluded the most.

    python pose_plausibility.py <csv> [<csv> ...] [--parts head thorax cercal]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# A cockroach cannot fold head-to-cercal past this; anything sharper is a
# tracking artefact rather than a posture.
FOLDED_DEG = 60.0
# Fraction of its own median a segment may deviate before it is implausible.
LENGTH_TOLERANCE = 0.5
# Axis turn between consecutive frames that indicates a head/tail swap.
FLIP_DEG = 150.0


def _load(csv_path: Path):
    df = pd.read_csv(csv_path, header=[0, 1, 2])
    if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    bodies = list(dict.fromkeys(c[0] for c in df.columns))
    nodes = list(dict.fromkeys(c[1] for c in df.columns))
    return df, bodies, nodes


def _xyl(df, body, node):
    x = df[(body, node, "x")].to_numpy(dtype=float)
    y = df[(body, node, "y")].to_numpy(dtype=float)
    lik = df[(body, node, "likelihood")].to_numpy(dtype=float)
    return x, y, lik


def _angle_at(centre, a, b):
    """Interior angle in degrees at `centre`, between rays to a and to b."""
    v1 = a - centre
    v2 = b - centre
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = (n1 > 1e-9) & (n2 > 1e-9)
    cos = np.full(len(centre), np.nan)
    cos[ok] = np.sum(v1[ok] * v2[ok], axis=1) / (n1[ok] * n2[ok])
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def pose_plausibility(csv_path: Path, parts=("head", "thorax", "cercal")) -> dict:
    df, bodies, nodes = _load(csv_path)
    parts = [p for p in parts if p in nodes]
    if len(parts) < 3:
        raise ValueError(f"need 3 named parts, found {parts} in {nodes}")
    head, thorax, cercal = parts[:3]

    cv_ht, cv_tc, out_frac, bends, folded, flips, counts = [], [], [], [], [], [], []

    for body in bodies:
        hx, hy, hl = _xyl(df, body, head)
        tx, ty, tl = _xyl(df, body, thorax)
        cx, cy, cl = _xyl(df, body, cercal)

        # Detected-only: a held (occluded) point is frozen and would make the
        # geometry look perfectly stable for free.
        keep = (hl > 0) & (tl > 0) & (cl > 0)
        counts.append(int(keep.sum()))
        if keep.sum() < 20:
            continue

        H = np.column_stack([hx[keep], hy[keep]])
        T = np.column_stack([tx[keep], ty[keep]])
        C = np.column_stack([cx[keep], cy[keep]])

        d_ht = np.linalg.norm(H - T, axis=1)
        d_tc = np.linalg.norm(T - C, axis=1)

        for d, store in ((d_ht, cv_ht), (d_tc, cv_tc)):
            m = np.median(d)
            if m > 1e-9:
                store.append(float(np.std(d) / m))

        for d in (d_ht, d_tc):
            m = np.median(d)
            if m > 1e-9:
                out_frac.append(float(np.mean(np.abs(d - m) > LENGTH_TOLERANCE * m)))

        ang = _angle_at(T, H, C)
        finite = ang[np.isfinite(ang)]
        if finite.size:
            bends.append(float(np.median(finite)))
            folded.append(float(np.mean(finite < FOLDED_DEG)))

        # Axis flips between consecutive *detected* frames.
        axis = H - C
        norm = np.linalg.norm(axis, axis=1)
        good = norm > 1e-9
        axis = axis[good] / norm[good][:, None]
        if len(axis) > 1:
            cos = np.clip(np.sum(axis[1:] * axis[:-1], axis=1), -1.0, 1.0)
            turn = np.degrees(np.arccos(cos))
            flips.append(float(np.mean(turn > FLIP_DEG)))

    mean = lambda v: round(float(np.mean(v)), 4) if v else float("nan")
    return {
        "variant": csv_path.parent.parent.name,
        "complete_frames": int(np.sum(counts)),
        "seg_cv_head_thorax": mean(cv_ht),
        "seg_cv_thorax_cercal": mean(cv_tc),
        "frac_length_outlier": mean(out_frac),
        "median_bend_deg": mean(bends),
        "frac_folded": mean(folded),
        "frac_axis_flip": mean(flips),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--parts", nargs=3, default=["head", "thorax", "cercal"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in args.csvs:
        try:
            rows.append(pose_plausibility(p, tuple(args.parts)))
        except Exception as exc:
            print(f"{p}: FAILED {exc}")

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    hdr = (f"{'variant':<26}{'frames':>9}{'cv_h-t':>8}{'cv_t-c':>8}"
           f"{'len_out':>9}{'bend':>8}{'folded':>8}{'flips':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['variant']:<26}{r['complete_frames']:>9}"
              f"{r['seg_cv_head_thorax']:>8.3f}{r['seg_cv_thorax_cercal']:>8.3f}"
              f"{r['frac_length_outlier']:>9.4f}{r['median_bend_deg']:>8.1f}"
              f"{r['frac_folded']:>8.4f}{r['frac_axis_flip']:>8.4f}")
    print("\nLower is better for cv_*, len_out, folded, flips.")
    print("bend is the median head-thorax-cercal angle; 180 = perfectly straight.")


if __name__ == "__main__":
    main()
