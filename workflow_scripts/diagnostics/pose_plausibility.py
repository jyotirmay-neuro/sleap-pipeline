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

The body is treated as a chain of parts from front to back: head, thorax,
cercal on the 3-node model, c1..c5 on the 5-node one. By default the chain is
the CSV's node order, which is the model's. What is measured, per animal:

  segment length consistency
      An animal is near-rigid at these scales, so every consecutive segment
      should barely change length. Two separate figures, so neither hides the
      other: a robust coefficient of variation (1.4826 * MAD / median, averaged
      over segments and for the worst one) for ordinary jitter, and the
      fraction of frames whose length is more than half a median away from
      that segment's own median, for gross errors such as a part landing on
      another animal.

  joint bend
      The interior angle at every interior part, reported as the median angle
      averaged over joints, plus the fraction of frames with any joint folded
      past a threshold, which is anatomically impossible for a cockroach.

  straightness
      End-to-end distance over the summed segment lengths, on frames with
      every part detected. A chain of mislocalised parts zig-zags well below
      1 even when no single joint is folded, so this catches what the per-joint
      angle misses. Only informative with 4 or more parts.

  axis flips
      A head/tail swap shows up as the first-to-last axis reversing between
      consecutive frames. Counted as the fraction of consecutive detected
      pairs whose axis turns more than 150 degrees.

Crucially, only *detected* parts are used, each measurement on the frames
where the parts it needs were detected. DIPLOMAT emits a held position with
likelihood 0 for an occluded part, and those held positions are frozen --
including them would make segment lengths look perfectly constant and would
reward whichever variant occluded the most.

    python pose_plausibility.py <csv> [<csv> ...] [--parts c1 c2 c3 c4 c5]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# A cockroach cannot fold past this at any one joint; anything sharper is a
# tracking artefact rather than a posture.
FOLDED_DEG = 60.0
# Fraction of its own median a segment may deviate before it is implausible.
LENGTH_TOLERANCE = 0.5
# Axis turn between consecutive frames that indicates a head/tail swap.
FLIP_DEG = 150.0
# Fewer detected frames than this and a statistic is noise, not a measurement.
MIN_FRAMES = 20


def _load(csv_path: Path):
    df = pd.read_csv(csv_path, header=[0, 1, 2])
    if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    bodies = list(dict.fromkeys(c[0] for c in df.columns))
    nodes = list(dict.fromkeys(c[1] for c in df.columns))
    return df, bodies, nodes


def _points(df, body, node):
    """(frames, 2) positions and the mask of frames where the part was detected."""
    xy = np.column_stack([df[(body, node, "x")].to_numpy(dtype=float),
                          df[(body, node, "y")].to_numpy(dtype=float)])
    return xy, df[(body, node, "likelihood")].to_numpy(dtype=float) > 0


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


def _mean(values):
    return round(float(np.mean(values)), 4) if values else float("nan")


def pose_plausibility(csv_path: Path, parts=None) -> dict:
    df, bodies, nodes = _load(csv_path)
    if parts:
        missing = [p for p in parts if p not in nodes]
        if missing:
            raise ValueError(f"parts {missing} not found in {nodes}")
        chain = list(parts)
    else:
        chain = nodes
    if len(chain) < 2:
        raise ValueError(f"need a chain of at least 2 parts, got {chain}")

    n_frames = len(df)
    seg_cv, seg_cv_worst, out_frac = [], [], []
    bends, folded, straight, flips, counts = [], [], [], [], []

    for body in bodies:
        pts, det = zip(*(_points(df, body, p) for p in chain))
        all_detected = np.logical_and.reduce(det)
        counts.append(int(all_detected.sum()))

        # Segments, each on the frames where both of its ends were detected.
        body_cv = []
        for i in range(len(chain) - 1):
            keep = det[i] & det[i + 1]
            if keep.sum() < MIN_FRAMES:
                continue
            d = np.linalg.norm(pts[i][keep] - pts[i + 1][keep], axis=1)
            m = np.median(d)
            if m <= 1e-9:
                continue
            # Robust spread. std is dominated by the rare frame where a part
            # lands on another animal hundreds of px away (one such CSV read
            # 1.7 against a typical 0.03); those are what frac_length_outlier
            # counts, so this one should describe ordinary jitter.
            body_cv.append(float(1.4826 * np.median(np.abs(d - m)) / m))
            out_frac.append(float(np.mean(np.abs(d - m) > LENGTH_TOLERANCE * m)))
        if body_cv:
            seg_cv.append(float(np.mean(body_cv)))
            seg_cv_worst.append(max(body_cv))

        # Joints. A frame counts as folded if any joint it can measure is.
        measured = np.zeros(n_frames, dtype=bool)
        any_folded = np.zeros(n_frames, dtype=bool)
        joint_medians = []
        for j in range(1, len(chain) - 1):
            keep = det[j - 1] & det[j] & det[j + 1]
            if keep.sum() < MIN_FRAMES:
                continue
            ang = np.full(n_frames, np.nan)
            ang[keep] = _angle_at(pts[j][keep], pts[j - 1][keep], pts[j + 1][keep])
            finite = np.isfinite(ang)
            if not finite.any():
                continue
            joint_medians.append(float(np.median(ang[finite])))
            measured |= finite
            any_folded |= finite & (np.where(finite, ang, 180.0) < FOLDED_DEG)
        if joint_medians:
            bends.append(float(np.mean(joint_medians)))
            folded.append(float(any_folded[measured].mean()))

        if len(chain) >= 3 and all_detected.sum() >= MIN_FRAMES:
            path = sum(np.linalg.norm(pts[i][all_detected] - pts[i + 1][all_detected], axis=1)
                       for i in range(len(chain) - 1))
            end = np.linalg.norm(pts[0][all_detected] - pts[-1][all_detected], axis=1)
            ok = path > 1e-9
            if ok.any():
                straight.append(float(np.median(end[ok] / path[ok])))

        # Axis flips between consecutive frames with both ends detected.
        keep = det[0] & det[-1]
        axis = pts[0][keep] - pts[-1][keep]
        norm = np.linalg.norm(axis, axis=1)
        good = norm > 1e-9
        axis = axis[good] / norm[good][:, None]
        if len(axis) > 1:
            cos = np.clip(np.sum(axis[1:] * axis[:-1], axis=1), -1.0, 1.0)
            flips.append(float(np.mean(np.degrees(np.arccos(cos)) > FLIP_DEG)))

    return {
        "variant": csv_path.parent.parent.name,
        "parts": "-".join(chain),
        "complete_frames": int(np.sum(counts)),
        "seg_cv_mean": _mean(seg_cv),
        "seg_cv_worst": _mean(seg_cv_worst),
        "frac_length_outlier": _mean(out_frac),
        "median_bend_deg": _mean(bends),
        "frac_folded": _mean(folded),
        "median_straightness": _mean(straight),
        "frac_axis_flip": _mean(flips),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--parts", nargs="+", default=None,
                    help="the body chain, front to back (default: every node, "
                         "in CSV order)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in args.csvs:
        try:
            rows.append(pose_plausibility(p, args.parts))
        except Exception as exc:
            print(f"{p}: FAILED {exc}")

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    hdr = (f"{'variant':<26}{'frames':>9}{'cv':>7}{'cv_max':>8}{'len_out':>9}"
           f"{'bend':>7}{'folded':>8}{'straight':>9}{'flips':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['variant']:<26}{r['complete_frames']:>9}"
              f"{r['seg_cv_mean']:>7.3f}{r['seg_cv_worst']:>8.3f}"
              f"{r['frac_length_outlier']:>9.4f}{r['median_bend_deg']:>7.1f}"
              f"{r['frac_folded']:>8.4f}{r['median_straightness']:>9.3f}"
              f"{r['frac_axis_flip']:>8.4f}")
    # CSVs from different models can be scored together; name each chain.
    chains = {}
    for r in rows:
        chains.setdefault(r["parts"], []).append(r["variant"])
    print()
    for chain, names in chains.items():
        print(f"Chain {chain}: {', '.join(names)}")
    print("Lower is better for cv, cv_max, len_out, folded, flips; higher for straight.")
    print("bend is the median interior angle per joint, averaged; 180 = straight.")


if __name__ == "__main__":
    main()
