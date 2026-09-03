#!/usr/bin/env python3
"""Bodies-per-frame for any DIPLOMAT CSV."""
import sys, numpy as np, pandas as pd
for label, p in [a.split("=", 1) for a in sys.argv[1:]]:
    try:
        df = pd.read_csv(p, header=[0, 1, 2])
        if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
            df = pd.read_csv(p, header=[0, 1, 2], index_col=0)
    except FileNotFoundError:
        print(f"{label}: missing"); continue
    tracks = list(dict.fromkeys(c[0] for c in df.columns))
    nodes = list(dict.fromkeys(c[1] for c in df.columns))
    lh = np.stack([[df[(t, n, "likelihood")].values for n in nodes]
                   for t in tracks], 1).transpose(2, 1, 0)
    valid = lh > 0.1
    bodies = valid.any(axis=2).sum(axis=1)
    hist = "  ".join(f"{k}:{(bodies == k).mean():.2f}" for k in range(len(tracks) + 1))
    print(f"\n{label}  ({len(lh)} frames, {len(tracks)} tracks)")
    print(f"  mean bodies/frame = {bodies.mean():.2f}   "
          f"frames with >=1: {(bodies > 0).mean():.3f}")
    print(f"  slot coverage = {valid.mean():.4f}")
    print(f"  histogram      {hist}")
