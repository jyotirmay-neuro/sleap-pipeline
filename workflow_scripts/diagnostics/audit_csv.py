#!/usr/bin/env python3
"""Audit a DIPLOMAT-driver CSV for tracking pathologies.

    python audit_csv.py <csv> [anchor_node]
"""
import sys
import numpy as np
import pandas as pd

p = sys.argv[1]
df = pd.read_csv(p, header=[0, 1, 2])
if str(df.columns[0][2]).strip().lower() not in ("x", "y", "likelihood"):
    df = pd.read_csv(p, header=[0, 1, 2], index_col=0)
tracks = list(dict.fromkeys([c[0] for c in df.columns]))
nodes = list(dict.fromkeys([c[1] for c in df.columns]))
print(f"frames={len(df)}  tracks={len(tracks)}  nodes={nodes}")
print()

print("likelihood>0.1 fraction per track/node:")
for t in tracks:
    row = []
    for n in nodes:
        lh = df[(t, n, "likelihood")].values
        row.append(f"{n}:{(lh > 0.1).mean():.3f}")
    print("  " + t + "  " + "  ".join(row))
print()

print("all-nodes-collapsed-to-one-point fraction:")
for t in tracks:
    xs = np.stack([df[(t, n, "x")].values for n in nodes], 1)
    ys = np.stack([df[(t, n, "y")].values for n in nodes], 1)
    same = ((np.nanmax(xs, 1) - np.nanmin(xs, 1) < 1e-3)
            & (np.nanmax(ys, 1) - np.nanmin(ys, 1) < 1e-3))
    print(f"  {t}: {same.mean():.3f}")
print()

# The part the models anchor on: thorax on the 3-node model, c3 on the 5-node
# one. Both sit mid-chain, so the middle node is the default.
anchor = sys.argv[2] if len(sys.argv) > 2 else nodes[len(nodes) // 2]
if anchor not in nodes:
    sys.exit(f"anchor {anchor!r} is not a tracked node: {nodes}")
X = np.stack([df[(t, anchor, "x")].values for t in tracks], 1)
Y = np.stack([df[(t, anchor, "y")].values for t in tracks], 1)
d = np.sqrt((X[:, :, None] - X[:, None, :]) ** 2
            + (Y[:, :, None] - Y[:, None, :]) ** 2)
iu = np.triu_indices(len(tracks), 1)
pair = d[:, iu[0], iu[1]]
print(f"{anchor} pairwise track distance: "
      f"frac<5px={(pair < 5).mean():.3f}  frac<20px={(pair < 20).mean():.3f}  "
      f"median={np.nanmedian(pair):.1f}")
print()

print(f"{anchor} step size (px/frame) per track:")
for i, t in enumerate(tracks):
    v = np.sqrt(np.diff(X[:, i]) ** 2 + np.diff(Y[:, i]) ** 2)
    print(f"  {t}: median={np.nanmedian(v):.2f}  p95={np.nanpercentile(v, 95):.1f}  "
          f"max={np.nanmax(v):.0f}  frac>100px={(v > 100).mean():.4f}")
print()

print("unique positions per track (identity-collapse check):")
for i, t in enumerate(tracks):
    u = len(set(zip(np.round(X[:, i], 1), np.round(Y[:, i], 1))))
    print(f"  {t}: {u} unique {anchor} positions over {len(df)} frames")
