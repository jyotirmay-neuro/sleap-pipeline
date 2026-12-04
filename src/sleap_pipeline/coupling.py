"""Coupling between animals' trajectories: who follows whom, and how closely.

Two layers:

1. **Built in** (numpy only): for every ordered pair (leader A, follower B)

   - ``trail_share``: frames where B is on the path A walked ``lag`` frames
     earlier (within ``trail_radius_px`` of A's position then) but *not* next
     to A now. Being close at the same moment is proximity, not following;
     this counts B retracing A's route after A has moved on.
   - ``best_trail_lag_s``: the lag at which that share peaks.
   - ``velocity_xcorr`` / ``velocity_lag_s``: peak correlation of the two
     velocity vectors over lags; a positive lag means B moves the way A moved
     that long before.

   Motion is only compared on frames where both animals were TRACKED when a
   ``tracked`` mask is given: held positions are motionless by construction
   and would read as two animals freezing together.

2. **pyspi** (optional, ``pip install pyspi``; 3.0 needs Python >= 3.11):
   every pairwise statistic in a pyspi config, on each animal's speed
   series. pyspi's statistic names changed between releases (2.x
   ``te_kraskov_...`` / ``gc_gaussian_...`` / ``xcorr_...``; 3.0 config
   classes ``TransferEntropy``, ``ConditionalGrangerCausality``,
   ``LagResolvedCorrelation``), so nothing here hard-codes them: the whole
   table is returned in long form and filtered by name prefix if wanted.
   pyspi z-scores each process by default.

Directed statistics read "source -> target": a higher transfer entropy or
Granger value from A to B means A's past helps predict B, consistent with B
following A. Neither proves it; check against ``trail_share``.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULTS = {
    "max_lag_s": 5.0,          # longest lead/follow delay considered
    "trail_radius_px": 20.0,   # "on A's path": within this of where A was
    "min_frames": 50,          # pairs with fewer usable frames are skipped
}


def _velocity(pos: np.ndarray, fps: float) -> np.ndarray:
    v = np.full_like(pos, np.nan, dtype=float)
    v[1:] = (pos[1:] - pos[:-1]) * fps
    return v


def velocity_cross_correlation(va: np.ndarray, vb: np.ndarray, max_lag: int,
                               valid: Optional[np.ndarray] = None):
    """Peak lag and correlation of two 2-D velocity series.

    ``corr(lag) = mean(va[t - lag] . vb[t]) / (|va| |vb|)`` on centred series;
    a positive lag means b repeats a's motion ``lag`` frames later.
    """
    n = len(va)
    ok = ~np.isnan(va).any(axis=1) & ~np.isnan(vb).any(axis=1)
    if valid is not None:
        ok &= valid
    best_lag, best_r = 0, np.nan
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b, m = va[:n - lag], vb[lag:], ok[:n - lag] & ok[lag:]
        else:
            a, b, m = va[-lag:], vb[:n + lag], ok[-lag:] & ok[:n + lag]
        if m.sum() < 3:
            continue
        a, b = a[m] - a[m].mean(axis=0), b[m] - b[m].mean(axis=0)
        denom = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        if denom <= 0:
            continue
        r = float((a * b).sum() / denom)
        if np.isnan(best_r) or r > best_r:
            best_lag, best_r = lag, r
    return best_lag, best_r


def trail_following(pa: np.ndarray, pb: np.ndarray, max_lag: int, radius: float,
                    valid: Optional[np.ndarray] = None):
    """Share of frames B spends on A's earlier path (not beside A), and the lag.

    The share counts a frame when B is within ``radius`` of where A was at
    any lag up to ``max_lag``. Neighbouring lags all pass that test on a
    slow walk, so the reported lag is the one at which B sits closest to
    A's old position (median distance over B's apart frames), or NaN when B
    never walks A's path.
    """
    n = len(pa)
    ok_now = ~np.isnan(pa[:, 0]) & ~np.isnan(pb[:, 0])
    if valid is not None:
        ok_now &= valid
    counted = int(ok_now.sum())
    if counted == 0:
        return float("nan"), float("nan")
    apart = np.zeros(n, dtype=bool)
    apart[ok_now] = np.linalg.norm(pa[ok_now] - pb[ok_now], axis=1) > radius
    on_trail = np.zeros(n, dtype=bool)
    best_lag, best_dist = float("nan"), np.inf
    for lag in range(1, min(max_lag, n - 1) + 1):
        m = ok_now[lag:] & apart[lag:] & ~np.isnan(pa[:n - lag, 0])
        if not m.any():
            continue
        d = np.full(n - lag, np.inf)
        d[m] = np.linalg.norm(pb[lag:][m] - pa[:n - lag][m], axis=1)
        on_trail[lag:] |= d <= radius
        if (d <= radius).any():
            med = float(np.median(d[m]))
            if med < best_dist:
                best_lag, best_dist = lag, med
    return float(on_trail.sum() / counted), best_lag


def pair_coupling(positions: np.ndarray, fps: float,
                  track_names: Optional[Sequence[str]] = None,
                  tracked: Optional[np.ndarray] = None,
                  opts: Optional[dict] = None) -> pd.DataFrame:
    """One row per ordered pair (leader, follower) with the built-in measures."""
    opts = {**DEFAULTS, **(opts or {})}
    n_frames, n_animals = positions.shape[:2]
    names = list(track_names or [f"A{t + 1}" for t in range(n_animals)])
    max_lag = max(1, int(round(opts["max_lag_s"] * fps)))
    vel = _velocity(positions, fps)
    if tracked is not None:
        # A velocity needs two consecutive tracked frames.
        both = np.zeros_like(tracked)
        both[1:] = tracked[1:] & tracked[:-1]
    rows = []
    for a in range(n_animals):
        for b in range(n_animals):
            if a == b:
                continue
            valid = None if tracked is None else (both[:, a] & both[:, b])
            usable = int((~np.isnan(vel[:, a, 0]) & ~np.isnan(vel[:, b, 0])
                          & (valid if valid is not None else True)).sum())
            row = {"leader": names[a], "follower": names[b], "frames_used": usable}
            if usable < opts["min_frames"]:
                row.update(trail_share=np.nan, best_trail_lag_s=np.nan,
                           velocity_xcorr=np.nan, velocity_lag_s=np.nan)
            else:
                share, tlag = trail_following(positions[:, a], positions[:, b], max_lag,
                                              float(opts["trail_radius_px"]),
                                              None if tracked is None
                                              else tracked[:, a] & tracked[:, b])
                vlag, r = velocity_cross_correlation(vel[:, a], vel[:, b], max_lag, valid)
                row.update(trail_share=share, best_trail_lag_s=tlag / fps,
                           velocity_xcorr=r, velocity_lag_s=vlag / fps)
            rows.append(row)
    return pd.DataFrame(rows)


# ── pyspi ────────────────────────────────────────────────────────────────────

def pyspi_available() -> bool:
    try:
        import pyspi  # noqa: F401
        return True
    except Exception:
        return False


def speed_series(positions: np.ndarray, fps: float,
                 tracked: Optional[np.ndarray] = None) -> np.ndarray:
    """(animals, frames) speed, gaps linearly filled (pyspi needs complete series)."""
    speed = np.linalg.norm(_velocity(positions, fps), axis=-1)            # (F, T)
    if tracked is not None:
        speed[~tracked] = np.nan
    out = pd.DataFrame(speed).interpolate(limit_direction="both").fillna(0.0)
    return out.to_numpy().T


def pyspi_table(series: np.ndarray, names: Sequence[str], config: str = "fast",
                n_jobs: Optional[int] = None) -> pd.DataFrame:
    """Every pairwise statistic in a pyspi config, long form.

    ``series`` is (processes, time). Returns columns ``spi``, ``source``,
    ``target``, ``value``; for a directed statistic the value is the
    influence of source on target as pyspi orients its matrices.
    """
    try:
        from pyspi.calculator import Calculator
    except ImportError as exc:
        raise ImportError("pyspi is not installed: pip install pyspi "
                          "(3.0 needs Python >= 3.11)") from exc
    calc = Calculator(dataset=np.asarray(series, dtype=float), config=config)
    calc.compute(**({"n_jobs": n_jobs} if n_jobs else {}))
    table = calc.table
    rows = []
    for spi in table.columns.get_level_values(0).unique():
        mat = np.asarray(table[spi], dtype=float)
        for i, src in enumerate(names):
            for j, tgt in enumerate(names):
                if i != j:
                    rows.append({"spi": spi, "source": src, "target": tgt,
                                 "value": mat[i, j]})
    return pd.DataFrame(rows)


def directed_summary(spi_long: pd.DataFrame,
                     prefixes: Sequence[str] = ("te", "gc", "cgc", "TransferEntropy",
                                                "ConditionalGranger", "xcorr",
                                                "LagResolved")) -> pd.DataFrame:
    """The leader/follower-relevant rows of a pyspi table, by SPI name prefix."""
    if spi_long.empty:
        return spi_long
    keep = spi_long["spi"].astype(str).str.startswith(tuple(prefixes))
    return spi_long[keep].reset_index(drop=True)


def session_coupling(positions: np.ndarray, fps: float, track_names: Sequence[str],
                     tracked: Optional[np.ndarray] = None, opts: Optional[dict] = None,
                     use_pyspi: bool = False, pyspi_config: str = "fast",
                     ) -> Dict[str, pd.DataFrame]:
    """Built-in pair measures, plus pyspi's when asked for and installed."""
    out = {"pairs": pair_coupling(positions, fps, track_names, tracked, opts)}
    if use_pyspi:
        if pyspi_available():
            out["pyspi"] = pyspi_table(speed_series(positions, fps, tracked),
                                       track_names, pyspi_config)
        else:
            log.warning("pyspi requested but not installed (pip install pyspi); "
                        "built-in coupling only")
    return out
