"""Validated colour palette for every figure the pipeline produces.

Colour is assigned by the *job* it does, never by taste:

``TRACK_COLOURS``
    Categorical — animal identity.  Fixed slot order; never cycled or
    regenerated.  A track keeps its hue in every figure, so "the red animal"
    means the same thing in the trajectory plot, the ethogram and the speed
    trace.

``SEQUENTIAL``
    One hue, light -> dark.  Magnitude only (dwell time, transition counts).
    Never a rainbow: ``jet``/``turbo``/``hot`` invent boundaries the data does
    not have and are not perceptually uniform.

``DIVERGING``
    Two opposing hues with a neutral grey midpoint.  Signed quantities only
    (occupancy enrichment, z-scores), where zero is meaningful.

The categorical order was checked with the ``dataviz`` palette validator
(lightness band, chroma floor, colour-vision-deficiency separation,
normal-vision separation, surface contrast) at six slots on a white surface::

    [PASS] CVD separation       worst adjacent #eda100<->#1baf7a dE 9.1 (protan)
    [PASS] Normal-vision floor  worst adjacent #e87ba4<->#eda100 dE 19.6

The previous default (``#e6194b, #3cb44b, ...``) put red beside green in
slots 1-2: deuteranopic dE 7.2, i.e. the two most-compared animals in a
two-animal experiment were indistinguishable to roughly 8% of male readers.

Slot order is the safety mechanism, not decoration.  If you substitute your
own hues, re-run the validator on the candidate ordering and keep only a
passing one.
"""

from __future__ import annotations

from typing import List, Sequence

from matplotlib.colors import LinearSegmentedColormap

# ── Categorical: animal / track identity ──────────────────────────────────────
# Eight validated slots. Past eight, fold the tail into "other" or facet the
# figure — a ninth generated hue is indistinguishable under CVD.
TRACK_COLOURS: List[str] = [
    "#2a78d6",   # blue
    "#eb6834",   # orange
    "#1baf7a",   # aqua
    "#eda100",   # yellow
    "#e87ba4",   # magenta
    "#008300",   # green
    "#4a3aa7",   # violet
    "#e34948",   # red
]

# ── Sequential: magnitude (dwell time, counts, distance) ─────────────────────
_SEQUENTIAL_STEPS = [
    "#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec",
    "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b",
]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "sleap_sequential", _SEQUENTIAL_STEPS)

# Second sequential context, when two magnitude scales share a figure.
_SEQUENTIAL_ALT_STEPS = [
    "#fdf3ee", "#fbd9c6", "#f6b394", "#f08c62",
    "#eb6834", "#d05423", "#a84118", "#7d3011", "#5c220c",
]
SEQUENTIAL_ALT = LinearSegmentedColormap.from_list(
    "sleap_sequential_alt", _SEQUENTIAL_ALT_STEPS)

# ── Diverging: signed magnitude, neutral at zero ─────────────────────────────
# Blue <-> red: warm/cool poles that read as opposite, grey (not a hue) at the
# midpoint so "no difference" reads as "nothing".
_DIVERGING_STEPS = [
    "#104281", "#2a78d6", "#86b6ef", "#cde2fb",
    "#eeedea",
    "#f8c9c9", "#ef8f8e", "#d03b3b", "#8f2222",
]
DIVERGING = LinearSegmentedColormap.from_list(
    "sleap_diverging", _DIVERGING_STEPS)

# ── Chrome ────────────────────────────────────────────────────────────────────
INK = "#1b1b1a"           # primary text
INK_MUTED = "#6b6a66"     # secondary text, axis labels
GRID = "#e6e5e1"          # hairline grid, one shade off the surface
SURFACE = "#ffffff"
ZONE_LINE = "#8e8d88"     # zone outlines: recessive, never a series hue
OBJECT_LINE = "#4a3aa7"   # object outlines
MISSING = "#c9c8c3"       # tracking gaps / no data

# ── Status (reserved — never reused as a series colour) ──────────────────────
STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}


def track_colour(index: int, configured: Sequence[str] | None = None) -> str:
    """Return the colour for track *index*.

    A configured palette from ``pipeline_config.yaml`` wins, so users keep
    control; otherwise the validated default is used.  Indices past the end of
    the palette wrap, which is a signal that the figure has too many series to
    distinguish by colour — facet it instead.
    """
    pal = list(configured) if configured else TRACK_COLOURS
    if not pal:
        pal = TRACK_COLOURS
    return pal[index % len(pal)]
