"""Row selection logic for the per-animal metrics panel.

The wx widgets need a display, but the decision of *which* lines to draw is
plain data and is where the bugs would be, so it is tested directly.
"""

import pytest

pytest.importorskip("wx")

from diplomat.wx_gui.metrics_panel import (  # noqa: E402
    AGGREGATE, COMBINED, PER_ANIMAL, Row, build_rows,
)

ENGINES = ["Maximum Entropy of Transitions", "Maximum Jump in Standard Deviations"]


def test_combined_gives_one_row_per_metric():
    rows = build_rows(ENGINES, [0, 1, 2], COMBINED)
    assert len(rows) == len(ENGINES)
    assert all(r.is_aggregate for r in rows)
    assert [r.engine for r in rows] == ENGINES


def test_combined_ignores_animal_selection():
    """The aggregate is over every animal, so filtering animals cannot change it."""
    assert build_rows(ENGINES, [0], COMBINED) == build_rows(
        ENGINES, [0, 1, 2, 3, 4, 5], COMBINED)


def test_per_animal_is_metric_major():
    rows = build_rows(ENGINES, [0, 1], PER_ANIMAL)
    assert [(r.engine, r.body) for r in rows] == [
        (ENGINES[0], 0), (ENGINES[0], 1),
        (ENGINES[1], 0), (ENGINES[1], 1),
    ]


def test_per_animal_honours_a_subset():
    rows = build_rows(ENGINES[:1], [2, 4], PER_ANIMAL)
    assert [r.body for r in rows] == [2, 4]


def test_no_metrics_selected_yields_nothing():
    assert build_rows([], [0, 1], PER_ANIMAL) == []
    assert build_rows([], [0, 1], COMBINED) == []


def test_aggregate_label_is_just_the_metric():
    assert Row("Entropy", AGGREGATE).label(None) == "Entropy"
    assert Row("Entropy", AGGREGATE).label(["a", "b"]) == "Entropy"


def test_per_animal_label_leads_with_the_animal():
    # The animal is the part that differs between rows, so it must survive
    # clipping of a long engine name.
    assert Row("Entropy", 0).label(None).startswith("Body 1")
    assert Row("Entropy", 2).label(["x", "y", "Mouse C"]).startswith("Mouse C")


def test_label_falls_back_when_labels_are_short():
    assert Row("Entropy", 5).label(["only-one"]).startswith("Body 6")


def test_rows_are_hashable_and_comparable():
    # The panel diffs and caches rows, which needs value semantics.
    assert Row("A", 1) == Row("A", 1)
    assert len({Row("A", 1), Row("A", 1), Row("A", 2)}) == 2
