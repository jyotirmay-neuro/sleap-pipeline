"""Severity ranking for the correction worklist.

Only the pure ranking logic is covered here; the wx frame around it needs a
display. Severity is per-detector on purpose — engines report on different
scales (entropy vs standard deviations) and a shared absolute cut-off would be
meaningless — so that is what these assert.
"""

import numpy as np
import pytest

pytest.importorskip("wx")

from diplomat.wx_gui.breakpoint_list import (  # noqa: E402
    MODE_DAMAGE, MODE_SEVERITY, collect_breakpoints,
)


class _FakeDisplay:
    def __init__(self, name, data, bad):
        self._name = name
        self._data = np.asarray(data, dtype=float)
        self._bad = np.asarray(bad, dtype=np.int64)

    def get_name(self):
        return self._name

    def get_data(self):
        return self._data

    def get_bad_locations(self):
        return self._bad


def test_empty_when_nothing_is_flagged():
    disp = _FakeDisplay("Entropy", np.zeros(100), [])
    assert collect_breakpoints([disp]) == []


def test_worst_first_then_playback_order():
    data = np.zeros(100)
    for f, v in zip(range(10, 100, 10), [1, 9, 2, 8, 3, 7, 4, 6, 5]):
        data[f] = v
    disp = _FakeDisplay("Entropy", data, list(range(10, 100, 10)))

    bps = collect_breakpoints([disp])
    severities = [b.severity for b in bps]
    assert severities == sorted(severities, reverse=True)

    # Within one severity band, frames ascend so the list reads top-to-bottom
    # as you scrub forward.
    for sev in set(severities):
        frames = [b.frame for b in bps if b.severity == sev]
        assert frames == sorted(frames)


def test_severity_is_scored_per_detector_not_globally():
    """A detector reporting large numbers must not swamp one reporting small
    numbers; each is ranked against its own distribution."""
    small = _FakeDisplay("Entropy", np.linspace(0, 1, 100), list(range(0, 100, 10)))
    large = _FakeDisplay("Jump", np.linspace(0, 900, 100), list(range(0, 100, 10)))

    bps = collect_breakpoints([small, large])
    for name in ("Entropy", "Jump"):
        sevs = {b.severity for b in bps if b.engine == name}
        assert sevs == {0, 1, 2}, f"{name} did not use the full severity range"


def test_out_of_range_and_non_finite_flags_are_dropped():
    data = np.zeros(50)
    data[10] = np.nan
    disp = _FakeDisplay("Entropy", data, [-5, 10, 20, 999])

    frames = [b.frame for b in collect_breakpoints([disp])]
    assert frames == [20]          # -5 and 999 out of range, 10 is NaN


def test_too_few_flags_are_all_minor():
    """Percentiles are meaningless on a handful of points, so nothing is
    promoted to severe on thin evidence."""
    data = np.zeros(50)
    data[[5, 15]] = [3.0, 90.0]
    disp = _FakeDisplay("Entropy", data, [5, 15])

    assert {b.severity for b in collect_breakpoints([disp])} == {0}


def test_a_broken_display_does_not_break_the_list():
    class Exploding:
        def get_name(self):
            raise RuntimeError("boom")

    data = np.zeros(30)
    data[3] = 5.0
    good = _FakeDisplay("Entropy", data, [3])
    assert [b.frame for b in collect_breakpoints([Exploding(), good])] == [3]


def test_mode_names_are_distinct():
    assert MODE_SEVERITY != MODE_DAMAGE
