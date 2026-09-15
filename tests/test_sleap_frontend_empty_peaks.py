"""A batch with no detections must not end a tracking run.

The top-down extractor looks for centroid peaks, then cuts a refinement window
around each. When nothing in a 4-frame batch cleared the threshold -- every
animal hidden in the food dish, say -- cutting windows around zero peaks took
np.min of an empty array and killed the run. Any recording long enough to
analyse contains such a batch.
"""
import numpy as np
import pytest

from diplomat.frontends.sleap.sleap_providers import (
    _cap_peaks_per_frame,
    _local_peak_estimation,
)


@pytest.mark.parametrize("refinement", [0, 5])
def test_no_peaks_returns_empty_arrays(refinement):
    confmaps = np.zeros((4, 32, 48, 1), dtype=np.float32)
    batch, rows, cols, parts = _local_peak_estimation(
        confmaps, None, 2.0, local_search_area=5, threshold=0.1,
        integral_refinement=refinement)
    assert len(batch) == len(rows) == len(cols) == len(parts) == 0


def test_empty_peaks_pass_through_the_per_frame_cap():
    confmaps = np.zeros((4, 32, 48, 1), dtype=np.float32)
    centres = _local_peak_estimation(confmaps, None, 2.0, 5, 0.1, 5)
    capped = _cap_peaks_per_frame(centres, confmaps, 2.0, 5)
    assert len(capped[0]) == 0


def test_a_real_peak_is_still_found():
    confmaps = np.zeros((4, 32, 48, 1), dtype=np.float32)
    confmaps[2, 10, 20, 0] = 0.9
    batch, rows, cols, _ = _local_peak_estimation(confmaps, None, 2.0, 5, 0.1, 5)
    assert list(batch) == [2]
    assert rows[0] == pytest.approx(21.0, abs=1.0)
    assert cols[0] == pytest.approx(41.0, abs=1.0)
