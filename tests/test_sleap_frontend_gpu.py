"""The GPU post-processing must give the same peaks and offsets as numpy.

Refining peaks over every cell of the canvas took 78% of inference time and
finding them another 9%, on the CPU, while the GPU sat idle. Both now run in
torch when the models are on a CUDA device. Tracking consumes these numbers
directly, so the GPU versions are held to the numpy results rather than to an
idea of what they should be.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from diplomat.frontends.sleap.sleap_providers import (  # noqa: E402
    _create_integral_offsets,
    _create_integral_offsets_torch,
    _local_peak_estimation,
    _local_peak_estimation_torch,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _confmaps(seed=0, shape=(3, 48, 64, 4), blobs=12):
    """Gaussian blobs with noise, several touching the edges, like real maps."""
    rng = np.random.default_rng(seed)
    batch, height, width, parts = shape
    maps = rng.random(shape, dtype=np.float32) * 0.02
    yy, xx = np.mgrid[0:height, 0:width]
    for _ in range(blobs):
        b, p = rng.integers(batch), rng.integers(parts)
        cy, cx = rng.uniform(-2, height + 2), rng.uniform(-2, width + 2)
        sigma = rng.uniform(1.0, 3.0)
        amp = rng.uniform(0.2, 1.0)
        maps[b, :, :, p] += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
    return np.clip(maps, 0, 1).astype(np.float32)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refinement", [0, 3, 5, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_peaks_match_numpy(device, refinement, seed):
    maps = _confmaps(seed)
    expected = _local_peak_estimation(maps, None, 2.0, 5, 0.1, refinement)
    got = _local_peak_estimation_torch(maps, 2.0, 5, 0.1, refinement, device)

    assert len(expected[0]) > 0
    np.testing.assert_array_equal(got[0], expected[0])     # batch
    np.testing.assert_array_equal(got[3], expected[3])     # part
    np.testing.assert_allclose(got[1], expected[1], atol=1e-3)   # row
    np.testing.assert_allclose(got[2], expected[2], atol=1e-3)   # column


@pytest.mark.parametrize("device", DEVICES)
def test_plateau_ties_resolve_the_same_way(device):
    """Equal neighbouring maxima: only the first in its window counts as a peak."""
    maps = np.zeros((1, 20, 20, 1), dtype=np.float32)
    maps[0, 8:10, 8:10, 0] = 0.5
    expected = _local_peak_estimation(maps, None, 1.0, 5, 0.1, 5)
    got = _local_peak_estimation_torch(maps, 1.0, 5, 0.1, 5, device)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_allclose(got[1], expected[1], atol=1e-4)
    np.testing.assert_allclose(got[2], expected[2], atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refinement", [0, 5])
def test_no_peaks_returns_empty_arrays(device, refinement):
    maps = np.zeros((4, 32, 48, 1), dtype=np.float32)
    got = _local_peak_estimation_torch(maps, 2.0, 5, 0.1, refinement, device)
    assert all(len(v) == 0 for v in got)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel", [3, 5, 4])
@pytest.mark.parametrize("stride", [1.0, 2.0, 4.0])
def test_integral_offsets_match_numpy(device, kernel, stride):
    maps = _confmaps(3, shape=(2, 40, 56, 5))
    expected = _create_integral_offsets(maps, stride, kernel)
    got = _create_integral_offsets_torch(maps, stride, kernel, device)

    assert got.shape == expected.shape and got.dtype == expected.dtype
    # Where the window holds real weight, which is every cell tracking can read
    # (it only keeps cells above its threshold), the offsets must agree.
    weight = _window_weight(maps, kernel)
    held = weight > 1e-3
    np.testing.assert_allclose(got[held], expected[held], atol=1e-3)


def _window_weight(maps, kernel):
    from scipy.ndimage import correlate1d
    k = kernel + (kernel % 2 == 0)
    ones = np.ones(k, dtype=maps.dtype)
    return correlate1d(correlate1d(maps, ones, axis=1, mode="constant"), ones, axis=2,
                       mode="constant")


@pytest.mark.parametrize("device", DEVICES)
def test_empty_canvas_gives_zero_offsets(device):
    maps = np.zeros((2, 16, 16, 3), dtype=np.float32)
    got = _create_integral_offsets_torch(maps, 2.0, 5, device)
    assert np.all(got == 0)
