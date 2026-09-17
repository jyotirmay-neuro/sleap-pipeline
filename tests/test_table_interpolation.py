"""The interpolated transition table must be the same written in one pass.

table_transition_interpolate built about thirty arrays the size of its result
for every call, and clustering calls it some forty times a frame: two thirds of
the clustering pass. The kernel writes the result directly, and clustering and
the correction UI's scorers consume these numbers, so it is held to the array
version exactly.
"""
import numpy as np
import pytest

from diplomat.predictors.fpe import fpe_math
from diplomat.predictors.fpe.fpe_math import (
    _interpolate_with_arrays,
    table_transition_interpolate,
)

HEIGHT, WIDTH = 151, 211


def _table(kind):
    if kind == "squared":
        return fpe_math.get_func_table(HEIGHT, WIDTH, lambda x, y: (x * x + y * y), False)
    return fpe_math.gaussian_table(HEIGHT, WIDTH, 7.0, 1, 1e-6, None, False, True)


def _coords(rng, n, dtype, scale):
    return (rng.uniform(0, (WIDTH - 1) / scale, n).astype(dtype),
            rng.uniform(0, (HEIGHT - 1) / scale, n).astype(dtype))


def _arrays_version(prior, prior_scale, current, current_scale, table, lookup_scale):
    px = [np.asarray(v) * (prior_scale / lookup_scale) for v in prior]
    cx = [np.asarray(v) * (current_scale / lookup_scale) for v in current]
    return _interpolate_with_arrays(px[0], px[1], cx[0], cx[1], table)


@pytest.mark.parametrize("kind", ["squared", "gaussian"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale", [1.0, 2.0, np.float32(2.0), np.float64(0.5)])
@pytest.mark.parametrize("sizes", [(1, 1), (7, 40), (64, 64), (120, 3)])
def test_matches_the_array_version(kind, dtype, scale, sizes):
    rng = np.random.default_rng(sizes[0] + sizes[1])
    table = _table(kind)
    current = _coords(rng, sizes[0], dtype, scale)
    prior = _coords(rng, sizes[1], dtype, scale)

    got = table_transition_interpolate(prior, scale, current, scale, table, 1)
    expected = _arrays_version(prior, scale, current, scale, table, 1)
    assert got.dtype == expected.dtype and got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


def test_mixed_dtypes_and_scales_match():
    rng = np.random.default_rng(5)
    table = _table("gaussian")
    current = _coords(rng, 33, np.float32, 2.0)
    prior = _coords(rng, 21, np.float64, 1.0)
    got = table_transition_interpolate(prior, 1.0, current, 2.0, table, 1)
    px = [np.asarray(v) * 1.0 for v in prior]
    cx = [np.asarray(v) * 2.0 for v in current]
    np.testing.assert_array_equal(got, _interpolate_with_arrays(px[0], px[1], cx[0], cx[1], table))


def test_a_lookup_off_the_table_still_raises():
    table = _table("squared")
    far = (np.array([WIDTH + 3.0]), np.array([1.0]))
    near = (np.array([0.0]), np.array([0.0]))
    with pytest.raises(IndexError):
        table_transition_interpolate(near, 1, far, 1, table, 1)


@pytest.mark.parametrize("table_dtype", [np.float32, np.int64, np.int32])
def test_other_table_dtypes_match(table_dtype):
    """Clustering's cost table holds integers; the Viterbi tables hold floats."""
    rng = np.random.default_rng(7)
    table = _table("squared").astype(table_dtype)
    current = _coords(rng, 10, np.float32, 1.0)
    prior = _coords(rng, 10, np.float32, 1.0)
    got = table_transition_interpolate(prior, 1, current, 1, table, 1)
    px = [np.asarray(v) * 1.0 for v in prior]
    cx = [np.asarray(v) * 1.0 for v in current]
    expected = _interpolate_with_arrays(px[0], px[1], cx[0], cx[1], table)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)
