"""Viterbi's best transitions must be the numbers the transition matrices gave.

For every pair of states MITViterbi built a (current cells x prior cells)
matrix, table_transition_interpolate's lookups plus both sides' log
probabilities, and kept each row's maximum. Those temporaries were most of the
time spent tracking. The fused kernel computes each row's maximum directly, and
tracking consumes these values as they are, so it is held to the matrix result
bit for bit, not to a tolerance.
"""
import warnings

import numpy as np
import pytest

from diplomat.predictors.fpe import fpe_math
from diplomat.predictors.fpe.frame_passes.mit_viterbi import (
    MITViterbi,
    States,
    ViterbiTransitionTable,
    max_norm,
)

HEIGHT, WIDTH = 181, 263


def _table():
    return max_norm(fpe_math.gaussian_table(HEIGHT, WIDTH, 9.0, 1, 1e-6, None, False, True))


def _skeleton_table():
    return max_norm(fpe_math.get_func_table(
        HEIGHT, WIDTH,
        lambda x, y: fpe_math.skeleton_formula(x, y, 30.0, 8.0, 1, 0.3, in_log_space=True)))


def _cells(rng, n, dtype, scale):
    x = rng.uniform(0, (WIDTH - 1) / scale, n).astype(dtype)
    y = rng.uniform(0, (HEIGHT - 1) / scale, n).astype(dtype)
    return x, y


def _log_probs(rng, n, dtype, holes=0.2):
    probs = np.log(rng.uniform(0.001, 1, n)).astype(dtype)
    probs[rng.random(n) < holes] = -np.inf
    return probs


def _states(rng, n_frame, n_occluded, coord_dtype, prob_dtype, scale):
    fx, fy = _cells(rng, n_frame, coord_dtype, scale)
    ox, oy = _cells(rng, n_occluded, coord_dtype, scale)
    return [
        (States.FRAME, _log_probs(rng, n_frame, prob_dtype), (fx, fy), scale),
        (States.OCCLUDED, _log_probs(rng, n_occluded, np.float64),
         np.array([ox, oy]), scale),
        (States.ENTER, np.array([np.log(0.5)]),
         (np.array([-np.inf]), np.array([-np.inf])), scale),
    ]


def _matrix_path(transition):
    # A plain function has no best_transitions, so log_viterbi_between builds
    # the matrices exactly as it always did.
    return lambda *args: transition(*args)


def _assert_identical(expected, got):
    assert len(expected) == len(got)
    for e, g in zip(expected, got):
        e, g = np.asarray(e), np.asarray(g)
        assert e.dtype == g.dtype and e.shape == g.shape
        np.testing.assert_array_equal(g, e)


@pytest.mark.parametrize("merge_internal", [np.nanmax, np.max])
@pytest.mark.parametrize("coord_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("prob_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale", [1.0, 2.0, np.float32(2.0), np.float64(4.0)])
@pytest.mark.parametrize("table_maker", [_table, _skeleton_table])
def test_matches_the_transition_matrices(merge_internal, coord_dtype, prob_dtype, scale,
                                         table_maker):
    rng = np.random.default_rng(7)
    transition = ViterbiTransitionTable(table_maker(), 1, 0.3, 0.7, 0.7)
    for _ in range(3):
        current = _states(rng, rng.integers(1, 90), rng.integers(1, 120), coord_dtype,
                          prob_dtype, scale)
        prior = _states(rng, rng.integers(1, 90), rng.integers(1, 60), coord_dtype,
                        np.float64, scale)

        expected = MITViterbi.log_viterbi_between(
            current, prior, _matrix_path(transition), np.maximum.reduce, merge_internal)
        got = MITViterbi.log_viterbi_between(
            current, prior, transition, np.maximum.reduce, merge_internal)
        _assert_identical(expected, got)


@pytest.mark.parametrize("merge_internal", [np.nanmax, np.max])
def test_nan_follows_the_merge(merge_internal):
    rng = np.random.default_rng(3)
    transition = ViterbiTransitionTable(_table(), 1, 0.3, 0.7, 0.7)
    current = _states(rng, 40, 30, np.float32, np.float32, 1.0)
    prior = _states(rng, 40, 30, np.float32, np.float64, 1.0)
    # +inf and -inf meeting gives NaN: ignored by nanmax, carried by max.
    current[0][1][:5] = np.inf
    prior[0][1][::3] = -np.inf
    prior[1][1][:] = np.nan

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows in nanmax
        expected = MITViterbi.log_viterbi_between(
            current, prior, _matrix_path(transition), np.maximum.reduce, merge_internal)
        got = MITViterbi.log_viterbi_between(
            current, prior, transition, np.maximum.reduce, merge_internal)
    _assert_identical(expected, got)


def test_skeleton_scores_match():
    """The skeleton path merges with np.max and scores every linked part."""
    rng = np.random.default_rng(11)
    tables = {"a": _skeleton_table()}
    transition = ViterbiTransitionTable(tables["a"], 1, 0.5, 0.5, 0.7)
    current = _states(rng, 70, 90, np.float32, np.float32, 2.0)
    prior = _states(rng, 60, 40, np.float32, np.float64, 2.0)
    expected = MITViterbi.log_viterbi_between(
        current, prior, _matrix_path(transition), np.maximum.reduce, np.max)
    got = MITViterbi.log_viterbi_between(current, prior, transition, np.maximum.reduce, np.max)
    _assert_identical(expected, got)


def test_a_lookup_off_the_table_still_raises():
    transition = ViterbiTransitionTable(_table(), 1, 0.3, 0.7, 0.7)
    far = (np.array([WIDTH + 5.0], np.float32), np.array([1.0], np.float32))
    near = (np.array([0.0], np.float32), np.array([0.0], np.float32))
    current = [(States.FRAME, np.array([0.0], np.float32), far, 1.0)]
    prior = [(States.FRAME, np.array([0.0]), near, 1.0)]
    with pytest.raises(IndexError):
        MITViterbi.log_viterbi_between(current, prior, _matrix_path(transition))
    with pytest.raises(IndexError):
        MITViterbi.log_viterbi_between(current, prior, transition)


def test_other_merges_use_the_matrices():
    transition = ViterbiTransitionTable(_table(), 1, 0.3, 0.7, 0.7)
    rng = np.random.default_rng(5)
    current = _states(rng, 20, 20, np.float32, np.float32, 1.0)
    prior = _states(rng, 20, 20, np.float32, np.float64, 1.0)
    fx, fy = current[0][2]
    px, py = prior[0][2]
    assert transition.best_transitions(
        States.FRAME, prior[0][1], (px, py), 1.0, States.FRAME, current[0][1], (fx, fy), 1.0,
        np.mean) is None
    expected = MITViterbi.log_viterbi_between(
        current, prior, _matrix_path(transition), np.maximum.reduce, np.mean)
    got = MITViterbi.log_viterbi_between(current, prior, transition, np.maximum.reduce, np.mean)
    _assert_identical(expected, got)
