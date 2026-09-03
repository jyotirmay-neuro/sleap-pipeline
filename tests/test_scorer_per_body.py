"""The per-body split of the score engines must not move the published score.

`compute_scores` fed DIPLOMAT's breakpoint navigation long before the per-body
breakdown existed. Refactoring it to reuse a per-body matrix is only safe if
the aggregate comes out bit-identical, so that is asserted directly against a
transcription of the original implementation.
"""

import numpy as np
import pytest

pytest.importorskip("diplomat.predictors.supervised_fpe.scorers")

from diplomat.predictors.supervised_fpe.scorers import (  # noqa: E402
    MaximumJumpInStandardDeviations,
)


class _FakePoses:
    """Minimal stand-in exposing only what the scorers call."""

    def __init__(self, xs, ys, ps):
        self._x, self._y, self._p = xs, ys, ps

    def get_frame_count(self):
        return self._x.shape[0]

    def get_bodypart_count(self):
        return self._x.shape[1]

    def get_x_at(self, f, s):
        return np.array(self._x[f, s], copy=True)

    def get_y_at(self, f, s):
        return np.array(self._y[f, s], copy=True)

    def get_prob_at(self, f, s):
        return np.array(self._p[f, s], copy=True)


class _FakeBar:
    def update(self, n=1):
        pass


class _FakeMeta:
    """`optimal_std` is looked up with `in`, so __contains__ must be on the type."""

    num_outputs = 0
    optimal_std = (0, 0, 2.0)

    def __init__(self, num_outputs):
        self.num_outputs = num_outputs

    def __contains__(self, key):
        return key in ("optimal_std", "num_outputs")


class _FakeEngine:
    def __init__(self, num_outputs):
        self.frame_data = type("F", (), {"metadata": _FakeMeta(num_outputs)})()
        self.video_metadata = {"pcutoff": 0.1}
        self.width, self.height = 64, 64


def _original_jump(poses, std, pcutoff):
    """Transcription of the pre-split implementation."""
    sub = range(1, poses.get_frame_count(), 1)
    scores = np.zeros(len(sub) + 1, dtype=np.float32)
    for f_i in sub:
        px = poses.get_x_at(f_i - 1, slice(None))
        py = poses.get_y_at(f_i - 1, slice(None))
        pp = poses.get_prob_at(f_i - 1, slice(None))
        cx = poses.get_x_at(f_i, slice(None))
        cy = poses.get_y_at(f_i, slice(None))
        cp = poses.get_prob_at(f_i, slice(None))
        d = np.sqrt((cx - px) ** 2 + (cy - py) ** 2) / std
        d[(pp < pcutoff) | (cp < pcutoff)] = 0
        scores[f_i - sub.start + 1] = np.max(d)
    return scores


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jump_aggregate_matches_original(seed):
    rng = np.random.default_rng(seed)
    n_frames, n_bodies, n_parts = 40, 4, 3
    n_cols = n_bodies * n_parts
    xs = rng.uniform(0, 60, (n_frames, n_cols)).astype(np.float32)
    ys = rng.uniform(0, 60, (n_frames, n_cols)).astype(np.float32)
    ps = rng.uniform(0, 1, (n_frames, n_cols)).astype(np.float32)

    poses = _FakePoses(xs, ys, ps)
    eng = MaximumJumpInStandardDeviations(_FakeEngine(n_bodies))

    got = eng.compute_scores(poses, _FakeBar())
    want = _original_jump(_FakePoses(xs, ys, ps), 2.0, 0.1)
    np.testing.assert_array_equal(got, want)


def test_jump_per_body_maxes_to_aggregate():
    rng = np.random.default_rng(7)
    n_frames, n_bodies, n_parts = 30, 5, 2
    n_cols = n_bodies * n_parts
    poses = _FakePoses(
        rng.uniform(0, 60, (n_frames, n_cols)).astype(np.float32),
        rng.uniform(0, 60, (n_frames, n_cols)).astype(np.float32),
        rng.uniform(0.2, 1, (n_frames, n_cols)).astype(np.float32),
    )
    eng = MaximumJumpInStandardDeviations(_FakeEngine(n_bodies))

    per_body = eng.compute_scores_per_body(poses, _FakeBar())
    aggregate = eng.compute_scores(poses, _FakeBar())

    assert per_body.shape == (n_frames, n_bodies)
    np.testing.assert_array_equal(per_body.max(axis=1), aggregate)


def test_jump_per_body_attributes_to_the_right_animal():
    """A jump by one animal must show up on that animal's column only."""
    n_frames, n_bodies, n_parts = 10, 3, 1
    xs = np.zeros((n_frames, n_bodies * n_parts), dtype=np.float32)
    ys = np.zeros_like(xs)
    ps = np.ones_like(xs)
    xs[5:, 1] = 50.0                      # body index 1 teleports at frame 5

    eng = MaximumJumpInStandardDeviations(_FakeEngine(n_bodies))
    per_body = eng.compute_scores_per_body(_FakePoses(xs, ys, ps), _FakeBar())

    assert per_body[5, 1] == pytest.approx(25.0)      # 50 px / std 2.0
    assert per_body[5, 0] == 0.0
    assert per_body[5, 2] == 0.0
