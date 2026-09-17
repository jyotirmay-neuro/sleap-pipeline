"""A video where some animal is always out of view must still be anchored locally.

DIPLOMAT anchors each segment on a fix frame, and a fix frame needs every body
detected. In recordings that show part of an arena no frame qualifies, so the
whole video fell back to one anchor, with every other segment seeded from its
neighbour in turn: one core, and errors carried the length of the video. With
partial_fix_frames the uncovered stretches are anchored on their best frame by
the fallback score instead.
"""
import numpy as np
import pytest

from diplomat.predictors.sfpe.segmentation import EndPointSegmentor


def _check_covering(segments, n_frames, size):
    order = np.argsort(segments[:, 0])
    segments = segments[order]
    assert segments[0, 0] == 0
    assert segments[-1, 1] == n_frames
    np.testing.assert_array_equal(segments[1:, 0], segments[:-1, 1])   # contiguous
    assert np.all(segments[:, 1] - segments[:, 0] <= size)
    return segments


def _anchored(segments):
    return segments[segments[:, 2] != -1]


def test_without_full_detections_every_stretch_gets_an_anchor():
    rng = np.random.default_rng(0)
    n, size = 10_000, 1000
    scores = np.full(n, -np.inf)            # no frame has every body detected
    fallback = rng.normal(size=n)

    segments = _check_covering(EndPointSegmentor(size, True).segment(scores, fallback, None),
                               n, size)

    anchored = _anchored(segments)
    # Anchors sit at least half a segment apart, so a 10k-frame video needs
    # several; every anchor is the first frame of its own segment.
    assert len(anchored) >= n // size
    np.testing.assert_array_equal(anchored[:, 2], anchored[:, 0])
    # Only the stretch before the first anchor can be left unanchored.
    unanchored = segments[segments[:, 2] == -1]
    assert np.all(unanchored[:, 1] <= anchored[:, 0].min())


def test_the_old_behaviour_is_kept_when_switched_off():
    rng = np.random.default_rng(1)
    n, size = 10_000, 1000
    scores = np.full(n, -np.inf)
    fallback = rng.normal(size=n)

    segments = _check_covering(EndPointSegmentor(size, False).segment(scores, fallback, None),
                               n, size)

    assert len(_anchored(segments)) == 1
    assert _anchored(segments)[0, 2] == np.argmax(fallback)


def test_full_detection_anchors_are_not_displaced():
    """Where every body is detected, the anchors are the same as before."""
    rng = np.random.default_rng(2)
    n, size = 8_000, 1000
    scores = np.full(n, -np.inf)
    scores[:4000] = rng.normal(size=4000) + 10     # the first half is fully detected
    fallback = rng.normal(size=n)

    strict_only = EndPointSegmentor(size, False).segment(scores, fallback, None)
    with_partial = EndPointSegmentor(size, True).segment(scores, fallback, None)

    strict_anchors = set(_anchored(strict_only)[:, 2].tolist())
    partial_anchors = set(_anchored(with_partial)[:, 2].tolist())
    assert strict_anchors <= partial_anchors
    added = sorted(partial_anchors - strict_anchors)
    assert added and all(a >= 4000 - size // 2 for a in added)   # only the uncovered half


def test_a_fully_detected_video_is_unchanged():
    rng = np.random.default_rng(3)
    n, size = 6_000, 500
    scores = rng.normal(size=n)
    fallback = scores - 1.0

    np.testing.assert_array_equal(EndPointSegmentor(size, False).segment(scores, fallback, None),
                                  EndPointSegmentor(size, True).segment(scores, fallback, None))


@pytest.mark.parametrize("partial", [False, True])
def test_short_video_is_one_anchored_segment(partial):
    scores = np.full(300, -np.inf)
    fallback = np.linspace(0, 1, 300)
    segments = EndPointSegmentor(1000, partial).segment(scores, fallback, None)
    assert len(_anchored(segments)) == 1
