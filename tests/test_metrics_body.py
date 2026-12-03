"""Metrics read body positions and only measure motion where it was seen."""
import numpy as np

from sleap_pipeline.coord_transform import CoordTransform
from sleap_pipeline.expansion import HELD, TRACKED
from sleap_pipeline.metrics import MetricsCalculator

NODES = ["c1", "c2", "c3"]


def _mc():
    cfg = {"tracking": {"part_distances": [["c1", "c2", 10.0], ["c2", "c3", 10.0]],
                        "anchor_node": "c2"},
           "metrics": {"speed_smooth_window_s": 0.0}}
    return MetricsCalculator({"fps": 10.0}, cfg, NODES,
                             CoordTransform(no_crop=True, img_w=500, img_h=500))


def _walker(n=30):
    tracks = np.zeros((n, 1, 3, 2))
    t = np.arange(n)
    for k in range(3):
        tracks[:, 0, k, 0] = 100 + 2 * t + (1 - k) * 10      # c1 in front, moving +x
        tracks[:, 0, k, 1] = 200
    return tracks


def test_hidden_anchor_does_not_move_the_animal():
    tracks = _walker()
    tracks[10:15, 0, 1] = np.nan
    pf = _mc()._perframe(tracks)
    np.testing.assert_allclose(pf["x_px"].to_numpy()[10:15], 100 + 2 * np.arange(10, 15))


def test_heading_points_forward():
    pf = _mc()._perframe(_walker())
    np.testing.assert_allclose(pf["heading_deg"].to_numpy(), 0.0, atol=1e-6)


def test_speed_only_where_tracked():
    tracks = _walker()
    source = np.full((30, 1), TRACKED, np.uint8)
    source[12:18] = HELD
    mc = _mc()
    pos, heading = mc._pose(tracks)
    pf = mc._perframe(pos, heading, source)
    speed = pf["velocity_px_s"].to_numpy()
    assert np.isnan(speed[12:18]).all()
    assert np.nanmedian(speed[:12]) == np.float64(20.0)
    assert (pf["position_source"].to_numpy()[12:18] == HELD).all()


def test_two_part_skeleton_still_has_a_heading():
    tracks = _walker()[:, :, :2]
    mc = MetricsCalculator({"fps": 10.0}, {"tracking": {"anchor_node": "c2"}, "metrics": {}},
                           NODES[:2], CoordTransform(no_crop=True, img_w=500, img_h=500))
    pf = mc._perframe(tracks)
    np.testing.assert_allclose(pf["heading_deg"].to_numpy(), 0.0, atol=1e-6)
