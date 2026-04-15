"""Tests for CoordTransform: crop mapping, display dimensions, identity."""
import numpy as np
import pytest

from sleap_pipeline.coord_transform import CoordTransform


# ── No-crop (identity) mode ───────────────────────────────────────────────────

def test_no_crop_to_display_identity():
    t = CoordTransform(no_crop=True, img_w=640, img_h=480)
    x = np.array([100.0, 200.0])
    y = np.array([50.0, 150.0])
    xd, yd = t.to_display(x, y)
    np.testing.assert_array_equal(xd, x)
    np.testing.assert_array_equal(yd, y)


def test_no_crop_display_size_uses_img_dims():
    t = CoordTransform(no_crop=True, img_w=640, img_h=480)
    assert t.display_width == 640
    assert t.display_height == 480


# ── Crop mode ─────────────────────────────────────────────────────────────────

def test_crop_to_display_subtracts_offset():
    t = CoordTransform(no_crop=False, crop_x0=100, crop_y0=50,
                       crop_x1=500, crop_y1=400)
    x = np.array([150.0, 300.0])
    y = np.array([80.0, 200.0])
    xd, yd = t.to_display(x, y)
    np.testing.assert_array_equal(xd, x - 100)
    np.testing.assert_array_equal(yd, y - 50)


def test_crop_display_width_height():
    t = CoordTransform(no_crop=False, crop_x0=50, crop_y0=20,
                       crop_x1=300, crop_y1=220)
    assert t.display_width == 250   # 300 - 50
    assert t.display_height == 200  # 220 - 20


def test_crop_zero_offset():
    t = CoordTransform(no_crop=False, crop_x0=0, crop_y0=0,
                       crop_x1=320, crop_y1=240)
    x = np.array([10.0])
    y = np.array([20.0])
    xd, yd = t.to_display(x, y)
    np.testing.assert_array_equal(xd, x)
    np.testing.assert_array_equal(yd, y)


# ── crop_image ────────────────────────────────────────────────────────────────

def test_crop_image_correct_shape():
    t = CoordTransform(no_crop=False, crop_x0=10, crop_y0=5,
                       crop_x1=50, crop_y1=30)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    out = t.crop_image(img)
    # height = 30-5 = 25, width = 50-10 = 40
    assert out.shape == (25, 40, 3)


def test_no_crop_image_unchanged():
    t = CoordTransform(no_crop=True, img_w=10, img_h=10)
    img = np.ones((10, 10), dtype=np.uint8)
    out = t.crop_image(img)
    np.testing.assert_array_equal(out, img)


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_to_display_empty_arrays():
    t = CoordTransform(no_crop=False, crop_x0=10, crop_y0=10,
                       crop_x1=100, crop_y1=100)
    x = np.array([], dtype=float)
    y = np.array([], dtype=float)
    xd, yd = t.to_display(x, y)
    assert len(xd) == 0
    assert len(yd) == 0


def test_crop_x1_defaults_to_img_w():
    t = CoordTransform(no_crop=False, crop_x0=0, crop_y0=0,
                       img_w=640, img_h=480)
    assert t.crop_x1 == 640
    assert t.crop_y1 == 480
