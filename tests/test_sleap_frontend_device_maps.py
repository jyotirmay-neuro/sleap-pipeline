"""Tracking must see the same cells whether the maps stayed on the GPU or not.

The top-down frontend paints a full-resolution map per part and computes its
offsets. Copying both to the CPU each batch and thresholding them there took
most of each frame's time, so on a GPU they now stay there and only the cells
above the tracking threshold come back. Everything tracking stores is built
from those cells, so the device path is held to the numpy path exactly.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from diplomat.core_ops.shared_commands.tracking import _keeps_every_part  # noqa: E402
from diplomat.frontends.sleap.sleap_providers import (  # noqa: E402
    DeviceTrackingData,
    _create_integral_offsets_torch,
    _fix_conf_map,
    _integral_offsets_on_device,
    _restore_crops,
    _restore_crops_torch,
)
from diplomat.predictors.fpe.sparse_storage import SparseTrackingData  # noqa: E402
from diplomat.processing import TrackingData  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MODES = SparseTrackingData.SparseModes


def _crops(seed, batch=3, height=70, width=90, parts=3, crops_per_frame=4, size=24):
    """Crop confidence maps around centres that overlap and run off the edges."""
    rng = np.random.default_rng(seed)
    n = batch * crops_per_frame
    frame = np.repeat(np.arange(batch), crops_per_frame)
    rows = rng.uniform(-5, height + 5, n)
    cols = rng.uniform(-5, width + 5, n)
    rows[1], cols[1] = rows[0] + 3.3, cols[0] - 2.7          # overlapping pair
    yy, xx = np.mgrid[0:size, 0:size]
    confs = np.zeros((n, size, size, parts), np.float32)
    for i in range(n):
        for p in range(parts):
            cy, cx = rng.uniform(4, size - 4, 2)
            confs[i, :, :, p] = rng.uniform(0.3, 1.0) * np.exp(
                -((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rng.uniform(1.0, 2.5) ** 2))
            confs[i, :, :, p] += rng.random((size, size)) * 0.004    # low background
    confs = np.clip(confs, 0, 1)
    flat = confs.transpose(0, 3, 1, 2).reshape(n * parts, size, size)
    entries = (
        np.repeat(frame, parts),
        np.repeat(rows, parts),
        np.repeat(cols, parts),
        np.tile(np.arange(parts), n),
    )
    return (batch, height + 1, width + 1, parts), entries, flat


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_canvas_matches_numpy(device, seed):
    shape, entries, flat = _crops(seed)
    expected = _restore_crops(shape, entries, flat)
    got = _restore_crops_torch(shape, entries, flat, device).cpu().numpy()
    assert got.dtype == expected.dtype and got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


def _both(seed, device, kernel=5, stride=1.0):
    shape, entries, flat = _crops(seed)
    canvas = _restore_crops(shape, entries, flat)
    host = TrackingData(
        _fix_conf_map(canvas), _create_integral_offsets_torch(canvas, stride, kernel, device),
        stride)
    on_device = _restore_crops_torch(shape, entries, flat, device)
    dev = DeviceTrackingData(
        torch.clamp(on_device, 0, 1), _integral_offsets_on_device(on_device, stride, kernel),
        stride)
    return host, dev


def _assert_same_sparse(a, b):
    assert a.downscaling == b.downscaling
    da, db = a.unpack(), b.unpack()
    if da[0] is None:
        assert db[0] is None
        return
    for x, y in zip(da, db):
        assert x.dtype == y.dtype and x.shape == y.shape
        np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", [MODES.IGNORE_OFFSETS, MODES.OFFSET_DOMINATION,
                                  MODES.OFFSET_COMBINATION, MODES.OFFSET_SUMMATION])
@pytest.mark.parametrize("threshold", [0.001, np.float64(0.001), 0.2, 0])
@pytest.mark.parametrize("max_cells", [None, 40])
def test_sparsified_frames_match(device, mode, threshold, max_cells):
    host, dev = _both(3, device)
    assert dev.get_frame_count() == host.get_frame_count()
    assert dev.get_frame_width() == host.get_frame_width()
    assert dev.get_frame_height() == host.get_frame_height()
    assert dev.get_bodypart_count() == host.get_bodypart_count()
    for frame in range(host.get_frame_count()):
        for part in range(host.get_bodypart_count()):
            expected = SparseTrackingData.sparsify(host, frame, part, threshold, max_cells, mode)
            got = SparseTrackingData.sparsify(dev, frame, part, threshold, max_cells, mode)
            _assert_same_sparse(expected, got)


@pytest.mark.parametrize("device", DEVICES)
def test_threshold_precision_follows_numpy(device):
    """A cell exactly at float32(0.1) is above np.float64(0.1) but not above 0.1."""
    probs = np.zeros((1, 4, 4, 1), np.float32)
    probs[0, 1, 2, 0] = np.float32(0.1)
    probs[0, 3, 0, 0] = 0.5
    host = TrackingData(probs, None, 1.0)
    dev = DeviceTrackingData(torch.as_tensor(probs, device=device), None, 1.0)
    for threshold in (0.1, np.float64(0.1), np.float32(0.1)):
        expected = SparseTrackingData.sparsify(host, 0, 0, threshold)
        got = SparseTrackingData.sparsify(dev, 0, 0, threshold)
        _assert_same_sparse(expected, got)
    assert len(SparseTrackingData.sparsify(dev, 0, 0, np.float64(0.1)).unpack()[0]) == 2
    assert len(SparseTrackingData.sparsify(dev, 0, 0, 0.1).unpack()[0]) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_reading_the_maps_gives_the_numpy_maps(device):
    host, dev = _both(4, device)
    np.testing.assert_array_equal(dev.get_source_map(), host.get_source_map())
    np.testing.assert_array_equal(dev.get_offset_map(), host.get_offset_map())
    np.testing.assert_array_equal(dev.get_prob_table(1, 2), host.get_prob_table(1, 2))


@pytest.mark.parametrize("device", DEVICES)
def test_replaced_maps_are_what_tracking_reads(device):
    host, dev = _both(5, device)
    edited = host.get_source_map()[:, :, :, ::-1].copy()
    dev.set_source_map(edited)
    host.set_source_map(edited)
    assert dev.cells_above(0, 0, 0.001) is None
    for part in range(host.get_bodypart_count()):
        _assert_same_sparse(SparseTrackingData.sparsify(host, 0, part, 0.001),
                            SparseTrackingData.sparsify(dev, 0, part, 0.001))


@pytest.mark.parametrize("device", DEVICES)
def test_no_offsets_gives_zero_offsets(device):
    host, dev = _both(6, device)
    host.set_offset_map(None)
    dev.set_offset_map(None)
    for mode in (MODES.IGNORE_OFFSETS, MODES.OFFSET_DOMINATION):
        _assert_same_sparse(SparseTrackingData.sparsify(host, 2, 1, 0.001, None, mode),
                            SparseTrackingData.sparsify(dev, 2, 1, 0.001, None, mode))


def test_part_selection_is_skipped_only_when_it_keeps_everything():
    data = TrackingData(np.zeros((2, 3, 3, 4), np.float32), None, 1.0)
    assert _keeps_every_part(data, [0, 1, 2, 3])
    assert not _keeps_every_part(data, [0, 1, 3, 2])
    assert not _keeps_every_part(data, [0, 1, 2])
