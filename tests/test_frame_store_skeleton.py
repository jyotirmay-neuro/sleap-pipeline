"""DIPLOMAT frame stores must round-trip a skeleton.

Exporting model output once and re-tracking it on CPU is how tracking settings
get swept without re-running the GPU. None of it worked with a skeleton: the
header's edge check rejected integer pairs and returned None, the exporter
passed part names, the writer put the skeleton chunk where the reader expects
the frame lookup and wrote half the edge count, and the reader called len() on
an integer.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from diplomat.predictors.frame_exporter import FrameExporter
from diplomat.processing import TrackingData
from diplomat.utils.frame_store_api import edge_list
from diplomat.utils.frame_store_fmt import DLFSHeader, DLFSReader, DLFSWriter

PARTS = ["c1", "c2", "c3", "c4", "c5"]
CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_edge_list_normalises_integer_pairs():
    edges = [(1, 0), (2, 1), (0, 1), (np.uint32(3), np.uint32(2))]
    assert edge_list(edges) == [(0, 1), (1, 2), (2, 3)]


def test_edge_list_rejects_part_names():
    with pytest.raises(ValueError):
        edge_list([("c1", "c2")])


def test_exporter_converts_part_names_to_indices():
    exporter = SimpleNamespace(bodyparts=PARTS, _bp_to_idx=None)
    named = [("c1", "c2"), ("c2", "c3"), ("c3", "c4"), ("c4", "c5")]
    assert FrameExporter._skeleton_indices(exporter, named) == CHAIN
    assert FrameExporter._skeleton_indices(exporter, None) == []


def _write(path, skeleton, frames=3):
    rng = np.random.default_rng(0)
    scmap = rng.random((frames, 6, 8, len(PARTS))).astype(np.float32)
    header = DLFSHeader(frames, 6, 8, 20.0, 4.0, 24, 32, None, None, PARTS, skeleton)
    with open(path, "w+b") as fh:
        writer = DLFSWriter(fh, header, None, 6)
        writer.write_data(TrackingData(scmap, None, 4.0))
        writer.close()
    return scmap


@pytest.mark.parametrize("skeleton", [CHAIN, []])
def test_frames_and_skeleton_round_trip(tmp_path, skeleton):
    path = tmp_path / "clip.dlfs"
    scmap = _write(path, skeleton)
    with open(path, "rb") as fh:
        with DLFSReader(fh) as reader:
            header = reader.get_header()
            assert header.bodypart_names == PARTS
            assert header.skeleton == skeleton
            frames = reader.read_frames(3)
    np.testing.assert_allclose(frames.get_source_map(), scmap, rtol=1e-6)
