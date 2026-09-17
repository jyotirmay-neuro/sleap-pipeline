"""Clustering tasks must not carry the cost table, and must cluster the same.

ClusterFrames runs one pool task per frame, and each task carried the squared
distance table: a float64 array the size of the video, ~25 MB at 2198x1434,
pickled through a queue for every frame. Tasks now carry its shape and each
worker builds the table once; the clusters must be exactly what the table
itself gave.
"""
import pickle

import numpy as np

from diplomat.predictors.fpe import fpe_math
from diplomat.predictors.fpe.frame_passes.cluster_frames import ClusterFrames
from diplomat.predictors.fpe.sparse_storage import (
    ForwardBackwardData,
    ForwardBackwardFrame,
    SparseTrackingData,
)
from diplomat.utils.clustering import ClusteringMethod

HEIGHT, WIDTH, OUTPUTS, PARTS = 240, 320, 3, 2


def _frames(seed):
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(PARTS):
        centres = rng.uniform([20, 20], [WIDTH / 2 - 20, HEIGHT / 2 - 20], (OUTPUTS, 2))
        pts = np.concatenate([c + rng.normal(0, 2.5, (40, 2)) for c in centres])
        probs = rng.uniform(0.05, 1.0, len(pts)).astype(np.float32)
        for _ in range(OUTPUTS):
            frame = ForwardBackwardFrame()
            frame.orig_data = SparseTrackingData(2.0).pack(
                pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32), probs)
            frame.src_data = frame.orig_data
            frames.append(frame)
    return frames


def _pass():
    data = ForwardBackwardData(4, OUTPUTS * PARTS)
    data.metadata.num_outputs = OUTPUTS
    for f in range(4):
        data.frames[f] = _frames(f)
    cluster = ClusterFrames(WIDTH, HEIGHT, 4, {})
    cluster._frame_data = data
    return cluster, data


def test_tasks_carry_the_table_shape_not_the_table():
    cluster, _ = _pass()
    task = cluster._get_frame(0)
    assert task[2] == (HEIGHT, WIDTH)
    assert len(pickle.dumps(task[2])) < 100


def test_clusters_match_the_table_itself():
    cluster, data = _pass()
    table = fpe_math.get_func_table(HEIGHT, WIDTH, lambda x, y: (x * x + y * y), False)
    for f in range(4):
        by_shape = ClusterFrames._cluster_frames(*cluster._get_frame(f))
        _, outputs, _, dscale, config, mode, cluster_with = cluster._get_frame(f)
        by_table = ClusterFrames._cluster_frames(
            [frame.copy() for frame in data.frames[f]], outputs, table, dscale, config, mode,
            cluster_with)
        for a, b in zip(by_shape, by_table):
            for x, y in zip(a.src_data.unpack(), b.src_data.unpack()):
                np.testing.assert_array_equal(x, y)


def test_the_cached_table_is_the_table():
    cluster, _ = _pass()
    table = fpe_math.get_func_table(HEIGHT, WIDTH, lambda x, y: (x * x + y * y), False)
    np.testing.assert_array_equal(cluster._cost_table, table)
    assert ClusteringMethod[cluster.config.clustering_mode] is not None
