from typing import Optional, Tuple
import numpy as np
from typing_extensions import Protocol
from diplomat.predictors.fpe import fpe_math
from diplomat.predictors.fpe.sparse_storage import (
    ForwardBackwardData,
)
from diplomat.wx_gui import labeler_lib
from diplomat.wx_gui.score_lib import ScoreEngine
from diplomat.processing import *
import warnings


class ScoreAbleFramePassEngine(Protocol):
    @property
    def frame_data(self) -> ForwardBackwardData:
        raise NotImplementedError

    @property
    def video_metadata(self) -> Config:
        raise NotImplementedError

    @property
    def width(self) -> int:
        raise NotImplementedError

    @property
    def height(self) -> int:
        raise NotImplementedError


def normalized_shanon_entropy(dists: np.ndarray):
    # Entropy in bits / Entropy in bits of uniform distribution of size n...
    dists = dists / np.sum(dists, -1)
    dists[dists == 0] = 1
    return (-np.sum(dists * np.log2(dists), -1)) / np.log2(dists.shape[-1])


class EntropyOfTransitions(ScoreEngine):
    def __init__(self, frame_engine: ScoreAbleFramePassEngine):
        super().__init__()
        self._frame_engine = frame_engine

        self._gaussian_table = None
        self._std = self._get_std(self._frame_engine.frame_data.metadata)
        self._init_gaussian_table(
            int(frame_engine.width) + 1, int(frame_engine.height) + 1
        )

        self._settings = labeler_lib.SettingCollection(
            threshold=labeler_lib.FloatSpin(0, 1, 0.8, 0.05, 4)
        )

    def _get_std(self, metadata):
        if "optimal_std" in metadata:
            return metadata.optimal_std[2]
        else:
            return 1

    def _init_gaussian_table(self, width, height):
        if self._gaussian_table is None:
            self._gaussian_table = fpe_math.gaussian_table(
                height, width, self._std, 1, 0
            )

    def _score_matrix(
        self, poses: Pose, prog_bar: ProgressBar, sub_section: Optional[slice] = None
    ) -> Tuple[np.ndarray, range]:
        """Per-body scores, shape (frames + 2, num_outputs).

        The entropy is computed per body all along; the published score just
        took a maximum over the body axis and threw the rest away. Keeping the
        axis lets the UI show which animal is responsible for a bad frame,
        which is the difference between "something is wrong here" and "Body 3
        is being confused with Body 5 here".
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            frames = self._frame_engine.frame_data

            if sub_section is None:
                sub_section = slice(None)

            s, e, j = sub_section.indices(frames.num_frames)
            sub_section = range(s + 1, e, j)

            num_in_group = frames.metadata.num_outputs
            num_groups = poses.get_bodypart_count() // num_in_group
            mat = np.zeros((len(sub_section) + 2, num_in_group), dtype=np.float32)

            for f_i in sub_section:
                for b_g_i in range(num_groups):
                    part = slice(b_g_i * num_in_group, (b_g_i + 1) * num_in_group)
                    cxs = poses.get_x_at(f_i, part)
                    cys = poses.get_y_at(f_i, part)
                    cprobs = poses.get_prob_at(f_i, part)
                    pxs = poses.get_x_at(f_i, part)
                    pys = poses.get_y_at(f_i, part)
                    pprobs = poses.get_prob_at(f_i, part)

                    bad_idxs = (
                        np.isnan(cxs) | np.isnan(cys) | np.isnan(pxs) | np.isnan(pys)
                    )
                    if np.any(bad_idxs):
                        pprobs[bad_idxs] = np.nan
                        cprobs[bad_idxs] = np.nan
                        for arr in [cxs, cys, pxs, pys]:
                            arr[bad_idxs] = 0

                    matrix = (
                        np.expand_dims(cprobs, 1)
                        * fpe_math.table_transition_interpolate(
                            (pxs, pys), 1, (cxs, cys), 1, self._gaussian_table, 1
                        )
                        * np.expand_dims(pprobs, 0)
                    )

                    row = f_i - sub_section.start + 1
                    # fmax, not maximum: NaN entries must not poison the running
                    # best. This reproduces the old `max(scores[i], nanmax(k))`
                    # exactly, including its 0.0 floor when every body is NaN.
                    mat[row] = np.fmax(mat[row], normalized_shanon_entropy(matrix))

                prog_bar.update()

            return mat, sub_section

    @staticmethod
    def _smooth(scores: np.ndarray) -> np.ndarray:
        """Pad the ends, then average adjacent frames. Operates on axis 0."""
        scores = np.array(scores, copy=True)
        scores[0] = scores[1]
        scores[-1] = scores[-2]
        return (scores[:-1] + scores[1:]) / 2

    def compute_scores(
        self, poses: Pose, prog_bar: ProgressBar, sub_section: Optional[slice] = None
    ) -> np.ndarray:
        mat, _ = self._score_matrix(poses, prog_bar, sub_section)
        # Max over bodies BEFORE smoothing, matching the original order. Max and
        # mean do not commute, so smoothing first would change the numbers.
        return self._smooth(np.max(mat, axis=1))

    def compute_scores_per_body(
        self, poses: Pose, prog_bar: ProgressBar, sub_section: Optional[slice] = None
    ) -> np.ndarray:
        mat, _ = self._score_matrix(poses, prog_bar, sub_section)
        return self._smooth(mat)

    def compute_bad_indexes(self, scores: np.ndarray) -> np.ndarray:
        threshold = self._settings.get_values().threshold
        return np.flatnonzero(scores > threshold)

    def get_settings(self) -> labeler_lib.SettingCollection:
        return self._settings

    def get_name(self) -> str:
        return "Maximum Entropy of Transitions"


class MaximumJumpInStandardDeviations(ScoreEngine):
    def __init__(self, frame_engine: ScoreAbleFramePassEngine):
        self._frame_engine = frame_engine
        self._std = self._get_std(self._frame_engine.frame_data.metadata)
        self._pcutoff = self._frame_engine.video_metadata["pcutoff"]

        self._settings = labeler_lib.SettingCollection(
            threshold=labeler_lib.FloatSpin(0.25, 1000, 4, 0.25, 4)
        )

    def _get_std(self, metadata):
        if "optimal_std" in metadata:
            return metadata.optimal_std[2]
        else:
            return 1

    def _score_matrix(
        self, poses: Pose, prog_bar: ProgressBar, sub_section: Optional[slice] = None
    ) -> np.ndarray:
        """Per-body jump distances, shape (frames + 1, num_outputs).

        DIPLOMAT lays parts out part-major with the body index varying fastest,
        so reshaping to (parts, bodies) and taking the maximum down the part
        axis gives the worst jump for each animal.
        """
        if sub_section is None:
            sub_section = slice(None)

        s, e, j = sub_section.indices(poses.get_frame_count())
        sub_section = range(s + 1, e, j)

        num_outputs = self._frame_engine.frame_data.metadata.num_outputs
        mat = np.zeros((len(sub_section) + 1, num_outputs), dtype=np.float32)

        for f_i in sub_section:
            prior_x = poses.get_x_at(f_i - 1, slice(None))
            prior_y = poses.get_y_at(f_i - 1, slice(None))
            prior_p = poses.get_prob_at(f_i - 1, slice(None))
            c_x = poses.get_x_at(f_i, slice(None))
            c_y = poses.get_y_at(f_i, slice(None))
            c_p = poses.get_prob_at(f_i, slice(None))

            dists = np.sqrt((c_x - prior_x) ** 2 + (c_y - prior_y) ** 2)
            dists /= self._std
            dists[(prior_p < self._pcutoff) | (c_p < self._pcutoff)] = 0

            mat[f_i - sub_section.start + 1] = np.max(
                dists.reshape(-1, num_outputs), axis=0
            )

            prog_bar.update()

        return mat

    def compute_scores(
        self, poses: Pose, prog_bar: ProgressBar, sub_section: Optional[slice] = None
    ) -> np.ndarray:
        # Max over bodies of the per-body maxima is the max over every part,
        # which is what this engine published before the split.
        return np.max(self._score_matrix(poses, prog_bar, sub_section), axis=1)

    def compute_scores_per_body(
        self, poses: Pose, prog_bar: ProgressBar, sub_section: Optional[slice] = None
    ) -> np.ndarray:
        return self._score_matrix(poses, prog_bar, sub_section)

    def compute_bad_indexes(self, scores: np.ndarray) -> np.ndarray:
        threshold = self._settings.get_values().threshold
        return np.flatnonzero(scores > threshold)

    def get_settings(self) -> labeler_lib.SettingCollection:
        return self._settings

    def get_name(self) -> str:
        return "Maximum Jump in Standard Deviations"
