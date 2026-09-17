from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from diplomat.predictors.sfpe.growable_numpy_array import GrowableNumpyArray
from diplomat.processing import ProgressBar


class Segmentor(ABC):
    @abstractmethod
    def __init__(self, size: int):
        pass

    @abstractmethod
    def segment(
        self,
        scores: np.ndarray,
        fallback_scores: np.ndarray,
        progress_bar: Optional[ProgressBar],
    ) -> np.ndarray:
        pass


class MidpointSegmentor(Segmentor):
    def __init__(self, size: int):
        self._size = size

    def segment(
        self,
        scores: np.ndarray,
        fallback_scores: np.ndarray,
        progress_bar: Optional[ProgressBar],
    ) -> np.ndarray:
        visited = np.zeros(len(scores), bool)
        ordered_scores = np.argsort(scores, kind="stable")[::-1]

        segments = GrowableNumpyArray(3, np.int64)

        # We now iterate through the scores in sorted order, marking off segments...
        for frame_idx in ordered_scores:
            if visited[frame_idx]:
                continue

            search_start = max(0, int(frame_idx - self._size / 2))
            search_end = min(len(ordered_scores), int(frame_idx + self._size / 2))
            section = slice(search_start, search_end)
            rev_section = slice(
                search_end - 1, search_start - 1 if (search_start > 0) else None, -1
            )

            start_idx = search_start + np.argmin(visited[section])
            end_idx = search_end - np.argmin(visited[rev_section])
            visited[section] = True

            if np.isneginf(scores[frame_idx]):
                # Bad segment, we resolve these later, setting the fix frame to -1 tells the segmented FPE to use
                # fallback to a method that is basically sequential...
                if len(segments) == 0:
                    raise ValueError("No fix frame found over the entire video!")
                frame_idx = -1

            # Start of the segment, end of the segment, the fix frame index...
            segments.add([start_idx, end_idx, frame_idx])

            if progress_bar is not None:
                progress_bar.update()

        return segments.finalize()


class EndPointSegmentor(Segmentor):
    def __init__(self, size: int, partial_fix_frames: bool = False):
        """
        :param size: The largest segment, in frames.
        :param partial_fix_frames: Also anchor segments on frames where some
            bodies are not detected, wherever no frame with every body detected
            is available. Without it, a video in which some animal is always
            out of view has no fix frame at all: one frame then anchors the
            whole video, every other segment is seeded from its neighbour in
            turn -- one after another, so on one core, and with errors carried
            the whole length of the video.
        """
        self._size = size
        self._partial_fix_frames = partial_fix_frames

    def _place_fix_frames(
        self,
        scores: np.ndarray,
        eligible: np.ndarray,
        location_ids: np.ndarray,
        progress_bar: Optional[ProgressBar],
    ):
        ordered_scores = np.argsort(scores, kind="stable")[::-1]

        for frame_idx in ordered_scores:
            if not eligible[frame_idx]:
                continue

            if location_ids[frame_idx] != 0:
                continue

            search_start = max(0, int(frame_idx - self._size / 2))
            search_end = min(len(ordered_scores), int(frame_idx + self._size / 2))
            section = slice(search_start, search_end)

            location_ids[section] = 1
            location_ids[frame_idx] = 2

            if progress_bar is not None:
                progress_bar.update()

    def segment(
        self,
        scores: np.ndarray,
        fallback_scores: np.ndarray,
        progress_bar: Optional[ProgressBar],
    ) -> np.ndarray:
        location_ids = np.zeros(len(scores), np.uint8)
        self._place_fix_frames(scores, ~np.isneginf(scores), location_ids, progress_bar)
        full_count = int(np.sum(location_ids == 2))

        if self._partial_fix_frames:
            # Anchor every stretch the full-detection frames left uncovered, by
            # the fallback score, which penalises missing parts rather than
            # ruling the frame out. Stretches already anchored are untouched.
            self._place_fix_frames(
                fallback_scores, np.isfinite(fallback_scores), location_ids, progress_bar
            )
            partial_count = int(np.sum(location_ids == 2)) - full_count
            if partial_count > 0:
                print(
                    f"Fix frames: {full_count} with every body detected, "
                    f"{partial_count} with some bodies out of view."
                )

        segments = GrowableNumpyArray(3, np.int64)

        prior_border = -1
        fix_frames = np.flatnonzero(location_ids == 2)

        if len(fix_frames) <= 0:
            print(
                "No fix frame found over the entire video! Running in fallback mode..."
            )
            fix_frames = np.array([np.argmax(fallback_scores)])

        for next_border in np.append(fix_frames, len(scores)):
            if next_border == 0:
                prior_border = next_border
                continue

            orig_prior = prior_border
            prior_border = max(prior_border, 0)

            while (next_border - prior_border) > self._size:
                segments.add(
                    [
                        prior_border,
                        prior_border + self._size,
                        prior_border if (prior_border == orig_prior) else -1,
                    ]
                )
                prior_border += self._size

            segments.add(
                [
                    prior_border,
                    next_border,
                    prior_border if (prior_border == orig_prior) else -1,
                ]
            )
            prior_border = next_border

        return segments.finalize()
