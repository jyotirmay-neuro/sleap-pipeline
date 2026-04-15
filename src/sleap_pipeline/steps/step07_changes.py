"""Non-destructive change buffer for track corrections with undo/redo.

All edits are stored as Change objects and applied on-the-fly to the
tracks array. The original data is never modified directly — corrections
are layered on top, enabling full undo/redo.

Follows SLEAP conventions: corrections convert PredictedInstance -> Instance
with from_predicted back-link when saved.
"""

import enum
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


class ChangeType(enum.Enum):
    """Types of track correction operations."""
    SWAP = "swap"              # Swap two track identities
    DELETE = "delete"          # Set track to NaN over range
    MOVE_NODE = "move_node"   # Reposition a single node
    ASSIGN_TRACK = "assign"   # Reassign instance to different track
    INTERPOLATE = "interp"    # Fill a gap by interpolation
    MARK_EMPTY = "empty"      # Mark frame as intentionally empty


class Severity(enum.Enum):
    """Error severity for breakpoint prioritisation."""
    CRITICAL = 3   # ID swaps — corrupt all per-animal metrics
    HIGH = 2       # Spatial jumps — spike velocity, corrupt trajectory
    MEDIUM = 1     # Gaps — affect zone occupancy, artificial immobility
    LOW = 0        # Extra/missing tracks — less impactful


@dataclass
class Change:
    """A single correction operation.

    Stores enough information to apply and reverse the change.
    """
    change_type: ChangeType
    frame_start: int
    frame_end: int         # inclusive
    track_a: int           # primary track
    track_b: int = -1      # secondary track (for swaps)
    node_idx: int = -1     # node index (for move_node)
    old_value: Optional[np.ndarray] = None  # snapshot before change
    new_value: Optional[np.ndarray] = None  # for move_node: new (x, y)
    description: str = ""

    @property
    def frame_range(self) -> range:
        return range(self.frame_start, self.frame_end + 1)


class ChangeBuffer:
    """Non-destructive edit buffer with undo/redo for track corrections.

    Works on a copy of the tracks array. The original is preserved for
    comparison and backup.

    Parameters
    ----------
    tracks : ndarray, shape (n_frames, n_tracks, n_nodes, 2)
        The original (unmodified) tracks data.
    """

    def __init__(self, tracks: np.ndarray) -> None:
        self._original = tracks.copy()
        self._working = tracks.copy()
        self._undo_stack: List[Change] = []
        self._redo_stack: List[Change] = []

    @property
    def working(self) -> np.ndarray:
        """Current working tracks with all applied changes."""
        return self._working

    @property
    def original(self) -> np.ndarray:
        """The original unmodified tracks."""
        return self._original

    @property
    def n_changes(self) -> int:
        return len(self._undo_stack)

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    @property
    def has_changes(self) -> bool:
        return not np.array_equal(
            np.nan_to_num(self._working),
            np.nan_to_num(self._original))

    @property
    def changes(self) -> List[Change]:
        return list(self._undo_stack)

    # ── Edit operations ─────────────────────────────────────────────────────

    def swap_tracks(self, track_a: int, track_b: int,
                    from_frame: int, to_frame: int) -> Change:
        """Swap two track identities over a frame range."""
        rng = slice(from_frame, to_frame + 1)
        # Snapshot for undo
        old_a = self._working[rng, track_a].copy()
        old_b = self._working[rng, track_b].copy()
        old_combined = np.stack([old_a, old_b])

        # Apply swap
        self._working[rng, track_a] = old_b
        self._working[rng, track_b] = old_a

        change = Change(
            change_type=ChangeType.SWAP,
            frame_start=from_frame, frame_end=to_frame,
            track_a=track_a, track_b=track_b,
            old_value=old_combined,
            description=(
                f"Swap track {track_a} <-> {track_b} "
                f"(frames {from_frame}-{to_frame})"),
        )
        self._push(change)
        logging.info(f"Change: {change.description}")
        return change

    def delete_range(self, track_id: int,
                     from_frame: int, to_frame: int) -> Change:
        """Set a track to NaN over a frame range."""
        rng = slice(from_frame, to_frame + 1)
        old = self._working[rng, track_id].copy()

        self._working[from_frame:to_frame + 1, track_id] = np.nan

        change = Change(
            change_type=ChangeType.DELETE,
            frame_start=from_frame, frame_end=to_frame,
            track_a=track_id, old_value=old,
            description=(
                f"Delete track {track_id} "
                f"(frames {from_frame}-{to_frame})"),
        )
        self._push(change)
        logging.info(f"Change: {change.description}")
        return change

    def move_node(self, frame: int, track_id: int, node_idx: int,
                  new_x: float, new_y: float) -> Change:
        """Move a single node to a new position."""
        old = self._working[frame, track_id, node_idx].copy()
        self._working[frame, track_id, node_idx] = [new_x, new_y]

        change = Change(
            change_type=ChangeType.MOVE_NODE,
            frame_start=frame, frame_end=frame,
            track_a=track_id, node_idx=node_idx,
            old_value=old, new_value=np.array([new_x, new_y]),
            description=(
                f"Move track {track_id} node {node_idx} "
                f"at frame {frame} -> ({new_x:.1f}, {new_y:.1f})"),
        )
        self._push(change)
        return change

    def assign_track(self, frame: int, from_track: int, to_track: int,
                     propagate: bool = False) -> Change:
        """Move an instance from one track to another.

        Parameters
        ----------
        propagate : bool
            If True, apply from this frame to end of video.
        """
        end = self._working.shape[0] - 1 if propagate else frame
        rng = slice(frame, end + 1)

        old_from = self._working[rng, from_track].copy()
        old_to = self._working[rng, to_track].copy()
        old_combined = np.stack([old_from, old_to])

        # Move instance data from_track -> to_track, clear from_track
        self._working[rng, to_track] = self._working[rng, from_track]
        self._working[rng, from_track] = np.nan

        scope = f"frames {frame}-{end}" if propagate else f"frame {frame}"
        change = Change(
            change_type=ChangeType.ASSIGN_TRACK,
            frame_start=frame, frame_end=end,
            track_a=from_track, track_b=to_track,
            old_value=old_combined,
            description=f"Assign track {from_track} -> {to_track} ({scope})",
        )
        self._push(change)
        logging.info(f"Change: {change.description}")
        return change

    def interpolate_gap(self, track_id: int,
                        from_frame: int, to_frame: int) -> Change:
        """Linearly interpolate a gap in a single track."""
        old = self._working[from_frame:to_frame + 1, track_id].copy()

        n_nodes = self._working.shape[2]
        # Find valid endpoints
        before = from_frame - 1 if from_frame > 0 else None
        after = to_frame + 1 if to_frame < self._working.shape[0] - 1 else None

        if before is not None and after is not None:
            start_pos = self._working[before, track_id]
            end_pos = self._working[after, track_id]
            n_gap = to_frame - from_frame + 1
            for i in range(n_gap):
                t = (i + 1) / (n_gap + 1)
                self._working[from_frame + i, track_id] = (
                    start_pos * (1 - t) + end_pos * t)

        change = Change(
            change_type=ChangeType.INTERPOLATE,
            frame_start=from_frame, frame_end=to_frame,
            track_a=track_id, old_value=old,
            description=(
                f"Interpolate track {track_id} "
                f"(frames {from_frame}-{to_frame})"),
        )
        self._push(change)
        logging.info(f"Change: {change.description}")
        return change

    # ── Undo / Redo ──────���──────────────────────────────────────────────────

    def undo(self) -> Optional[Change]:
        """Undo the most recent change. Returns the undone Change or None."""
        if not self._undo_stack:
            return None

        change = self._undo_stack.pop()
        self._reverse(change)
        self._redo_stack.append(change)
        logging.info(f"Undo: {change.description}")
        return change

    def redo(self) -> Optional[Change]:
        """Redo the most recently undone change. Returns the Change or None."""
        if not self._redo_stack:
            return None

        change = self._redo_stack.pop()
        self._reapply(change)
        self._undo_stack.append(change)
        logging.info(f"Redo: {change.description}")
        return change

    # ── Internal ────────────────────────────────────────────────────────────

    def _push(self, change: Change) -> None:
        """Push a change onto the undo stack and clear redo stack."""
        self._undo_stack.append(change)
        self._redo_stack.clear()

    def _reverse(self, change: Change) -> None:
        """Reverse a change using its stored old_value."""
        rng = slice(change.frame_start, change.frame_end + 1)

        if change.change_type == ChangeType.SWAP:
            # Re-swap (swap is its own inverse)
            tmp = self._working[rng, change.track_a].copy()
            self._working[rng, change.track_a] = self._working[rng, change.track_b]
            self._working[rng, change.track_b] = tmp

        elif change.change_type == ChangeType.DELETE:
            self._working[rng, change.track_a] = change.old_value

        elif change.change_type == ChangeType.MOVE_NODE:
            self._working[change.frame_start, change.track_a,
                          change.node_idx] = change.old_value

        elif change.change_type == ChangeType.ASSIGN_TRACK:
            # Restore both tracks from snapshot
            self._working[rng, change.track_a] = change.old_value[0]
            self._working[rng, change.track_b] = change.old_value[1]

        elif change.change_type == ChangeType.INTERPOLATE:
            self._working[rng, change.track_a] = change.old_value

    def _reapply(self, change: Change) -> None:
        """Re-apply a previously undone change."""
        rng = slice(change.frame_start, change.frame_end + 1)

        if change.change_type == ChangeType.SWAP:
            tmp = self._working[rng, change.track_a].copy()
            self._working[rng, change.track_a] = self._working[rng, change.track_b]
            self._working[rng, change.track_b] = tmp

        elif change.change_type == ChangeType.DELETE:
            self._working[rng, change.track_a] = np.nan

        elif change.change_type == ChangeType.MOVE_NODE:
            self._working[change.frame_start, change.track_a,
                          change.node_idx] = change.new_value

        elif change.change_type == ChangeType.ASSIGN_TRACK:
            self._working[rng, change.track_b] = self._working[rng, change.track_a]
            self._working[rng, change.track_a] = np.nan

        elif change.change_type == ChangeType.INTERPOLATE:
            # Re-run interpolation
            before = change.frame_start - 1 if change.frame_start > 0 else None
            after = change.frame_end + 1 if change.frame_end < self._working.shape[0] - 1 else None
            if before is not None and after is not None:
                start_pos = self._working[before, change.track_a]
                end_pos = self._working[after, change.track_a]
                n_gap = change.frame_end - change.frame_start + 1
                for i in range(n_gap):
                    t = (i + 1) / (n_gap + 1)
                    self._working[change.frame_start + i, change.track_a] = (
                        start_pos * (1 - t) + end_pos * t)
