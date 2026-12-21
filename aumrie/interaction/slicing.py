# Copyright (c) OpenMMLab. All rights reserved.
# Modifications copyright the Darg Labs contributors. Licensed under the Apache License 2.0.
#
# The interaction state machine comes from the 2024 prototype's
# demo/action_detection.py, a modified copy of pyskl's skeleton demo.
"""Slice a pose stream into door interactions (the cheap, always-on trigger).

This is the hand/arm state machine from the 2024 prototype
(``demo/action_detection.py``), pulled out of the video loop so it runs on any
per-frame keypoints and can be tested on synthetic tracks without mmcv.

Per frame the slicer looks at one person's COCO-17 keypoints:

* **enter**: a visible wrist (score > ``wrist_visible``) is inside the interaction
  zone. After more than ``enter_frames`` such frames, an interaction starts.
* **exit**: each arm whose wrist *and* elbow are hidden (score < ``hidden``) adds
  one to an exit counter, as does a frame with nobody in it. When the counter
  exceeds ``exit_frames`` the interaction ends.

The result is a list of ``Segment(start, end)`` frame ranges (end exclusive).
Whether a segment is a *take* or a *put*, and of what, is decided later by the
pose recogniser and/or the VLM clip reader. Nothing here has been evaluated:
the thresholds are the 2024 values tuned by eye on one camera.

``legacy=True`` reproduces the 2024 behaviour exactly, including two quirks that
the default mode fixes: the entry counter was never reset (so after the first
interaction any single in-zone frame started the next one), and the end check
only ran on frames where a person was detected.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

# COCO-17 keypoint indices
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10


class Zone(Protocol):
    def contains(self, wrists: np.ndarray, visible: np.ndarray) -> bool:
        """``wrists``: (2, 2) normalised (x, y) in [0, 1]; ``visible``: (2,) bools."""


@dataclass(frozen=True)
class LegacyZone:
    """The 2024 rule, tuned for one rotated door camera.

    In-zone if *either* wrist has y > ``low_y`` or x < ``left_x`` or y < ``high_y``.
    Like the original, it checks both wrists' coordinates once any wrist is visible.
    """

    low_y: float = 0.4
    left_x: float = 0.5
    high_y: float = 0.1

    def contains(self, wrists: np.ndarray, visible: np.ndarray) -> bool:
        if not visible.any():
            return False
        xs, ys = wrists[:, 0], wrists[:, 1]
        return bool(((ys > self.low_y) | (xs < self.left_x) | (ys < self.high_y)).any())


@dataclass(frozen=True)
class RectZone:
    """A visible wrist inside a normalised rectangle (e.g. the door opening)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, wrists: np.ndarray, visible: np.ndarray) -> bool:
        inside = (
            (wrists[:, 0] >= self.x0)
            & (wrists[:, 0] <= self.x1)
            & (wrists[:, 1] >= self.y0)
            & (wrists[:, 1] <= self.y1)
        )
        return bool((inside & visible).any())


@dataclass
class SliceConfig:
    wrist_visible: float = 0.5
    hidden: float = 0.3
    enter_frames: int = 5
    exit_frames: int = 20
    tail_frames: int = 10
    zone: Zone = field(default_factory=LegacyZone)
    legacy: bool = False


@dataclass(frozen=True)
class Segment:
    start: int
    end: int  # exclusive
    closed_by: str = "exit"  # "exit" or "end_of_video"

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)


PoseFrame = Sequence[np.ndarray]  # persons in one frame, each (17, 3) [x, y, score]


def _pick_person(persons: PoseFrame) -> np.ndarray | None:
    """The 2024 code used the first detection in each frame."""
    if len(persons) == 0:
        return None
    kp = np.asarray(persons[0], dtype=float)
    if kp.ndim != 2 or kp.shape[0] <= R_WRIST or kp.shape[1] < 3:
        return None
    return kp


def slice_interactions(
    poses: Sequence[PoseFrame],
    width: int,
    height: int,
    config: SliceConfig | None = None,
) -> list[Segment]:
    """Turn per-frame keypoints into interaction segments.

    Args:
        poses: per frame, a list of persons, each a ``(17, 3)`` array in pixels.
        width, height: frame size used to normalise coordinates.
    """
    cfg = config or SliceConfig()
    segments: list[Segment] = []
    active = False
    start = 0
    in_count = 0
    exit_count = 0
    n = len(poses)

    for idx, persons in enumerate(poses):
        kp = _pick_person(persons)
        if kp is None:
            exit_count += 1
            if cfg.legacy:
                continue  # 2024: the end check lived inside the per-person branch
        else:
            wrists = kp[[L_WRIST, R_WRIST], :2] / np.array([width, height], dtype=float)
            w_score = kp[[L_WRIST, R_WRIST], 2]
            e_score = kp[[L_ELBOW, R_ELBOW], 2]
            visible = w_score > cfg.wrist_visible
            if visible.any() and cfg.zone.contains(wrists, visible):
                in_count += 1
                if not active and in_count > cfg.enter_frames:
                    active, start, exit_count = True, idx, 0
            for arm in (0, 1):
                if w_score[arm] < cfg.hidden and e_score[arm] < cfg.hidden:
                    exit_count += 1

        if active and exit_count > cfg.exit_frames:
            segments.append(Segment(start, idx, "exit"))
            active = False
            exit_count = 0
            if not cfg.legacy:
                in_count = 0

    if active:
        segments.append(Segment(start, min(start + cfg.tail_frames, n), "end_of_video"))
    return [s for s in segments if s.length > 0]


def frame_states(
    poses: Sequence[PoseFrame], width: int, height: int, config: SliceConfig | None = None
) -> list[dict]:
    """Per-frame debug view (in-zone, visible wrists) for plotting and tests."""
    cfg = config or SliceConfig()
    out = []
    for persons in poses:
        kp = _pick_person(persons)
        if kp is None:
            out.append({"person": False, "in_zone": False, "hidden_arms": 2})
            continue
        wrists = kp[[L_WRIST, R_WRIST], :2] / np.array([width, height], dtype=float)
        w_score = kp[[L_WRIST, R_WRIST], 2]
        e_score = kp[[L_ELBOW, R_ELBOW], 2]
        visible = w_score > cfg.wrist_visible
        out.append(
            {
                "person": True,
                "in_zone": bool(visible.any() and cfg.zone.contains(wrists, visible)),
                "hidden_arms": int(
                    sum(w_score[a] < cfg.hidden and e_score[a] < cfg.hidden for a in (0, 1))
                ),
            }
        )
    return out
