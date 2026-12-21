# Copyright (c) OpenMMLab. All rights reserved.
# Modifications copyright the Darg Labs contributors. Licensed under the Apache License 2.0.
#
# Skeleton tracking ported from pyskl's demo (``dist_ske`` / ``pose_tracking``),
# as carried in the 2024 prototype. Behaviour is unchanged apart from typing and
# an explicit ``max_gap`` name for the original ``thre`` argument.
"""Associate per-frame skeletons into tracks (Hungarian matching on joint distance)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def dist_ske(ske1: np.ndarray, ske2: np.ndarray) -> float:
    """Distance between two (J, 3) skeletons: position (x2) vs score difference, per joint."""
    dist = np.linalg.norm(ske1[:, :2] - ske2[:, :2], axis=1) * 2
    diff = np.abs(ske1[:, 2] - ske2[:, 2])
    return float(np.sum(np.maximum(dist, diff)))


def pose_tracking(
    pose_results: Sequence[Sequence[np.ndarray]],
    max_tracks: int = 2,
    max_gap: int = 30,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Track skeletons across frames.

    Args:
        pose_results: per frame, a list of ``(J, 3)`` arrays ``[x, y, score]``.
        max_tracks: keep the ``max_tracks`` longest tracks.
        max_gap: a track can be continued if its last frame is within this many frames.

    Returns:
        ``(keypoint, keypoint_score)`` with shapes ``(M, T, J, 2)`` and ``(M, T, J)``,
        or ``(None, None)`` if no skeleton was seen.
    """
    tracks: list[dict] = []
    num_tracks = 0
    num_joints = None
    for idx, poses in enumerate(pose_results):
        if len(poses) == 0:
            continue
        if num_joints is None:
            num_joints = np.asarray(poses[0]).shape[0]
        proposals = [t for t in tracks if t["data"][-1][0] > idx - max_gap]
        n, m = len(proposals), len(poses)
        scores = np.zeros((n, m))
        for i in range(n):
            for j in range(m):
                scores[i][j] = dist_ske(proposals[i]["data"][-1][1], np.asarray(poses[j]))
        row, col = linear_sum_assignment(scores)
        for r, c in zip(row, col):
            proposals[r]["data"].append((idx, np.asarray(poses[c])))
        if m > n:
            for j in range(m):
                if j not in col:
                    num_tracks += 1
                    tracks.append({"track_id": num_tracks, "data": [(idx, np.asarray(poses[j]))]})
    if num_joints is None:
        return None, None
    tracks.sort(key=lambda x: -len(x["data"]))
    result = np.zeros((max_tracks, len(pose_results), num_joints, 3), dtype=np.float16)
    for i, track in enumerate(tracks[:max_tracks]):
        for idx, pose in track["data"]:
            result[i, idx] = pose
    return result[..., :2], result[..., 2]
