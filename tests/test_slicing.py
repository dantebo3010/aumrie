"""Interaction slicing on synthetic pose tracks (no video, no mmcv)."""

import json
import sys

import numpy as np
from conftest import H, W, empty, idle, person, reach

from aumrie.interaction import (
    LegacyZone,
    RectZone,
    Segment,
    SliceConfig,
    frame_states,
    pose_tracking,
    slice_interactions,
)
from aumrie.interaction.clips import load_poses, poses_to_json
from aumrie.interaction.frames import rescale_size, sample_keyframe_indices

# 10 idle, 30 reach, 15 idle, 30 reach, 15 idle = 100 frames
TWO_REACHES = idle(10) + reach(30) + idle(15) + reach(30) + idle(15)


def test_two_interactions_default_mode():
    segs = slice_interactions(TWO_REACHES, W, H)
    # start once >5 in-zone frames (frame 15); end once >20 hidden-arm counts
    # (2 per idle frame -> 11th idle frame, index 50)
    assert segs == [Segment(15, 50, "exit"), Segment(60, 95, "exit")]


def test_legacy_mode_keeps_2024_entry_counter_quirk():
    segs = slice_interactions(TWO_REACHES, W, H, SliceConfig(legacy=True))
    # the entry counter was never reset, so the 2nd interaction starts on its first frame
    assert segs == [Segment(15, 50, "exit"), Segment(55, 95, "exit")]


def test_person_leaving_frame_closes_interaction():
    poses = idle(10) + reach(30) + empty(30)
    assert slice_interactions(poses, W, H) == [Segment(15, 60, "exit")]
    # 2024 only checked for the end on frames with a person: falls back to the tail rule
    legacy = slice_interactions(poses, W, H, SliceConfig(legacy=True))
    assert legacy == [Segment(15, 25, "end_of_video")]


def test_open_interaction_at_end_of_video_uses_tail():
    segs = slice_interactions(idle(5) + reach(20), W, H)
    assert segs == [Segment(10, 20, "end_of_video")]


def test_short_reach_does_not_trigger():
    assert slice_interactions(idle(10) + reach(5) + idle(30), W, H) == []


def test_invisible_wrists_never_enter():
    poses = [[person(wrist_xy=(0.3, 0.6))] for _ in range(30)]
    for p in poses:
        p[0][[9, 10], 2] = 0.2  # below wrist_visible
    assert slice_interactions(poses, W, H) == []


def test_rect_zone():
    door = RectZone(0.0, 0.5, 0.5, 1.0)  # bottom-left quarter
    inside = idle(5) + reach(20, xy=(0.25, 0.75)) + idle(15)
    outside = idle(5) + reach(20, xy=(0.9, 0.2)) + idle(15)
    assert len(slice_interactions(inside, W, H, SliceConfig(zone=door))) == 1
    assert slice_interactions(outside, W, H, SliceConfig(zone=door)) == []
    # the legacy rule counts anything with y < 0.1 or y > 0.4 or x < 0.5 as in-zone
    assert (
        LegacyZone().contains(np.array([[0.9, 0.2], [0.9, 0.2]]), np.array([True, True])) is False
    )


def test_frame_states_debug_view():
    states = frame_states(idle(1) + reach(1) + empty(1), W, H)
    assert states == [
        {"person": True, "in_zone": False, "hidden_arms": 2},
        {"person": True, "in_zone": True, "hidden_arms": 0},
        {"person": False, "in_zone": False, "hidden_arms": 2},
    ]


def test_malformed_keypoints_count_as_no_person():
    poses = idle(10) + reach(30) + [[np.zeros((5, 3))] for _ in range(30)]
    assert slice_interactions(poses, W, H) == [Segment(15, 60, "exit")]


def test_pose_tracking_follows_people_across_order_swaps():
    a = person(wrist_xy=(0.2, 0.5))
    b = person(wrist_xy=(0.8, 0.5))
    b[:, 0] -= 200  # move person b's body too
    frames = [[a, b], [b, a], [a, b], [], [b]]
    kp, score = pose_tracking(frames, max_tracks=2)
    assert kp.shape == (2, 5, 17, 2) and score.shape == (2, 5, 17)
    wrist_x = kp[:, :, 9, 0]
    track_a = int(np.argmin(np.abs(wrist_x[:, 0] - a[9, 0])))
    assert np.allclose(wrist_x[track_a, :3], a[9, 0], atol=1)
    assert np.allclose(wrist_x[1 - track_a, [0, 1, 2, 4]], b[9, 0], atol=1)
    assert pose_tracking([[], []]) == (None, None)


def test_poses_json_roundtrip(tmp_path):
    p = tmp_path / "poses.json"
    p.write_text(json.dumps(poses_to_json(TWO_REACHES)))
    loaded = load_poses(p)
    assert slice_interactions(loaded, W, H) == slice_interactions(TWO_REACHES, W, H)


def test_frame_helpers():
    assert rescale_size((1920, 1080), 480) == (853, 480)
    assert rescale_size((720, 1280), 480) == (480, 853)
    assert sample_keyframe_indices(100, 4) == [0, 33, 66, 99]
    assert sample_keyframe_indices(3, 4) == [0, 1, 2]
    assert sample_keyframe_indices(0, 4) == []


def test_core_import_does_not_pull_heavy_deps():
    import aumrie.interaction  # noqa: F401

    for heavy in ("mmcv", "torch", "cv2", "pyskl", "mmdet", "mmpose"):
        assert heavy not in sys.modules
