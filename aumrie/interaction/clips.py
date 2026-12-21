"""The shared clip format both interaction paths read.

A clip is a directory::

    <clip_id>/
      clip.json        ClipRecord (source, frame range, fps, size, keyframe indices)
      pose.json        per-frame keypoints for the clip (optional; pose path)
      keyframes/000.jpg ... sampled RGB frames (VLM path)
      clip.mp4         the clip video (optional; needs the [video] extra)

The pose path reads ``pose.json``; the VLM path reads ``keyframes/``. Because both
read the same directory, their judgements are directly comparable on the same
clip, which is what the planned sealed evaluation needs.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .frames import sample_keyframe_indices
from .slicing import PoseFrame, Segment


class ClipRecord(BaseModel):
    clip_id: str
    source_video: str | None = None
    start_frame: int
    end_frame: int  # exclusive
    fps: float = 24.0
    width: int
    height: int
    keyframes: list[int] = Field(default_factory=list, description="indices within the clip")
    closed_by: str = "exit"
    has_pose: bool = False
    has_video: bool = False

    @property
    def n_frames(self) -> int:
        return self.end_frame - self.start_frame


def poses_to_json(poses: Sequence[PoseFrame]) -> list:
    return [[np.asarray(p, dtype=float).round(2).tolist() for p in persons] for persons in poses]


def poses_from_json(data: list) -> list[list[np.ndarray]]:
    return [[np.asarray(p, dtype=float) for p in persons] for persons in data]


def load_poses(path: str | Path) -> list[list[np.ndarray]]:
    """Load per-frame keypoints from ``.json`` (list of frames of persons) or ``.npz``.

    The ``.npz`` form holds ``keypoints`` (T, P, 17, 3) and optional ``counts`` (T,).
    """
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        kp = z["keypoints"]
        counts = z["counts"] if "counts" in z else np.full(kp.shape[0], kp.shape[1])
        return [[kp[t, p] for p in range(int(counts[t]))] for t in range(kp.shape[0])]
    return poses_from_json(json.loads(path.read_text()))


def write_clip(
    out_dir: str | Path,
    clip_id: str,
    segment: Segment,
    frames: Sequence[np.ndarray] | None,
    poses: Sequence[PoseFrame] | None,
    width: int,
    height: int,
    fps: float = 24.0,
    source_video: str | None = None,
    n_keyframes: int = 4,
    write_mp4: bool = True,
) -> ClipRecord:
    """Write one clip directory from full-video frames/poses and a segment."""
    from PIL import Image

    d = Path(out_dir) / clip_id
    (d / "keyframes").mkdir(parents=True, exist_ok=True)
    rec = ClipRecord(
        clip_id=clip_id,
        source_video=source_video,
        start_frame=segment.start,
        end_frame=segment.end,
        fps=fps,
        width=width,
        height=height,
        closed_by=segment.closed_by,
    )
    if poses is not None:
        (d / "pose.json").write_text(json.dumps(poses_to_json(poses[segment.start : segment.end])))
        rec.has_pose = True
    if frames is not None:
        clip_frames = list(frames[segment.start : segment.end])
        rec.keyframes = sample_keyframe_indices(len(clip_frames), n_keyframes)
        for n, i in enumerate(rec.keyframes):
            Image.fromarray(np.asarray(clip_frames[i], dtype=np.uint8)).save(
                d / "keyframes" / f"{n:03d}.jpg", quality=90
            )
        if write_mp4 and clip_frames:
            from .frames import write_video

            write_video(clip_frames, d / "clip.mp4", fps)
            rec.has_video = True
    (d / "clip.json").write_text(rec.model_dump_json(indent=2))
    return rec


def load_clip(clip_dir: str | Path) -> ClipRecord:
    return ClipRecord.model_validate_json((Path(clip_dir) / "clip.json").read_text())


def clip_keyframe_paths(clip_dir: str | Path) -> list[Path]:
    return sorted((Path(clip_dir) / "keyframes").glob("*.jpg"))


def clip_poses(clip_dir: str | Path) -> list[list[np.ndarray]] | None:
    p = Path(clip_dir) / "pose.json"
    return load_poses(p) if p.exists() else None


def iter_clips(root: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).rglob("clip.json"))
