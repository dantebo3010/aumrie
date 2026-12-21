"""Video -> pose -> interaction clips -> judgements (pose, VLM, combined)."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .clips import ClipRecord, clip_poses, iter_clips, load_clip, poses_to_json, write_clip
from .judgement import InteractionJudgement, combine, pose_label_to_action
from .slicing import Segment, SliceConfig, slice_interactions


def slice_video(
    video: str | Path,
    out_dir: str | Path,
    backend=None,
    poses: Sequence[Sequence[np.ndarray]] | None = None,
    config: SliceConfig | None = None,
    short_side: int = 480,
    n_keyframes: int = 4,
    write_mp4: bool = True,
) -> list[ClipRecord]:
    """Slice one video into interaction clips under ``out_dir/<video_stem>/<n>/``.

    Supply precomputed ``poses`` (per-frame persons, pixel coords at the resized
    frame size) to skip pose estimation; otherwise ``backend`` (a ``PoseBackend``)
    is used.
    """
    from .frames import extract_frames

    video = Path(video)
    frames, fps = extract_frames(video, short_side=short_side)
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    if poses is None:
        if backend is None:
            raise ValueError("need either precomputed poses or a pose backend")
        poses = backend.keypoints(frames)
    if len(poses) != len(frames):
        raise ValueError(f"{len(poses)} pose frames for {len(frames)} video frames")
    root = Path(out_dir) / video.stem
    root.mkdir(parents=True, exist_ok=True)
    (root / "poses.json").write_text(json.dumps(poses_to_json(poses)))
    segments = slice_interactions(poses, w, h, config)
    (root / "segments.json").write_text(json.dumps([s.to_dict() for s in segments], indent=1))
    return [
        write_clip(
            root,
            f"{video.stem}-{n:03d}",
            seg,
            frames,
            poses,
            w,
            h,
            fps,
            source_video=video.name,
            n_keyframes=n_keyframes,
            write_mp4=write_mp4,
        )
        for n, seg in enumerate(segments)
    ]


def slice_poses(
    poses: Sequence[Sequence[np.ndarray]],
    width: int,
    height: int,
    config: SliceConfig | None = None,
) -> list[Segment]:
    """Slicing only, from saved keypoints (no video, no models)."""
    return slice_interactions(poses, width, height, config)


def judge_pose(clip_dir: str | Path, backend, label_map=None) -> InteractionJudgement:
    rec = load_clip(clip_dir)
    poses = clip_poses(clip_dir)
    if poses is None:
        return InteractionJudgement(
            clip_id=rec.clip_id, source="pose", action="unclear", notes=["clip has no pose.json"]
        )
    t0 = time.perf_counter()
    label, _ = backend.recognise(poses, rec.width, rec.height)
    return InteractionJudgement(
        clip_id=rec.clip_id,
        source="pose",
        action=pose_label_to_action(label, label_map),
        label=label or None,
        model="posec3d",
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def judge_clips(
    root: str | Path, pose_backend=None, clip_reader=None, out: str | Path | None = None
) -> list[InteractionJudgement]:
    """Run whichever paths are available on every clip under ``root``.

    Writes ``judgements.jsonl`` (pose, vlm and combined rows) if ``out`` is given.
    """
    from .judgement import write_judgements

    results: list[InteractionJudgement] = []
    for clip_dir in iter_clips(root):
        p = judge_pose(clip_dir, pose_backend) if pose_backend is not None else None
        v = clip_reader.judge_clip(clip_dir) if clip_reader is not None else None
        results += [j for j in (p, v) if j is not None]
        if p is not None or v is not None:
            results.append(combine(p, v))
    if out is not None:
        write_judgements(out, results)
    return results
