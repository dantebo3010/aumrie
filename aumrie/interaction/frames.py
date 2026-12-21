# Copyright (c) OpenMMLab. All rights reserved.
# Modifications copyright the Darg Labs contributors. Licensed under the Apache License 2.0.
#
# Frame extraction and clip writing, derived from pyskl's demo script as adapted
# in the 2024 prototype (demo/action_detection.py). mmcv is no longer needed:
# resizing uses OpenCV directly and the size rule is reimplemented below.
"""Video frame I/O. OpenCV is imported lazily (extra ``[video]``)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def rescale_size(size: tuple[int, int], short_side: int) -> tuple[int, int]:
    """Scale ``(w, h)`` so the short side equals ``short_side``, keeping aspect ratio.

    Matches ``mmcv.rescale_size((w, h), (short_side, np.inf))`` as used by the 2024 demo.
    """
    w, h = size
    scale = short_side / min(w, h)
    if max(w, h) * scale == math.inf:
        raise ValueError("invalid size")
    return int(w * scale + 0.5), int(h * scale + 0.5)


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("video I/O needs OpenCV: pip install 'aumrie[video]'") from exc
    return cv2


def extract_frames(
    video_path: str | Path,
    short_side: int = 480,
    frames_dir: str | Path | None = None,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], float]:
    """Decode a video into RGB frames resized to ``short_side``.

    If ``frames_dir`` is given, frames are also written there as ``img_000001.jpg``...
    (the naming used by the 2024 prototype). Returns ``(frames, fps)``.
    """
    cv2 = _cv2()
    vid = cv2.VideoCapture(str(video_path))
    if not vid.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    fps = float(vid.get(cv2.CAP_PROP_FPS) or 0) or 24.0
    out_dir = Path(frames_dir) if frames_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []
    new_size = None
    while True:
        ok, frame = vid.read()
        if not ok:
            break
        if new_size is None:
            h, w = frame.shape[:2]
            new_size = rescale_size((w, h), short_side)
        frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)
        if out_dir:
            cv2.imwrite(str(out_dir / f"img_{len(frames) + 1:06d}.jpg"), frame)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    vid.release()
    return frames, fps


def write_video(frames: Sequence[np.ndarray], path: str | Path, fps: float = 24.0) -> Path:
    """Write RGB frames to an mp4 (the 2024 ``images_to_video``)."""
    cv2 = _cv2()
    if not frames:
        raise ValueError("no frames to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
    out.release()
    return path


def read_video_frames(path: str | Path, indices: Sequence[int] | None = None) -> list[np.ndarray]:
    """Read selected (or all) frames from a clip as RGB arrays."""
    cv2 = _cv2()
    vid = cv2.VideoCapture(str(path))
    wanted = set(indices) if indices is not None else None
    frames, i = [], 0
    while True:
        ok, frame = vid.read()
        if not ok:
            break
        if wanted is None or i in wanted:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    vid.release()
    return frames


def sample_keyframe_indices(n_frames: int, k: int = 4) -> list[int]:
    """``k`` indices spread evenly over a clip, always including first and last frame."""
    if n_frames <= 0:
        return []
    if k <= 1:
        return [n_frames // 2]
    if n_frames <= k:
        return list(range(n_frames))
    return sorted({round(i * (n_frames - 1) / (k - 1)) for i in range(k)})
