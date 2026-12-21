"""Take/put interaction detection.

Two comparable paths over one clip format:

* **pose** (cheap, always-on trigger): keypoints -> :func:`slice_interactions`
  -> clips -> PoseC3D label (needs the ``[interaction]`` extra for models).
* **vlm** (identifier): keyframes of a clip -> :class:`ClipReader` -> which item,
  take or put.

Everything imported here is light; OpenMMLab and OpenCV load only when used.
"""

from .clips import ClipRecord, load_clip, load_poses, write_clip
from .judgement import InteractionJudgement, combine, pose_label_to_action
from .slicing import LegacyZone, RectZone, Segment, SliceConfig, frame_states, slice_interactions
from .tracking import dist_ske, pose_tracking
from .vlm_clip import ClipAnswer, ClipReader

__all__ = [
    "ClipAnswer",
    "ClipReader",
    "ClipRecord",
    "InteractionJudgement",
    "LegacyZone",
    "RectZone",
    "Segment",
    "SliceConfig",
    "combine",
    "dist_ske",
    "frame_states",
    "load_clip",
    "load_poses",
    "pose_label_to_action",
    "pose_tracking",
    "slice_interactions",
    "write_clip",
]
