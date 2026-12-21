"""Item detection: open-vocabulary (default), SSD (BSD) and YOLO (AGPL extra).

Only the pure helpers are imported eagerly; every model backend loads lazily.
"""

from .labels import Detection, box_iou, box_to_yolo, mask_iou, mask_to_box, nms, write_yolo_labels
from .sharpness import laplacian_variance, sharpest

__all__ = [
    "Detection",
    "box_iou",
    "box_to_yolo",
    "laplacian_variance",
    "mask_iou",
    "mask_to_box",
    "nms",
    "sharpest",
    "write_yolo_labels",
]
