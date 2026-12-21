"""Box/mask helpers and YOLO-format labels (pure numpy, no detector needed)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # pixels, x0 y0 x1 y1

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "score": round(float(self.score), 4),
            "box": [round(float(v), 1) for v in self.box],
        }


def mask_to_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tight pixel box ``(x0, y0, x1, y1)`` around the non-zero pixels; ``None`` if empty."""
    ys, xs = np.nonzero(np.asarray(mask))
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def box_to_yolo(
    box: tuple[float, float, float, float], width: int, height: int, cls: int = 0
) -> str:
    """One YOLO label line: ``cls x_center y_center w h`` normalised to [0, 1]."""
    x0, y0, x1, y1 = box
    xc = (x0 + x1) / 2 / width
    yc = (y0 + y1) / 2 / height
    bw = (x1 - x0) / width
    bh = (y1 - y0) / height
    vals = [min(max(v, 0.0), 1.0) for v in (xc, yc, bw, bh)]
    return f"{cls} " + " ".join(f"{v:.6f}" for v in vals)


def write_yolo_labels(path: str | Path, lines: Iterable[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines))
    return path


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two binary masks (the 2024 notebook's ``compute_iou``)."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def box_iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / area) if area > 0 else 0.0


def nms(dets: list[Detection], iou: float = 0.5) -> list[Detection]:
    """Greedy per-label non-maximum suppression."""
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if all(k.label != d.label or box_iou(k.box, d.box) < iou for k in keep):
            keep.append(d)
    return keep
