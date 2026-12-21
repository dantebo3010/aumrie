"""YOLO item detector via Ultralytics (legacy 2024 route, plus YOLO-World).

LICENCE NOTE: Ultralytics is AGPL-3.0. This module only imports it when called,
and it is installed only with the ``[detect-yolo]`` extra. If you install that
extra and distribute or serve the result over a network, AGPL-3.0 obligations
apply to that combined work. The rest of aumrie (Apache-2.0) does not need it;
use :mod:`aumrie.detect.ssd` or :mod:`aumrie.detect.openvocab` instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .labels import Detection
from .sharpness import sharpest


def _ultralytics():
    try:
        import ultralytics
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("YOLO needs pip install 'aumrie[detect-yolo]' (AGPL-3.0)") from exc
    return ultralytics


def train(
    data_yaml: str | Path,
    model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    device: str = "cpu",
    project: str | Path = "runs/detect",
):
    """Fine-tune a YOLO detector on a YOLO-format dataset (``data.yaml``)."""
    YOLO = _ultralytics().YOLO
    return YOLO(model).train(
        data=str(data_yaml), epochs=epochs, imgsz=imgsz, device=device, project=str(project)
    )


def predict(
    weights: str | Path,
    source,
    conf: float = 0.7,
    device: str = "cpu",
    classes: list[str] | None = None,
) -> list[list[Detection]]:
    """Detections per frame. ``classes`` sets the vocabulary of a YOLO-World model."""
    YOLO = _ultralytics().YOLO
    model = YOLO(str(weights))
    if classes:
        model.set_classes(classes)
    out = []
    for r in model.predict(source=source, conf=conf, device=device, verbose=False, stream=True):
        names = r.names
        dets = []
        for b in r.boxes:
            x0, y0, x1, y1 = (float(v) for v in b.xyxy[0].tolist())
            dets.append(
                Detection(label=names[int(b.cls)], score=float(b.conf), box=(x0, y0, x1, y1))
            )
        out.append(dets)
    return out


def best_item_crop(
    weights: str | Path, video: str | Path, conf: float = 0.7, device: str = "cpu"
) -> tuple[np.ndarray, float] | None:
    """The 2024 flow: detect the item in every frame, return the sharpest crop."""
    YOLO = _ultralytics().YOLO
    crops = []
    for r in YOLO(str(weights)).predict(
        source=str(video), conf=conf, device=device, verbose=False, stream=True
    ):
        if len(r.boxes) == 0:
            continue
        x0, y0, x1, y1 = (int(v) for v in r.boxes[0].xyxy[0].tolist())
        crop = r.orig_img[y0:y1, x0:x1, ::-1]  # BGR -> RGB
        if crop.size:
            crops.append(crop)
    if not crops:
        return None
    i, score = sharpest(crops)
    return crops[i], score
