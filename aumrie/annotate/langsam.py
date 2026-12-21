"""Auto-annotation, legacy 2024 path: LangSAM on a clip with IoU propagation.

Extracted from ``notebooks/SAM_LangSAM_AutoAnnotate.ipynb``:

1. Scan the clip until LangSAM (Grounding DINO + SAM behind one text prompt,
   e.g. ``"juice carton"``) returns a mask: that is the reference mask.
2. For every later frame, segment again and keep the mask if its IoU with the
   previous kept mask is above ``min_iou`` (0.1 in 2024), so the label follows
   the item and skips stray hits.
3. Each kept frame is written as image + mask + single-class YOLO label.

Changes from the notebook: no hardcoded paths, no cloud upload, a shape-safe IoU
(the notebook resized with undefined variables), and the ``is_object_blob``
filter is dropped because its condition (``500 > area > 20000``) could never be
true. Needs ``[annotate-legacy]`` (lang-sam, Apache-2.0). GPU strongly advised.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..detect.labels import box_to_yolo, mask_iou, mask_to_box, write_yolo_labels


def _load_langsam():
    try:
        from lang_sam import LangSAM
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("legacy annotation needs pip install 'aumrie[annotate-legacy]'") from exc
    return LangSAM()


def _predict(model, image, prompt: str) -> list[np.ndarray]:
    """Masks for ``prompt``, across lang-sam API versions."""
    try:
        res = model.predict([image], [prompt])  # current API: list in, list of dicts out
        masks = res[0].get("masks", [])
    except TypeError:
        masks, _boxes, _phrases, _logits = model.predict(image, prompt)  # 2024 API
        masks = masks.numpy() if hasattr(masks, "numpy") else masks
    return [np.asarray(m).astype(bool) for m in masks]


def propagate(
    frames: Iterable[np.ndarray], prompt: str, segment=None, min_iou: float = 0.1
) -> list[tuple[int, np.ndarray]]:
    """Return ``(frame_index, mask)`` for frames where the item was tracked.

    ``segment(image, prompt) -> list[mask]`` defaults to LangSAM; tests pass a fake.
    """
    from PIL import Image

    if segment is None:
        model = _load_langsam()

        def segment(img, p):
            return _predict(model, img, p)

    kept: list[tuple[int, np.ndarray]] = []
    ref: np.ndarray | None = None
    for i, frame in enumerate(frames):
        masks = segment(Image.fromarray(np.asarray(frame, dtype=np.uint8)), prompt)
        if not masks:
            continue
        mask = masks[0]
        if ref is None or (mask.shape == ref.shape and mask_iou(mask, ref) > min_iou):
            ref = mask
            kept.append((i, mask))
    return kept


def annotate_clip(
    frames: list[np.ndarray],
    prompt: str,
    out_dir: str | Path,
    name: str,
    segment=None,
    min_iou: float = 0.1,
    split: str = "train",
) -> int:
    from PIL import Image

    out = Path(out_dir)
    for sub in (f"images/{split}", f"labels/{split}", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for i, mask in propagate(frames, prompt, segment, min_iou):
        box = mask_to_box(mask)
        if box is None:
            continue
        h, w = mask.shape
        stem = f"{name}_{i:05d}"
        Image.fromarray(np.asarray(frames[i], dtype=np.uint8)).save(
            out / f"images/{split}" / f"{stem}.jpg", quality=95
        )
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / "masks" / f"{stem}.png")
        write_yolo_labels(out / f"labels/{split}" / f"{stem}.txt", [box_to_yolo(box, w, h, 0)])
        n += 1
    return n
