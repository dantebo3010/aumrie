"""Auto-annotation, modern path: VLM proposes -> open-vocab detector localises -> SAM segments.

1. **Propose**: item names come from ``--names`` or from the snapshot reader (the
   local VLM lists what it sees, in storage mode).
2. **Localise**: OWLv2 or Grounding DINO boxes each name
   (:mod:`aumrie.detect.openvocab`).
3. **Segment**: SAM turns each box into a mask (``facebook/sam-vit-base``,
   Apache-2.0, pinned revision).

Output is a YOLO-format folder (``images/``, ``labels/``, ``masks/``,
``classes.txt``) plus ``annotations.jsonl`` with every box, score and source,
so the labels can be audited before anyone trains on them.
Needs the ``[annotate]`` extra. Not benchmarked yet.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..detect.labels import Detection, box_to_yolo, write_yolo_labels

SAM_MODEL = ("facebook/sam-vit-base", "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f")


class SamSegmenter:
    def __init__(
        self, model_id: str = SAM_MODEL[0], revision: str | None = SAM_MODEL[1], device: str = "cpu"
    ):
        try:
            import torch
            from transformers import SamModel, SamProcessor
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError("SAM needs pip install 'aumrie[annotate]'") from exc
        self._torch = torch
        self.device = device
        self.processor = SamProcessor.from_pretrained(model_id, revision=revision)
        self.model = SamModel.from_pretrained(model_id, revision=revision).to(device).eval()

    def masks_for_boxes(self, image, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
        if not boxes:
            return []
        inputs = self.processor(
            image, input_boxes=[[list(map(float, b)) for b in boxes]], return_tensors="pt"
        ).to(self.device)
        with self._torch.no_grad():
            out = self.model(**inputs, multimask_output=False)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        return [m[0].numpy().astype(bool) for m in masks]


def propose_names(image_path: str | Path, client) -> list[str]:
    """Ask the snapshot reader (storage mode) which items are visible."""
    from ..inventory import SnapshotReader

    rec = SnapshotReader(client, grounding=False).read(str(image_path), mode="storage")
    inv = rec.snapshot.inventory
    names = [] if inv is None else [i.name for _, i in inv.items()]
    return list(dict.fromkeys(n.lower() for n in names))


@dataclass
class AnnotateResult:
    image: str
    detections: list[Detection]
    mask_files: list[str]


def annotate_images(
    images: Sequence[str | Path],
    out_dir: str | Path,
    detector,
    names: Sequence[str] | None = None,
    client=None,
    segmenter=None,
    split: str = "train",
) -> list[AnnotateResult]:
    from PIL import Image

    out = Path(out_dir)
    for sub in (f"images/{split}", f"labels/{split}", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    classes_file = out / "classes.txt"
    classes = classes_file.read_text().split("\n") if classes_file.exists() else []
    classes = [c for c in classes if c]
    results = []
    with (out / "annotations.jsonl").open("a") as log:
        for path in images:
            path = Path(path)
            img = Image.open(path).convert("RGB")
            w, h = img.size
            vocab = list(names) if names else (propose_names(path, client) if client else [])
            dets = detector.detect(img, vocab) if vocab else []
            masks = segmenter.masks_for_boxes(img, [d.box for d in dets]) if segmenter else []
            lines, mask_files = [], []
            for k, d in enumerate(dets):
                if d.label not in classes:
                    classes.append(d.label)
                lines.append(box_to_yolo(d.box, w, h, classes.index(d.label)))
                if k < len(masks):
                    mf = out / "masks" / f"{path.stem}_{k:02d}.png"
                    Image.fromarray(masks[k].astype(np.uint8) * 255).save(mf)
                    mask_files.append(mf.name)
            img.save(out / f"images/{split}" / f"{path.stem}.jpg", quality=95)
            write_yolo_labels(out / f"labels/{split}" / f"{path.stem}.txt", lines)
            log.write(
                json.dumps(
                    {
                        "image": path.name,
                        "vocabulary": vocab,
                        "detector": getattr(detector, "model_id", None),
                        "detections": [d.to_dict() for d in dets],
                        "masks": mask_files,
                    }
                )
                + "\n"
            )
            results.append(AnnotateResult(path.name, dets, mask_files))
    classes_file.write_text("\n".join(classes) + "\n")
    return results
