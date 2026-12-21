"""Open-vocabulary item detection (the modern path).

Text-prompted detectors localise items by name, so the VLM can *propose* names
and the detector *grounds* them, with no fridge-specific training data. Both
backends load through Hugging Face ``transformers`` (extra ``[annotate]``):

=================  ==========================================  ===========
backend            default checkpoint (pinned revision)        licence
=================  ==========================================  ===========
``owlv2``          google/owlv2-base-patch16-ensemble          Apache-2.0
``grounding-dino`` IDEA-Research/grounding-dino-tiny           Apache-2.0
=================  ==========================================  ===========

YOLO-World-class detectors are available through the Ultralytics extra
(``[detect-yolo]``, AGPL-3.0); see :mod:`aumrie.detect.yolo`.
Nothing here has been benchmarked yet; CPU numbers are an open ticket.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .labels import Detection, nms

MODELS = {
    "owlv2": ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"),
    "grounding-dino": (
        "IDEA-Research/grounding-dino-tiny",
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    ),
}


def _transformers():
    try:
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("open-vocabulary detection needs pip install 'aumrie[annotate]'") from exc
    return torch, transformers


@dataclass
class OpenVocabConfig:
    backend: str = "owlv2"
    model_id: str | None = None
    revision: str | None = None
    threshold: float = 0.25
    text_threshold: float = 0.25
    device: str = "cpu"


class OpenVocabDetector:
    def __init__(self, cfg: OpenVocabConfig | None = None):
        self.cfg = cfg or OpenVocabConfig()
        if self.cfg.backend not in MODELS:
            raise ValueError(f"backend must be one of {sorted(MODELS)}")
        default_id, default_rev = MODELS[self.cfg.backend]
        self.model_id = self.cfg.model_id or default_id
        self.revision = self.cfg.revision or (default_rev if self.cfg.model_id is None else None)
        torch, tf = _transformers()
        self._torch = torch
        self.processor = tf.AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        if self.cfg.backend == "owlv2":
            self.model = tf.Owlv2ForObjectDetection.from_pretrained(
                self.model_id, revision=self.revision
            )
        else:
            self.model = tf.AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id, revision=self.revision
            )
        self.model.to(self.cfg.device).eval()

    def detect(self, image, names: Sequence[str]) -> list[Detection]:
        """Boxes for each of ``names`` in a PIL image (pixel coordinates)."""
        names = [n.strip().lower() for n in names if n and n.strip()]
        if not names:
            return []
        torch = self._torch
        w, h = image.size
        if self.cfg.backend == "owlv2":
            inputs = self.processor(
                text=[[f"a photo of {n}" for n in names]], images=image, return_tensors="pt"
            ).to(self.cfg.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            # OWLv2 pads to a square; boxes are relative to the padded square
            side = max(w, h)
            res = self.processor.post_process_object_detection(
                outputs, threshold=self.cfg.threshold, target_sizes=[(side, side)]
            )[0]
            labels = [names[int(i)] for i in res["labels"]]
        else:
            text = ". ".join(names) + "."
            inputs = self.processor(images=image, text=text, return_tensors="pt").to(
                self.cfg.device
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
            post = self.processor.post_process_grounded_object_detection
            try:
                res = post(
                    outputs,
                    inputs.input_ids,
                    threshold=self.cfg.threshold,
                    text_threshold=self.cfg.text_threshold,
                    target_sizes=[(h, w)],
                )[0]
            except TypeError:  # older transformers
                res = post(
                    outputs,
                    inputs.input_ids,
                    box_threshold=self.cfg.threshold,
                    text_threshold=self.cfg.text_threshold,
                    target_sizes=[(h, w)],
                )[0]
            labels = [str(t) for t in res.get("text_labels", res["labels"])]
        dets = []
        for label, score, box in zip(labels, res["scores"], res["boxes"]):
            x0, y0, x1, y1 = (float(v) for v in box)
            box_c = (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1))
            if box_c[2] > box_c[0] and box_c[3] > box_c[1]:
                dets.append(Detection(label=label, score=float(score), box=box_c))
        return nms(dets)
