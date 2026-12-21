"""Auto-annotation for item detection data.

* :mod:`aumrie.annotate.openvocab` (default): VLM-proposed names, open-vocabulary
  boxes, SAM masks. Extra ``[annotate]``.
* :mod:`aumrie.annotate.langsam` (legacy 2024): LangSAM + IoU propagation over a
  clip. Extra ``[annotate-legacy]``.

Both write YOLO-format folders that :mod:`aumrie.detect` trains on.
"""
