"""``aumrie detect ...`` subcommands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aumrie detect")
    sub = p.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("openvocab", help="text-prompted boxes (OWLv2 / Grounding DINO)")
    o.add_argument("image")
    o.add_argument("--names", required=True, help="comma-separated item names")
    o.add_argument("--backend", choices=["owlv2", "grounding-dino"], default="owlv2")
    o.add_argument("--threshold", type=float, default=0.25)
    o.add_argument("--device", default="cpu")

    st = sub.add_parser("ssd-train", help="train SSDlite on a YOLO-format folder")
    st.add_argument("root")
    st.add_argument("--classes", required=True, help="classes.txt")
    st.add_argument("--epochs", type=int, default=20)
    st.add_argument("--device", default="cpu")
    st.add_argument("--out", default="ssd.pt")

    sp = sub.add_parser("ssd-predict")
    sp.add_argument("weights")
    sp.add_argument("image")
    sp.add_argument("--classes", required=True)
    sp.add_argument("--conf", type=float, default=0.5)

    yt = sub.add_parser("yolo-train", help="Ultralytics YOLO training (AGPL-3.0 extra)")
    yt.add_argument("data_yaml")
    yt.add_argument("--model", default="yolov8n.pt")
    yt.add_argument("--epochs", type=int, default=50)
    yt.add_argument("--device", default="cpu")

    yp = sub.add_parser("yolo-predict", help="Ultralytics YOLO / YOLO-World inference (AGPL-3.0)")
    yp.add_argument("weights")
    yp.add_argument("source")
    yp.add_argument("--conf", type=float, default=0.7)
    yp.add_argument("--classes", help="comma-separated vocabulary for YOLO-World weights")

    bc = sub.add_parser("best-crop", help="2024 flow: sharpest YOLO crop of the item in a clip")
    bc.add_argument("weights")
    bc.add_argument("video")
    bc.add_argument("--out", default="best_crop.jpg")
    bc.add_argument("--conf", type=float, default=0.7)

    a = p.parse_args(argv)
    if a.cmd == "openvocab":
        from PIL import Image

        from .openvocab import OpenVocabConfig, OpenVocabDetector

        det = OpenVocabDetector(
            OpenVocabConfig(backend=a.backend, threshold=a.threshold, device=a.device)
        )
        dets = det.detect(Image.open(a.image).convert("RGB"), a.names.split(","))
        print(json.dumps([d.to_dict() for d in dets], indent=1))
    elif a.cmd == "ssd-train":
        from . import ssd

        names = [c for c in Path(a.classes).read_text().splitlines() if c]
        ssd.train(a.root, len(names), epochs=a.epochs, device=a.device, out=a.out)
    elif a.cmd == "ssd-predict":
        from PIL import Image

        from . import ssd

        names = [c for c in Path(a.classes).read_text().splitlines() if c]
        dets = ssd.predict(a.weights, Image.open(a.image), names, conf=a.conf)
        print(json.dumps([d.to_dict() for d in dets], indent=1))
    elif a.cmd == "yolo-train":
        from . import yolo

        yolo.train(a.data_yaml, model=a.model, epochs=a.epochs, device=a.device)
    elif a.cmd == "yolo-predict":
        from . import yolo

        classes = a.classes.split(",") if a.classes else None
        for n, dets in enumerate(yolo.predict(a.weights, a.source, conf=a.conf, classes=classes)):
            print(n, json.dumps([d.to_dict() for d in dets]))
    else:
        from PIL import Image

        from . import yolo

        res = yolo.best_item_crop(a.weights, a.video, conf=a.conf)
        if res is None:
            print("no detections")
            return 1
        crop, score = res
        Image.fromarray(crop).save(a.out)
        print(f"wrote {a.out} (laplacian variance {score:.1f})")
    return 0
