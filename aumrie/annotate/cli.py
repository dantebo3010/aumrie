"""``aumrie annotate {openvocab,langsam} ...``"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aumrie annotate")
    sub = p.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("openvocab", help="VLM proposes, OWLv2/Grounding DINO boxes, SAM masks")
    o.add_argument("images", nargs="+")
    o.add_argument("--out", required=True)
    o.add_argument("--names", help="comma-separated vocabulary; default: ask the VLM")
    o.add_argument("--backend", choices=["owlv2", "grounding-dino"], default="owlv2")
    o.add_argument("--threshold", type=float, default=0.25)
    o.add_argument("--no-masks", action="store_true", help="boxes only, skip SAM")
    o.add_argument("--device", default="cpu")

    lg = sub.add_parser("langsam", help="legacy 2024: LangSAM + IoU propagation over a clip")
    lg.add_argument("video")
    lg.add_argument("--prompt", required=True, help='e.g. "juice carton"')
    lg.add_argument("--out", required=True)
    lg.add_argument("--min-iou", type=float, default=0.1)

    args = p.parse_args(argv)
    if args.cmd == "openvocab":
        from ..detect.openvocab import OpenVocabConfig, OpenVocabDetector
        from .openvocab import SamSegmenter, annotate_images

        det = OpenVocabDetector(
            OpenVocabConfig(backend=args.backend, threshold=args.threshold, device=args.device)
        )
        seg = None if args.no_masks else SamSegmenter(device=args.device)
        client = None
        names = [n.strip() for n in args.names.split(",")] if args.names else None
        if names is None:
            from ..vlm import client_from_env

            client = client_from_env()
        for r in annotate_images(args.images, args.out, det, names, client, seg):
            print(f"{r.image}: {len(r.detections)} boxes, {len(r.mask_files)} masks")
        return 0

    from ..interaction.frames import extract_frames
    from .langsam import annotate_clip

    frames, _ = extract_frames(args.video)
    n = annotate_clip(frames, args.prompt, args.out, Path(args.video).stem, min_iou=args.min_iou)
    print(f"{args.video}: {n} labelled frames")
    return 0
