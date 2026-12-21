"""``aumrie`` command line. Heavy extras are imported only by the subcommand that needs them."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _client(args):
    from .vlm import FakeVLMClient, client_from_env

    if getattr(args, "fake", False):
        from ._fake import FAKE_CLIP_REPLY, FAKE_STORAGE_REPLY

        return FakeVLMClient(
            lambda p, imgs, schema: (
                FAKE_CLIP_REPLY if "frames are in time order" in p else FAKE_STORAGE_REPLY
            )
        )
    return client_from_env()


def cmd_snapshot(args) -> int:
    from .inventory import SnapshotError, SnapshotReader

    reader = SnapshotReader(_client(args), currency=args.currency, grounding=not args.no_grounding)
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    status = 0
    for img in args.images:
        stem = Path(img).stem + ("" if args.mode == "auto" else f".{args.mode}")
        try:
            rec = reader.read(img, mode=args.mode, note=args.note, image_label=Path(img).name)
        except SnapshotError as exc:
            print(f"{img}: FAILED validation: {exc}", file=sys.stderr)
            if out:
                (out / f"{stem}.raw.txt").write_text(exc.raw_text)
            status = 1
            continue
        if out:
            (out / f"{stem}.raw.txt").write_text(rec.raw_text)
            (out / f"{stem}.snapshot.json").write_text(rec.model_dump_json(indent=2))
        snap = rec.snapshot
        if snap.kind == "storage" and snap.inventory:
            n = len(snap.inventory.items())
            boxes = sum(1 for _, i in snap.inventory.items() if i.bbox)
            summary = (
                f"storage/{snap.inventory.location}: {len(snap.inventory.shelves)} shelves, "
                f"{n} items ({boxes} grounded)"
            )
        else:
            summary = f"dish: {snap.dish.name if snap.dish else '?'}"
        print(f"{img}: {summary}; {rec.elapsed_s}s; repairs={len(rec.repairs)}")
        if not out:
            print(snap.model_dump_json(indent=2, exclude_none=True))
    return status


def cmd_overlay(args) -> int:
    """Draw a snapshot's grounded boxes on its image, to review grounding by eye."""
    from PIL import Image, ImageDraw

    from .inventory import SnapshotRecord

    rec = SnapshotRecord.model_validate_json(Path(args.snapshot).read_text())
    im = Image.open(args.image).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    snap = rec.snapshot
    boxes = []
    if snap.inventory is not None:
        boxes = [(i.name, i.bbox) for _, i in snap.inventory.items() if i.bbox]
    elif snap.dish is not None and snap.dish.bbox is not None:
        boxes = [(snap.dish.name, snap.dish.bbox)]
    for name, box in boxes:
        x0, y0, x1, y1 = box.to_pixels(w, h)
        draw.rectangle((x0, y0, x1, y1), outline=(255, 0, 0), width=3)
        draw.text((x0 + 3, y0 + 2), name, fill=(255, 255, 0))
    im.save(args.out, quality=85)
    print(f"{args.out}: {len(boxes)} boxes")
    return 0


def cmd_schema(args) -> int:
    from .inventory import snapshot_json_schema

    print(json.dumps(snapshot_json_schema(args.mode, grounding=not args.no_grounding), indent=2))
    return 0


def cmd_repair(args) -> int:
    from .inventory import RepairError, parse_snapshot

    try:
        res = parse_snapshot(Path(args.file).read_text(), mode=args.mode, currency=args.currency)
    except RepairError as exc:
        print(f"cannot repair: {exc}", file=sys.stderr)
        return 1
    for r in res.repairs:
        print(f"# repair: {r}", file=sys.stderr)
    print(res.snapshot.model_dump_json(indent=2, exclude_none=True))
    return 0


def cmd_inventory(args) -> int:
    from .inventory import EventLog, Inventory, SnapshotRecord

    data = json.loads(Path(args.snapshot).read_text())
    if "snapshot" in data:
        rec = SnapshotRecord.model_validate(data)
        if rec.snapshot.inventory is None:
            print("snapshot is a dish, not storage", file=sys.stderr)
            return 1
        base = rec.snapshot.inventory
    else:
        base = Inventory.model_validate(data)
    res = EventLog(args.events).replay(base)
    for w in res.warnings:
        print(f"# warning: {w}", file=sys.stderr)
    print(res.inventory.model_dump_json(indent=2, exclude_none=True))
    return 0


def _slice_config(args):
    from .interaction import LegacyZone, RectZone, SliceConfig

    zone = LegacyZone()
    if args.zone:
        x0, y0, x1, y1 = (float(v) for v in args.zone.split(","))
        zone = RectZone(x0, y0, x1, y1)
    return SliceConfig(
        zone=zone, legacy=args.legacy, enter_frames=args.enter_frames, exit_frames=args.exit_frames
    )


def cmd_slice_poses(args) -> int:
    from .interaction import load_poses, slice_interactions

    segs = slice_interactions(load_poses(args.poses), args.width, args.height, _slice_config(args))
    print(json.dumps([s.to_dict() for s in segs], indent=1))
    return 0


def cmd_slice(args) -> int:
    from .interaction.clips import load_poses
    from .interaction.pipeline import slice_video

    backend = None
    if not args.poses:
        from .interaction.pose import PoseBackend, PoseBackendConfig

        backend = PoseBackend(PoseBackendConfig(pyskl_root=args.pyskl_root, device=args.device))
    videos: list[Path] = []
    for v in args.videos:
        p = Path(v)
        videos += sorted(p.glob(args.glob)) if p.is_dir() else [p]
    for video in videos:
        poses = load_poses(args.poses) if args.poses else None
        clips = slice_video(
            video,
            args.out,
            backend=backend,
            poses=poses,
            config=_slice_config(args),
            short_side=args.short_side,
            n_keyframes=args.keyframes,
        )
        print(f"{video}: {len(clips)} interaction clips")
    return 0


def cmd_judge(args) -> int:
    from .interaction.pipeline import judge_clips

    backend = reader = None
    if args.pose:
        from .interaction.pose import PoseBackend, PoseBackendConfig

        backend = PoseBackend(PoseBackendConfig(pyskl_root=args.pyskl_root, device=args.device))
    if args.vlm or args.fake:
        from .interaction import ClipReader

        reader = ClipReader(_client(args), grounding=not args.no_grounding)
    if backend is None and reader is None:
        print("choose --pose and/or --vlm", file=sys.stderr)
        return 2
    for j in judge_clips(args.clips, backend, reader, out=args.out):
        print(f"{j.clip_id} [{j.source}] {j.action} {j.item or ''}".rstrip())
    return 0


def _delegate(module: str):
    def run(args) -> int:
        import importlib

        return importlib.import_module(module).main(args.rest)

    return run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aumrie", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot", help="read shelf/fridge/pantry photos into an inventory")
    s.add_argument("images", nargs="+")
    s.add_argument("--mode", choices=["auto", "storage", "dish"], default="auto")
    s.add_argument("--currency", default="GBP")
    s.add_argument("--note", help="optional user context passed to the model as a hint")
    s.add_argument("--no-grounding", action="store_true", help="do not ask for bounding boxes")
    s.add_argument("--out", help="directory for <image>.raw.txt and <image>.snapshot.json")
    s.add_argument("--fake", action="store_true", help="use a canned reply instead of a VLM")
    s.set_defaults(func=cmd_snapshot)

    s = sub.add_parser("overlay", help="draw a snapshot's boxes on its image")
    s.add_argument("image")
    s.add_argument("snapshot", help="<image>.snapshot.json")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_overlay)

    s = sub.add_parser("schema", help="print the JSON schema used for constrained decoding")
    s.add_argument("--mode", choices=["auto", "storage", "dish"], default="auto")
    s.add_argument("--no-grounding", action="store_true")
    s.set_defaults(func=cmd_schema)

    s = sub.add_parser("repair", help="validate/repair a saved raw model reply")
    s.add_argument("file")
    s.add_argument("--mode", choices=["auto", "storage", "dish"], default="auto")
    s.add_argument("--currency", default="GBP")
    s.set_defaults(func=cmd_repair)

    s = sub.add_parser("inventory", help="apply a take/put event log to a snapshot")
    s.add_argument("--snapshot", required=True, help="snapshot.json or inventory JSON")
    s.add_argument("--events", required=True, help="events.jsonl")
    s.set_defaults(func=cmd_inventory)

    def slice_opts(s):
        s.add_argument("--zone", help="x0,y0,x1,y1 normalised door rectangle (default: 2024 rule)")
        s.add_argument("--legacy", action="store_true", help="reproduce 2024 quirks exactly")
        s.add_argument("--enter-frames", type=int, default=5)
        s.add_argument("--exit-frames", type=int, default=20)

    s = sub.add_parser("slice-poses", help="slice saved keypoints (no video, no models)")
    s.add_argument("poses")
    s.add_argument("--width", type=int, required=True)
    s.add_argument("--height", type=int, required=True)
    slice_opts(s)
    s.set_defaults(func=cmd_slice_poses)

    s = sub.add_parser("slice", help="video(s) -> interaction clips ([video], [interaction])")
    s.add_argument("videos", nargs="+", help="video files or directories")
    s.add_argument("--out", required=True)
    s.add_argument("--glob", default="*.mp4")
    s.add_argument("--poses", help="precomputed keypoints instead of running pose models")
    s.add_argument("--pyskl-root", default=".", help="checkout of pyskl for configs/label maps")
    s.add_argument("--device", default="cpu")
    s.add_argument("--short-side", type=int, default=480)
    s.add_argument("--keyframes", type=int, default=4)
    slice_opts(s)
    s.set_defaults(func=cmd_slice)

    s = sub.add_parser("judge", help="take/put judgements per clip (pose, vlm, combined)")
    s.add_argument("clips")
    s.add_argument("--pose", action="store_true")
    s.add_argument("--vlm", action="store_true")
    s.add_argument("--fake", action="store_true")
    s.add_argument("--no-grounding", action="store_true")
    s.add_argument("--pyskl-root", default=".")
    s.add_argument("--device", default="cpu")
    s.add_argument("--out", default="judgements.jsonl")
    s.set_defaults(func=cmd_judge)

    for name, module, help_ in [
        ("annotate", "aumrie.annotate.cli", "auto-label frames (open-vocab or legacy LangSAM)"),
        ("detect", "aumrie.detect.cli", "item detection: open-vocab, SSD, YOLO (AGPL)"),
        ("augment", "aumrie.augment.inpaint", "Stable Diffusion in-painting augmenter (GPU)"),
    ]:
        s = sub.add_parser(name, help=help_, add_help=False)
        s.add_argument("rest", nargs=argparse.REMAINDER)
        s.set_defaults(func=_delegate(module))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
