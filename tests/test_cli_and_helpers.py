import json

import numpy as np
from conftest import H, W, idle, reach

from aumrie.annotate.langsam import annotate_clip, propagate
from aumrie.cli import main
from aumrie.detect import (
    Detection,
    box_to_yolo,
    laplacian_variance,
    mask_iou,
    mask_to_box,
    nms,
    sharpest,
)
from aumrie.interaction.clips import poses_to_json


def test_cli_snapshot_fake(tmp_path, fixtures, capsys):
    assert (
        main(["snapshot", str(fixtures / "tiny_shelf.jpg"), "--fake", "--out", str(tmp_path)]) == 0
    )
    out = capsys.readouterr().out
    assert "storage/fridge: 2 shelves, 3 items (2 grounded)" in out
    rec = json.loads((tmp_path / "tiny_shelf.snapshot.json").read_text())
    assert rec["snapshot"]["kind"] == "storage" and rec["model"] == "fake-vlm"
    assert (tmp_path / "tiny_shelf.raw.txt").exists()


def test_cli_schema_repair_inventory(tmp_path, fixtures, capsys):
    assert main(["schema", "--mode", "dish"]) == 0
    assert json.loads(capsys.readouterr().out)["properties"]["kind"]["const"] == "dish"
    assert main(["repair", str(fixtures / "legacy_reply.yaml")]) == 0
    repaired = capsys.readouterr()
    assert json.loads(repaired.out)["kind"] == "storage" and "# repair:" in repaired.err
    main(["snapshot", str(fixtures / "tiny_shelf.jpg"), "--fake", "--out", str(tmp_path)])
    capsys.readouterr()
    assert (
        main(
            [
                "inventory",
                "--snapshot",
                str(tmp_path / "tiny_shelf.snapshot.json"),
                "--events",
                str(fixtures / "events.jsonl"),
            ]
        )
        == 0
    )
    inv = json.loads(capsys.readouterr().out)
    door = {i["name"]: i["quantity"] for i in inv["shelves"][1]["items"]}
    assert door == {"eggs": 1, "orange juice": 1, "milk": 1}


def test_cli_slice_poses(tmp_path, capsys):
    p = tmp_path / "poses.json"
    p.write_text(json.dumps(poses_to_json(idle(10) + reach(30) + idle(15))))
    assert main(["slice-poses", str(p), "--width", str(W), "--height", str(H)]) == 0
    assert json.loads(capsys.readouterr().out) == [{"start": 15, "end": 50, "closed_by": "exit"}]
    assert (
        main(
            ["slice-poses", str(p), "--width", str(W), "--height", str(H), "--zone", "0.9,0.9,1,1"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == []


def test_cli_judge_fake(tmp_path, capsys):
    from aumrie.interaction import Segment, write_clip

    frames = [np.zeros((24, 32, 3), np.uint8)] * 6
    write_clip(tmp_path / "clips", "door-000", Segment(0, 6), frames, None, 32, 24, write_mp4=False)
    out = tmp_path / "j.jsonl"
    assert main(["judge", str(tmp_path / "clips"), "--fake", "--out", str(out)]) == 0
    assert "door-000 [vlm] take orange juice" in capsys.readouterr().out
    assert len(out.read_text().splitlines()) == 2  # vlm + combined


def test_label_helpers():
    m = np.zeros((10, 20), bool)
    m[2:5, 4:9] = True
    assert mask_to_box(m) == (4, 2, 9, 5)
    assert mask_to_box(np.zeros((3, 3))) is None
    assert box_to_yolo((4, 2, 9, 5), 20, 10, cls=3) == "3 0.325000 0.350000 0.250000 0.300000"
    assert mask_iou(m, m) == 1.0 and mask_iou(m, ~m) == 0.0
    dets = [
        Detection("milk", 0.9, (0, 0, 10, 10)),
        Detection("milk", 0.8, (1, 1, 10, 10)),
        Detection("eggs", 0.7, (1, 1, 10, 10)),
    ]
    assert [d.score for d in nms(dets)] == [0.9, 0.7]


def test_sharpness_prefers_detail():
    flat = np.full((32, 32), 128.0)
    checker = np.indices((32, 32)).sum(axis=0) % 2 * 255.0
    assert laplacian_variance(flat) == 0.0
    assert sharpest([flat, checker, flat])[0] == 1


def test_legacy_langsam_propagation_with_fake_segmenter(tmp_path):
    frames = [np.zeros((10, 10, 3), np.uint8) for _ in range(5)]

    def mask(x0):
        m = np.zeros((10, 10), bool)
        m[2:6, x0 : x0 + 4] = True
        return m

    script = [[], [mask(0)], [mask(1)], [mask(6)], [mask(2)]]  # frame 3 jumps away
    calls = iter(script)
    kept = propagate(frames, "juice carton", segment=lambda img, p: next(calls))
    assert [i for i, _ in kept] == [1, 2, 4]

    calls = iter(script)
    n = annotate_clip(frames, "juice carton", tmp_path, "clip", segment=lambda i, p: next(calls))
    assert n == 3
    assert (tmp_path / "labels/train/clip_00001.txt").read_text().startswith("0 ")
    assert len(list((tmp_path / "masks").glob("*.png"))) == 3


def test_cli_overlay(tmp_path, fixtures, capsys):
    main(["snapshot", str(fixtures / "tiny_shelf.jpg"), "--fake", "--out", str(tmp_path)])
    out = tmp_path / "overlay.jpg"
    assert (
        main(
            [
                "overlay",
                str(fixtures / "tiny_shelf.jpg"),
                str(tmp_path / "tiny_shelf.snapshot.json"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert "2 boxes" in capsys.readouterr().out and out.exists()
