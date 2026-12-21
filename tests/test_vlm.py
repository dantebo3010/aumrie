"""VLM client (mocked HTTP), snapshot reader and the clip (VLM) interaction path."""

import json

import httpx
import numpy as np
import pytest

from aumrie._fake import FAKE_CLIP_REPLY, FAKE_STORAGE_REPLY
from aumrie.interaction import ClipReader, Segment, combine, load_clip, write_clip
from aumrie.interaction.judgement import InteractionJudgement, pose_label_to_action
from aumrie.interaction.pipeline import judge_clips
from aumrie.inventory import SnapshotReader
from aumrie.inventory.snapshot import SnapshotError, build_prompt
from aumrie.vlm import (
    FakeVLMClient,
    OpenAICompatClient,
    VLMConfig,
    VLMError,
    image_to_data_url,
)


def chat_reply(text, model="local-model"):
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def test_config_from_env():
    cfg = VLMConfig.from_env(
        {
            "AUMRIE_VLM_BASE_URL": "http://h:1/v1",
            "AUMRIE_VLM_API_KEY": "k",
            "AUMRIE_VLM_EXTRA_BODY": '{"top_k": 20}',
        }
    )
    assert cfg.base_url == "http://h:1/v1" and cfg.model is None and cfg.extra_body == {"top_k": 20}
    with pytest.raises(VLMError):
        VLMConfig.from_env({"AUMRIE_VLM_STRUCTURED": "yaml"})
    with pytest.raises(VLMError):
        OpenAICompatClient(VLMConfig())


def test_request_carries_schema_image_and_auth(fixtures):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        seen["url"] = str(request.url)
        return httpx.Response(200, json=chat_reply(FAKE_STORAGE_REPLY))

    client = OpenAICompatClient(
        VLMConfig(base_url="http://vlm.test/v1", api_key="test-placeholder", model="m"),
        transport=httpx.MockTransport(handler),
    )
    rec = SnapshotReader(client).read(str(fixtures / "tiny_shelf.jpg"), mode="storage")
    body = seen["body"]
    assert seen["url"] == "http://vlm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer test-placeholder"
    assert body["model"] == "m" and body["temperature"] == 0
    rf = body["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"]["properties"]["kind"]
    content = body["messages"][-1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert rec.snapshot.kind == "storage" and rec.structured == "json_schema"
    assert rec.model == "local-model" and rec.repairs == []


def test_falls_back_when_server_rejects_response_format():
    modes = []

    def handler(request):
        body = json.loads(request.content)
        rf = body.get("response_format")
        modes.append(rf["type"] if rf else "none")
        if rf:
            return httpx.Response(400, text="unsupported response_format")
        return httpx.Response(200, json=chat_reply("```yaml\nfridge:\n  door: [milk]\n```"))

    client = OpenAICompatClient(
        VLMConfig(base_url="http://vlm.test/v1"), transport=httpx.MockTransport(handler)
    )
    rec = SnapshotReader(client).read(_png(), mode="storage")
    assert modes == ["json_schema", "json_object", "none"]
    assert rec.structured == "none" and rec.repairs  # validated via the repair fallback
    assert rec.snapshot.inventory.items()[0][1].name == "milk"


def test_server_error_raises():
    client = OpenAICompatClient(
        VLMConfig(base_url="http://vlm.test/v1"),
        transport=httpx.MockTransport(lambda r: httpx.Response(500)),
    )
    with pytest.raises(VLMError):
        client.complete("hi", [])


def test_unrepairable_output_raises_with_raw_text():
    reader = SnapshotReader(FakeVLMClient(["Sorry, I can't help with that."]))
    with pytest.raises(SnapshotError) as exc:
        reader.read(_png())
    assert "Sorry" in exc.value.raw_text


def test_prompt_options():
    p = build_prompt("dish", currency="EUR", grounding=False, note="leftovers from Sunday")
    assert "kind='dish'" in p and "EUR" in p and "bbox" not in p and "leftovers" in p
    assert "0-1000" in build_prompt("auto")


def test_image_encoding_downscales():
    url = image_to_data_url(_png(size=(3000, 1000)), max_side=300)
    from base64 import b64decode
    from io import BytesIO

    from PIL import Image

    img = Image.open(BytesIO(b64decode(url.split(",", 1)[1])))
    assert img.size == (300, 100)
    assert image_to_data_url("https://example.org/x.jpg") == "https://example.org/x.jpg"


# ----------------------------------------------------------------- clip path


def _frames(n=12):
    return [np.full((48, 64, 3), i * 10, dtype=np.uint8) for i in range(n)]


def _png(size=(32, 24)):
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_write_clip_without_video_extra(tmp_path):
    from conftest import person

    poses = [[person()] for _ in range(12)]
    rec = write_clip(
        tmp_path,
        "door-000",
        Segment(2, 10),
        _frames(),
        poses,
        64,
        48,
        fps=24,
        n_keyframes=3,
        write_mp4=False,
    )
    assert rec.keyframes == [0, 4, 7] and rec.has_pose and not rec.has_video
    assert len(list((tmp_path / "door-000" / "keyframes").glob("*.jpg"))) == 3
    assert load_clip(tmp_path / "door-000") == rec


def test_clip_reader_and_combined_judgement(tmp_path):
    write_clip(tmp_path, "door-000", Segment(0, 12), _frames(), None, 64, 48, write_mp4=False)
    fake = FakeVLMClient([FAKE_CLIP_REPLY])
    v = ClipReader(fake).judge_clip(tmp_path / "door-000")
    assert (v.action, v.item, v.shelf, v.source) == ("take", "orange juice", "door", "vlm")
    assert fake.calls[0]["n_images"] == 4 and "bbox" in fake.calls[0]["schema"]["properties"]
    ev = v.to_event()
    assert ev.action == "take" and ev.clip_id == "door-000" and ev.source == "vlm"

    p = InteractionJudgement(
        clip_id="door-000", source="pose", action="put", label="drop", confidence=0.6
    )
    c = combine(p, v)
    assert c.source == "combined" and c.action == "unclear" and "pose said put" in c.notes[0]
    agree = combine(p.model_copy(update={"action": "take"}), v)
    assert agree.action == "take" and agree.item == "orange juice" and agree.confidence == 0.6
    assert combine(p, None).action == "put" and combine(p, None).item is None


def test_clip_reader_handles_bad_answers(tmp_path):
    write_clip(tmp_path, "c", Segment(0, 12), _frames(), None, 64, 48, write_mp4=False)
    reply = json.dumps(
        {"action": "TAKE", "item": "milk", "evidence_frame": 9, "bbox": [0.1, 0.1, 0.5, 0.5]}
    )
    j = ClipReader(FakeVLMClient([reply])).judge_clip(tmp_path / "c")
    assert j.action == "take" and j.evidence_frame is None and j.bbox.x1 == 500
    j = ClipReader(FakeVLMClient(["no idea"])).judge_clip(tmp_path / "c")
    assert j.action == "unclear" and "unparseable" in j.notes[0]


def test_judge_clips_writes_comparable_rows(tmp_path):
    from conftest import person

    poses = [[person()] for _ in range(12)]
    for n in range(2):
        write_clip(
            tmp_path, f"door-{n:03d}", Segment(0, 12), _frames(), poses, 64, 48, write_mp4=False
        )

    class FakePose:
        def recognise(self, poses, w, h):
            return "pickup", 5

    out = tmp_path / "judgements.jsonl"
    rows = judge_clips(tmp_path, FakePose(), ClipReader(FakeVLMClient([FAKE_CLIP_REPLY])), out=out)
    assert [(r.clip_id, r.source) for r in rows] == [
        ("door-000", "pose"),
        ("door-000", "vlm"),
        ("door-000", "combined"),
        ("door-001", "pose"),
        ("door-001", "vlm"),
        ("door-001", "combined"),
    ]
    assert all(r.action == "take" for r in rows)
    assert len(out.read_text().splitlines()) == 6


def test_pose_label_mapping():
    assert pose_label_to_action("pickup") == "take"
    assert pose_label_to_action("put something into a bag") == "put"
    assert pose_label_to_action("take off a shoe") == "unclear"
    assert pose_label_to_action(None) == "unclear"
