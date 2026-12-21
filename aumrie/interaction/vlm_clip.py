"""VLM path: read a few keyframes of a clip and say what was taken or put back."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..inventory.repair import RepairError, extract_payload, parse_bbox
from ..inventory.schema import BBox
from ..vlm.client import ImageInput, VLMClient
from .clips import clip_keyframe_paths, load_clip
from .judgement import InteractionJudgement


class ClipAnswer(BaseModel):
    """The schema the VLM fills in for one clip (constrained decoding)."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["take", "put", "none", "unclear"]
    item: str | None = Field(default=None, max_length=120)
    shelf: str | None = Field(default=None, max_length=60)
    quantity: float | None = Field(default=None, gt=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence_frame: int | None = Field(
        default=None, ge=0, description="index of the keyframe that shows it best"
    )
    bbox: BBox | None = Field(default=None, description="item box on the evidence frame")


PROMPT = (
    "These {n} frames are in time order from a camera watching a fridge or pantry door. "
    "Someone's hand enters and leaves. Decide whether they TOOK an item out ('take'), "
    "PUT an item in ('put'), did neither ('none'), or it cannot be told ('unclear'). "
    "Name the item with a short generic name, the shelf if visible, and the quantity. "
    "Set evidence_frame to the 0-based index of the frame where the item is clearest"
    "{ground}. Give confidence between 0 and 1. Only report what the frames show."
)
_GROUND = (
    ", and bbox around the item on that frame as integers on a 0-1000 grid "
    "(x0,y0 top-left, x1,y1 bottom-right)"
)


class ClipReader:
    def __init__(self, client: VLMClient, grounding: bool = True):
        self.client = client
        self.grounding = grounding

    def schema(self) -> dict:
        s = ClipAnswer.model_json_schema()
        if not self.grounding:
            s["properties"].pop("bbox", None)
        return s

    def judge_frames(self, clip_id: str, frames: Sequence[ImageInput]) -> InteractionJudgement:
        if not frames:
            raise ValueError(f"clip {clip_id} has no keyframes")
        prompt = PROMPT.format(n=len(frames), ground=_GROUND if self.grounding else "")
        reply = self.client.complete(
            prompt, list(frames), schema=self.schema(), schema_name="aumrie_clip_answer"
        )
        notes: list[str] = []
        try:
            obj = extract_payload(reply.text, notes)
            if isinstance(obj, dict) and "bbox" in obj and obj["bbox"] is not None:
                fixed = parse_bbox(obj["bbox"])
                if fixed != obj["bbox"]:
                    notes.append("normalised bbox" if fixed else "dropped invalid bbox")
                obj["bbox"] = fixed
            if isinstance(obj, dict) and isinstance(obj.get("action"), str):
                obj["action"] = obj["action"].strip().lower()
            ans = ClipAnswer.model_validate(obj)
        except (RepairError, ValueError) as exc:
            return InteractionJudgement(
                clip_id=clip_id,
                source="vlm",
                action="unclear",
                model=reply.model,
                elapsed_s=reply.elapsed_s,
                notes=[f"unparseable VLM answer: {exc}"[:300]],
            )
        if ans.evidence_frame is not None and ans.evidence_frame >= len(frames):
            notes.append("evidence_frame out of range; dropped")
            ans.evidence_frame = None
        return InteractionJudgement(
            clip_id=clip_id,
            source="vlm",
            action=ans.action,
            item=ans.item,
            shelf=ans.shelf,
            quantity=ans.quantity,
            confidence=ans.confidence,
            bbox=ans.bbox,
            evidence_frame=ans.evidence_frame,
            model=reply.model,
            elapsed_s=reply.elapsed_s,
            notes=notes,
        )

    def judge_clip(self, clip_dir: str | Path) -> InteractionJudgement:
        rec = load_clip(clip_dir)
        return self.judge_frames(rec.clip_id, [str(p) for p in clip_keyframe_paths(clip_dir)])
