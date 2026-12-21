"""One judgement format for every interaction path: pose, VLM and combined.

Each path writes one ``InteractionJudgement`` per clip to ``judgements.jsonl``.
Comparing paths on the sealed evaluation set is then a join on ``clip_id``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..inventory.events import InventoryEvent
from ..inventory.schema import BBox

Action = Literal["take", "put", "none", "unclear"]
Source = Literal["pose", "vlm", "combined"]

# PoseC3D checkpoints shipped by pyskl are trained on NTU RGB+D 120, not on
# fridge doors. These NTU-120 classes are the closest proxies; everything else
# maps to "unclear". Treat this as a placeholder until a door-trained model exists.
DEFAULT_POSE_LABEL_MAP: dict[str, Action] = {
    "pickup": "take",
    "take something out of a bag": "take",
    "drop": "put",
    "put something into a bag": "put",
}


class InteractionJudgement(BaseModel):
    clip_id: str
    source: Source
    action: Action
    item: str | None = None
    shelf: str | None = None
    quantity: float | None = Field(default=None, gt=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    bbox: BBox | None = None
    evidence_frame: int | None = None
    label: str | None = Field(default=None, description="raw recogniser label (pose path)")
    model: str | None = None
    elapsed_s: float | None = None
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_event(self, ts: datetime | None = None) -> InventoryEvent | None:
        """An inventory event, if the judgement is actionable (take/put of a named item)."""
        if self.action not in ("take", "put") or not self.item:
            return None
        return InventoryEvent(
            action=self.action,
            item=self.item,
            quantity=self.quantity or 1,
            shelf=self.shelf,
            ts=ts or self.created_at,
            source=self.source,
            clip_id=self.clip_id,
            confidence=self.confidence,
        )


def pose_label_to_action(label: str | None, mapping: dict[str, Action] | None = None) -> Action:
    if not label:
        return "unclear"
    m = mapping or DEFAULT_POSE_LABEL_MAP
    key = label.strip().lower()
    return m.get(key, "unclear")


def combine(
    pose: InteractionJudgement | None, vlm: InteractionJudgement | None
) -> InteractionJudgement:
    """Pose is the trigger, the VLM is the identifier.

    * item, shelf, quantity, bbox: from the VLM.
    * action: the VLM's if it says take/put; else the pose path's.
      If both say take/put and disagree, the result is ``unclear`` with a note.
    """
    if pose is None and vlm is None:
        raise ValueError("nothing to combine")
    clip_id = (vlm or pose).clip_id  # type: ignore[union-attr]
    notes: list[str] = []
    p_act = pose.action if pose else "unclear"
    v_act = vlm.action if vlm else "unclear"
    if v_act in ("take", "put") and p_act in ("take", "put") and v_act != p_act:
        action: Action = "unclear"
        notes.append(f"pose said {p_act}, vlm said {v_act}")
    elif v_act in ("take", "put", "none"):
        action = v_act
    else:
        action = p_act
    confs = [j.confidence for j in (pose, vlm) if j is not None and j.confidence is not None]
    return InteractionJudgement(
        clip_id=clip_id,
        source="combined",
        action=action,
        item=vlm.item if vlm else None,
        shelf=vlm.shelf if vlm else None,
        quantity=vlm.quantity if vlm else None,
        bbox=vlm.bbox if vlm else None,
        evidence_frame=vlm.evidence_frame if vlm else None,
        label=pose.label if pose else None,
        confidence=min(confs) if confs else None,
        model=vlm.model if vlm else None,
        notes=notes,
    )


def write_judgements(path: str | Path, judgements: Iterable[InteractionJudgement]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for j in judgements:
            f.write(j.model_dump_json() + "\n")
    return path


def read_judgements(path: str | Path) -> list[InteractionJudgement]:
    return [
        InteractionJudgement.model_validate(json.loads(line))
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
