from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
W, H = 640, 480


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


def person(wrist_xy=None, wrist_score=0.1, elbow_score=0.1) -> np.ndarray:
    """A COCO-17 skeleton in pixels. Arms hidden unless ``wrist_xy`` is given."""
    kp = np.zeros((17, 3))
    kp[:, 0], kp[:, 1], kp[:, 2] = 0.75 * W, 0.3 * H, 0.9  # body, top-right, visible
    kp[[7, 8], 2] = elbow_score
    kp[[9, 10], 2] = wrist_score
    if wrist_xy is not None:
        kp[[9, 10], 0] = wrist_xy[0] * W
        kp[[9, 10], 1] = wrist_xy[1] * H
        kp[[9, 10], 2] = 0.9
        kp[[7, 8], 2] = 0.9
    return kp


def idle(n: int) -> list[list[np.ndarray]]:
    return [[person()] for _ in range(n)]


def reach(n: int, xy=(0.3, 0.6)) -> list[list[np.ndarray]]:
    return [[person(wrist_xy=xy)] for _ in range(n)]


def empty(n: int) -> list[list[np.ndarray]]:
    return [[] for _ in range(n)]
