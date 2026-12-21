"""Pick the sharpest crop of an item across a clip.

The 2024 notebooks scored crops with the variance of the Laplacian and sent the
sharpest one onwards. This is *selection*, not deblurring: aumrie has no deblur
step yet (see README, "What doesn't work yet").
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def _gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114])
    return a


def laplacian_variance(img: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian (same kernel as ``cv2.Laplacian(ksize=1)``)."""
    g = _gray(img)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def sharpest(crops: Sequence[np.ndarray]) -> tuple[int, float]:
    """Index and score of the sharpest crop."""
    if not crops:
        raise ValueError("no crops")
    scores = [laplacian_variance(c) for c in crops]
    i = int(np.argmax(scores))
    return i, scores[i]
