"""Move a Spine ROI off the dendrite: the smallest integer translation with zero overlap.

Annotators remove even a 1-2 px overlap of the Spine ROI with the dendritic shaft, and
they keep the ROI shape and size. This module reproduces that rule: if the ROI overlaps the
forbidden mask (shaft ROI and/or RESPAN dendrite), it is translated by the shortest integer
vector that clears the mask (touching is allowed). Ties between equally short moves are
broken by the image intensity inside the moved ROI (stay on the bright spine head).
"""

from __future__ import annotations

import numpy as np


def int_shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Move a 2D array by whole pixels, zero fill."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    dy, dx = int(dy), int(dx)
    ys, yd = (slice(0, max(0, h - dy)), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, max(0, w - dx)), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    if ys.start < ys.stop and xs.start < xs.stop:
        out[yd, xd] = mask[ys, xs]
    return out


def stable_dendrite_mask(masks: list[np.ndarray | None], min_frac: float = 0.5, open_px: int = 1,
                         min_size: int = 30) -> np.ndarray | None:
    """Set-level dendrite mask from per-frame RESPAN dendrite masks (same aligned coordinates).

    The shaft barely moves during a set, while the per-frame RESPAN dendrite class has noise
    fragments in dim frames and thin protrusions into spine necks/heads. Steps:
    1. keep pixels labelled dendrite in at least ``min_frac`` of the frames,
    2. binary opening with a (2*open_px+1) square to cut 1-2 px wide protrusions,
    3. drop connected components smaller than ``min_size`` px.
    """
    from scipy.ndimage import binary_opening, label

    valid = [m > 0 for m in masks if m is not None]
    if not valid:
        return None
    frac = np.mean(np.stack(valid, 0), axis=0)
    out = frac >= min_frac
    if open_px > 0:
        out = binary_opening(out, structure=np.ones((2 * open_px + 1, 2 * open_px + 1), bool))
    lab, n = label(out)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_size
        keep[0] = False
        out = keep[lab]
    return out


def _candidates(max_px: int) -> list[tuple[int, int]]:
    """Integer shifts within max_px, shortest first."""
    c = [(dy, dx) for dy in range(-max_px, max_px + 1) for dx in range(-max_px, max_px + 1)
         if dy * dy + dx * dx <= max_px * max_px]
    return sorted(c, key=lambda v: v[0] * v[0] + v[1] * v[1])


def clearance_shift(roi: np.ndarray, forbidden: np.ndarray | None, image: np.ndarray | None = None,
                    max_px: int = 6) -> tuple[int, int, str]:
    """Shortest integer (dy, dx) that moves ``roi`` off ``forbidden``.

    Args:
        roi: Boolean ROI mask (2D).
        forbidden: Boolean mask the ROI must not overlap (2D), or None.
        image: Optional intensity image for tie-breaking (higher sum inside the ROI wins).
        max_px: Largest move considered.

    Returns:
        (dy, dx, status) with status "clear" (no overlap, no move), "moved", or
        "no_solution" (no clear position within max_px; (0, 0) is returned).
    """
    roi = roi > 0
    if forbidden is None or not roi.any():
        return 0, 0, "clear"
    forbidden = forbidden > 0
    if not (roi & forbidden).any():
        return 0, 0, "clear"
    best, best_d2, best_score = None, None, None
    for dy, dx in _candidates(max_px):
        d2 = dy * dy + dx * dx
        if best_d2 is not None and d2 > best_d2:
            break
        moved = int_shift(roi, dy, dx)
        if moved.sum() < roi.sum():  # pushed out of the image
            continue
        if (moved & forbidden).any():
            continue
        score = float(image[moved].sum()) if image is not None else 0.0
        if best is None or score > best_score:
            best, best_d2, best_score = (dy, dx), d2, score
    if best is None:
        return 0, 0, "no_solution"
    return best[0], best[1], "moved"
