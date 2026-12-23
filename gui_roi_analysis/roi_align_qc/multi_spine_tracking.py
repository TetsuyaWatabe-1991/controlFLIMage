"""Track every RESPAN-detected spine of a set jointly, then follow the uncaged one.

The current tracker (respan_tracked_spine_roi.track_frames) follows only the uncaged spine
with a nearest-candidate rule, so it can jump to a neighbour when the uncaged head moves,
and it starts from the detection nearest to the uncaging point, which lies ~0.8 um beyond
the head. Here:

1. All detections of all pre/post frames are put into common (registered) coordinates.
2. Frames are linked with a global one-to-one assignment (Hungarian) between active tracks
   and detections, Trackmate-style, with gap closing over up to ``max_gap`` missed frames.
   A neighbour keeps its own track, so the target cannot take its place.
3. The target track is the one through the detection nearest to the target-spine head
   stored in the uncaging ``.ini`` (common coordinates) on the reference (last pre) frame.
4. The target position in frames where its track has no detection is interpolated.

All coordinates are (z, y, x) in pixels of the full frame; distances are converted with
``xy_um`` and ``z_weight_um`` (um per z slice used in the link cost; z is less reliable).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_LINK_UM = 1.0      # largest frame-to-frame move of one spine (about the spine spacing)
MAX_DZ = 3             # largest z change (slices) of one link, as in respan_tracked_spine_roi
MAX_GAP = 2            # frames a track may miss and still be continued
GAP_EXTRA_UM = 0.3     # extra allowed distance per missed frame
Z_WEIGHT_UM = 0.3      # um per z slice in the link distance
ANCHOR_MAX_UM = 0.8    # target detection must be this close to the ini head position
AMBIGUOUS_RATIO = 1.5  # second candidate closer than ratio * nearest -> ambiguous target
AMBIGUOUS_MARGIN_UM = 0.3  # ... or closer than nearest + this margin (both near the anchor)


@dataclass
class Track:
    """One spine followed over frames: frame index -> detection index."""

    track_id: int
    det_of_frame: dict[int, int] = field(default_factory=dict)

    @property
    def last_frame(self) -> int:
        return max(self.det_of_frame)


def _dist_um(a: np.ndarray, b: np.ndarray, xy_um: float, z_weight_um: float) -> np.ndarray:
    """Pairwise distance (um) between (n, 3) and (m, 3) zyx pixel arrays."""
    dz = (a[:, None, 0] - b[None, :, 0]) * z_weight_um
    dy = (a[:, None, 1] - b[None, :, 1]) * xy_um
    dx = (a[:, None, 2] - b[None, :, 2]) * xy_um
    return np.sqrt(dz * dz + dy * dy + dx * dx)


def link_tracks(dets: list[np.ndarray], xy_um: float, max_link_um: float = MAX_LINK_UM,
                max_gap: int = MAX_GAP, gap_extra_um: float = GAP_EXTRA_UM,
                z_weight_um: float = Z_WEIGHT_UM, max_dz: float | None = MAX_DZ,
                squared: bool = True) -> list[Track]:
    """Link detections of consecutive frames into tracks by global assignment.

    Args:
        dets: Per frame, an (n_t, 3) array of zyx positions in common coordinates.
        xy_um: um per pixel in x/y.
        max_dz: Largest z difference (slices) of a link, None for no limit.
        squared: Minimise the sum of squared distances (Trackmate LAP) instead of distances;
            squared costs favour several small moves over one large one in crowded fields.

    Returns:
        Tracks (each detection belongs to exactly one track).
    """
    tracks: list[Track] = []
    last_pos: dict[int, np.ndarray] = {}
    for t, d in enumerate(dets):
        d = np.asarray(d, dtype=float).reshape(-1, 3)
        active = [tr for tr in tracks if t - tr.last_frame <= max_gap + 1]
        assigned = set()
        if active and len(d):
            pos = np.stack([last_pos[tr.track_id] for tr in active])
            cost = _dist_um(pos, d, xy_um, z_weight_um)
            gaps = np.array([t - tr.last_frame - 1 for tr in active])
            limit = max_link_um + gap_extra_um * gaps
            ok = cost <= limit[:, None]
            if max_dz is not None:
                ok &= np.abs(pos[:, None, 0] - d[None, :, 0]) <= max_dz
            big = 1e6
            masked = np.where(ok, cost * cost if squared else cost, big)
            rows, cols = linear_sum_assignment(masked)
            for r, cidx in zip(rows, cols):
                if masked[r, cidx] >= big:
                    continue
                active[r].det_of_frame[t] = int(cidx)
                last_pos[active[r].track_id] = d[cidx]
                assigned.add(int(cidx))
        for j in range(len(d)):
            if j in assigned:
                continue
            tr = Track(track_id=len(tracks), det_of_frame={t: j})
            tracks.append(tr)
            last_pos[tr.track_id] = d[j]
    return tracks


def choose_target(tracks: list[Track], dets: list[np.ndarray], ref_frame: int, anchor_zyx: np.ndarray,
                  xy_um: float) -> tuple[Track | None, dict]:
    """Track whose reference-frame detection is nearest (in x/y) to the anchor head position."""
    d = np.asarray(dets[ref_frame], dtype=float).reshape(-1, 3)
    info = dict(anchor_d1_um=float("nan"), anchor_d2_um=float("nan"), ambiguous=False, status="no_detection")
    if not len(d):
        return None, info
    dist = np.hypot(d[:, 1] - anchor_zyx[1], d[:, 2] - anchor_zyx[2]) * xy_um
    order = np.argsort(dist)
    info["anchor_d1_um"] = float(dist[order[0]])
    if len(order) > 1:
        info["anchor_d2_um"] = float(dist[order[1]])
        d1, d2 = float(dist[order[0]]), float(dist[order[1]])
        info["ambiguous"] = bool(d2 < max(AMBIGUOUS_RATIO * d1, d1 + AMBIGUOUS_MARGIN_UM) and d2 < ANCHOR_MAX_UM)
    if dist[order[0]] > ANCHOR_MAX_UM:
        info["status"] = "anchor_far"
        return None, info
    det = int(order[0])
    target = next((tr for tr in tracks if tr.det_of_frame.get(ref_frame) == det), None)
    info["status"] = "ok" if target is not None else "no_track"
    return target, info


def stitch_target(target: Track, tracks: list[Track], dets: list[np.ndarray], xy_um: float,
                  max_link_um: float = MAX_LINK_UM, gap_extra_um: float = GAP_EXTRA_UM,
                  z_weight_um: float = Z_WEIGHT_UM, max_link_cap_um: float = 2.5) -> tuple[Track, int]:
    """Join the target with tracks that start after it ends (or end before it starts).

    A spine may be missed by RESPAN for more frames than the linker's gap closing allows; its
    later detections then form a new track. Here the target is extended forward (and backward)
    with the nearest such track whose first (last) detection lies within
    min(max_link_um + gap_extra_um * gap, max_link_cap_um) of the target's end (start), as long
    as that track does not overlap the target in time. Returns (merged track, number of joins).
    """
    merged = Track(track_id=target.track_id, det_of_frame=dict(target.det_of_frame))
    used = {target.track_id}
    joins = 0

    def pos(tr: Track, t: int) -> np.ndarray:
        return np.asarray(dets[t], dtype=float).reshape(-1, 3)[tr.det_of_frame[t]]

    for direction in (+1, -1):
        while True:
            edge = max(merged.det_of_frame) if direction > 0 else min(merged.det_of_frame)
            p_edge = pos(merged, edge)
            best, best_d = None, None
            for tr in tracks:
                if tr.track_id in used:
                    continue
                frames = sorted(tr.det_of_frame)
                if direction > 0 and frames[0] <= edge or direction < 0 and frames[-1] >= edge:
                    continue
                t_join = frames[0] if direction > 0 else frames[-1]
                gap = abs(t_join - edge) - 1
                limit = min(max_link_um + gap_extra_um * gap, max_link_cap_um)
                d = float(_dist_um(p_edge[None], pos(tr, t_join)[None], xy_um, z_weight_um)[0, 0])
                if d <= limit and (best_d is None or d < best_d):
                    best, best_d = tr, d
            if best is None:
                break
            merged.det_of_frame.update(best.det_of_frame)
            used.add(best.track_id)
            joins += 1
    return merged, joins


def target_positions(target: Track, dets: list[np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Per-frame zyx of the target (common coordinates); missing frames interpolated/held."""
    n = len(dets)
    seen = sorted(target.det_of_frame)
    obs = {t: np.asarray(dets[t], dtype=float).reshape(-1, 3)[target.det_of_frame[t]] for t in seen}
    out = np.zeros((n, 3))
    status = []
    for t in range(n):
        if t in obs:
            out[t] = obs[t]
            status.append("tracked")
            continue
        before = [s for s in seen if s < t]
        after = [s for s in seen if s > t]
        if before and after:
            a, b = before[-1], after[0]
            w = (t - a) / (b - a)
            out[t] = (1 - w) * obs[a] + w * obs[b]
            status.append("interpolated")
        else:
            out[t] = obs[before[-1]] if before else obs[after[0]]
            status.append("held")
    return out, status
