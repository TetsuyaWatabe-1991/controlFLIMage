"""Classify manual Spine ROI edits against the RESPAN-tracked auto ROI.

For every set whose ``<base>_Spine_roi_mask.tif`` was edited after the RESPAN tracking
prefill (``respan_tracked_spine_roi``), the auto ROI is rebuilt in memory with the same
functions (nothing is written next to the data), and every pre/post frame is compared
with the manual ROI. Each frame and each set gets a failure category:

* ``wrong_pick``  - already on the first pre frame the manual ROI is far from the auto ROI,
  and the manual ROI is closer to the uncaging point: the tracker started on another detection.
* ``uncaging_off`` - same, but the manual ROI is not closer to the uncaging point: the uncaging
  position itself was away from the spine the annotator chose.
* ``swap``        - on a later frame the manual ROI sits on a different RESPAN-detected
  spine than the one the tracker followed.
* ``lost``        - RESPAN lost the spine on that frame (ROI carried by the global shift)
  and the annotator moved it by more than the small-move limit.
* ``split_det``   - like ``swap``, but the two detections are closer than SWAP_MIN_SEP_UM:
  RESPAN split one spine into two heads and the tracker followed the off-centre one.
* ``shaft_away``  - the manual ROI overlaps the DendriticShaft ROI or the RESPAN dendrite less
  than the auto ROI, or was moved mainly away from the dendrite.
* ``shaft_toward``- moved mainly toward the dendrite (e.g. the head collapsed onto the shaft).
* ``large_other`` - moved by more than the small-move limit, no reason found above.
* ``noise``       - small move (<= SMALL_MOVE_UM).
* ``shape_only``  - same position, different shape.
* ``unchanged``   - identical to the auto ROI.

The position of a frame is the best-overlap translation of the auto ROI onto the manual ROI,
so a redrawn shape alone is not a move. The shape is reported separately per set
(``shape_redrawn``, ``area_ratio_manual_auto``, ``shaft_side_trim_px`` < 0 when the removed
pixels lie closer to the shaft than the kept ones).

The set category is the first category in SET_PRIORITY that occurs in any pre/post frame
(``wrong_pick`` / ``uncaging_off`` only from the first pre frame).

Unedited sets of the same sessions are rebuilt too (``--check-unedited N``) and compared
with the SHA1 stored in ``_source.json`` to show how faithfully the rebuild reproduces the
prefill that the annotator saw.

Sessions that the user keeps unreviewed as a blind test set are never read here
(HELD_OUT_SESSIONS).

Outputs (data side, never beside this script):
    G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/
        per_frame.csv, per_set.csv, summary_by_session.csv, summary.txt,
        rebuild_check.csv

Usage:
    python classify_manual_roi_edits.py
    python classify_manual_roi_edits.py --sessions G:/ImagingData/Tetsuya/20261117/auto1 --check-unedited 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

REVIEWED_SESSIONS: list[str] = [
    r"G:\ImagingData\Tetsuya\20260929\auto1",
    r"G:\ImagingData\Tetsuya\20261001\auto1",
    r"G:\ImagingData\Tetsuya\20261002\auto1",
    r"G:\ImagingData\Tetsuya\20261002\auto2",
    r"G:\ImagingData\Tetsuya\20261005\auto2",
    r"G:\ImagingData\Tetsuya\20261007\auto1",
    r"G:\ImagingData\Tetsuya\20261007\auto2",
    r"G:\ImagingData\Tetsuya\20261015\auto1",
    r"G:\ImagingData\Tetsuya\20261024\auto1",
    r"G:\ImagingData\Tetsuya\20261029\auto1",
    r"G:\ImagingData\Tetsuya\20261117\auto1",
    r"G:\ImagingData\Tetsuya\20261120\auto1",
    r"G:\ImagingData\Tetsuya\20261128\auto1",
    r"G:\ImagingData\Tetsuya\20261203\auto1",
]
# Not reviewed yet; kept untouched as a blind test set for a future ROI method.
HELD_OUT_SESSIONS: list[str] = [
    r"G:\ImagingData\Tetsuya\20261030\auto1",
    r"G:\ImagingData\Tetsuya\20261030\auto2",
    r"G:\ImagingData\Tetsuya\20261031\auto2",
    r"G:\ImagingData\Tetsuya\20261102\auto1",
]
DENDRITE_LABEL = 2  # respan_mushroom_core.DENDRITE_LABEL_VALUE
DEFAULT_OUT = r"G:\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy"

SMALL_MOVE_UM = 0.35     # moves up to this (about 2 px diagonal at zoom 14) are annotator noise
AWAY_FRACTION = 0.5      # a move is away from / toward the dendrite when that component is >= this fraction
DET_MATCH_UM = 0.6       # a manual ROI centroid "sits on" a detected spine within this distance
WRONG_SITE_UM = 0.6      # first-pre-frame offset that marks a wrong initial site
PREFILL_D1_SHAFT_MODE = "none"  # "none" | "perframe"; see prefill_params
SWAP_MIN_SEP_UM = 0.8   # two RESPAN detections closer than this are one spine split in two
SET_PRIORITY = ["swap", "lost", "split_det", "shaft_away", "shaft_toward", "large_other", "noise", "shape_only",
                "unchanged"]
SHAPE_REDRAWN_MIN_PX = 3  # set-level: manual shape differs from auto by more than this many pixels


# --------------------------------------------------------------------------- pure logic
def centroid(mask: np.ndarray) -> tuple[float, float]:
    """Centroid (y, x) of a boolean mask; NaN when empty."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return float("nan"), float("nan")
    return float(ys.mean()), float(xs.mean())


def int_shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Move a 2D mask by whole pixels, zero fill."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    dy, dx = int(dy), int(dx)
    ys, yd = (slice(0, max(0, h - dy)), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, max(0, w - dx)), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    if ys.start < ys.stop and xs.start < xs.stop:
        out[yd, xd] = mask[ys, xs]
    return out


def is_pure_translation(auto: np.ndarray, manual: np.ndarray) -> bool:
    """True when ``manual`` is ``auto`` moved by the rounded centroid difference."""
    if not auto.any() or not manual.any():
        return False
    (ay, ax), (my, mx) = centroid(auto), centroid(manual)
    return bool(np.array_equal(int_shift(auto, round(my - ay), round(mx - ax)), manual))


def best_shift(auto: np.ndarray, manual: np.ndarray, max_px: int = 15) -> tuple[int, int, float]:
    """Integer (dy, dx) of the auto ROI that overlaps the manual ROI best (IoU), shape ignored.

    Ties are broken by the smaller move. Returns (dy, dx, iou).
    """
    if not auto.any() or not manual.any():
        return 0, 0, 0.0
    (ay, ax), (my, mx) = centroid(auto), centroid(manual)
    cy, cx = int(round(my - ay)), int(round(mx - ax))
    best = (-1.0, 0.0, 0, 0)
    for dy in range(cy - 4, cy + 5):
        for dx in range(cx - 4, cx + 5):
            if abs(dy) > max_px or abs(dx) > max_px:
                continue
            moved = int_shift(auto, dy, dx)
            inter = int((moved & manual).sum())
            union = int((moved | manual).sum())
            iou = inter / union if union else 0.0
            key = (iou, -float(np.hypot(dy, dx)))
            if key > best[:2]:
                best = (iou, -float(np.hypot(dy, dx)), dy, dx)
    return best[2], best[3], best[0]


def min_dist_to(mask: np.ndarray, target: np.ndarray | None) -> float:
    """Smallest pixel distance from ``mask`` to ``target`` (0 when they overlap); NaN if unknown."""
    if target is None or not target.any() or not mask.any():
        return float("nan")
    from scipy.ndimage import distance_transform_edt

    return float(distance_transform_edt(~target)[mask].min())


def nearest(points: np.ndarray, y: float, x: float) -> tuple[int | None, float]:
    """Index and distance (px) of the point nearest to (y, x); (None, inf) when empty."""
    if points is None or len(points) == 0 or not np.isfinite(y):
        return None, float("inf")
    d = np.hypot(points[:, 0] - y, points[:, 1] - x)
    i = int(np.argmin(d))
    return i, float(d[i])


def frame_features(auto: np.ndarray, manual: np.ndarray, shaft: np.ndarray | None,
                   dets_yx: np.ndarray, target_idx: int | None, xy_um: float,
                   dendrite: np.ndarray | None = None) -> dict:
    """Compare one frame's auto and manual ROI (GUI coordinates).

    The position change is the best-overlap translation of the auto ROI onto the manual
    ROI (best_shift), so a redrawn shape alone does not count as a move.
    """
    auto, manual = auto > 0, manual > 0
    (ay, ax), (my, mx) = centroid(auto), centroid(manual)
    dy, dx, iou_shifted = best_shift(auto, manual)
    move_px = float(np.hypot(dy, dx)) if auto.any() and manual.any() else float("nan")
    moved_auto = int_shift(auto, dy, dx)
    sh_mask = shaft > 0 if shaft is not None else None
    if target_idx is None:
        auto_det, _ = nearest(dets_yx, ay, ax)
    else:
        auto_det = target_idx
    man_det, man_det_d = nearest(dets_yx, my, mx)
    if man_det_d * xy_um > DET_MATCH_UM:
        man_det = None
    sep_um = float("nan")
    if man_det is not None and auto_det is not None and len(dets_yx):
        sep_um = float(np.hypot(*(dets_yx[man_det] - dets_yx[auto_det]))) * xy_um
    sh = sh_mask
    # Whole dendrite (RESPAN class label), not only the local DendriticShaft ROI.
    dend = dendrite > 0 if dendrite is not None and dendrite.any() else None
    dend_c_auto = dend_c_man = float("nan")
    if dend is not None and auto.any() and manual.any():
        from scipy.ndimage import distance_transform_edt

        ddist = distance_transform_edt(~dend)
        h, w = dend.shape
        dend_c_auto = float(ddist[min(h - 1, int(round(ay))), min(w - 1, int(round(ax)))]) * xy_um
        dend_c_man = float(ddist[min(h - 1, int(round(my))), min(w - 1, int(round(mx)))]) * xy_um
    # Shape change, judged after the best translation: where were pixels removed / added?
    removed = moved_auto & ~manual
    added = manual & ~moved_auto
    shaft_side_trim = float("nan")
    if sh is not None and sh.any() and removed.any() and (moved_auto & manual).any():
        from scipy.ndimage import distance_transform_edt

        dist = distance_transform_edt(~sh)
        shaft_side_trim = float(dist[removed].mean() - dist[moved_auto & manual].mean())
    return dict(
        identical=bool(np.array_equal(auto, manual)),
        move_um=move_px * xy_um,
        dy_px=dy, dx_px=dx,
        centroid_move_um=float(np.hypot(my - ay, mx - ax)) * xy_um,
        iou_shifted=iou_shifted,
        pure=bool(np.array_equal(moved_auto, manual)),
        area_auto=int(auto.sum()), area_manual=int(manual.sum()),
        n_removed=int(removed.sum()), n_added=int(added.sum()),
        shaft_ov_auto=int((auto & sh).sum()) if sh is not None else -1,
        shaft_ov_manual=int((manual & sh).sum()) if sh is not None else -1,
        shaft_dist_auto_um=min_dist_to(auto, sh) * xy_um,
        shaft_dist_manual_um=min_dist_to(manual, sh) * xy_um,
        shaft_side_trim_px=shaft_side_trim,
        dend_ov_auto=int((auto & dend).sum()) if dend is not None else -1,
        dend_ov_manual=int((manual & dend).sum()) if dend is not None else -1,
        dend_cdist_auto_um=dend_c_auto, dend_cdist_manual_um=dend_c_man,
        away_um=dend_c_man - dend_c_auto,
        n_dets=int(len(dets_yx)), auto_det=auto_det, manual_det=man_det,
        det_sep_um=sep_um,
    )


def _det_or_none(v) -> int | None:
    """Detection index from a dict or a CSV row (NaN means none)."""
    if v is None:
        return None
    try:
        return None if not np.isfinite(float(v)) else int(v)
    except (TypeError, ValueError):
        return None


def classify_frame(f: dict, status: str) -> str:
    """Position category of one pre/post frame from frame_features() and the tracker status.

    The shape is judged separately per set (see analyse_set); here only the position counts.
    """
    if f["identical"]:
        return "unchanged"
    big = not (f["move_um"] <= SMALL_MOVE_UM)
    man_det, auto_det = _det_or_none(f["manual_det"]), _det_or_none(f["auto_det"])
    if big and man_det is not None and auto_det is not None and man_det != auto_det:
        sep = f.get("det_sep_um", float("nan"))
        return "swap" if not (sep < SWAP_MIN_SEP_UM) else "split_det"
    if big and status != "tracked":
        return "lost"
    if f["shaft_ov_auto"] > 0 and f["shaft_ov_manual"] < f["shaft_ov_auto"]:
        return "shaft_away"
    d_auto, d_man = f.get("dend_ov_auto", -1), f.get("dend_ov_manual", -1)
    if d_auto is not None and d_auto > 0 and d_man < d_auto:
        return "shaft_away"
    away = f.get("away_um", float("nan"))
    if big and np.isfinite(away) and away >= AWAY_FRACTION * f["move_um"]:
        return "shaft_away"
    if big and np.isfinite(away) and away <= -AWAY_FRACTION * f["move_um"]:
        return "shaft_toward"
    if big:
        return "large_other"
    if f["move_um"] > 0:
        return "noise"
    return "shape_only"


def classify_set(frame_cats: list[str], first_pre_move_um: float,
                 unc_dist_auto_um: float = float("nan"), unc_dist_manual_um: float = float("nan")) -> str:
    """Set category: wrong site from the first pre frame, else the highest-priority frame category.

    A wrong site is ``wrong_pick`` when the manual ROI is closer to the uncaging point than the
    auto ROI (the uncaging point was right, the tracker started on another detection), and
    ``uncaging_off`` otherwise (the uncaging point itself is away from the spine the annotator chose).
    """
    if np.isfinite(first_pre_move_um) and first_pre_move_um > WRONG_SITE_UM:
        if np.isfinite(unc_dist_auto_um) and np.isfinite(unc_dist_manual_um) and unc_dist_manual_um < unc_dist_auto_um:
            return "wrong_pick"
        return "uncaging_off"
    present = set(frame_cats)
    for cat in SET_PRIORITY:
        if cat in present:
            return cat
    return "unchanged"


# --------------------------------------------------------------------------- data access
def _is_true(v) -> bool:
    return v is True or v == 1 or str(v).strip().lower() in ("true", "1", "1.0")


def _read_stack(path: Path) -> np.ndarray:
    a = tifffile.imread(str(path)) > 0
    return a[None] if a.ndim == 2 else a


def prefill_params(source: str | None) -> tuple[int, str]:
    """(ROI dilation px, shaft mode) of the respan_tracked_spine_roi version named in _source.json.

    ``respan_tracked_lastpre_d1`` (until mid-October 2026, commit 5cf489c) dilated the RESPAN
    outline by 1 px; its shaft handling is given by PREFILL_D1_SHAFT_MODE (checked against
    unedited sets). ``..._d0_noshaftref`` trims the shaft of the reference frame once.
    """
    s = str(source or "")
    dilate = 1 if "_d1" in s else 0
    if "noshaftref" in s:
        return dilate, "ref"
    return dilate, PREFILL_D1_SHAFT_MODE


def rebuild_set(sdf: pd.DataFrame, records: list, session: Path, tiff: Path,
                source: str | None = None, override: tuple[int, str] | None = None) -> dict:
    """Rebuild the RESPAN-tracked Spine stack of one set in memory (mirrors apply_tracked_spine_rois).

    ``source`` is the prefill version from ``_source.json`` (selects the dilation and shaft
    handling of that version); ``override`` = (dilate_px, shaft_mode) forces them.
    """
    import respan_tracked_spine_roi as rts
    from gui_roi_respan_seg_masks import match_uncaging_record_for_set

    rec = match_uncaging_record_for_set(sdf, records)
    if rec is None:
        return dict(error="no uncaging record")
    roots = [session / "respan_track_queue", session / "respan_online_queue"]
    src = rts.load_track_source(rec.flim_path, roots)
    if src is None or not src["dir_of"]:
        return dict(error="no tracking source")
    info, crops = src["info"], src["crops"]
    rows = {st: rts._rows(Path(d) / "run", st, crops[st]["y0"], crops[st]["x0"]) for st, d in src["dir_of"].items()}
    tr = rts.track_source(src)
    picks = tr["picks"]
    base = tiff.stem
    frame_info = pd.read_csv(tiff.with_name(f"{base}_frame_info.csv"))
    by_base = {os.path.basename(p["flim"]).lower(): p for p in picks}
    pre_names = [str(f).lower() for f in frame_info[frame_info.phase == "pre"].filename]
    ref = next((by_base[n] for n in reversed(pre_names) if n in by_base and by_base[n]["status"] == "tracked"), None)
    if ref is None:
        return dict(error="spine not found in any pre frame")
    dilate_px, shaft_mode = prefill_params(source)
    if override is not None:
        dilate_px, shaft_mode = override
    saved = rts.ROI_DILATE_PX
    rts.ROI_DILATE_PX = dilate_px
    try:
        ref_roi = rts.reference_roi(Path(ref["job_dir"]), ref, tr["xy_um"])
    finally:
        rts.ROI_DILATE_PX = saved
    shaft_path = tiff.with_name(f"{base}_DendriticShaft_roi_mask.tif")
    shaft = _read_stack(shaft_path) if shaft_path.exists() else None
    if shaft_mode == "ref" and shaft is not None:
        fnames = [str(f).lower() for f in frame_info.filename]
        ref_i = fnames.index(os.path.basename(ref["flim"]).lower())
        if ref_i < len(shaft) and shaft[ref_i].shape == ref_roi.shape:
            fr = frame_info.iloc[ref_i]
            ref_roi, _ = rts.trim_reference_roi(ref_roi, shaft[ref_i].astype(np.uint8), int(fr.shift_y), int(fr.shift_x))
    stack, notes = rts.build_type_a_stack(picks, ref, ref_roi, frame_info)
    if shaft_mode == "perframe" and shaft is not None and shaft.shape == stack.shape:
        stack, _ = rts.subtract_shaft(stack, shaft.astype(np.uint8))
    dend = {}
    for p in picks:
        jd = p.get("job_dir")
        if jd is None:
            continue
        lab_path = Path(jd) / "run" / "Validation_Data" / "Segmentation_Labels" / f"{p['crop_stem']}.tif"
        if lab_path.exists():
            lab = tifffile.imread(str(lab_path))
            lab = lab[None] if lab.ndim == 2 else lab
            dend[p["crop_stem"]] = (np.any(lab == DENDRITE_LABEL, axis=0), int(p["y0"]), int(p["x0"]),
                                    tuple(p["full_shape_yx"]))
    return dict(stack=stack > 0, notes=notes, picks=by_base, rows=rows, frame_info=frame_info, dend=dend,
                shaft=shaft, xy_um=tr["xy_um"], rec=rec, info=info, sha=rts._sha(stack > 0))


def gui_dendrite(dend: dict, pick: dict | None, fr, shape: tuple[int, int]) -> np.ndarray | None:
    """RESPAN dendrite mask (Z MIP of the crop) of one frame in GUI coordinates."""
    if pick is None or pick["crop_stem"] not in dend:
        return None
    crop, y0, x0, full_shape = dend[pick["crop_stem"]]
    full = np.zeros(full_shape, bool)
    h, w = min(crop.shape[0], full.shape[0] - y0), min(crop.shape[1], full.shape[1] - x0)
    full[y0:y0 + h, x0:x0 + w] = crop[:h, :w]
    full = int_shift(full, int(fr.shift_y), int(fr.shift_x))
    if full.shape != tuple(shape):
        return None
    return full


def _gui_dets(pick: dict | None, rows: dict, fr) -> tuple[np.ndarray, int | None]:
    """All RESPAN spines of one frame in GUI coordinates, and the index of the tracked one."""
    if pick is None:
        return np.zeros((0, 2)), None
    rr = rows.get(pick["crop_stem"], [])
    dets = np.array([[r["y"] + int(fr.shift_y), r["x"] + int(fr.shift_x)] for r in rr], dtype=float).reshape(-1, 2)
    target = None
    if pick.get("row") is not None:
        sid = str(pick["row"].get("spine_id"))
        target = next((i for i, r in enumerate(rr) if str(r.get("spine_id")) == sid), None)
    return dets, target


def iter_session_sets(session: Path):
    """Yield (group, set_label, set_df, tiff_path, records) for every set of a session."""
    from gui_roi_respan_seg_masks import highmag_savefolder_from_filepath_without_number
    from respan_uncaging_log import parse_uncaging_records

    df = pd.read_pickle(session / "combined_df_respan.pkl")
    for fp_wo, fdf in df.groupby("filepath_without_number", sort=False):
        hdir = highmag_savefolder_from_filepath_without_number(str(fp_wo))
        if not os.path.isdir(hdir):
            hdir = str(session / Path(hdir).name)
        try:
            records = parse_uncaging_records(hdir)
        except Exception:  # noqa: BLE001
            records = []
        for (grp, sl), sdf in fdf.groupby(["group", "nth_set_label"], sort=False):
            if not np.isfinite(sl) or sl < 0:
                continue
            tiff = None
            for col in ("after_align_full_save_path", "after_align_save_path"):
                if col in sdf.columns and isinstance(sdf[col].iloc[0], str):
                    cand = session / "tif" / os.path.basename(sdf[col].iloc[0])
                    if cand.exists():
                        tiff = cand
                        break
            yield str(grp), int(sl), sdf, tiff, records


def analyse_set(session: Path, grp: str, sl: int, sdf: pd.DataFrame, tiff: Path, records: list,
                manual: np.ndarray, source: str | None = None) -> tuple[list[dict], dict]:
    """Per-frame rows and the per-set row of one edited set."""
    rb = rebuild_set(sdf, records, session, tiff, source=source)
    set_row = dict(session=str(session), group=grp, set_label=sl, tiff=str(tiff))
    if "error" in rb:
        set_row.update(category="rebuild_failed", note=rb["error"])
        return [], set_row
    auto, fi, xy_um = rb["stack"], rb["frame_info"], rb["xy_um"]
    n = min(len(auto), len(manual), len(fi))
    shaft = rb["shaft"]
    frames, cats, first_pre_move = [], [], float("nan")
    last_pre_i = max((i for i in range(n) if str(fi.phase.iloc[i]).lower() == "pre"), default=None)
    unc_edited = 0
    for i in range(n):
        fr = fi.iloc[i]
        phase = str(fr.phase).lower()
        if phase.startswith("unc"):
            unc_edited += int(not np.array_equal(auto[i], manual[i]))
            continue
        pick = rb["picks"].get(str(fr.filename).lower())
        dets, target = _gui_dets(pick, rb["rows"], fr)
        sh = shaft[i] if shaft is not None and i < len(shaft) else None
        f = frame_features(auto[i], manual[i], sh, dets, target, xy_um,
                           dendrite=gui_dendrite(rb["dend"], pick, fr, auto[i].shape))
        status = pick["status"] if pick is not None else "no pick"
        cat = classify_frame(f, status)
        if phase == "pre" and not np.isfinite(first_pre_move):
            first_pre_move = f["move_um"]
        frames.append(dict(session=str(session), group=grp, set_label=sl, frame=i, phase=phase,
                           filename=fr.filename, status=status, category=cat, **f))
        cats.append(cat)
    # Distance of the ROI to the uncaging point on the last pre frame (GUI coordinates).
    unc_auto_um = unc_man_um = float("nan")
    if last_pre_i is not None:
        fr = fi.iloc[last_pre_i]
        uy = float(rb["info"]["uncaging_y_pix"]) + int(fr.shift_y)
        ux = float(rb["info"]["uncaging_x_pix"]) + int(fr.shift_x)
        ay, ax = centroid(auto[last_pre_i])
        my, mx = centroid(manual[last_pre_i])
        unc_auto_um = float(np.hypot(ay - uy, ax - ux)) * xy_um
        unc_man_um = float(np.hypot(my - uy, mx - ux)) * xy_um
    counts = pd.Series(cats).value_counts().to_dict()
    moves = [f["move_um"] for f in frames if np.isfinite(f["move_um"])]
    shape_px = np.array([f["n_removed"] + f["n_added"] for f in frames], dtype=float)
    ratios = np.array([f["area_manual"] / f["area_auto"] for f in frames if f["area_auto"] > 0])
    trims = np.array([f["shaft_side_trim_px"] for f in frames], dtype=float)
    areas_manual = np.array([f["area_manual"] for f in frames], dtype=float)
    set_row.update(
        shape_redrawn=bool(len(shape_px) and np.median(shape_px) > SHAPE_REDRAWN_MIN_PX),
        area_ratio_manual_auto=float(np.median(ratios)) if len(ratios) else float("nan"),
        manual_area_cv=float(areas_manual.std() / areas_manual.mean()) if len(areas_manual) and areas_manual.mean() else float("nan"),
        shaft_side_trim_px=float(np.nanmedian(trims)) if np.isfinite(trims).any() else float("nan"),
        min_shaft_dist_auto_um=float(np.nanmin([f["shaft_dist_auto_um"] for f in frames])) if frames else float("nan"),
        category=classify_set(cats, first_pre_move, unc_auto_um, unc_man_um), n_frames=len(frames),
        n_unc_frames_edited=unc_edited, first_pre_move_um=first_pre_move,
        max_move_um=max(moves) if moves else float("nan"),
        n_lost_frames=sum(f["status"] != "tracked" for f in frames),
        unc_dist_auto_um=unc_auto_um, unc_dist_manual_um=unc_man_um,
        xy_um=xy_um, **{f"n_{c}": int(counts.get(c, 0)) for c in SET_PRIORITY if c != "wrong_site"},
    )
    return frames, set_row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sessions", nargs="*", default=REVIEWED_SESSIONS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check-unedited", type=int, default=8,
                    help="unedited sets per session rebuilt to check the rebuild against the stored SHA1")
    ap.add_argument("--reclassify-only", action="store_true",
                    help="recompute categories from existing per_frame.csv / per_set.csv (threshold changes)")
    args = ap.parse_args()
    if args.reclassify_only:
        reclassify(Path(args.out))
        return
    held = {os.path.normcase(os.path.normpath(s)) for s in HELD_OUT_SESSIONS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import respan_tracked_spine_roi as rts

    all_frames, all_sets, checks = [], [], []
    for s in args.sessions:
        if os.path.normcase(os.path.normpath(s)) in held:
            print(f"skip held-out session {s}")
            continue
        session = Path(s)
        t0 = time.time()
        n_checked = 0
        for grp, sl, sdf, tiff, records in iter_session_sets(session):
            if tiff is None:
                continue
            base = tiff.stem
            mpath = tiff.with_name(f"{base}_Spine_roi_mask.tif")
            side = tiff.with_name(f"{base}_Spine_roi_mask_source.json")
            if not mpath.exists() or not side.exists():
                continue
            meta = json.loads(side.read_text(encoding="utf-8"))
            if "respan_tracked" not in str(meta.get("source", "")):
                continue
            manual = _read_stack(mpath)
            edited = meta.get("sha1") != rts._sha(manual)
            reject = bool("reject" in sdf.columns and sdf["reject"].map(_is_true).any())
            if not edited:
                if n_checked < args.check_unedited:
                    n_checked += 1
                    try:
                        rb = rebuild_set(sdf, records, session, tiff, source=meta.get("source"))
                        ok = "error" not in rb and rb["sha"] == meta.get("sha1")
                        same = ("error" not in rb and rb["stack"].shape == manual.shape
                                and bool(np.array_equal(rb["stack"], manual)))
                        checks.append(dict(session=s, group=grp, set_label=sl, source=meta.get("source"),
                                           sha_match=ok, pixel_match=same, error=rb.get("error", "")))
                    except Exception as exc:  # noqa: BLE001
                        checks.append(dict(session=s, group=grp, set_label=sl, source=meta.get("source"),
                                           sha_match=False, pixel_match=False, error=repr(exc)))
                continue
            try:
                frames, set_row = analyse_set(session, grp, sl, sdf, tiff, records, manual, meta.get("source"))
            except Exception as exc:  # noqa: BLE001
                frames, set_row = [], dict(session=s, group=grp, set_label=sl, tiff=str(tiff),
                                           category="rebuild_failed", note=repr(exc))
            set_row.update(reject=reject, prefill_source=meta.get("source"))
            all_frames.extend(frames)
            all_sets.append(set_row)
        n_sets = sum(Path(r["session"]) == session for r in all_sets)
        print(f"{s}: {n_sets} edited sets, {n_checked} unedited checked, {time.time() - t0:.0f} s", flush=True)

    pf, ps, ck = pd.DataFrame(all_frames), pd.DataFrame(all_sets), pd.DataFrame(checks)
    write_outputs(out, pf, ps, ck)


def reclassify(out: Path) -> None:
    """Recompute frame and set categories from saved CSVs with the current thresholds."""
    pf = pd.read_csv(out / "per_frame.csv")
    ps = pd.read_csv(out / "per_set.csv")
    ck = pd.read_csv(out / "rebuild_check.csv") if (out / "rebuild_check.csv").exists() else pd.DataFrame()
    pf["category"] = [classify_frame(r._asdict(), r.status) for r in pf.itertuples(index=False)]
    cats = pf.groupby(["session", "group", "set_label"])["category"].apply(list).to_dict()
    new = []
    for r in ps.itertuples(index=False):
        if r.category == "rebuild_failed":
            new.append(r.category)
            continue
        new.append(classify_set(cats.get((r.session, r.group, r.set_label), []), r.first_pre_move_um,
                                r.unc_dist_auto_um, r.unc_dist_manual_um))
    ps["category"] = new
    for c in SET_PRIORITY:
        if c == "wrong_site":
            continue
        n = pf[pf.category == c].groupby(["session", "group", "set_label"]).size()
        ps[f"n_{c}"] = [int(n.get((r.session, r.group, r.set_label), 0)) for r in ps.itertuples(index=False)]
    write_outputs(out, pf, ps, ck)


def write_outputs(out: Path, pf: pd.DataFrame, ps: pd.DataFrame, ck: pd.DataFrame) -> None:
    """Write the CSVs and summary.txt."""
    pf.to_csv(out / "per_frame.csv", index=False)
    ps.to_csv(out / "per_set.csv", index=False)
    ck.to_csv(out / "rebuild_check.csv", index=False)
    lines = [f"edited sets: {len(ps)}  frames: {len(pf)}"]
    if len(ps):
        by = pd.crosstab(ps["session"], ps["category"], margins=True)
        by.to_csv(out / "summary_by_session.csv")
        lines += ["", "set category (all edited sets):", ps["category"].value_counts().to_string(),
                  "", "set category (edited and not rejected):",
                  ps.loc[~ps["reject"].astype(bool), "category"].value_counts().to_string()]
        if "shape_redrawn" in ps.columns:
            lines += ["", "position category x shape redrawn:",
                      pd.crosstab(ps["category"], ps["shape_redrawn"].fillna(False)).to_string(),
                      "", "area ratio manual/auto of redrawn sets:",
                      ps.loc[ps["shape_redrawn"].fillna(False).astype(bool), "area_ratio_manual_auto"].describe().to_string()]
    if len(pf):
        lines += ["", "frame category (pre/post frames of edited sets):", pf["category"].value_counts().to_string()]
    if len(ck):
        lines += ["", "rebuild check on unedited sets (by prefill source):",
                  ck.groupby("source")[["sha_match", "pixel_match"]].mean().to_string(),
                  ck.groupby("session")[["sha_match", "pixel_match"]].mean().to_string()]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
