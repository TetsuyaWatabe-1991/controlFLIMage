"""Compare the multi-spine tracker (+ shaft clearance) with the current auto ROI and the manual ROI.

For every set of the reviewed current-version sessions (edited and accepted), several Spine ROI
stacks are built in memory and compared with the ROI that was finally used (manual edit, or the
accepted auto ROI) on every pre/post frame:

* ``old``            - current RESPAN-tracked auto ROI (respan_tracked_spine_roi),
* ``old_clear``      - old + shaft clearance with the set-level stable dendrite mask,
* ``new<K>``         - multi_spine_tracking: joint tracking of all spines, target picked from the
  target-spine head stored in the uncaging .ini,
* ``new<K>_clear``   - new + shaft clearance (stable mask, no gap).
  ``<K>`` is a tracker configuration in TRACKER_CONFIGS (link distance, z limit, cost form).

Position error per frame = length of the best-overlap translation from the predicted ROI to the
final ROI (shape ignored), in um. A frame agrees when the error is <= SMALL_MOVE_UM.

Outputs (data side):
    G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/multi_spine_tracking/
        per_frame.csv, per_set.csv, summary.txt

Usage:
    python evaluate_multi_spine_tracking.py
    python evaluate_multi_spine_tracking.py --sessions G:/ImagingData/Tetsuya/20261120/auto1
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import binary_dilation

from classify_manual_roi_edits import (
    DEFAULT_OUT,
    HELD_OUT_SESSIONS,
    SMALL_MOVE_UM,
    _is_true,
    _read_stack,
    best_shift,
    gui_dendrite,
    iter_session_sets,
    rebuild_set,
)
from evaluate_shaft_clearance import CURRENT_VERSION_SESSIONS
from multi_spine_tracking import choose_target, link_tracks, stitch_target, target_positions
from shaft_clearance import clearance_shift, int_shift, stable_dendrite_mask

TRACKER_CONFIGS = {  # name -> link_tracks keyword arguments
    "A": dict(max_link_um=1.0, max_dz=3, squared=True),
    "B": dict(max_link_um=1.5, max_dz=3, squared=True),
    "C": dict(max_link_um=1.0, max_dz=3, squared=False),
}
VARIANTS = ("old", "old_clear") + tuple(f"new{k}" for k in TRACKER_CONFIGS) + tuple(f"new{k}_clear" for k in TRACKER_CONFIGS)


def read_ini_head(rec) -> np.ndarray | None:
    """Target-spine head (z, y, x) from the uncaging .ini (registered/common coordinates)."""
    candidates = [Path(str(rec.ini_path))] if getattr(rec, "ini_path", "") else []
    flim = Path(str(rec.flim_path))
    candidates.append(flim.parent / flim.stem.rsplit("_", 1)[0] / f"{rec.spine_stem}.ini")
    for p in candidates:
        if p.exists():
            cp = configparser.ConfigParser()
            cp.read(p)
            s = cp["uncaging_settings"]
            return np.array([float(s["spine_z"]), float(s["spine_y"]), float(s["spine_x"])])
    return None


def new_tracker_stack(rb: dict, link_kwargs: dict | None = None) -> tuple[np.ndarray | None, dict]:
    """Spine ROI stack (GUI coordinates) from multi_spine_tracking, plus QC info."""
    import respan_tracked_spine_roi as rts

    info, rows, xy = rb["info"], rb["rows"], rb["xy_um"]
    frames = info["frames"]
    dets = []
    for f in frames:
        sz, sy, sx = f["shift_zyx"]
        rr = rows.get(f["crop_stem"], [])
        dets.append(np.array([[r["z"] + sz, r["y"] + sy, r["x"] + sx] for r in rr], dtype=float).reshape(-1, 3))
    ref_i = next(i for i, f in enumerate(frames) if rts._norm(f["flim"]) == rts._norm(info["last_pre_flim"]))
    anchor = read_ini_head(rb["rec"])
    qc = dict(anchor_found=anchor is not None)
    if anchor is None:
        return None, dict(qc, status="no_ini")
    tracks = link_tracks(dets, xy, **(link_kwargs or {}))
    target, tinfo = choose_target(tracks, dets, ref_i, anchor, xy)
    qc.update(tinfo)
    if target is None:
        return None, qc
    target, qc["n_stitched"] = stitch_target(target, tracks, dets, xy, max_link_um=(link_kwargs or {}).get("max_link_um", 1.0))
    pos, status = target_positions(target, dets)
    qc["n_interpolated"] = sum(s == "interpolated" for s in status)
    qc["n_held"] = sum(s == "held" for s in status)
    old_ref = rb["picks"].get(os.path.basename(info["last_pre_flim"]).lower())
    ref_row = rows.get(frames[ref_i]["crop_stem"], [])[target.det_of_frame[ref_i]]
    qc["pick_changed"] = bool(old_ref is None or old_ref.get("row") is None
                              or str(old_ref["row"].get("spine_id")) != str(ref_row.get("spine_id")))
    picks = []
    for i, f in enumerate(frames):
        sz, sy, sx = f["shift_zyx"]
        head = [pos[i, 0] - sz, pos[i, 1] - sy, pos[i, 2] - sx]
        p = dict(flim=f["flim"], crop_stem=f["crop_stem"], shift_zyx=[sz, sy, sx], head=head,
                 status=status[i], y0=f["y0"], x0=f["x0"], full_shape_yx=f["full_shape_yx"],
                 job_dir=rb["src_dir_of"].get(f["crop_stem"]), row=None)
        if i in target.det_of_frame:
            p["row"] = rows.get(f["crop_stem"], [])[target.det_of_frame[i]]
        picks.append(p)
    ref = picks[ref_i]
    if ref["job_dir"] is None:
        return None, dict(qc, status="ref_not_processed")
    ref_roi = rts.reference_roi(Path(ref["job_dir"]), ref, xy)
    fi = rb["frame_info"]
    shaft = rb["shaft"]
    if shaft is not None:
        fnames = [str(x).lower() for x in fi.filename]
        bi = os.path.basename(ref["flim"]).lower()
        if bi in fnames:
            k = fnames.index(bi)
            if k < len(shaft) and shaft[k].shape == ref_roi.shape:
                fr = fi.iloc[k]
                ref_roi, _ = rts.trim_reference_roi(ref_roi, shaft[k].astype(np.uint8), int(fr.shift_y), int(fr.shift_x))
    stack, _ = rts.build_type_a_stack(picks, ref, ref_roi, fi)
    qc["status"] = "ok"
    return stack > 0, qc


def apply_clearance(stack: np.ndarray, forbidden: np.ndarray | None, img: np.ndarray, phases: list[str]) -> np.ndarray:
    """Shaft clearance per pre/post frame (uncaging frames copy the previous result)."""
    out = stack.copy()
    last = None
    for i in range(len(stack)):
        if phases[i].startswith("unc"):
            if last is not None:
                out[i] = last
            continue
        dy, dx, _ = clearance_shift(stack[i], forbidden, img[i])
        out[i] = int_shift(stack[i], dy, dx)
        last = out[i]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sessions", nargs="*", default=CURRENT_VERSION_SESSIONS)
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT, "multi_spine_tracking"))
    ap.add_argument("--categories", default=os.path.join(DEFAULT_OUT, "per_set.csv"))
    args = ap.parse_args()
    import respan_tracked_spine_roi as rts

    held = {os.path.normcase(os.path.normpath(s)) for s in HELD_OUT_SESSIONS}
    cats = pd.read_csv(args.categories) if os.path.exists(args.categories) else pd.DataFrame()
    cat_of = {(r.session, r.group, int(r.set_label)): r.category for r in cats.itertuples()} if len(cats) else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames_out, sets_out = [], []
    for s in args.sessions:
        if os.path.normcase(os.path.normpath(s)) in held:
            print(f"skip held-out session {s}")
            continue
        session, t0, n = Path(s), time.time(), 0
        for grp, sl, sdf, tiff, records in iter_session_sets(session):
            if tiff is None:
                continue
            mpath = tiff.with_name(f"{tiff.stem}_Spine_roi_mask.tif")
            side = tiff.with_name(f"{tiff.stem}_Spine_roi_mask_source.json")
            if not mpath.exists() or not side.exists():
                continue
            meta = json.loads(side.read_text(encoding="utf-8"))
            if "respan_tracked" not in str(meta.get("source", "")):
                continue
            final = _read_stack(mpath)
            edited = meta.get("sha1") != rts._sha(final)
            reject = bool("reject" in sdf.columns and sdf["reject"].map(_is_true).any())
            base = dict(session=str(session), group=grp, set_label=sl, edited=edited, reject=reject,
                        category=cat_of.get((str(session), grp, sl), "edited_unclassified") if edited else "accepted_as_is")
            try:
                rb = rebuild_set(sdf, records, session, tiff, source=meta.get("source"))
                if "error" in rb:
                    sets_out.append(dict(base, error=rb["error"]))
                    continue
                src = rts.load_track_source(rb["rec"].flim_path, [session / "respan_track_queue", session / "respan_online_queue"])
                rb["src_dir_of"] = src["dir_of"]
                fi = rb["frame_info"]
                phases = [str(p).lower() for p in fi.phase]
                img = tifffile.imread(str(tiff)).astype(np.float32)
                img = img[None] if img.ndim == 2 else img
                n_fr = min(len(rb["stack"]), len(final), len(fi), len(img))
                dend = []
                for i in range(n_fr):
                    if phases[i].startswith("unc"):
                        continue
                    pick = rb["picks"].get(str(fi.filename.iloc[i]).lower())
                    dend.append(gui_dendrite(rb["dend"], pick, fi.iloc[i], rb["stack"][i].shape))
                stable = stable_dendrite_mask(dend)
                stable_m1 = binary_dilation(stable, iterations=1) if stable is not None and stable.any() else stable
                stacks = {"old": rb["stack"], "old_clear": apply_clearance(rb["stack"], stable, img, phases)}
                qc = {}
                for k, kw in TRACKER_CONFIGS.items():
                    new, q = new_tracker_stack(rb, kw)
                    qc.update({f"{k}_{kk}": vv for kk, vv in q.items()})
                    if new is not None and len(new) == len(rb["stack"]):
                        stacks[f"new{k}"] = new
                        stacks[f"new{k}_clear"] = apply_clearance(new, stable, img, phases)
                    else:  # fall back to the old ROI
                        stacks[f"new{k}"] = stacks["old"]
                        stacks[f"new{k}_clear"] = stacks["old_clear"]
                        qc[f"{k}_fallback_old"] = True
            except Exception as exc:  # noqa: BLE001
                sets_out.append(dict(base, error=repr(exc)))
                continue
            rows = []
            for i in range(n_fr):
                if phases[i].startswith("unc"):
                    continue
                r = dict(frame=i, phase=phases[i])
                for v, st in stacks.items():
                    if np.array_equal(st[i], final[i] > 0):
                        e = 0.0
                    else:
                        dy, dx, _ = best_shift(st[i], final[i] > 0)
                        e = float(np.hypot(dy, dx)) * rb["xy_um"]
                    r[f"{v}_err_um"] = e
                rows.append(r)
            for r in rows:
                frames_out.append({**base, **r})
            srow = dict(base, error="", n_frames=len(rows), **{f"qc_{k}": v for k, v in qc.items()})
            df = pd.DataFrame(rows)
            for v in VARIANTS:
                srow[f"{v}_ok"] = bool((df[f"{v}_err_um"] <= SMALL_MOVE_UM).all()) if len(df) else False
                srow[f"{v}_n_off"] = int((df[f"{v}_err_um"] > SMALL_MOVE_UM).sum()) if len(df) else 0
            sets_out.append(srow)
            n += 1
        print(f"{s}: {n} sets, {time.time() - t0:.0f} s", flush=True)

    pf, ps = pd.DataFrame(frames_out), pd.DataFrame(sets_out)
    pf.to_csv(out / "per_frame.csv", index=False)
    ps.to_csv(out / "per_set.csv", index=False)
    ok = ps[(ps.error == "") & (~ps.reject.astype(bool))].copy()
    pfn = pf[~pf.reject.astype(bool)]
    lines = ["Sets (not rejected) where every pre/post frame agrees with the final ROI "
             f"(within {SMALL_MOVE_UM} um):",
             ok.groupby("category")[[f"{v}_ok" for v in VARIANTS]].mean().round(3).to_string(),
             "", "n sets per category:", ok.category.value_counts().to_string(),
             "", "Totals (not rejected): frames off / sets with any off frame"]
    for v in VARIANTS:
        bad = pfn[f"{v}_err_um"] > SMALL_MOVE_UM
        nsets = pfn[bad].groupby(["session", "group", "set_label"]).ngroups
        lines.append(f"  {v:13s} frames off {int(bad.sum()):5d}/{len(pfn)}  sets {nsets}")
    qcols = [c for c in ok.columns if c.startswith("qc_")]
    lines += ["", "QC of the new tracker (not rejected):",
              ok[qcols].apply(lambda c: c.value_counts(dropna=False).to_dict() if c.dtype == object or c.dtype == bool else c.describe().round(3).to_dict()).to_string()]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
