"""Does the shaft-clearance rule reproduce the manual Spine ROI edits?

For every set of the reviewed sessions prefilled by the current RESPAN tracking version
(edited and unedited), the auto ROI is rebuilt (classify_manual_roi_edits.rebuild_set), and
on every pre/post frame the shaft_clearance rule is applied with three forbidden masks:

* ``shaftroi`` - the DendriticShaft ROI of the GUI TIFF,
* ``dendrite`` - the RESPAN dendrite class (Z MIP of the tracking crop),
* ``dendrite_m1`` - the per-frame RESPAN dendrite dilated by 1 px (a gap between ROI and shaft).
* ``stable``, ``stable_m1``, ``stable_m2`` - set-level dendrite (shaft_clearance.stable_dendrite_mask:
  majority over pre/post frames, thin protrusions and fragments removed), plus 0/1/2 px margin.

The manual position is the best-overlap translation of the auto ROI onto the manual ROI
(shape ignored). A frame "agrees" when the predicted translation is within SMALL_MOVE_UM of
the manual one; a set agrees when all its pre/post frames agree.

Edited sets show whether the rule recovers the correction; unedited sets show whether it
moves ROIs the annotator accepted as they were.

Outputs (data side):
    G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/shaft_clearance/
        per_frame.csv, per_set.csv, summary.txt

Usage:
    python evaluate_shaft_clearance.py
"""

from __future__ import annotations

import argparse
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
from shaft_clearance import clearance_shift, stable_dendrite_mask

CURRENT_VERSION_SESSIONS = [
    r"G:\ImagingData\Tetsuya\20261015\auto1",
    r"G:\ImagingData\Tetsuya\20261024\auto1",
    r"G:\ImagingData\Tetsuya\20261029\auto1",
    r"G:\ImagingData\Tetsuya\20261117\auto1",
    r"G:\ImagingData\Tetsuya\20261120\auto1",
    r"G:\ImagingData\Tetsuya\20261128\auto1",
    r"G:\ImagingData\Tetsuya\20261203\auto1",
]
VARIANTS = ("shaftroi", "dendrite", "dendrite_m1", "stable", "stable_m1", "stable_m2")
MARGINS = {"dendrite_m1": 1}  # per-frame dendrite dilated by this many px
STABLE_MARGINS = {"stable": 0, "stable_m1": 1, "stable_m2": 2}  # set-level dendrite (stable_dendrite_mask)


def evaluate_set(session: Path, sdf: pd.DataFrame, tiff: Path, records: list, manual: np.ndarray,
                 source: str | None) -> tuple[list[dict], str]:
    """Per-frame rows for one set; returns (rows, error)."""
    rb = rebuild_set(sdf, records, session, tiff, source=source)
    if "error" in rb:
        return [], rb["error"]
    auto, fi, xy_um, shaft = rb["stack"], rb["frame_info"], rb["xy_um"], rb["shaft"]
    img = tifffile.imread(str(tiff)).astype(np.float32)
    img = img[None] if img.ndim == 2 else img
    n = min(len(auto), len(manual), len(fi), len(img))
    dend_by_frame = {}
    for i in range(n):
        fr = fi.iloc[i]
        if str(fr.phase).lower().startswith("unc"):
            continue
        pick = rb["picks"].get(str(fr.filename).lower())
        dend_by_frame[i] = gui_dendrite(rb["dend"], pick, fr, auto[i].shape)
    stable = stable_dendrite_mask(list(dend_by_frame.values()))
    stable_m = {name: (binary_dilation(stable, iterations=px) if px and stable is not None and stable.any() else stable)
                for name, px in STABLE_MARGINS.items()}
    rows = []
    for i in range(n):
        fr = fi.iloc[i]
        phase = str(fr.phase).lower()
        if phase.startswith("unc"):
            continue
        dend = dend_by_frame.get(i)
        sh = shaft[i] > 0 if shaft is not None and i < len(shaft) else None
        forb = {
            "shaftroi": sh,
            "dendrite": dend,
            **stable_m,
        }
        for name, px in MARGINS.items():
            forb[name] = binary_dilation(dend, iterations=px) if dend is not None and dend.any() else dend
        if np.array_equal(auto[i], manual[i]):
            mdy, mdx = 0, 0
        else:
            mdy, mdx, _ = best_shift(auto[i], manual[i] > 0)
        row = dict(frame=i, phase=phase, man_dy=mdy, man_dx=mdx,
                   man_move_um=float(np.hypot(mdy, mdx)) * xy_um, xy_um=xy_um)
        for v in VARIANTS:
            dy, dx, st = clearance_shift(auto[i], forb[v], img[i])
            err = float(np.hypot(dy - mdy, dx - mdx)) * xy_um
            row.update({f"{v}_dy": dy, f"{v}_dx": dx, f"{v}_status": st,
                        f"{v}_move_um": float(np.hypot(dy, dx)) * xy_um, f"{v}_err_um": err})
        row["auto_err_um"] = row["man_move_um"]
        rows.append(row)
    return rows, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sessions", nargs="*", default=CURRENT_VERSION_SESSIONS)
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT, "shaft_clearance"))
    ap.add_argument("--categories", default=os.path.join(DEFAULT_OUT, "per_set.csv"),
                    help="per_set.csv of classify_manual_roi_edits (category of edited sets)")
    args = ap.parse_args()
    import respan_tracked_spine_roi as rts

    held = {os.path.normcase(os.path.normpath(s)) for s in HELD_OUT_SESSIONS}
    cats = pd.read_csv(args.categories) if os.path.exists(args.categories) else pd.DataFrame()
    cat_of = {(r.session, r.group, int(r.set_label)): r.category for r in cats.itertuples()} if len(cats) else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames, sets = [], []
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
            manual = _read_stack(mpath)
            edited = meta.get("sha1") != rts._sha(manual)
            reject = bool("reject" in sdf.columns and sdf["reject"].map(_is_true).any())
            key = (str(session), grp, sl)
            category = cat_of.get(key, "edited_unclassified") if edited else "accepted_as_is"
            try:
                rows, err = evaluate_set(session, sdf, tiff, records, manual, meta.get("source"))
            except Exception as exc:  # noqa: BLE001
                rows, err = [], repr(exc)
            base = dict(session=str(session), group=grp, set_label=sl, edited=edited, reject=reject,
                        category=category)
            for r in rows:
                frames.append({**base, **r})
            srow = dict(base, error=err, n_frames=len(rows))
            if rows:
                df = pd.DataFrame(rows)
                srow["auto_ok"] = bool((df.auto_err_um <= SMALL_MOVE_UM).all())
                for v in VARIANTS:
                    srow[f"{v}_ok"] = bool((df[f"{v}_err_um"] <= SMALL_MOVE_UM).all())
                    srow[f"{v}_frames_moved"] = int((df[f"{v}_status"] == "moved").sum())
                    srow[f"{v}_no_solution"] = int((df[f"{v}_status"] == "no_solution").sum())
            sets.append(srow)
            n += 1
        print(f"{s}: {n} sets, {time.time() - t0:.0f} s", flush=True)

    pf, ps = pd.DataFrame(frames), pd.DataFrame(sets)
    pf.to_csv(out / "per_frame.csv", index=False)
    ps.to_csv(out / "per_set.csv", index=False)
    ok = ps[ps.n_frames > 0].copy()
    ok["group_label"] = np.where(~ok.edited, "accepted_as_is",
                                 np.where(ok.category == "shaft_away", "edited:shaft_away", "edited:other"))
    cols = ["auto_ok"] + [f"{v}_ok" for v in VARIANTS]
    lines = ["Fraction of sets where every pre/post frame agrees with the manual ROI "
             f"(within {SMALL_MOVE_UM} um), not rejected:",
             ok[~ok.reject].groupby("group_label")[cols].mean().round(3).to_string(),
             "", "n sets:", ok[~ok.reject].group_label.value_counts().to_string(),
             "", "Frames moved by the rule (all frames, not rejected):"]
    pfn = pf[~pf.reject].copy()
    pfn["group_label"] = np.where(~pfn.edited, "accepted_as_is",
                                  np.where(pfn.category == "shaft_away", "edited:shaft_away", "edited:other"))
    for v in VARIANTS:
        lines.append(f"  {v}: " + pfn.groupby("group_label")[f"{v}_status"].apply(
            lambda x: f"moved {np.mean(x == 'moved'):.3f} no_solution {np.mean(x == 'no_solution'):.3f}").to_string()
            .replace("\n", " | "))
    lines += ["", "Frame agreement (within limit), not rejected:",
              pfn.groupby("group_label")[["auto_err_um"] + [f"{v}_err_um" for v in VARIANTS]]
              .apply(lambda d: (d <= SMALL_MOVE_UM).mean()).round(3).to_string()]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
