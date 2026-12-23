"""Per-set time-series contact sheet for an AI-ROI run (final ROIs only).

One PNG per set, drawn with the same panel the review viewer shows: the spine crop of
every pre frame, the first / last uncaging frame and (thinned) post frames, with the
**final** Spine (red) and DendriticShaft (blue) ROI contours - i.e. the ROIs the AI
actually left behind and that were quantified, not the automatic RESPAN starting point -
plus the uncaging position as a yellow cross. The cross is drawn on the uncaging frames
the way the viewer draws it, and repeated faintly on the pre / post frames so the ROI can
be checked against it on every frame of the set.

Next to the crops, the normalized Spine / Shaft trace of that set is plotted, so a set
whose number looks wrong in the group summary can be traced back to the images it came
from.

The sets are taken from a ``set_selection.csv`` written by a quantification driver
(columns ``run``, ``batch``, ``group``, ``set_label``, ``used``, ``reason``, ...). Images
and masks are read from that run's per-batch sandbox, so nothing in the session folder is
touched. An ``index.html`` lists the sets per condition, sorted by the measured spine
volume change, with the excluded ones kept at the end together with the reason they were
dropped.

The sheet is also the review tool. Each set carries Include / Exclude / Redraw ROI
buttons and the same decisions on the keyboard, so a run can be gone through without
leaving the page; scrolling, printing and the plain links work exactly as before when
the buttons are not touched. Decisions live in the browser's local storage for that
folder and are exported with **Download decisions CSV**; ``--apply-decisions`` folds
that CSV back into a reviewed copy of the selection table. Nothing in the sheet writes
to a data file.

Usage::

    python render_set_timeseries.py \
        --selection "G:/ImagingData/.../1128_1130_combined_all/set_selection.csv" \
        --condition-map "cnt_=control gRNA,grin1_=Grin1 gRNA,camkii_=CaMKII gRNA"

    python render_set_timeseries.py \
        --selection "G:/ImagingData/.../set_selection.csv" \
        --apply-decisions "C:/Users/.../Downloads/set_decisions_2026-12-11T09-00-00.csv"

``--out`` defaults to ``set_timeseries`` beside the selection table, i.e. on the data
side; it must never point into a source folder.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
GUI_DIR = os.path.dirname(HERE)
for _p in (GUI_DIR, os.path.dirname(GUI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from set_review_panel import (  # noqa: E402
    MAX_REVIEW_FRAMES, REVIEW_PRIORITY_MIN, draw_set_review, load_set_review)
from set_review_viewer import read_ignored_frames  # noqa: E402

#: Default location of the AI-ROI run folders (``<RUN_ROOT>/<run>/<batch>``).
DEFAULT_RUN_ROOT = r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy"
PKL_NAME = "combined_df_respan.pkl"
CSV_NAME = "combined_df_respan_intensity_lifetime_all_frames.csv"
SUMMARY_REL = os.path.join("summary", "summary_df.csv")
DELTA_COL = "delta_FF0_intensity_ch2"
#: Width the contact sheet gives each panel; the PNGs themselves are full resolution.
INDEX_IMG_WIDTH_PX = 1100
#: Distance (pixels, aligned TIFF) from the uncaging position to the Spine ROI above which
#: the set is flagged in the sheet. The uncaging laser hits roughly one spine head, so a
#: Spine ROI several pixels away from the cross is likely on a neighbouring spine.
UNCAGING_OFFSET_FLAG_PX = 4.0
#: Folder of the run that holds the Spine masks the session carried before the AI run, i.e. the
#: experimenter's own ROIs, and the suffix their files use.
MANUAL_REFERENCE_DIR = "manual_reference"
MANUAL_REFERENCE_SUFFIX = "_Spine_roi_mask_manual_reference.tif"
#: Distance (pixels, aligned TIFF) between the AI Spine ROI and the experimenter's reference ROI
#: above which the set is flagged. Both are meant to sit on the same spine head, so a larger gap
#: means one of the two is on another structure and a human has to decide which.
MANUAL_OFFSET_FLAG_PX = 4.0


@dataclass
class SetJob:
    """One set to draw."""

    run: str
    batch: str
    group: str
    set_label: float
    used: bool
    reason: str
    confidence: str
    condition: str
    delta: float
    png_name: str
    #: Distance from the uncaging cross to the Spine ROI, in aligned-TIFF pixels
    #: (0 when the cross is inside the ROI, NaN when either is missing).
    uncaging_offset_px: float = float("nan")
    #: Distance between the AI and the experimenter's Spine ROI centre on the last pre frame,
    #: and its median over every frame of the set. NaN without a reference mask.
    manual_offset_last_pre_px: float = float("nan")
    manual_offset_median_px: float = float("nan")

    @property
    def manual_offset_flagged(self) -> bool:
        """True when either distance to the experimenter's ROI exceeds the threshold."""
        offsets = [self.manual_offset_last_pre_px, self.manual_offset_median_px]
        return any(np.isfinite(d) and d > MANUAL_OFFSET_FLAG_PX for d in offsets)


def parse_condition_map(text: str | None) -> dict[str, str]:
    """``"cnt_=control gRNA,grin1_=Grin1 gRNA"`` -> mapping of file-name prefix to label."""
    if not text:
        return {}
    out: dict[str, str] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"condition map entry without '=': {item!r}")
        prefix, label = item.split("=", 1)
        out[prefix.strip()] = label.strip()
    return out


def condition_of(group: str, condition_map: dict[str, str]) -> str:
    """Condition label of a set, from the longest matching file-name prefix."""
    name = str(group)
    for prefix in sorted(condition_map, key=len, reverse=True):
        if name.lower().startswith(prefix.lower()):
            return condition_map[prefix]
    return name.split("_pos")[0]


def safe_name(text: str) -> str:
    """File name without characters Windows refuses."""
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in str(text)]
    return "".join(keep).strip("_") or "x"


def read_summary(selection_path: str) -> pd.DataFrame:
    """``summary_df.csv`` beside the selection table, or an empty frame."""
    path = os.path.join(os.path.dirname(selection_path), SUMMARY_REL)
    if not os.path.exists(path):
        return pd.DataFrame(columns=["group", "set_label", "condition", DELTA_COL])
    summary = pd.read_csv(path)
    cols = [c for c in ["group", "set_label", "condition", DELTA_COL] if c in summary.columns]
    return summary[cols].copy()


def build_jobs(selection: pd.DataFrame, summary: pd.DataFrame,
               condition_map: dict[str, str], *, only_used: bool) -> list[SetJob]:
    """Sets to draw, ordered by condition and then by decreasing volume change."""
    table = selection.copy()
    table["set_label"] = table["set_label"].astype(float)
    if only_used:
        table = table[table["used"].astype(bool)]
    if len(summary):
        summary = summary.copy()
        summary["set_label"] = summary["set_label"].astype(float)
        table = table.merge(summary, on=["group", "set_label"], how="left",
                            suffixes=("", "_summary"))
    if DELTA_COL not in table.columns:
        table[DELTA_COL] = np.nan
    jobs: list[SetJob] = []
    for row in table.itertuples():
        group = str(row.group)
        label = float(row.set_label)
        condition = condition_of(group, condition_map)
        jobs.append(SetJob(
            run=str(row.run), batch=str(row.batch), group=group, set_label=label,
            used=bool(row.used), reason=str(getattr(row, "reason", "")),
            confidence=str(getattr(row, "confidence", "") or ""),
            condition=condition,
            delta=float(getattr(row, DELTA_COL, np.nan)),
            png_name=f"{safe_name(condition)}__{safe_name(row.run)}__{safe_name(group)}"
                     f"__set{label:g}.png",
        ))
    order = {c: i for i, c in enumerate(condition_map.values())}

    def sort_key(j: SetJob) -> tuple:
        delta = j.delta if np.isfinite(j.delta) else -np.inf
        return (order.get(j.condition, len(order)), j.condition, not j.used, -delta, j.group, j.set_label)

    return sorted(jobs, key=sort_key)


def mark_uncaging_everywhere(crop_axes: list, review) -> None:
    """Repeat the uncaging cross faintly on the pre / post tiles.

    ``draw_set_review`` only marks the uncaging frames. The aligned TIFF puts every
    frame in the same pixel grid, so the same position can be shown on the other
    frames, which is what makes it possible to see whether the ROI follows the spine
    that was actually uncaged.
    """
    if review.uncaging_xy is None:
        return
    ux = review.uncaging_xy[0] - review.crop_box[2]
    uy = review.uncaging_xy[1] - review.crop_box[0]
    for ax, frame in crop_axes:
        if str(frame.phase).startswith("unc"):
            continue  # already drawn, full strength
        ax.plot(ux, uy, "+", color="yellow", ms=8, mew=1.0, alpha=0.65)


def spine_mask_last_pre(tiff: str) -> np.ndarray | None:
    """Spine ROI mask of the last pre frame, the frame the crop is centred on."""
    base = os.path.splitext(str(tiff))[0]
    mask_path = f"{base}_Spine_roi_mask.tif"
    info_path = f"{base}_frame_info.csv"
    if not (os.path.exists(mask_path) and os.path.exists(info_path)):
        return None
    mask = np.asarray(tifffile.imread(mask_path)) > 0
    if mask.ndim == 2:
        return mask
    phases = pd.read_csv(info_path)["phase"].astype(str).str.lower().tolist()
    pre = [i for i, p in enumerate(phases) if p == "pre" and i < len(mask)]
    return mask[pre[-1] if pre else 0]


def uncaging_offset_px(tiff: str, uncaging_xy: tuple[float, float] | None) -> float:
    """Distance from the uncaging position to the Spine ROI, in aligned-TIFF pixels.

    0 when the position falls inside the ROI. NaN when the mask or the position is
    missing. Used to flag sets whose ROI may sit on a spine that was not uncaged.
    """
    if uncaging_xy is None:
        return float("nan")
    mask = spine_mask_last_pre(tiff)
    if mask is None or not mask.any():
        return float("nan")
    ux, uy = float(uncaging_xy[0]), float(uncaging_xy[1])
    iy, ix = int(round(uy)), int(round(ux))
    if 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and mask[iy, ix]:
        return 0.0
    ys, xs = np.nonzero(mask)
    return float(np.min(np.hypot(ys - uy, xs - ux)))


def manual_reference_mask_path(tiff: str, run_root: str, run: str) -> str:
    """Where the experimenter's Spine mask of this set was copied before the AI run."""
    stem = os.path.splitext(os.path.basename(str(tiff)))[0]
    return os.path.join(run_root, run, MANUAL_REFERENCE_DIR, f"{stem}{MANUAL_REFERENCE_SUFFIX}")


def _roi_centres(mask: np.ndarray) -> np.ndarray:
    """Centre of mass (y, x) of every frame of a boolean mask stack; NaN for an empty frame."""
    out = []
    for frame in mask:
        ys, xs = np.nonzero(frame)
        out.append((ys.mean(), xs.mean()) if len(ys) else (np.nan, np.nan))
    return np.asarray(out, dtype=float)


def manual_offset_px(tiff: str, run_root: str, run: str) -> tuple[float, float]:
    """Distance from the AI Spine ROI to the experimenter's, in aligned-TIFF pixels.

    Returns the distance on the last pre frame (the frame the crop is centred on) and the
    median over every frame the two masks share. Both are NaN when the AI mask, the reference
    mask or the frame table is missing. The two catch different failures: a set drawn on the
    wrong object from the start is far on the last pre frame, while a set that starts right and
    then walks off during the run is far only in the median.
    """
    base = os.path.splitext(str(tiff))[0]
    ai_path, info_path = f"{base}_Spine_roi_mask.tif", f"{base}_frame_info.csv"
    ref_path = manual_reference_mask_path(tiff, run_root, run)
    if not all(os.path.exists(p) for p in (ai_path, ref_path, info_path)):
        return float("nan"), float("nan")
    ai = np.atleast_3d(np.asarray(tifffile.imread(ai_path)) > 0)
    ref = np.atleast_3d(np.asarray(tifffile.imread(ref_path)) > 0)
    n = min(len(ai), len(ref))
    if n == 0:
        return float("nan"), float("nan")
    centres_ai, centres_ref = _roi_centres(ai[:n]), _roi_centres(ref[:n])
    distance = np.hypot(centres_ai[:, 0] - centres_ref[:, 0], centres_ai[:, 1] - centres_ref[:, 1])
    phases = pd.read_csv(info_path)["phase"].astype(str).str.lower().tolist()[:n]
    pre = [i for i, p in enumerate(phases) if p == "pre"]
    last_pre = distance[pre[-1]] if pre else float("nan")
    with np.errstate(invalid="ignore"):
        median = float(np.nanmedian(distance)) if np.isfinite(distance).any() else float("nan")
    return float(last_pre), median


def render_set(job: SetJob, run_root: str, out_dir: str, *, ch: int = 2, dpi: int = 100,
               max_frames: int = MAX_REVIEW_FRAMES,
               priority_min: float = REVIEW_PRIORITY_MIN) -> str:
    """Draw one set and return the PNG path. Raises if the set is not in its sandbox.

    ``max_frames`` / ``priority_min`` are passed to ``load_set_review``: raise the first,
    or pass ``inf`` for the second, when the post frames after the priority window are
    the ones to be judged (see set_review_panel.load_set_review).
    """
    import matplotlib.pyplot as plt

    from gui_roi_respan_seg_masks import uncaging_xy_in_tiff

    folder = os.path.join(run_root, job.run, job.batch)
    df = pd.read_pickle(os.path.join(folder, PKL_NAME))
    rows = (df["group"].astype(str) == job.group) & (
        pd.to_numeric(df["nth_set_label"], errors="coerce") == job.set_label)
    if not rows.any():
        raise KeyError(f"{job.group} set {job.set_label:g} not in {folder}")
    set_df = df[rows]
    col = ("after_align_full_save_path" if "after_align_full_save_path" in set_df.columns
           else "after_align_save_path")
    tiff = str(set_df[col].dropna().iloc[0])

    csv_path = os.path.join(folder, CSV_NAME)
    quant = pd.DataFrame(columns=["phase", "elapsed_time_sec", "file_path", "nAveFrame"])
    if os.path.exists(csv_path):
        all_q = pd.read_csv(csv_path)
        q_rows = (all_q["group"].astype(str) == job.group) & (
            pd.to_numeric(all_q["set_label"], errors="coerce") == job.set_label)
        if q_rows.any():
            quant = all_q[q_rows]

    status = "USED" if job.used else f"EXCLUDED ({job.reason})"
    delta = f"delta {job.delta:+.2f}" if np.isfinite(job.delta) else "delta n/a"
    uncaging_xy = uncaging_xy_in_tiff(set_df, tiff)
    job.uncaging_offset_px = uncaging_offset_px(tiff, uncaging_xy)
    offset = (f"cross-to-ROI {job.uncaging_offset_px:.1f} px"
              if np.isfinite(job.uncaging_offset_px) else "cross-to-ROI n/a")
    job.manual_offset_last_pre_px, job.manual_offset_median_px = manual_offset_px(
        tiff, run_root, job.run)
    vs_manual = (f"vs manual {job.manual_offset_last_pre_px:.1f}/"
                 f"{job.manual_offset_median_px:.1f} px"
                 if np.isfinite(job.manual_offset_median_px) else "vs manual n/a")
    title = (f"{job.condition}  |  {job.group} set {job.set_label:g}  |  {job.run}/{job.batch}"
             f"  |  {status}  |  {delta}  |  {offset}  |  {vs_manual}")
    review = load_set_review(tiff, quant, title=title, ch=ch,
                             ignored_frames=read_ignored_frames(tiff),
                             max_frames=max_frames, priority_min=priority_min)
    review.uncaging_xy = uncaging_xy
    if review.uncaging_xy is None:
        review.notes.append("no uncaging position in the header")
    if job.uncaging_offset_px > UNCAGING_OFFSET_FLAG_PX:
        review.notes.append(
            f"uncaging position {job.uncaging_offset_px:.1f} px outside the Spine ROI")
    if job.manual_offset_flagged:
        review.notes.append(
            f"Spine ROI {job.manual_offset_last_pre_px:.1f} px (last pre) / "
            f"{job.manual_offset_median_px:.1f} px (median) from the experimenter's own ROI")
    if not job.used:
        review.notes.append(f"excluded: {job.reason}")

    n_rows = int(np.ceil(len(review.frames) / 6)) or 1
    fig = plt.figure(figsize=(16, 2.6 * n_rows + 0.9))
    crop_axes = draw_set_review(fig, review)
    mark_uncaging_everywhere(crop_axes, review)
    out_png = os.path.join(out_dir, job.png_name)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_png


INDEX_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:0 24px 60px;max-width:1200px;color:#111}
h1{font-size:20px}
h2{font-size:17px;margin-top:34px;border-bottom:2px solid #333;padding-bottom:4px}
figcaption{font-size:13px;margin-bottom:4px}
img{width:100%;max-width:__IMGW__px;border:1px solid #ccc;display:block}
.used{color:#060} .excluded{color:#a00} .meta{color:#555;font-size:12px}
.flag{color:#b35c00;font-weight:bold}
p{font-size:13px;line-height:1.5}
/* One reviewable set. The card keeps the plain stacked layout, so scrolling
   through the sheet works exactly as before when the buttons are not used. */
.card{margin:0 0 26px 0;padding:8px 10px;border-left:6px solid transparent;border-radius:3px;
      scroll-margin-top:96px}
.card.current{outline:3px solid #0a7a5a;outline-offset:3px;background:#f3fbf8}
.card[data-dec="keep"]{border-left-color:#0a7a2a;background:#f4fbf4}
.card[data-dec="exclude"]{border-left-color:#b00020;background:#fdf4f5}
.card[data-dec="redraw"]{border-left-color:#b35c00;background:#fff9f0}
.card.current[data-dec="keep"]{background:#eaf7ea}
.card.current[data-dec="exclude"]{background:#fbeaec}
.card.current[data-dec="redraw"]{background:#fdf1e2}
.bar{display:flex;gap:6px;align-items:center;margin:4px 0 6px}
.bar button{font:inherit;font-size:12px;padding:3px 10px;border:1px solid #999;border-radius:3px;
            background:#fff;cursor:pointer}
.bar button:hover{background:#eee}
.bar button.on{border-color:#111;font-weight:bold}
.bar button[data-act="keep"].on{background:#0a7a2a;color:#fff;border-color:#0a7a2a}
.bar button[data-act="exclude"].on{background:#b00020;color:#fff;border-color:#b00020}
.bar button[data-act="redraw"].on{background:#b35c00;color:#fff;border-color:#b35c00}
.dec{font-size:12px;color:#444;margin-left:6px}
/* Sticky controls. position:sticky keeps normal document flow, so the page still
   scrolls the usual way. */
#top{position:sticky;top:0;z-index:20;background:#fffffff2;backdrop-filter:blur(3px);
     border-bottom:1px solid #ccc;padding:8px 0;margin:0 -24px;padding-left:24px;padding-right:24px;
     display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:12px}
#top button,#top select,#top label{font:inherit;font-size:12px}
#top button{padding:3px 10px;border:1px solid #999;border-radius:3px;background:#fff;cursor:pointer}
#counts b{font-variant-numeric:tabular-nums}
#help{display:none;background:#fcfcfc;border:1px solid #bbb;border-radius:4px;padding:10px 14px;
      margin:10px 0;font-size:13px}
#help table{border-collapse:collapse} #help td{padding:1px 14px 1px 0}
#help kbd{background:#eee;border:1px solid #bbb;border-radius:3px;padding:0 5px;font-family:inherit}
.hidden{display:none}
"""

INDEX_JS = r"""
(function () {
  "use strict";
  var ROWS = __ROWS__;
  var KEY = "set_timeseries_decisions:" + __KEY__;
  var DECISIONS = ["keep", "exclude", "redraw"];
  var store = {};
  try { store = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { store = {}; }

  var cards = Array.prototype.slice.call(document.querySelectorAll(".card"));
  var byId = {};
  cards.forEach(function (c) { byId[c.dataset.id] = c; });
  var current = null;
  var autoAdvance = true;

  function visibleCards() {
    return cards.filter(function (c) { return !c.classList.contains("hidden"); });
  }

  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(store)); }
    catch (e) { setStatus("could not save to this browser: " + e); }
  }

  function setStatus(text) { document.getElementById("status").textContent = text || ""; }

  function paint(card) {
    var dec = store[card.dataset.id] || "";
    if (dec) { card.dataset.dec = dec; } else { card.removeAttribute("data-dec"); }
    card.querySelectorAll(".bar button[data-act]").forEach(function (b) {
      b.classList.toggle("on", b.dataset.act === dec);
    });
    var label = card.querySelector(".dec");
    if (dec === "keep") { label.textContent = "→ include"; }
    else if (dec === "exclude") { label.textContent = "→ exclude"; }
    else if (dec === "redraw") { label.textContent = "→ redraw ROI by hand"; }
    else { label.textContent = "(no decision yet: the analysis setting above stands)"; }
  }

  function counts() {
    var c = { keep: 0, exclude: 0, redraw: 0 };
    cards.forEach(function (card) {
      var d = store[card.dataset.id];
      if (d && c[d] !== undefined) { c[d] += 1; }
    });
    var decided = c.keep + c.exclude + c.redraw;
    document.getElementById("counts").innerHTML =
      "decided <b>" + decided + "</b> / " + cards.length +
      " &nbsp; include <b>" + c.keep + "</b>" +
      " &nbsp; exclude <b>" + c.exclude + "</b>" +
      " &nbsp; redraw <b>" + c.redraw + "</b>" +
      " &nbsp; left <b>" + (cards.length - decided) + "</b>";
  }

  function setCurrent(card, scroll) {
    if (!card) { return; }
    if (current) { current.classList.remove("current"); }
    current = card;
    card.classList.add("current");
    if (scroll) { card.scrollIntoView({ block: "center", behavior: "smooth" }); }
  }

  function step(delta) {
    var list = visibleCards();
    var i = list.indexOf(current);
    if (i < 0) { setCurrent(list[0], true); return; }
    var j = Math.min(Math.max(i + delta, 0), list.length - 1);
    setCurrent(list[j], true);
  }

  function nextUndecided() {
    var list = visibleCards();
    var start = Math.max(list.indexOf(current), 0);
    for (var k = 1; k <= list.length; k++) {
      var card = list[(start + k) % list.length];
      if (!store[card.dataset.id]) { setCurrent(card, true); return; }
    }
    setStatus("every set has a decision");
  }

  function decide(card, action) {
    if (!card) { return; }
    if (action === "clear") { delete store[card.dataset.id]; }
    else if (DECISIONS.indexOf(action) >= 0) { store[card.dataset.id] = action; }
    else { return; }
    save();
    paint(card);
    counts();
    setCurrent(card, false);
    if (autoAdvance && action !== "clear") { step(1); }
  }

  function applyFilter(mode) {
    cards.forEach(function (card) {
      var dec = store[card.dataset.id] || "";
      var show = mode === "all"
        || (mode === "undecided" && !dec)
        || (mode === "flagged" && card.dataset.flagged === "1")
        || (mode === "manualflag" && card.dataset.manualflag === "1")
        || (mode === dec);
      card.classList.toggle("hidden", !show);
    });
    // Section headings with nothing left under them would be confusing.
    document.querySelectorAll("section").forEach(function (sec) {
      var any = sec.querySelector(".card:not(.hidden)");
      sec.classList.toggle("hidden", !any);
    });
    if (current && current.classList.contains("hidden")) { setCurrent(visibleCards()[0], true); }
  }

  function csv() {
    var head = ["condition", "run", "batch", "group", "set_label", "png",
                "analysis_used", "analysis_reason", "decision"];
    var lines = [head.join(",")];
    ROWS.forEach(function (r) {
      var cell = [r.condition, r.run, r.batch, r.group, r.set_label, r.png,
                  r.used, r.reason, store[r.png] || ""];
      lines.push(cell.map(function (v) {
        v = String(v === undefined || v === null ? "" : v);
        return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
      }).join(","));
    });
    return lines.join("\n") + "\n";
  }

  function download() {
    var stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    var blob = new Blob([csv()], { type: "text/csv;charset=utf-8" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "set_decisions_" + stamp + ".csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setStatus("downloaded " + a.download);
  }

  function importCsv(file) {
    var reader = new FileReader();
    reader.onload = function () {
      var lines = String(reader.result).split(/\r?\n/).filter(function (l) { return l.length; });
      if (!lines.length) { return; }
      var head = lines[0].split(",");
      var iPng = head.indexOf("png");
      var iDec = head.indexOf("decision");
      if (iPng < 0 || iDec < 0) { setStatus("that CSV has no png/decision column"); return; }
      var n = 0;
      lines.slice(1).forEach(function (line) {
        // The written columns never contain a comma except in quoted group names,
        // which sit before png; split on commas outside quotes.
        var cell = line.match(/("([^"]|"")*"|[^,]*)(,|$)/g) || [];
        cell = cell.map(function (c) {
          c = c.replace(/,$/, "");
          return c.replace(/^"|"$/g, "").replace(/""/g, '"');
        });
        var png = cell[iPng], dec = cell[iDec];
        if (png && byId[png] && DECISIONS.indexOf(dec) >= 0) { store[png] = dec; n += 1; }
      });
      save();
      cards.forEach(paint);
      counts();
      setStatus("restored " + n + " decisions from the file");
    };
    reader.readAsText(file);
  }

  cards.forEach(function (card) {
    paint(card);
    card.querySelectorAll(".bar button[data-act]").forEach(function (b) {
      b.addEventListener("click", function (ev) {
        ev.preventDefault();
        decide(card, b.dataset.act);
      });
    });
    card.addEventListener("mousedown", function () { setCurrent(card, false); });
  });
  counts();

  // Free scrolling stays the way to browse: whatever is nearest the middle of the
  // window becomes the current set, without the page ever jumping on its own.
  if ("IntersectionObserver" in window) {
    var seen = new Map();
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { seen.set(e.target, e.intersectionRatio); });
      var best = null, bestRatio = 0;
      seen.forEach(function (ratio, el) {
        if (!el.classList.contains("hidden") && ratio > bestRatio) { bestRatio = ratio; best = el; }
      });
      if (best && best !== current && bestRatio > 0.25) {
        if (current) { current.classList.remove("current"); }
        current = best;
        best.classList.add("current");
      }
    }, { rootMargin: "-20% 0px -20% 0px", threshold: [0, 0.25, 0.5, 0.75, 1] });
    cards.forEach(function (c) { io.observe(c); });
  }

  document.addEventListener("keydown", function (ev) {
    var tag = (ev.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea" || ev.ctrlKey || ev.altKey || ev.metaKey) {
      return;
    }
    var k = ev.key;
    if (k === "ArrowDown" || k === "ArrowRight" || k === "j") { ev.preventDefault(); step(1); }
    else if (k === "ArrowUp" || k === "ArrowLeft" || k === "k") { ev.preventDefault(); step(-1); }
    else if (k === "i") { ev.preventDefault(); decide(current, "keep"); }
    else if (k === "e" || k === "x") { ev.preventDefault(); decide(current, "exclude"); }
    else if (k === "r") { ev.preventDefault(); decide(current, "redraw"); }
    else if (k === "c" || k === "0" || k === "Backspace") { ev.preventDefault(); decide(current, "clear"); }
    else if (k === "n") { ev.preventDefault(); nextUndecided(); }
    else if (k === "a") {
      ev.preventDefault();
      autoAdvance = !autoAdvance;
      document.getElementById("auto").checked = autoAdvance;
      setStatus("auto-advance " + (autoAdvance ? "on" : "off"));
    } else if (k === "?" || k === "h") {
      ev.preventDefault();
      var help = document.getElementById("help");
      help.style.display = help.style.display === "block" ? "none" : "block";
    }
  });

  document.getElementById("download").addEventListener("click", download);
  document.getElementById("clearall").addEventListener("click", function () {
    if (!window.confirm("Clear every decision on this sheet?")) { return; }
    store = {};
    save();
    cards.forEach(paint);
    counts();
    setStatus("all decisions cleared");
  });
  document.getElementById("auto").addEventListener("change", function (ev) {
    autoAdvance = ev.target.checked;
  });
  document.getElementById("filter").addEventListener("change", function (ev) {
    applyFilter(ev.target.value);
  });
  document.getElementById("restore").addEventListener("change", function (ev) {
    if (ev.target.files && ev.target.files[0]) { importCsv(ev.target.files[0]); }
    ev.target.value = "";
  });
  document.getElementById("helpbtn").addEventListener("click", function () {
    var help = document.getElementById("help");
    help.style.display = help.style.display === "block" ? "none" : "block";
  });
  setCurrent(cards[0], false);
})();
"""

INDEX_HELP = """
<div id='help'>
<b>Keyboard</b>
<table>
<tr><td><kbd>&darr;</kbd> <kbd>&rarr;</kbd> <kbd>j</kbd></td><td>next set</td>
    <td><kbd>i</kbd></td><td>include this set</td></tr>
<tr><td><kbd>&uarr;</kbd> <kbd>&larr;</kbd> <kbd>k</kbd></td><td>previous set</td>
    <td><kbd>e</kbd> <kbd>x</kbd></td><td>exclude this set</td></tr>
<tr><td><kbd>n</kbd></td><td>next set with no decision</td>
    <td><kbd>r</kbd></td><td>mark for a hand-drawn ROI</td></tr>
<tr><td><kbd>a</kbd></td><td>auto-advance on / off</td>
    <td><kbd>c</kbd> <kbd>0</kbd></td><td>clear the decision</td></tr>
<tr><td><kbd>?</kbd> <kbd>h</kbd></td><td>show / hide this help</td><td></td><td></td></tr>
</table>
<p class='meta'>The mouse wheel, the scrollbar and <kbd>Page&nbsp;Down</kbd> scroll the page as
they always did; the set nearest the middle of the window becomes the current one, so a key
always acts on what you are looking at. Decisions are kept in this browser for this folder, and
<b>Download decisions CSV</b> writes them out for
<code>render_set_timeseries.py --apply-decisions</code>. Nothing here changes any data file.</p>
</div>
"""


def index_rows_json(jobs: list[SetJob], done: dict[str, str]) -> str:
    """The reviewable sets, as JSON for the sheet's own export."""
    rows = [{"condition": j.condition, "run": j.run, "batch": j.batch, "group": j.group,
             "set_label": f"{j.set_label:g}", "png": j.png_name,
             "used": bool(j.used), "reason": j.reason}
            for j in jobs if j.png_name in done]
    return json.dumps(rows)


def write_index(jobs: list[SetJob], done: dict[str, str], failed: dict[str, str],
                out_dir: str, selection_path: str) -> str:
    """Contact sheet linking every rendered panel, grouped by condition.

    The sheet is a plain static page: it still scrolls and prints the way it did before
    the review controls were added. With JavaScript it also records one decision per set
    (include / exclude / redraw by hand) in this browser's local storage and exports them
    as a CSV that ``apply_decisions`` folds back into the selection table.
    """
    parts: list[str] = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Set time series (final ROIs)</title><style>",
        INDEX_CSS.replace("__IMGW__", str(INDEX_IMG_WIDTH_PX)),
        "</style></head><body>",
        "<div id='top'>",
        "<span id='counts'></span>",
        "<button id='download'>Download decisions CSV</button>",
        "<label>restore <input type='file' id='restore' accept='.csv'></label>",
        "<label><input type='checkbox' id='auto' checked> auto-advance</label>",
        "<label>show <select id='filter'>"
        "<option value='all'>all</option><option value='undecided'>undecided</option>"
        "<option value='keep'>include</option><option value='exclude'>exclude</option>"
        "<option value='redraw'>redraw</option><option value='flagged'>flagged offset</option>"
        "<option value='manualflag'>differs from manual ROI</option>"
        "</select></label>",
        "<button id='clearall'>Clear all</button>",
        "<button id='helpbtn'>Keys (?)</button>",
        "<span id='status' class='meta'></span>",
        "</div>",
        "<h1>Per-set time series &mdash; final (AI-drawn) ROIs and uncaging position</h1>",
        INDEX_HELP,
        f"<p>Selection table: <code>{html.escape(selection_path)}</code><br>",
        "Each panel shows the spine crop of every pre frame, the first and last uncaging frame and "
        "the post frames (thinned to fit), with the <b style='color:#c00'>Spine</b> and "
        "<b style='color:#0092cc'>DendriticShaft</b> ROIs that were quantified, and the uncaging "
        "position as a yellow cross (bright on the uncaging frames, faint on the others). "
        "The automatic starting ROIs are not shown. The plot on the right is that set's "
        "Spine / Shaft intensity divided by the pre mean.<br>",
        "Sets are sorted by spine volume change within each condition, largest first; excluded "
        "sets follow, with the reason in the caption.<br>",
        f"<b>cross-to-ROI</b> is the distance from the uncaging position to the Spine ROI on the "
        f"last pre frame (0 = inside). More than {UNCAGING_OFFSET_FLAG_PX:g} px is flagged: the "
        "ROI may be on a spine that was not the one uncaged.<br>",
        f"<b>vs manual</b> is how far the AI Spine ROI sits from the experimenter's own ROI for "
        f"that set (the mask the session carried before the run), on the last pre frame and as "
        f"the median over every frame. More than {MANUAL_OFFSET_FLAG_PX:g} px in either is "
        "flagged and selectable under <i>show &rarr; differs from manual ROI</i>: the two are on "
        "different structures, so one of them is wrong and only a human can say which. The panel "
        "shows the AI ROI; open the set in the review viewer to see the experimenter's.</p>",
    ]
    for condition in dict.fromkeys(j.condition for j in jobs):
        block = [j for j in jobs if j.condition == condition and j.png_name in done]
        if not block:
            continue
        n_used = sum(1 for j in block if j.used)
        parts.append("<section>")
        parts.append(f"<h2>{html.escape(condition)} &mdash; {n_used} used, "
                     f"{len(block) - n_used} excluded</h2>")
        for job in block:
            status = ("<span class='used'>used</span>" if job.used
                      else f"<span class='excluded'>excluded: {html.escape(job.reason)}</span>")
            delta = f"{job.delta:+.2f}" if np.isfinite(job.delta) else "n/a"
            flagged = (np.isfinite(job.uncaging_offset_px)
                       and job.uncaging_offset_px > UNCAGING_OFFSET_FLAG_PX)
            if not np.isfinite(job.uncaging_offset_px):
                offset = "<span class='meta'>cross-to-ROI n/a</span>"
            elif flagged:
                offset = (f"<span class='flag'>cross-to-ROI "
                          f"{job.uncaging_offset_px:.1f} px</span>")
            else:
                offset = f"<span class='meta'>cross-to-ROI {job.uncaging_offset_px:.1f} px</span>"
            if not np.isfinite(job.manual_offset_median_px):
                vs_manual = "<span class='meta'>vs manual n/a</span>"
            else:
                text = (f"vs manual {job.manual_offset_last_pre_px:.1f}/"
                        f"{job.manual_offset_median_px:.1f} px")
                css = "flag" if job.manual_offset_flagged else "meta"
                vs_manual = f"<span class='{css}'>{text}</span>"
            parts.append(
                f"<figure class='card' data-id='{html.escape(job.png_name)}' "
                f"data-flagged='{1 if flagged else 0}' "
                f"data-manualflag='{1 if job.manual_offset_flagged else 0}'>"
                + "<figcaption><b>" + html.escape(f"{job.group} set {job.set_label:g}")
                + f"</b> &nbsp; delta {delta} &nbsp; {status} &nbsp; {offset} &nbsp; {vs_manual}"
                + f"<br><span class='meta'>{html.escape(job.run)} / {html.escape(job.batch)}"
                + (f" &nbsp; AI confidence: {html.escape(job.confidence)}" if job.confidence else "")
                + "</span></figcaption>"
                + "<div class='bar'>"
                + "<button data-act='keep' title='i'>Include</button>"
                + "<button data-act='exclude' title='e'>Exclude</button>"
                + "<button data-act='redraw' title='r'>Redraw ROI</button>"
                + "<button data-act='clear' title='c'>Clear</button>"
                + "<span class='dec'></span></div>"
                + f"<a href='{html.escape(job.png_name)}'>"
                + f"<img loading='lazy' src='{html.escape(job.png_name)}'></a></figure>")
        parts.append("</section>")
    if failed:
        parts.append("<h2>Not rendered</h2><ul>")
        for name, why in failed.items():
            parts.append(f"<li><code>{html.escape(name)}</code>: {html.escape(why)}</li>")
        parts.append("</ul>")
    script = (INDEX_JS
              .replace("__ROWS__", index_rows_json(jobs, done))
              .replace("__KEY__", json.dumps(os.path.abspath(selection_path))))
    parts.append("<script>" + script + "</script>")
    parts.append("</body></html>")
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return path


#: Decisions the sheet can record, and the ``reason`` each one writes.
DECISION_REASONS = {
    "keep": "human_included",
    "exclude": "human_excluded",
    "redraw": "needs_human_roi",
}


def apply_decisions(selection: pd.DataFrame, decisions: pd.DataFrame, *,
                    redraw_done: bool = False) -> pd.DataFrame:
    """Fold the sheet's decisions into a selection table.

    ``keep`` puts a set back in whatever the automatic gates said; ``exclude`` takes it
    out; ``redraw`` takes it out and names it for a hand-drawn ROI, so the set is easy to
    find again. Sets with no decision keep the analysis' own ``used`` / ``reason``.

    With ``redraw_done`` the ``redraw`` sets go back in instead, as ``roi_redrawn``: use
    it for the second pass, after the ROIs have actually been redrawn in the sandbox, so
    the corrected sets rejoin the analysis rather than staying out of it.

    Adds a ``human_decision`` column and never drops rows, so the table can be fed back
    to the quantification driver unchanged.
    """
    out = selection.copy()
    out["set_label"] = out["set_label"].astype(float)
    key = ["run", "batch", "group", "set_label"]
    if decisions is None or not len(decisions):
        out["human_decision"] = ""
        return out
    taken = decisions.copy()
    taken["decision"] = taken["decision"].fillna("").astype(str).str.strip()
    taken = taken[taken["decision"].isin(DECISION_REASONS)]
    taken["set_label"] = taken["set_label"].astype(float)
    # The sheet can be exported more than once; the last row for a set wins.
    taken = taken.drop_duplicates(key, keep="last")
    merged = out[key].merge(taken[key + ["decision"]], on=key, how="left")
    out["human_decision"] = merged["decision"].fillna("").to_numpy()
    outcomes = dict(DECISION_REASONS)
    if redraw_done:
        outcomes["redraw"] = "roi_redrawn"
    for decision, reason in outcomes.items():
        rows = out["human_decision"] == decision
        if not rows.any():
            continue
        out.loc[rows, "used"] = decision == "keep" or (decision == "redraw" and redraw_done)
        out.loc[rows, "reason"] = reason
    return out


def apply_decisions_file(selection_path: str, decisions_path: str,
                         out_path: str | None = None, *, redraw_done: bool = False) -> str:
    """Write a reviewed copy of the selection table beside the original."""
    selection = pd.read_csv(selection_path)
    decisions = pd.read_csv(decisions_path)
    reviewed = apply_decisions(selection, decisions, redraw_done=redraw_done)
    if out_path is None:
        base, ext = os.path.splitext(os.path.abspath(selection_path))
        out_path = f"{base}_reviewed{ext}"
    reviewed.to_csv(out_path, index=False)
    counts = reviewed["human_decision"].replace("", "no decision").value_counts()
    print(counts.to_string())
    print(f"used sets: {int(reviewed['used'].astype(bool).sum())} of {len(reviewed)}")
    print("wrote", out_path)
    return out_path


def run(selection_path: str, out_dir: str, run_root: str, condition_map: dict[str, str],
        *, only_used: bool = False, limit: int | None = None, ch: int = 2,
        dpi: int = 100, max_frames: int = MAX_REVIEW_FRAMES,
        priority_min: float = REVIEW_PRIORITY_MIN) -> tuple[str, int, int]:
    """Render every selected set and write the index. Returns (index, n_ok, n_failed)."""
    selection = pd.read_csv(selection_path)
    jobs = build_jobs(selection, read_summary(selection_path), condition_map, only_used=only_used)
    if limit is not None:
        jobs = jobs[:limit]
    os.makedirs(out_dir, exist_ok=True)
    done: dict[str, str] = {}
    failed: dict[str, str] = {}
    for i, job in enumerate(jobs, 1):
        try:
            done[job.png_name] = render_set(job, run_root, out_dir, ch=ch, dpi=dpi,
                                            max_frames=max_frames, priority_min=priority_min)
            print(f"[{i}/{len(jobs)}] {job.png_name}")
        except Exception as exc:  # one unreadable set must not stop the sheet
            failed[job.png_name] = repr(exc)
            print(f"[{i}/{len(jobs)}] FAILED {job.png_name}: {exc!r}")
    index = write_index(jobs, done, failed, out_dir, selection_path)
    rows = pd.DataFrame([{
        "condition": j.condition, "run": j.run, "batch": j.batch, "group": j.group,
        "set_label": j.set_label, "used": j.used, "reason": j.reason,
        "confidence": j.confidence, "delta_FF0_intensity_ch2": j.delta,
        "uncaging_offset_px": j.uncaging_offset_px,
        "uncaging_offset_flagged": (np.isfinite(j.uncaging_offset_px)
                                    and j.uncaging_offset_px > UNCAGING_OFFSET_FLAG_PX),
        "manual_offset_last_pre_px": j.manual_offset_last_pre_px,
        "manual_offset_median_px": j.manual_offset_median_px,
        "manual_offset_flagged": j.manual_offset_flagged,
        "png": j.png_name, "rendered": j.png_name in done,
        "error": failed.get(j.png_name, ""),
    } for j in jobs])
    rows.to_csv(os.path.join(out_dir, "set_timeseries_index.csv"), index=False)
    return index, len(done), len(failed)


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selection", required=True, help="set_selection.csv of the analysis")
    ap.add_argument("--apply-decisions", default=None,
                    help="CSV downloaded from the sheet; write a reviewed selection table "
                         "instead of rendering")
    ap.add_argument("--out-selection", default=None,
                    help="where --apply-decisions writes (default: <selection>_reviewed.csv)")
    ap.add_argument("--redraw-done", action="store_true",
                    help="with --apply-decisions: the sets marked redraw have been redrawn, "
                         "so put them back in as roi_redrawn instead of leaving them out")
    ap.add_argument("--out", default=None,
                    help="output folder (default: set_timeseries beside the selection table)")
    ap.add_argument("--run-root", default=DEFAULT_RUN_ROOT, help="folder holding <run>/<batch>")
    ap.add_argument("--condition-map", default=None,
                    help='e.g. "cnt_=control gRNA,grin1_=Grin1 gRNA"')
    ap.add_argument("--only-used", action="store_true", help="skip the excluded sets")
    ap.add_argument("--limit", type=int, default=None, help="render only the first N sets")
    ap.add_argument("--ch", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=MAX_REVIEW_FRAMES,
                    help="image tiles per set (default %(default)s, 6 per row)")
    ap.add_argument("--priority-min", type=float, default=REVIEW_PRIORITY_MIN,
                    help="post minutes kept in full before thinning; pass inf to thin the "
                         "whole post series evenly, so the late frames are shown too "
                         "(default %(default)s)")
    a = ap.parse_args(argv)

    if a.apply_decisions:
        apply_decisions_file(a.selection, a.apply_decisions, a.out_selection,
                             redraw_done=a.redraw_done)
        return

    out_dir = a.out or os.path.join(os.path.dirname(os.path.abspath(a.selection)), "set_timeseries")
    index, n_ok, n_failed = run(a.selection, out_dir, a.run_root,
                                parse_condition_map(a.condition_map),
                                only_used=a.only_used, limit=a.limit, ch=a.ch, dpi=a.dpi,
                                max_frames=a.max_frames, priority_min=a.priority_min)
    print(f"rendered {n_ok} sets, {n_failed} failed")
    print("index:", index)


if __name__ == "__main__":
    main()
