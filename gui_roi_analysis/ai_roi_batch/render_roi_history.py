"""Replay and render how an AI agent built the ROIs of a set, step by step.

Every edit an agent makes goes through ``set_review_api`` and is written to the batch's
``set_review_api_log.csv`` with its parameters and the agent's own ``reason`` string. The mask
files themselves keep only two states: ``*_roi_mask.bak_api_*.tif`` (the RESPAN prefill, saved
once before the first API write) and ``*_roi_mask.tif`` (the final ROI). The intermediate states
are therefore not on disk - but they are fully determined by the log, because every action records
the geometry it applied.

This module replays the log through the same geometry helpers the API itself uses
(``circle_mask``, ``rectangle_mask``, ``polygon_mask``, ``shift_mask``, ``select_frames``), so each
intermediate mask is reconstructed exactly. ``verify_replay`` checks the reconstruction against the
final mask on disk and the report refuses to claim a step history it could not reproduce.

Outputs (PNG + HTML) are written to a data-side folder, never next to this script.

Run:
    python render_roi_history.py --picks picks.csv --out G:/ImagingData/.../roi_history
    python render_roi_history.py --run sonnet100 --batch batch_01 \
        --group water_4_pos1__highmag_6_ --set-label 0 --out ...
    python render_roi_history.py --self-test
"""
from __future__ import annotations

import argparse
import base64
import glob
import html
import json
import os
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

GUI_DIR = Path(__file__).resolve().parent.parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from set_review_api import (  # noqa: E402
    circle_mask,
    polygon_mask,
    rectangle_mask,
    roi_geometry_2d,
    select_frames,
    shift_mask,
    snap_angle,
)

DEFAULT_ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy")
ROI_TYPES = ("Spine", "DendriticShaft")
EDIT_ACTIONS = ("move_roi", "set_circle", "set_rectangle", "set_polygon")
SPINE_COLOR = "#ffd21e"
SHAFT_COLOR = "#45d9c0"
HUMAN_COLOR = "#ff5e5e"
PREFILL_COLOR = "#9aa0ff"
#: Characters that fit in one inch of the figure's text column at 8 pt (a 0.6 em advance
#: for DejaVu Sans, with a margin); used to wrap the
#: step descriptions, because matplotlib wraps text to the figure and not to its axes.
TEXT_CHARS_PER_INCH = 14.0
#: The Spine ROI yellow is for outlines on a dark image; a trace on white needs a darker ink.
SPINE_LINE_COLOR = "#c98a00"


# --------------------------------------------------------------------------- replay


@dataclass
class Step:
    """One state of the ROIs: the prefill, or the result of one logged action."""

    index: int
    label: str
    action: str
    roi_type: str
    time: str = ""
    reason: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    frames: list[int] = field(default_factory=list)
    spine: np.ndarray | None = None
    shaft: np.ndarray | None = None

    @property
    def geometry_text(self) -> str:
        """One-line description of what the action asked for."""
        p = self.params
        if self.action == "prefill":
            return "RESPAN segmentation, tracked across frames"
        if self.action == "move_roi":
            return f"dy={p.get('dy')}, dx={p.get('dx')}"
        if self.action == "set_circle":
            centre = "keep each frame's centre" if p.get("cy") is None else f"centre (y={p['cy']}, x={p['cx']})"
            radius = "largest current radius" if p.get("radius") is None else f"r={p['radius']}"
            return f"circle, {radius}, {centre}"
        if self.action == "set_rectangle":
            centre = "keep current centre" if p.get("cy") is None else f"centre (y={p['cy']}, x={p['cx']})"
            return (f"rectangle {p.get('length')}x{p.get('width')} px, "
                    f"{p.get('angle_deg')} deg, {centre}")
        if self.action == "set_polygon":
            return f"polygon, {len(p.get('points', []))} points"
        return ""

    @property
    def frames_text(self) -> str:
        """The frame selector as the agent wrote it, with the frame count it resolved to."""
        sel = self.params.get("frames", "all")
        if isinstance(sel, list):
            sel = f"{len(sel)} explicit frames ({sel[0]}-{sel[-1]})" if sel else "none"
        return f"{sel} ({len(self.frames)} frames)"


def apply_action(stacks: dict[str, np.ndarray], phases: list[str], action: str,
                 params: dict[str, Any]) -> tuple[str, list[int]] | None:
    """Apply one logged action to ``stacks`` in place, mirroring ``set_review_api``.

    Parameters
    ----------
    stacks:
        Current masks keyed by ROI type; the entry the action touches is replaced.
    phases:
        Per-frame phase strings, used to resolve the frame selector.
    action, params:
        The ``action`` and parsed ``params`` columns of one log row.

    Returns
    -------
    tuple or None
        The ROI type that changed and the resolved frame indices, or None when the action is
        not an edit (``goto``, ``set_reject``, ``toggle_ignore_frame`` and the read-only calls).
    """
    if action not in EDIT_ACTIONS:
        return None
    roi_type = str(params.get("roi_type") or ("DendriticShaft" if action == "set_rectangle" else "Spine"))
    stack = stacks[roi_type]
    idx = select_frames(phases[: len(stack)], params.get("frames", "all"))
    new = stack.copy()
    on = int(stack.max()) if stack.max() > 0 else 255

    if action == "move_roi":
        for i in idx:
            new[i] = shift_mask(stack[i], int(params["dy"]), int(params["dx"]))
    elif action == "set_circle":
        radius = params.get("radius")
        if radius is None:
            radii = [roi_geometry_2d(stack[i] > 0)["equiv_radius"] for i in range(len(stack))]
            radii = [r for r in radii if r is not None]
            radius = max(radii) if radii else None
        targets = list(idx)
        if params.get("uniform", True):
            targets = sorted(set(idx) | {i for i in range(len(stack)) if (stack[i] > 0).any()})
        cy, cx = params.get("cy"), params.get("cx")
        for i in targets:
            g = roi_geometry_2d(stack[i] > 0)
            explicit = i in idx and cy is not None and cx is not None
            yc = cy if explicit else g["centroid_y"]
            xc = cx if explicit else g["centroid_x"]
            new[i] = circle_mask(stack[i].shape, yc, xc, radius) * on
    elif action == "set_rectangle":
        for i in idx:
            g = roi_geometry_2d(stack[i] > 0)
            yc = params["cy"] if params.get("cy") is not None else g["centroid_y"]
            xc = params["cx"] if params.get("cx") is not None else g["centroid_x"]
            ang = snap_angle(params["angle_deg"] if params.get("angle_deg") is not None else g["angle_deg"])
            length = params["length"] if params.get("length") is not None else g["length"]
            width = params["width"] if params.get("width") is not None else g["width"]
            new[i] = rectangle_mask(stack[i].shape, yc, xc, length, width, ang) * on
    else:  # set_polygon
        pts = np.asarray(params["points"], dtype=float)
        for i in idx:
            p = pts
            if params.get("relative_to_centroid"):
                g = roi_geometry_2d(stack[i] > 0)
                p = pts + np.array([g["centroid_y"], g["centroid_x"]])
            new[i] = polygon_mask(stack[i].shape, p) * on

    stacks[roi_type] = new
    return roi_type, idx


def mask_paths(root: Path, run: str, batch: str, group: str, set_label: float) -> dict[str, Any]:
    """Every file of one set: image, frame info, prefill and final masks, human reference."""
    tif = root / run / batch / "tif"
    stem = f"{group}_{float(set_label):.1f}_after_align_full"
    out: dict[str, Any] = {"stem": stem, "tif_dir": tif, "image": tif / f"{stem}.tif",
                           "frame_info": tif / f"{stem}_frame_info.csv",
                           "log": root / run / batch / "set_review_api_log.csv"}
    for roi in ROI_TYPES:
        final = tif / f"{stem}_{roi}_roi_mask.tif"
        bak = sorted(glob.glob(str(tif / f"{stem}_{roi}_roi_mask.bak_api_*.tif")))
        out[f"final_{roi}"] = final
        out[f"prefill_{roi}"] = Path(bak[0]) if bak else final
        human = root / run / "manual_reference" / f"{stem}_{roi}_roi_mask_manual_reference.tif"
        out[f"human_{roi}"] = human if human.exists() else None
    return out


def build_steps(root: Path, run: str, batch: str, group: str, set_label: float) -> list[Step]:
    """Replay the API log of one set and return the prefill plus one Step per edit."""
    paths = mask_paths(root, run, batch, group, set_label)
    info = pd.read_csv(paths["frame_info"])
    phases = info["phase"].astype(str).tolist()
    stacks = {roi: tifffile.imread(str(paths[f"prefill_{roi}"])) for roi in ROI_TYPES}
    steps = [Step(index=0, label="Step 0: RESPAN prefill", action="prefill", roi_type="both",
                  spine=stacks["Spine"] > 0, shaft=stacks["DendriticShaft"] > 0)]
    log = pd.read_csv(paths["log"])
    rows = log[(log["group"] == group) & (log["set_label"] == float(set_label))]
    for row in rows.itertuples():
        params = json.loads(row.params) if isinstance(row.params, str) else {}
        applied = apply_action(stacks, phases, str(row.action), params)
        if applied is None:
            continue
        roi_type, idx = applied
        n = len(steps)
        steps.append(Step(index=n, label=f"Step {n}: {row.action}", action=str(row.action),
                          roi_type=roi_type, time=str(row.time), reason=str(params.get("reason") or ""),
                          params=params, frames=idx,
                          spine=stacks["Spine"] > 0, shaft=stacks["DendriticShaft"] > 0))
    return steps


def verify_replay(root: Path, run: str, batch: str, group: str, set_label: float,
                  steps: list[Step]) -> dict[str, float]:
    """Intersection-over-union of the replayed last step against the final mask on disk.

    A value of 1.0 means the reconstruction is exact. Anything less means the log does not
    account for the mask as it stands, and the step history must not be presented as complete.
    """
    paths = mask_paths(root, run, batch, group, set_label)
    out = {}
    for roi in ROI_TYPES:
        final = tifffile.imread(str(paths[f"final_{roi}"])) > 0
        replayed = steps[-1].spine if roi == "Spine" else steps[-1].shaft
        union = (final | replayed).sum()
        out[roi] = float((final & replayed).sum() / union) if union else 1.0
    return out


# --------------------------------------------------------------------------- measurements


def frame_mean(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean intensity inside the mask on each frame (NaN where the mask is empty)."""
    out = np.full(image.shape[0], np.nan)
    for t in range(image.shape[0]):
        if t < len(mask) and mask[t].any():
            out[t] = image[t][mask[t]].mean()
    return out


def delta_ff0(trace: np.ndarray, info: pd.DataFrame, window_min: tuple[float, float] = (25.0, 35.0)) -> float:
    """Post/pre - 1 over the LTP window, as ``ForUse/ltp_group_analysis.py`` computes it."""
    phase = info["phase"].astype(str).str.lower().to_numpy()
    t = info["elapsed_time_sec"].to_numpy(float)
    unc = np.flatnonzero(np.isin(phase, ["uncaging", "unc"]))
    t0 = t[unc[0]] if len(unc) else t[np.flatnonzero(phase == "post")[0]]
    rel = t - t0
    pre = trace[phase == "pre"]
    post_sel = (phase == "post") & (rel > window_min[0] * 60) & (rel < window_min[1] * 60)
    if not post_sel.any():
        post_sel = (phase == "post") & (rel > window_min[0] * 60)
    post = trace[post_sel]
    if not np.isfinite(pre).any() or not np.isfinite(post).any():
        return float("nan")
    return float(np.nanmean(post) / np.nanmean(pre) - 1)


def mean_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU per frame, averaged over the frames where either mask has pixels."""
    vals = []
    for t in range(min(len(a), len(b))):
        union = (a[t] | b[t]).sum()
        if union:
            vals.append((a[t] & b[t]).sum() / union)
    return float(np.mean(vals)) if vals else float("nan")


def representative_frames(info: pd.DataFrame,
                          window_min: tuple[float, float] = (25.0, 35.0)) -> list[tuple[int, str]]:
    """Five points along the set's own time axis, which become the columns of the figure.

    First pre, last pre, first post, a post frame halfway through, and the last post frame inside
    the 25-35 min window the readout averages. Duplicates are dropped, so a short set gives fewer
    columns rather than the same frame twice.
    """
    phase = info["phase"].astype(str).str.lower().to_numpy()
    t = info["elapsed_time_sec"].to_numpy(float)
    unc = np.flatnonzero(np.isin(phase, ["uncaging", "unc"]))
    t0 = t[unc[0]] if len(unc) else t[np.flatnonzero(phase == "post")[0]]
    pre_idx = np.flatnonzero(phase == "pre")
    post_idx = np.flatnonzero(phase == "post")
    picks: list[tuple[int, str]] = []
    if len(pre_idx):
        picks.append((int(pre_idx[0]), "Pre 1"))
        picks.append((int(pre_idx[-1]), f"Pre last (n={len(pre_idx)})"))
    if len(post_idx):
        rel = (t[post_idx] - t0) / 60.0
        in_window = np.flatnonzero((rel > window_min[0]) & (rel < window_min[1]))
        if not len(in_window):
            in_window = np.flatnonzero(rel > window_min[0])
        last = int(in_window[-1]) if len(in_window) else len(post_idx) - 1
        for j, name in ((0, "Post 1"), (last // 2, "Post mid"), (last, "Post last of 25-35 min")):
            picks.append((int(post_idx[j]), f"{name}\n{rel[j]:+.0f} min"))
    out: list[tuple[int, str]] = []
    for frame, name in picks:
        if frame not in [f for f, _ in out]:
            out.append((frame, name))
    return out


def describe_change(prev: np.ndarray | None, cur: np.ndarray | None,
                    roi_type: str = "Spine") -> str:
    """What actually changed between two mask stacks, in words and numbers.

    Reports the frames whose pixels differ, and on those frames how the shape and the centroid
    moved: the equal-area radius for a Spine ROI, the length, width and angle for the rectangular
    DendriticShaft ROI. Everything is measured from the masks, not read off the call, so a call
    that asked for one thing and achieved another is described by what it achieved.
    """
    if prev is None or cur is None:
        return ""
    n = min(len(prev), len(cur))
    changed = [t for t in range(n) if not np.array_equal(prev[t], cur[t])]
    if not changed:
        return "no pixel changed"
    before = [roi_geometry_2d(prev[t]) for t in changed]
    after = [roi_geometry_2d(cur[t]) for t in changed]

    def mean_of(items: list[dict], key: str) -> float:
        vals = [g[key] for g in items if g.get(key) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    parts = [f"{len(changed)} of {n} frames changed"]
    if roi_type == "DendriticShaft":
        for key, name, unit in (("length", "length", " px"), ("width", "width", " px"),
                                ("angle_deg", "angle", " deg")):
            v0, v1 = mean_of(before, key), mean_of(after, key)
            if np.isfinite(v0) and np.isfinite(v1) and abs(v1 - v0) >= 0.5:
                parts.append(f"{name} {v0:.0f} -> {v1:.0f}{unit}")
    else:
        r0, r1 = mean_of(before, "equiv_radius"), mean_of(after, "equiv_radius")
        if np.isfinite(r0) and np.isfinite(r1) and abs(r1 - r0) >= 0.05:
            parts.append(f"radius {r0:.1f} -> {r1:.1f} px ({r1 - r0:+.1f})")
    a0, a1 = mean_of(before, "area"), mean_of(after, "area")
    if np.isfinite(a0) and np.isfinite(a1) and a0 > 0 and abs(a1 / a0 - 1) >= 0.02:
        parts.append(f"area {a1 / a0 - 1:+.0%}")
    dy = mean_of(after, "centroid_y") - mean_of(before, "centroid_y")
    dx = mean_of(after, "centroid_x") - mean_of(before, "centroid_x")
    if np.isfinite(dy) and (abs(dy) >= 0.3 or abs(dx) >= 0.3):
        parts.append(f"centre moved dy={dy:+.1f}, dx={dx:+.1f} px")
    elif np.isfinite(dy):
        parts.append("centre unchanged")
    return "; ".join(parts)


# --------------------------------------------------------------------------- rendering


def outline(ax: plt.Axes, mask: np.ndarray, color: str, lw: float = 1.1, ls: str = "-") -> None:
    """Draw the boundary of a 2-D mask."""
    if mask is None or not mask.any():
        return
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def crop_box(masks: list[np.ndarray], shape: tuple[int, int], pad: int = 16) -> tuple[int, int, int, int]:
    """A square window around every mask given, so all panels of a set share one field of view."""
    ys, xs = [], []
    for m in masks:
        if m is not None and m.any():
            yy, xx = np.nonzero(m)
            ys += [yy.min(), yy.max()]
            xs += [xx.min(), xx.max()]
    if not ys:
        return 0, shape[0], 0, shape[1]
    cy, cx = (min(ys) + max(ys)) / 2, (min(xs) + max(xs)) / 2
    half = max(max(ys) - min(ys), max(xs) - min(xs)) / 2 + pad
    y0 = int(max(0, min(shape[0] - 2 * half, cy - half)))
    x0 = int(max(0, min(shape[1] - 2 * half, cx - half)))
    return y0, int(min(shape[0], y0 + 2 * half)), x0, int(min(shape[1], x0 + 2 * half))


def render_steps(root: Path, run: str, batch: str, group: str, set_label: float,
                 steps: list[Step], out_png: Path, dpi: int = 130) -> Path:
    """One figure per set: columns are the set's time axis, rows are the successive edits.

    Reading down a column shows what each edit did to that frame; reading across a row shows the
    ROI of that state over pre, uncaging-to-post and the window the readout averages. Each row
    carries, on the left, what the edit changed in numbers and the agent's own reason for it.
    """
    paths = mask_paths(root, run, batch, group, set_label)
    image = tifffile.imread(str(paths["image"])).astype(float)
    info = pd.read_csv(paths["frame_info"])
    frames = representative_frames(info)
    human_spine = tifffile.imread(str(paths["human_Spine"])) > 0 if paths["human_Spine"] else None
    human_shaft = tifffile.imread(str(paths["human_DendriticShaft"])) > 0 if paths["human_DendriticShaft"] else None

    rows: list[dict] = []
    for i, st in enumerate(steps):
        if i == 0:
            head = "Step 0  RESPAN prefill"
            change = "the starting point: what RESPAN produced, before any AI edit"
            reason = ""
        else:
            head = f"Step {i}  {st.action}  ({st.roi_type})"
            prev = steps[i - 1]
            target = (st.spine, prev.spine) if st.roi_type == "Spine" else (st.shaft, prev.shaft)
            change = describe_change(target[1], target[0], st.roi_type)
            reason = st.reason
        rows.append(dict(head=head, asked=st.geometry_text, change=change, reason=reason,
                         spine=st.spine, shaft=st.shaft, human=False))
    if human_spine is not None:
        rows.append(dict(head="Human reference", asked="drawn by the experimenter",
                         change="", reason="", spine=human_spine, shaft=human_shaft, human=True))

    all_masks = [m[f] for r in rows for m in (r["spine"], r["shaft"]) if m is not None
                 for f, _ in frames if f < len(m)]
    y0, y1, x0, x1 = crop_box(all_masks, image.shape[1:])

    tile_in = 1.45
    text_in = 3.1
    fig = plt.figure(figsize=(text_in + tile_in * len(frames), 0.45 + tile_in * len(rows)))
    gs = fig.add_gridspec(len(rows), len(frames) + 1, left=0.005, right=0.995, top=0.90,
                          bottom=0.012, wspace=0.04, hspace=0.06,
                          width_ratios=[text_in / tile_in] + [1] * len(frames))
    for r, row in enumerate(rows):
        tax = fig.add_subplot(gs[r, 0])
        tax.axis("off")
        colour = HUMAN_COLOR if row["human"] else (PREFILL_COLOR if r == 0 else SPINE_COLOR)
        # Matplotlib's wrap=True wraps to the figure, not to this axes, so the lines are wrapped
        # here against the width of the text column and stacked by hand.
        blocks = [(row["head"], 8.2, "#111", "bold", "normal")]
        if row["asked"]:
            blocks.append((f"asked for: {row['asked']}", 7.0, "#333", "normal", "normal"))
        if row["change"]:
            blocks.append((f"changed: {row['change']}", 7.0, "#067d4a", "normal", "normal"))
        if row["reason"]:
            blocks.append((f'AI reason: "{row["reason"]}"', 7.2, "#6a4bd8", "normal", "italic"))
        y = 0.97
        for text, size, text_colour, weight, style in blocks:
            width = max(20, int(TEXT_CHARS_PER_INCH * text_in * 8.0 / size))
            lines = textwrap.wrap(text, width=width) or [""]
            tax.text(0.025, y, "\n".join(lines), fontsize=size, va="top", color=text_colour,
                     fontweight=weight, style=style, linespacing=1.3, transform=tax.transAxes)
            line_h = (size * 1.3 / 72.0) / tile_in
            y -= len(lines) * line_h + 0.045
        tax.add_patch(plt.Rectangle((0.0, 0.08), 0.012, 0.86, color=colour,
                                    transform=tax.transAxes, clip_on=False))
        for c, (f, frame_name) in enumerate(frames):
            ax = fig.add_subplot(gs[r, c + 1])
            tile = image[f, y0:y1, x0:x1]
            vmax = np.percentile(tile, 99.5) or 1.0
            ax.imshow(tile, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            sh, sp = row["shaft"], row["spine"]
            if sh is not None and f < len(sh):
                outline(ax, sh[f, y0:y1, x0:x1], SHAFT_COLOR, lw=0.9, ls="--")
            # The human ROI is repeated faintly on every AI row, so each state can be read
            # against the target without scrolling back to the bottom row.
            if human_spine is not None and not row["human"] and f < len(human_spine):
                outline(ax, human_spine[f, y0:y1, x0:x1], HUMAN_COLOR, lw=0.8, ls=":")
            if sp is not None and f < len(sp):
                outline(ax, sp[f, y0:y1, x0:x1], colour, lw=1.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{frame_name}\nframe {f}", fontsize=7, pad=3)
    fig.suptitle(f"{group.rstrip('_')} set {set_label:g}  ({run}/{batch})  -  "
                 f"columns: time, rows: each edit in order", fontsize=9.5, y=0.985)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    return out_png


def embed(path: Path) -> str:
    """A PNG as a data URI, so the report is a single shareable file."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


# --------------------------------------------------------------------------- report


def agent_report_lines(root: Path, run: str, batch: str, group: str) -> str:
    """The agent's own prose about this set, from ``agent_reports/<batch>.md``."""
    md = root / run / "agent_reports" / f"{batch}.md"
    if not md.exists():
        return ""
    keep = [line.strip() for line in md.read_text(encoding="utf-8", errors="replace").splitlines()
            if group.rstrip("_") in line]
    return "\n".join(keep)


def measure_set(root: Path, run: str, batch: str, group: str, set_label: float,
                steps: list[Step]) -> dict[str, Any]:
    """Delta F/F0 and mask agreement for the prefill, the final AI ROI and the human ROI."""
    paths = mask_paths(root, run, batch, group, set_label)
    image = tifffile.imread(str(paths["image"])).astype(float)
    info = pd.read_csv(paths["frame_info"])
    prefill, final = steps[0].spine, steps[-1].spine
    human = tifffile.imread(str(paths["human_Spine"])) > 0 if paths["human_Spine"] else None
    out = {"d_respan": delta_ff0(frame_mean(image, prefill), info),
           "d_sonnet": delta_ff0(frame_mean(image, final), info),
           "d_human": delta_ff0(frame_mean(image, human), info) if human is not None else float("nan"),
           "iou_respan_human": mean_iou(prefill, human) if human is not None else float("nan"),
           "iou_sonnet_human": mean_iou(final, human) if human is not None else float("nan"),
           "n_steps": len(steps) - 1}
    out["closer_to_human"] = (abs(out["d_respan"] - out["d_human"]) - abs(out["d_sonnet"] - out["d_human"]))
    return out


def spine_traces(image: np.ndarray, info: pd.DataFrame, spine: np.ndarray,
                 shaft: np.ndarray | None) -> dict[str, np.ndarray]:
    """Time, the spine signal and the spine/shaft ratio of one ROI pair, each over its own pre mean.

    ``F/F0`` is the quantity the delta of this report is taken from. ``Spine/Shaft`` is the usual
    volume proxy, which divides out bleaching and focus drift shared by the whole dendrite; it is
    plotted beside F/F0 because the shaft ROI changes between steps too.
    """
    phase = info["phase"].astype(str).str.lower().to_numpy()
    t = info["elapsed_time_sec"].to_numpy(float)
    unc = np.flatnonzero(np.isin(phase, ["uncaging", "unc"]))
    t0 = t[unc[0]] if len(unc) else t[np.flatnonzero(phase == "post")[0]]
    rel = (t - t0) / 60.0
    keep = np.isin(phase, ["pre", "post"])
    spine_trace = frame_mean(image, spine)
    out = {"minutes": rel[keep[: len(rel)]]}

    def normalise(values: np.ndarray) -> np.ndarray:
        pre = values[: len(phase)][phase[: len(values)] == "pre"]
        base = np.nanmean(pre) if np.isfinite(pre).any() else np.nan
        return values[: len(keep)][keep[: len(values)]] / base if base else np.full(keep.sum(), np.nan)

    out["ff0"] = normalise(spine_trace)
    if shaft is not None:
        shaft_trace = frame_mean(image, shaft)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = spine_trace / shaft_trace
        out["ratio"] = normalise(ratio)
    else:
        out["ratio"] = np.full(len(out["minutes"]), np.nan)
    return out


def render_traces(root: Path, run: str, batch: str, group: str, set_label: float,
                  steps: list[Step], out_png: Path, dpi: int = 150,
                  window_min: tuple[float, float] = (25.0, 35.0)) -> Path:
    """Spine signal over time for every state of the ROI: the prefill, each edit, and the human ROI.

    Two panels: the Spine ROI mean over its pre mean (the quantity this report's delta uses), and
    the Spine/DendriticShaft ratio over its pre mean (the usual volume proxy). Intermediate states
    are drawn thin and grey, so what matters - where the prefill, the final AI ROI and the human
    ROI sit - stays readable.
    """
    paths = mask_paths(root, run, batch, group, set_label)
    image = tifffile.imread(str(paths["image"])).astype(float)
    info = pd.read_csv(paths["frame_info"])
    human_spine = tifffile.imread(str(paths["human_Spine"])) > 0 if paths["human_Spine"] else None
    human_shaft = tifffile.imread(str(paths["human_DendriticShaft"])) > 0 if paths["human_DendriticShaft"] else None

    series = []
    for i, st in enumerate(steps):
        last = i == len(steps) - 1
        if i == 0:
            style = dict(color=PREFILL_COLOR, lw=2.0, zorder=3, label="Step 0: RESPAN prefill")
        elif last:
            style = dict(color=SPINE_LINE_COLOR, lw=2.4, zorder=4,
                         label=f"Step {i}: final AI ROI")
        else:
            style = dict(color="0.65", lw=0.9, zorder=2, label=f"Step {i}")
        series.append((spine_traces(image, info, st.spine, st.shaft), style))
    if human_spine is not None:
        series.append((spine_traces(image, info, human_spine, human_shaft),
                       dict(color=HUMAN_COLOR, lw=2.4, ls="--", zorder=5, label="Human reference")))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), sharex=True)
    for ax, key, title in ((axes[0], "ff0", "Spine ROI mean, F/F$_0$"),
                           (axes[1], "ratio", "Spine / DendriticShaft, over pre")):
        for data, style in series:
            ax.plot(data["minutes"], data[key], marker="o", markersize=2.4, **style)
        ax.axvspan(window_min[0], window_min[1], color="#257de0", alpha=0.08, zorder=0)
        ax.axhline(1.0, color="0.4", lw=0.8, ls=":", zorder=1)
        ax.axvline(0.0, color="0.4", lw=0.8, zorder=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("time from uncaging (min)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("normalised to the pre mean", fontsize=8)
    axes[1].legend(fontsize=6.6, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.suptitle(f"{group.rstrip('_')} set {set_label:g}: what each edit does to the measured trace "
                 f"(shaded = the {window_min[0]:g}-{window_min[1]:g} min window the delta averages)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.86, 0.93))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    return out_png


def step_deltas(root: Path, run: str, batch: str, group: str, set_label: float,
                steps: list[Step]) -> list[float]:
    """The delta F/F0 the set would have had if the agent had stopped after each step."""
    paths = mask_paths(root, run, batch, group, set_label)
    image = tifffile.imread(str(paths["image"])).astype(float)
    info = pd.read_csv(paths["frame_info"])
    return [delta_ff0(frame_mean(image, st.spine), info) for st in steps]


def step_table_html(steps: list[Step], deltas: list[float] | None = None) -> str:
    """The replayed history as a table, with the agent's reason on each row."""
    rows = []
    for s in steps:
        reason = html.escape(s.reason) if s.reason else "<i>(none recorded)</i>"
        rows.append(f"<tr><td>{s.index}</td><td>{html.escape(s.time[11:] if s.time else '')}</td>"
                    f"<td><code>{html.escape(s.action)}</code></td><td>{html.escape(s.roi_type)}</td>"
                    f"<td>{html.escape(s.geometry_text)}</td>"
                    f"<td>{html.escape(s.frames_text) if s.index else 'all'}</td>"
                    f"<td>{reason}</td>"
                    + (f"<td>{deltas[s.index]:+.3f}</td>" if deltas else "") + "</tr>")
    head = ("<table><tr><th>#</th><th>Time</th><th>Action</th><th>ROI</th><th>Geometry asked for</th>"
            "<th>Frames</th><th>Agent's stated reason</th>"
            + ("<th>&Delta;F/F<sub>0</sub> if it had stopped here</th>" if deltas else "") + "</tr>")
    return head + "".join(rows) + "</table>"


CSS = """body{font-family:Arial,sans-serif;max-width:1180px;margin:auto;color:#111}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #999;padding:3px 7px;font-size:12.5px;
vertical-align:top}th{background:#eee}img{max-width:100%}figcaption{font-size:12px;color:#444}
.meta{color:#555;font-size:12px}code{background:#f3f3f3;padding:0 3px}
.ai{background:#f3f0ff;border-left:4px solid #7a5cff;padding:5px 10px;margin:6px 0}
.q{background:#fff6e0;border-left:4px solid #e0a000;padding:5px 10px;margin:6px 0}
.key{background:#eef7ff;border-left:4px solid #257de0;padding:5px 10px;margin:6px 0}"""


def render_set(root: Path, run: str, batch: str, group: str, set_label: float, out_dir: Path,
               note: str = "") -> dict[str, Any]:
    """Replay, verify, render and describe one set. Returns the measurements plus HTML."""
    steps = build_steps(root, run, batch, group, set_label)
    fidelity = verify_replay(root, run, batch, group, set_label, steps)
    measures = measure_set(root, run, batch, group, set_label, steps)
    png = out_dir / f"history_{group.rstrip('_')}_s{set_label:g}.png"
    render_steps(root, run, batch, group, set_label, steps, png)
    trace_png = out_dir / f"trace_{group.rstrip('_')}_s{set_label:g}.png"
    render_traces(root, run, batch, group, set_label, steps, trace_png)
    deltas = step_deltas(root, run, batch, group, set_label, steps)
    report = agent_report_lines(root, run, batch, group)

    exact = all(v >= 0.9999 for v in fidelity.values())
    fidelity_txt = ", ".join(f"{k} IoU {v:.4f}" for k, v in fidelity.items())
    body = [f"<h2>{html.escape(group.rstrip('_'))} set {set_label:g}</h2>",
            f"<p class='meta'>{run} / {batch}. Replay of {measures['n_steps']} logged edits "
            f"verified against the final mask on disk: {fidelity_txt}"
            f"{'' if exact else ' <b>- not exact, the step history below is incomplete</b>'}.</p>"]
    if note:
        body.append(f"<p class='key'>{note}</p>")
    body.append(f"<figure><img src='{embed(png)}'><figcaption>"
                "Columns are the set's time axis; rows are the edits in the order the agent made "
                "them, each labelled with what it changed in pixels and the reason the agent gave. "
                "Blue = the RESPAN prefill, yellow = the AI Spine ROI after that edit, solid red "
                "(bottom row) = the human Spine ROI, repeated dotted on every AI row so each state "
                "can be read against it. Dashed teal = dendritic-shaft ROI. All panels share one "
                "field of view."
                "</figcaption></figure>")
    body.append("<table><tr><th>Spine ROI</th><th>&Delta;F/F<sub>0</sub> (25-35 min)</th>"
                "<th>Mean IoU vs human</th></tr>"
                f"<tr><td>RESPAN (prefill)</td><td>{measures['d_respan']:+.3f}</td>"
                f"<td>{measures['iou_respan_human']:.3f}</td></tr>"
                f"<tr><td>AI, after {measures['n_steps']} edits</td><td>{measures['d_sonnet']:+.3f}</td>"
                f"<td>{measures['iou_sonnet_human']:.3f}</td></tr>"
                f"<tr><td>Human reference</td><td>{measures['d_human']:+.3f}</td><td>1.000</td></tr>"
                "</table>")
    body.append(f"<figure><img src='{embed(trace_png)}'><figcaption>"
                "Spine signal over the set's time axis for every state of the ROI. Left: the mean "
                "inside the Spine ROI over its own pre mean, which is what the &Delta;F/F<sub>0</sub> "
                "above is taken from. Right: Spine / DendriticShaft over its pre mean, the usual "
                "volume proxy, which divides out bleaching and focus drift shared with the dendrite "
                "- it moves between steps as well, because the shaft ROI is edited too. Blue = the "
                "RESPAN prefill, grey = the intermediate states, dark yellow = the final AI ROI, "
                "dashed red = the human ROI. The shaded band is the 25-35 min window the delta "
                "averages.</figcaption></figure>")
    body.append(step_table_html(steps, deltas))
    if report:
        body.append("<p><b>What the agent wrote in its batch report:</b></p>"
                    f"<pre style='white-space:pre-wrap;font-size:12px;background:#f7f7f7;padding:6px'>"
                    f"{html.escape(report)}</pre>")
    measures.update(run=run, batch=batch, group=group, set_label=set_label,
                    fidelity_spine=fidelity["Spine"], fidelity_shaft=fidelity["DendriticShaft"],
                    png=str(png), trace_png=str(trace_png), html="\n".join(body))
    return measures


def build_report(picks: list[dict[str, Any]], out_dir: Path, root: Path = DEFAULT_ROOT,
                 title: str = "How the AI built its ROIs", intro: str = "") -> Path:
    """Render every pick and write one self-contained HTML report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sections, rows = [], []
    for pick in picks:
        m = render_set(root, pick["run"], pick["batch"], pick["group"], float(pick["set_label"]),
                       out_dir, note=pick.get("note", ""))
        sections.append(m["html"])
        rows.append({k: m[k] for k in ("run", "batch", "group", "set_label", "n_steps", "d_respan",
                                       "d_human", "d_sonnet", "iou_respan_human", "iou_sonnet_human",
                                       "closer_to_human", "fidelity_spine", "fidelity_shaft")})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "roi_history_summary.csv", index=False)
    page = (f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>{intro}"
            + "\n<hr>\n".join(sections) + "</body></html>")
    path = out_dir / "roi_history_report.html"
    path.write_text(page, encoding="utf-8")
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    return path


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="folder holding the AI run folders")
    ap.add_argument("--picks", help="CSV with columns run,batch,group,set_label[,note]")
    ap.add_argument("--run")
    ap.add_argument("--batch")
    ap.add_argument("--group")
    ap.add_argument("--set-label", type=float)
    ap.add_argument("--out", help="data-side output folder (required unless --self-test)")
    ap.add_argument("--title", default="How the AI built its ROIs")
    ap.add_argument("--self-test", action="store_true", help="run the unit tests of this module")
    args = ap.parse_args(argv)

    if args.self_test:
        import test_render_roi_history  # noqa: F401  (kept next to this file)

        return test_render_roi_history.main()
    if not args.out:
        ap.error("--out is required")
    if args.picks:
        picks = pd.read_csv(args.picks).to_dict("records")
    elif args.run and args.batch and args.group and args.set_label is not None:
        picks = [dict(run=args.run, batch=args.batch, group=args.group, set_label=args.set_label)]
    else:
        ap.error("give --picks, or --run --batch --group --set-label")
    build_report(picks, Path(args.out), Path(args.root), title=args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
