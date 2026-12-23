"""Programmatic (AI) control of the set review workflow: inspect a set, move ROIs, reject.

Wraps set_review_viewer.ReviewSession so a program (e.g. an AI agent through
set_review_mcp_server.py) can do what the experimenter does in the set review viewer and the
ROI edit window:

* list sets / go to a set,
* read the current set as numbers (frames, phases, ROI centroid / area, shaft overlap,
  uncaging position, reject and ignore state),
* render the same tiled review figure as PNG (to look at it),
* translate the Spine (or DendriticShaft) ROI of selected frames by whole pixels,
* replace the ROI by a circle (new / change radius; centre = each frame's current centroid by
  default; one radius and one pixel area on every frame of the set), measure the spine head and
  suggest that radius (spine_radius: head at its largest + 1.5 px), a rotated rectangle (length, width, angle in 5-degree steps; for the shaft), or a
  polygon; read the current shape numbers (roi_geometry),
* reject / un-reject, ignore a frame, undo the last ROI change.

ROI moves write the same ``<base>_<RoiType>_roi_mask.tif`` that the ROI edit window writes
(and reads back when opened), then re-quantify the set with the viewer's own function.
Every action is appended to ``set_review_api_log.csv`` next to the pkl with the actor
("ai" by default), so edits made by an AI stay distinguishable from manual ones.

Coordinates: pixels of the aligned GUI TIFF; ``dy`` > 0 moves the ROI down (larger row),
``dx`` > 0 moves it right.

Ways to run:
    # 1) inside the viewer (the experimenter sees every change live)
    python set_review_viewer.py --pkl <combined_df_respan.pkl> --api-port 8765
    # 2) headless, no window
    python set_review_api.py --pkl <combined_df_respan.pkl> --port 8765

HTTP (127.0.0.1 only): GET /api/state, GET /api/sets, GET /api/render (PNG),
POST /api/<method> with a JSON body of keyword arguments (goto, move_roi, set_reject,
toggle_ignore_frame, undo, requantify; render_frames returns a PNG of enlarged crops with
TIFF pixel coordinates on the axes).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ROI_TYPES = ("Spine", "DendriticShaft")
MAX_MOVE_PX = 20
MAX_RADIUS_PX = 20
MAX_RECT_PX = 80
ANGLE_STEP_DEG = 5.0
LOG_NAME = "set_review_api_log.csv"


# --------------------------------------------------------------------------- pure helpers
def shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Move a 2D mask by whole pixels; vacated pixels are 0."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    dy, dx = int(dy), int(dx)
    ys, yd = (slice(0, max(0, h - dy)), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, max(0, w - dx)), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    if ys.start < ys.stop and xs.start < xs.stop:
        out[yd, xd] = mask[ys, xs]
    return out


def select_frames(phases: list[str], frames: Any) -> list[int]:
    """Frame indices from a selector.

    ``frames`` may be "all", a phase name ("pre", "post", "unc"), "pre+post", a list of
    indices, or {"start": i, "end": j} (inclusive, any phase).
    """
    n = len(phases)
    norm = [str(p).strip().lower() for p in phases]
    if frames is None or frames == "all":
        return list(range(n))
    if isinstance(frames, str):
        wanted = {f.strip() for f in frames.lower().split("+")}
        bad = wanted - {"pre", "post", "unc"}
        if bad:
            raise ValueError(f"unknown frame selector {frames!r}; use all, pre, post, unc, pre+post, a list or start/end")
        return [i for i, p in enumerate(norm) if ("unc" if p.startswith("unc") else p) in wanted]
    if isinstance(frames, dict):
        start, end = int(frames.get("start", 0)), int(frames.get("end", n - 1))
        return [i for i in range(max(0, start), min(n - 1, end) + 1)]
    idx = sorted({int(i) for i in frames})
    if any(i < 0 or i >= n for i in idx):
        raise ValueError(f"frame index out of range 0..{n - 1}: {idx}")
    return idx


def thin_to(idx: list[int], max_frames: int) -> list[int]:
    """At most ``max_frames`` of ``idx``, spread evenly and always keeping both ends.

    Taking the first ``max_frames`` instead would answer "pre+post" with the pre frames and
    the first few post frames only, so the end of a long run is never rendered and an ROI
    that has left the spine there cannot be seen (20261119 / 20261120).
    """
    from set_review_panel import evenly_spaced

    if max_frames <= 0 or len(idx) <= max_frames:
        return list(idx)
    return [idx[k] for k in evenly_spaced(len(idx), max_frames)]


def circle_mask(shape: tuple[int, int], cy: float, cx: float, radius: float) -> np.ndarray:
    """Pixels whose centre lies within radius of (cy, cx), with the centre rounded to a whole pixel.

    Rounding makes a given radius always cover the same pixel pattern (same area) wherever it is
    placed. The spine value is a mean intensity, so the area must not change between frames.
    """
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    cy, cx = int(round(float(cy))), int(round(float(cx)))
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= float(radius) ** 2).astype(np.uint8)


def head_radius_halfmax(image: np.ndarray, cy: float, cx: float, forbidden: np.ndarray | None = None,
                        frac: float = 0.5, search_px: float = 3.0, max_extent_px: float = 6.0,
                        smooth_sigma: float = 0.7) -> tuple[float | None, bool]:
    """Equal-area radius of the spine head around (cy, cx) in one frame.

    Head = pixels brighter than ``bg + frac * (peak - bg)`` that are connected to the brightest
    pixel within ``search_px`` of (cy, cx), lie within ``max_extent_px`` of (cy, cx) and are not
    in ``forbidden`` (the shaft ROI, dilated by 1 px). ``bg`` is the 20th percentile of the frame.

    Returns:
        (radius, leaked). ``leaked`` is True when the head region reaches the edge of the search
        disc, i.e. it probably runs into the neck, the dendrite or a neighbour; check such frames.
        radius is None when no head pixel is found.
    """
    from scipy import ndimage as ndi

    im = ndi.gaussian_filter(np.asarray(image, float), smooth_sigma) if smooth_sigma else np.asarray(image, float)
    cy, cx = int(round(float(cy))), int(round(float(cx)))
    yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    bad = np.zeros(im.shape, bool) if forbidden is None else ndi.binary_dilation(np.asarray(forbidden) > 0)
    near = (d2 <= search_px ** 2) & ~bad
    if not near.any():
        return None, False
    peak_idx = np.unravel_index(np.where(near, im, -np.inf).argmax(), im.shape)
    bg = np.percentile(im, 20)
    disc = d2 <= max_extent_px ** 2
    lab, _ = ndi.label((im > bg + frac * (im[peak_idx] - bg)) & disc & ~bad)
    if lab[peak_idx] == 0:
        return None, False
    reg = lab == lab[peak_idx]
    area = int(reg.sum())
    leaked = bool((d2[reg] >= (max_extent_px - 0.75) ** 2).any())  # region reaches the disc edge
    return float(np.sqrt(area / np.pi)), leaked


def suggest_spine_radius(head_radii: list[float | None], margin_px: float = 1.5, min_px: float = 3.0,
                         max_px: float = 6.0) -> tuple[float | None, bool]:
    """One radius for every frame: the head at its largest (2nd-largest frame, robust to one noisy
    frame) plus ``margin_px``, clipped to [min_px, max_px]. Returns (radius, capped)."""
    r = sorted(v for v in head_radii if v is not None and np.isfinite(v))
    if not r:
        return None, False
    raw = (r[-2] if len(r) >= 2 else r[-1]) + margin_px
    return round(float(np.clip(raw, min_px, max_px)) * 2) / 2, bool(raw > max_px)


def snap_angle(angle_deg: float, step: float | None = None) -> float:
    """Round an angle to a multiple of step (ANGLE_STEP_DEG) in [0, 180)."""
    step = ANGLE_STEP_DEG if step is None else step
    return float((round(float(angle_deg) / step) * step) % 180)


def rectangle_mask(shape: tuple[int, int], cy: float, cx: float, length: float, width: float,
                   angle_deg: float) -> np.ndarray:
    """Filled rectangle; long side along angle_deg (0 = horizontal, 90 = vertical, CCW on screen)."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    t = np.deg2rad(angle_deg)
    u = (xx - cx) * np.cos(t) - (yy - cy) * np.sin(t)   # along the long side
    v = (xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)   # across it
    return ((np.abs(u) <= length / 2.0) & (np.abs(v) <= width / 2.0)).astype(np.uint8)


def polygon_mask(shape: tuple[int, int], points_yx: np.ndarray) -> np.ndarray:
    """Pixels whose centre lies inside the polygon [[y, x], ...]."""
    from matplotlib.path import Path as MplPath

    yy, xx = np.mgrid[: shape[0], : shape[1]]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    path = MplPath(np.asarray(points_yx, float)[:, ::-1])
    return path.contains_points(pts, radius=1e-9).reshape(shape).astype(np.uint8)


def roi_geometry_2d(mask: np.ndarray) -> dict:
    """Centroid, area, equal-area radius, long-axis angle (CCW on screen, 5-degree steps), length, width."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return dict(area=0, centroid_y=None, centroid_x=None, equiv_radius=None, angle_deg=None,
                    length=None, width=None)
    cy, cx = float(ys.mean()), float(xs.mean())
    if ys.size >= 3:
        cov = np.cov(np.vstack([xs - cx, -(ys - cy)]))  # x right, y up -> CCW angles
        w, v = np.linalg.eigh(cov)
        major = v[:, int(np.argmax(w))]
        ang = float(np.degrees(np.arctan2(major[1], major[0])) % 180)
    else:
        ang = 0.0
    t = np.deg2rad(ang)
    u = (xs - cx) * np.cos(t) - (ys - cy) * np.sin(t)
    vv = (xs - cx) * np.sin(t) + (ys - cy) * np.cos(t)
    return dict(area=int(ys.size), centroid_y=round(cy, 2), centroid_x=round(cx, 2),
                equiv_radius=round(float(np.sqrt(ys.size / np.pi)), 2), angle_deg=snap_angle(ang),
                angle_raw_deg=round(ang, 1), length=round(float(u.max() - u.min() + 1), 1),
                width=round(float(vv.max() - vv.min() + 1), 1))


def mask_stats(mask: np.ndarray) -> dict:
    """Centroid (y, x) and area of a 2D mask."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return dict(area=0, centroid_y=None, centroid_x=None)
    return dict(area=int(ys.size), centroid_y=round(float(ys.mean()), 2), centroid_x=round(float(xs.mean()), 2))


# --------------------------------------------------------------------------- API
class RoiApi:
    """AI-facing operations on a ReviewSession (duck-typed; see set_review_viewer.ReviewSession).

    Args:
        session: The review session (current set, df, file operations).
        on_change: Called with a short message after anything that changes the display
            (the viewer passes its redraw here).
        actor: Default actor written to the action log.
    """

    def __init__(self, session, on_change: Callable[[str], None] | None = None, actor: str = "ai"):
        self.session = session
        self.on_change = on_change or (lambda msg: None)
        self.actor = actor
        self._undo: list[tuple[str, np.ndarray, str]] = []  # (mask path, previous stack, description)
        self._backed_up: set[str] = set()

    # -- paths / reading
    def _base(self) -> str:
        return os.path.splitext(self.session.current[2])[0]

    def _mask_path(self, roi_type: str) -> str:
        if roi_type not in ROI_TYPES:
            raise ValueError(f"roi_type must be one of {ROI_TYPES}")
        return f"{self._base()}_{roi_type}_roi_mask.tif"

    def _phases_and_files(self) -> tuple[list[str], list[str]]:
        info = f"{self._base()}_frame_info.csv"
        if not os.path.exists(info):
            raise FileNotFoundError(f"frame_info.csv missing: {info}")
        fi = pd.read_csv(info)
        phases = fi["phase"].astype(str).tolist() if "phase" in fi.columns else []
        files = fi["filename"].astype(str).tolist() if "filename" in fi.columns else [""] * len(phases)
        return phases, files

    @staticmethod
    def _read_stack(path: str, n: int | None = None) -> np.ndarray | None:
        import tifffile

        if not os.path.exists(path):
            return None
        a = tifffile.imread(path)
        if a.ndim == 2:
            a = np.repeat(a[None], n or 1, axis=0)
        return a

    def _log(self, action: str, params: dict, result: str, actor: str | None) -> None:
        g, s, _ = self.session.current
        path = os.path.join(os.path.dirname(os.path.abspath(self.session.pkl_path)), LOG_NAME)
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "actor", "group", "set_label", "action", "params", "result"])
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), actor or self.actor, g, f"{s:g}",
                        action, json.dumps(params, default=str), result])

    # -- read-only
    def list_sets(self) -> list[dict]:
        out = []
        for k, (g, s, tiff) in enumerate(self.session.sets):
            out.append(dict(index=k, group=g, set_label=float(s), rejected=bool(self.session.rejected(k)),
                            current=k == self.session.i))
        return out

    def state(self) -> dict:
        """Current set as numbers (what the tiles show)."""
        from set_review_viewer import read_ignored_frames

        g, s, tiff = self.session.current
        phases, files = self._phases_and_files()
        n = len(phases)
        spine = self._read_stack(self._mask_path("Spine"), n)
        shaft = self._read_stack(self._mask_path("DendriticShaft"), n)
        ignored = read_ignored_frames(tiff)
        frames = []
        for i in range(n):
            f = dict(index=i, phase=phases[i], file=files[i], ignored=os.path.basename(files[i]).lower() in ignored)
            if spine is not None and i < len(spine):
                f["spine"] = mask_stats(spine[i] > 0)
                if shaft is not None and i < len(shaft):
                    f["spine_shaft_overlap_px"] = int(((spine[i] > 0) & (shaft[i] > 0)).sum())
            if shaft is not None and i < len(shaft):
                f["shaft"] = mask_stats(shaft[i] > 0)
            frames.append(f)
        unc = None
        try:
            xy = self.session.uncaging_xy()
            unc = None if xy is None else dict(x=float(xy[0]), y=float(xy[1]))
        except Exception:  # noqa: BLE001 - informative only
            unc = None
        shape = None if spine is None else list(spine.shape[1:])
        return dict(index=self.session.i, n_sets=len(self.session.sets), group=g, set_label=float(s),
                    rejected=bool(self.session.rejected()), image_shape_yx=shape, uncaging_xy=unc,
                    n_undo=len(self._undo), coordinate_note="pixels of the aligned TIFF; dy>0 down, dx>0 right",
                    frames=frames)

    def render_png(self, dpi: int = 80) -> bytes:
        """The tiled review figure of the current set (same as the viewer) as PNG bytes."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from set_review_panel import draw_set_review

        fig = Figure(figsize=(16, 6))
        FigureCanvasAgg(fig)
        draw_set_review(fig, self.session.review())
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        return buf.getvalue()

    def render_frames_png(self, frames: Any = None, half: int = 16, max_frames: int = 8,
                          center_y: float | None = None, center_x: float | None = None) -> bytes:
        """Enlarged crops of selected frames with TIFF pixel coordinates on the axes.

        Red = Spine ROI, cyan = DendriticShaft ROI, yellow x = uncaging position (pre/unc frames).
        Default frames: first and last pre, and up to 6 post frames spread over time. The crop is
        centred on the Spine ROI of the first shown frame and is the same for all panels, so
        positions can be compared and dy/dx read off the axes.
        """
        import tifffile
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        phases, files = self._phases_and_files()
        n = len(phases)
        if frames is None:
            pre = [i for i, p in enumerate(phases) if str(p).lower() == "pre"]
            post = [i for i, p in enumerate(phases) if str(p).lower() == "post"]
            pick = [post[k] for k in np.linspace(0, len(post) - 1, num=min(6, len(post))).round().astype(int)] if post else []
            idx = list(dict.fromkeys(([pre[0]] if pre else []) + ([pre[-1]] if len(pre) > 1 else []) + pick))
        else:
            idx = select_frames(phases, frames)
        idx = thin_to(idx, max_frames)
        img = tifffile.imread(self.session.current[2])
        img = img[None] if img.ndim == 2 else img
        spine = self._read_stack(self._mask_path("Spine"), n)
        shaft = self._read_stack(self._mask_path("DendriticShaft"), n)
        st = mask_stats(spine[idx[0]] > 0) if spine is not None else dict(centroid_y=None)
        cy = st["centroid_y"] if st["centroid_y"] is not None else img.shape[1] / 2
        cx = st["centroid_x"] if st.get("centroid_x") is not None else img.shape[2] / 2
        if center_y is not None and center_x is not None:  # look elsewhere than the current ROI
            cy, cx = float(center_y), float(center_x)
        h, w = img.shape[1:]
        y0 = int(np.clip(round(cy) - half, 0, max(0, h - 2 * half)))
        x0 = int(np.clip(round(cx) - half, 0, max(0, w - 2 * half)))
        ys, xs = slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half)
        try:
            unc = self.session.uncaging_xy()
        except Exception:  # noqa: BLE001
            unc = None
        cols = min(4, len(idx))
        rows = int(np.ceil(len(idx) / cols))
        fig = Figure(figsize=(3.4 * cols, 3.5 * rows))
        FigureCanvasAgg(fig)
        extent = (x0 - 0.5, x0 + 2 * half - 0.5, y0 + 2 * half - 0.5, y0 - 0.5)
        for k, t in enumerate(idx):
            ax = fig.add_subplot(rows, cols, k + 1)
            crop = img[t][ys, xs].astype(float)
            lo, hi = np.percentile(crop, [1, 99.7])
            ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
            for stack, color in ((shaft, "cyan"), (spine, "red")):
                if stack is not None and t < len(stack) and (stack[t][ys, xs] > 0).any():
                    ax.contour(np.arange(x0, x0 + 2 * half), np.arange(y0, y0 + 2 * half),
                               (stack[t][ys, xs] > 0).astype(float), levels=[0.5], colors=color, linewidths=1.2)
            ph = str(phases[t]).lower()
            if unc is not None and (ph == "pre" or ph.startswith("unc")):
                ax.plot(unc[0], unc[1], "x", color="yellow", ms=9, mew=2)
            if spine is not None and t < len(spine):
                s = mask_stats(spine[t] > 0)
                if s["centroid_x"] is not None:
                    ax.plot(s["centroid_x"], s["centroid_y"], "+", color="red", ms=8)
            ax.set_title(f"frame {t} ({phases[t]})", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_xticks(range(x0, x0 + 2 * half + 1, 4))
            ax.set_yticks(range(y0, y0 + 2 * half + 1, 4))
            ax.grid(color="white", alpha=0.15, linewidth=0.5)
        g, s_lab, _ = self.session.current
        fig.suptitle(f"{g} set {s_lab:g}  (x right, y down; TIFF pixels; red + = Spine ROI centroid)", fontsize=9)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        return buf.getvalue()

    # -- navigation
    def goto(self, index: int | None = None, group: str | None = None, set_label: float | None = None) -> dict:
        if index is None:
            matches = [k for k, (g, s, _) in enumerate(self.session.sets)
                       if (group is None or str(g) == str(group)) and (set_label is None or float(s) == float(set_label))]
            if not matches:
                raise ValueError(f"no set with group={group!r} set_label={set_label!r}")
            index = matches[0]
        if not 0 <= int(index) < len(self.session.sets):
            raise ValueError(f"index out of range 0..{len(self.session.sets) - 1}")
        self.session.i = int(index)
        self._undo.clear()  # undo is per set
        self.on_change("moved to this set (API)")
        return self.state()

    # -- edits
    def move_roi(self, dy: int, dx: int, frames: Any = "all", roi_type: str = "Spine", requantify: bool = True,
                 reason: str = "", actor: str | None = None) -> dict:
        """Translate the ROI of the selected frames by (dy, dx) whole pixels and re-quantify."""
        dy, dx = int(dy), int(dx)
        if max(abs(dy), abs(dx)) > MAX_MOVE_PX:
            raise ValueError(f"move larger than {MAX_MOVE_PX} px refused; use several smaller moves if intended")
        stack, idx, path = self._load_for_edit(roi_type, frames)
        lost = [i for i in idx if (shift_mask(stack[i] > 0, dy, dx).sum() < (stack[i] > 0).sum())]
        if lost:
            raise ValueError(f"move would push the ROI out of the image on frames {lost}")
        new = stack.copy()
        for i in idx:
            new[i] = shift_mask(stack[i], dy, dx)
        params = dict(dy=dy, dx=dx, frames=frames, roi_type=roi_type, reason=reason)
        return self._commit(path, stack, new, idx, "move_roi", params, requantify, actor,
                            f"{roi_type} ROI moved dy={dy} dx={dx}")

    # -- shapes
    def _load_for_edit(self, roi_type: str, frames: Any) -> tuple[np.ndarray, list[int], str]:
        phases, _ = self._phases_and_files()
        path = self._mask_path(roi_type)
        stack = self._read_stack(path, len(phases))
        if stack is None:
            raise FileNotFoundError(f"no {roi_type} mask: {path}")
        return stack, select_frames(phases[: len(stack)], frames), path

    def _commit(self, path: str, old: np.ndarray, new: np.ndarray, idx: list[int], action: str, params: dict,
                requantify: bool, actor: str | None, message: str) -> dict:
        """Backup once, push undo, write, re-quantify, log, refresh."""
        import tifffile

        empty = [i for i in idx if not (new[i] > 0).any()]
        if empty:
            raise ValueError(f"the ROI would be empty on frames {empty}")
        if path not in self._backed_up:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            tifffile.imwrite(f"{os.path.splitext(path)[0]}.bak_api_{stamp}.tif", old, photometric="minisblack")
            self._backed_up.add(path)
        self._undo.append((path, old, f"{action} {json.dumps(params, default=str)}"))
        self._write_mask(path, new.astype(old.dtype))
        n_rows = self.session.requantify_current() if requantify else None
        self._log(action, params, f"{len(idx)} frames changed; requantified={n_rows}", actor)
        self.on_change(f"{message} on {len(idx)} frames (API)")
        return dict(changed_frames=idx, moved_frames=idx, requantified_rows=n_rows, state=self.state())

    def roi_geometry(self, roi_type: str = "Spine", frames: Any = "all") -> list[dict]:
        """Shape numbers of the current ROI per frame (see roi_geometry_2d)."""
        stack, idx, _ = self._load_for_edit(roi_type, frames)
        return [dict(frame=i, **roi_geometry_2d(stack[i] > 0)) for i in idx]

    def set_circle(self, radius: float | None = None, frames: Any = "all", cy: float | None = None,
                   cx: float | None = None, roi_type: str = "Spine", requantify: bool = True, reason: str = "",
                   actor: str | None = None, uniform: bool = True) -> dict:
        """Replace the ROI of the selected frames by a filled circle.

        Centre: (cy, cx) if given (same on all selected frames), else each frame's current ROI
        centroid, so the per-frame tracking is kept; centres are rounded to whole pixels.
        radius None = the largest equal-area radius of the current ROI over the set's frames.

        uniform (default True): the radius is the same on every frame of the set. Frames outside
        ``frames`` that have an ROI are redrawn as circles of the same radius at their own centroid,
        so the ROI area never differs between frames (the spine value is a mean intensity).
        Changing the radius = calling this again with the new radius.
        """
        stack, idx, path = self._load_for_edit(roi_type, frames)
        if radius is None:
            radii = [roi_geometry_2d(stack[i] > 0)["equiv_radius"] for i in range(len(stack))]
            radii = [r for r in radii if r is not None]
            radius = max(radii) if radii else None
        if radius is None:
            raise ValueError("no current ROI; give cy, cx and radius")
        if not 1 <= float(radius) <= MAX_RADIUS_PX:
            raise ValueError(f"radius must be 1..{MAX_RADIUS_PX} px")
        targets = list(idx)
        if uniform:
            targets = sorted(set(idx) | {i for i in range(len(stack)) if (stack[i] > 0).any()})
        new = stack.copy()
        on = int(stack.max()) if stack.max() > 0 else 255
        used = []
        for i in targets:
            g = roi_geometry_2d(stack[i] > 0)
            explicit = i in idx and cy is not None and cx is not None
            yc = cy if explicit else g["centroid_y"]
            xc = cx if explicit else g["centroid_x"]
            if yc is None:
                raise ValueError(f"frame {i}: no current ROI; give cy and cx")
            new[i] = circle_mask(stack[i].shape, yc, xc, radius) * on
            used.append(dict(frame=i, cy=int(round(float(yc))), cx=int(round(float(xc))),
                             radius=round(float(radius), 2)))
        params = dict(radius=radius, cy=cy, cx=cx, frames=frames, roi_type=roi_type, uniform=uniform, reason=reason)
        out = self._commit(path, stack, new, targets, "set_circle", params, requantify, actor,
                           f"{roi_type} ROI -> circle r={radius}")
        out["circles"] = used
        return out

    def spine_radius(self, frames: Any = "pre+post", margin_px: float = 1.5, max_px: float = 6.0) -> dict:
        """Measure the spine head on each frame and suggest one radius for the whole set.

        Head size per frame = equal-area radius of the half-maximum region around the current Spine
        ROI centroid, excluding the DendriticShaft ROI (see head_radius_halfmax). Suggested radius =
        head at its largest (2nd-largest frame) + margin_px, clipped to 3..max_px, rounded to 0.5 px.
        Read-only; pass the result to set_circle(radius=...).
        """
        import tifffile

        stack, idx, _ = self._load_for_edit("Spine", frames)
        shaft = self._read_stack(self._mask_path("DendriticShaft"), len(stack))
        img = tifffile.imread(self.session.current[2])
        if img.ndim == 2:
            img = img[None]
        per = []
        for i in idx:
            g = roi_geometry_2d(stack[i] > 0)
            if g["centroid_y"] is None or i >= len(img):
                per.append(dict(frame=i, head_radius=None, leaked=False))
                continue
            r, leaked = head_radius_halfmax(img[i], g["centroid_y"], g["centroid_x"],
                                            None if shaft is None else shaft[i] > 0)
            per.append(dict(frame=i, head_radius=None if r is None else round(r, 2), leaked=leaked))
        clean = [p["head_radius"] for p in per if not p["leaked"]]
        radius, capped = suggest_spine_radius(clean or [p["head_radius"] for p in per], margin_px, max_px=max_px)
        largest = max((p for p in per if p["head_radius"] is not None), key=lambda p: p["head_radius"], default=None)
        return dict(suggested_radius=radius, capped=capped, margin_px=margin_px,
                    largest_frame=None if largest is None else largest["frame"],
                    n_leaked=sum(p["leaked"] for p in per), frames=per,
                    note="leaked = head region ran into the neck/dendrite/neighbour on that frame (not used); "
                         "capped = head + margin exceeded max_px; check those visually.")

    def set_rectangle(self, length: float | None = None, width: float | None = None, angle_deg: float | None = None,
                      frames: Any = "all", cy: float | None = None, cx: float | None = None,
                      roi_type: str = "DendriticShaft", requantify: bool = True, reason: str = "",
                      actor: str | None = None) -> dict:
        """Replace the ROI of the selected frames by a rotated filled rectangle.

        angle_deg: direction of the long side; 0 = horizontal, 90 = vertical, counterclockwise on
        screen positive; rounded to a multiple of ANGLE_STEP_DEG. Values not given are taken from
        each frame's current ROI (centroid, principal angle, length, width), so e.g. only the angle
        or only the width can be changed.
        """
        stack, idx, path = self._load_for_edit(roi_type, frames)
        new = stack.copy()
        on = int(stack.max()) if stack.max() > 0 else 255
        used = []
        for i in idx:
            g = roi_geometry_2d(stack[i] > 0)
            yc = cy if cy is not None else g["centroid_y"]
            xc = cx if cx is not None else g["centroid_x"]
            ang = snap_angle(angle_deg if angle_deg is not None else g["angle_deg"])
            ln = length if length is not None else g["length"]
            wd = width if width is not None else g["width"]
            if yc is None or ln is None or wd is None:
                raise ValueError(f"frame {i}: no current ROI; give cy, cx, length, width and angle_deg")
            if not (1 <= float(ln) <= MAX_RECT_PX and 1 <= float(wd) <= MAX_RECT_PX):
                raise ValueError(f"length and width must be 1..{MAX_RECT_PX} px")
            new[i] = rectangle_mask(stack[i].shape, yc, xc, ln, wd, ang) * on
            used.append(dict(frame=i, cy=round(float(yc), 2), cx=round(float(xc), 2), length=round(float(ln), 2),
                             width=round(float(wd), 2), angle_deg=ang))
        params = dict(length=length, width=width, angle_deg=angle_deg, cy=cy, cx=cx, frames=frames,
                      roi_type=roi_type, reason=reason)
        out = self._commit(path, stack, new, idx, "set_rectangle", params, requantify, actor,
                           f"{roi_type} ROI -> rectangle")
        out["rectangles"] = used
        return out

    def set_polygon(self, points: list, frames: Any = "all", relative_to_centroid: bool = False,
                    roi_type: str = "Spine", requantify: bool = True, reason: str = "",
                    actor: str | None = None) -> dict:
        """Replace the ROI of the selected frames by a filled polygon.

        points: [[y, x], ...] (at least 3) in TIFF pixels, or offsets from each frame's current ROI
        centroid when relative_to_centroid is true (the polygon then follows the tracking).
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError("points must be a list of at least 3 [y, x] pairs")
        stack, idx, path = self._load_for_edit(roi_type, frames)
        new = stack.copy()
        on = int(stack.max()) if stack.max() > 0 else 255
        for i in idx:
            p = pts
            if relative_to_centroid:
                g = roi_geometry_2d(stack[i] > 0)
                if g["centroid_y"] is None:
                    raise ValueError(f"frame {i}: no current ROI to be relative to")
                p = pts + np.array([g["centroid_y"], g["centroid_x"]])
            new[i] = polygon_mask(stack[i].shape, p) * on
        params = dict(points=pts.tolist(), relative_to_centroid=relative_to_centroid, frames=frames,
                      roi_type=roi_type, reason=reason)
        return self._commit(path, stack, new, idx, "set_polygon", params, requantify, actor,
                            f"{roi_type} ROI -> polygon")

    @staticmethod
    def _write_mask(path: str, stack: np.ndarray) -> None:
        import tifffile

        tmp = f"{path}.tmp_{os.getpid()}.tif"
        tifffile.imwrite(tmp, stack, photometric="minisblack")
        from set_review_viewer import _atomic_replace

        _atomic_replace(tmp, path)

    def undo(self, requantify: bool = True, actor: str | None = None) -> dict:
        """Restore the mask before the last move_roi of this set."""
        if not self._undo:
            raise ValueError("nothing to undo for this set")
        path, prev, what = self._undo.pop()
        self._write_mask(path, prev)
        n_rows = self.session.requantify_current() if requantify else None
        self._log("undo", dict(undone=what), f"requantified={n_rows}", actor)
        self.on_change(f"undone: {what} (API)")
        return dict(undone=what, state=self.state())

    def set_reject(self, rejected: bool, reason: str = "", actor: str | None = None) -> dict:
        """Reject or un-reject the current set (same flag file and pkl column as the viewer)."""
        if bool(rejected) != bool(self.session.rejected()):
            self.session.toggle_reject()
        self._log("set_reject", dict(rejected=bool(rejected), reason=reason), "ok", actor)
        self.on_change(("rejected" if rejected else "un-rejected") + " (API)")
        return self.state()

    def toggle_ignore_frame(self, frame: int, actor: str | None = None) -> dict:
        """Ignore one pre/post frame, or put it back (same as clicking a tile)."""
        phases, files = self._phases_and_files()
        if not str(phases[int(frame)]).lower() in ("pre", "post"):
            raise ValueError("only a pre or post frame can be ignored")
        on = self.session.toggle_ignore_frame(files[int(frame)])
        self._log("toggle_ignore_frame", dict(frame=int(frame)), "ignored" if on else "included", actor)
        self.on_change(("ignored" if on else "included") + f" frame {frame} (API)")
        return self.state()

    def requantify(self, actor: str | None = None) -> dict:
        n = self.session.requantify_current()
        self._log("requantify", {}, f"{n} rows", actor)
        self.on_change(f"re-quantified ({n} rows, API)")
        return self.state()


# --------------------------------------------------------------------------- HTTP
POST_METHODS = ("goto", "move_roi", "undo", "set_reject", "toggle_ignore_frame", "requantify", "render_frames",
                "roi_geometry", "set_circle", "set_rectangle", "set_polygon", "spine_radius")


def make_handler(api: RoiApi, run: Callable[[Callable[[], Any]], Any]):
    """HTTP handler; ``run`` executes a callable where the session may be touched (GUI thread)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, default=str).encode("utf-8"), "application/json")

        def do_GET(self):
            try:
                if self.path.startswith("/api/state"):
                    self._json(200, run(api.state))
                elif self.path.startswith("/api/sets"):
                    self._json(200, run(api.list_sets))
                elif self.path.startswith("/api/render"):
                    self._send(200, run(api.render_png), "image/png")
                else:
                    self._json(404, dict(error=f"unknown path {self.path}"))
            except Exception as exc:  # noqa: BLE001
                self._json(400, dict(error=repr(exc)))

        def do_POST(self):
            name = self.path.rstrip("/").split("/")[-1]
            if not self.path.startswith("/api/") or name not in POST_METHODS:
                self._json(404, dict(error=f"unknown method {self.path}"))
                return
            try:
                length = int(self.headers.get("Content-Length", 0) or 0)
                kwargs = json.loads(self.rfile.read(length) or b"{}") if length else {}
                if name == "render_frames":
                    self._send(200, run(lambda: api.render_frames_png(**kwargs)), "image/png")
                    return
                self._json(200, run(lambda: getattr(api, name)(**kwargs)))
            except Exception as exc:  # noqa: BLE001
                self._json(400, dict(error=repr(exc)))

    return Handler


def serve(api: RoiApi, port: int, run: Callable[[Callable[[], Any]], Any] | None = None,
          background: bool = True) -> ThreadingHTTPServer:
    """Start the HTTP API on 127.0.0.1:port. ``run`` defaults to calling directly (one lock)."""
    if run is None:
        lock = threading.Lock()

        def run(fn):
            with lock:
                return fn()

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(api, run))
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    else:
        server.serve_forever()
    return server


def start_viewer_api(session, viewer, port: int) -> ThreadingHTTPServer:
    """Attach the API to an open set review viewer; calls run on the Qt main thread."""
    from PyQt5.QtCore import QObject, pyqtSignal

    class _MainThreadCaller(QObject):
        call = pyqtSignal(object)

        def __init__(self):
            super().__init__()
            self.call.connect(self._run)

        @staticmethod
        def _run(job):
            fn, box, done = job
            try:
                box["value"] = fn()
            except Exception as exc:  # noqa: BLE001
                box["error"] = exc
            finally:
                done.set()

    caller = _MainThreadCaller()
    viewer._api_caller = caller  # keep a reference

    def run(fn):
        box, done = {}, threading.Event()
        caller.call.emit((fn, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def on_change(msg: str) -> None:
        viewer._fill_combo()
        viewer.redraw(msg)

    api = RoiApi(session, on_change=on_change)
    server = serve(api, port, run=run)
    print(f"Set review API on http://127.0.0.1:{server.server_address[1]}/api/  "
          f"(AI actions are logged to {LOG_NAME})")
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="Headless set review API (no window).")
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ch", type=int, default=2)
    ap.add_argument("--max-review-frames", type=int, default=None,
                    help="image tiles the rendered view holds (default: the panel's own 18). "
                         "A run longer than the priority window needs more, or the view stops "
                         "before the last post frames and they are never checked.")
    ap.add_argument("--review-priority-min", type=float, default=None,
                    help="post minutes kept in full before thinning; inf thins the whole post "
                         "series evenly")
    a = ap.parse_args()
    from set_review_viewer import ReviewSession

    extra = {}
    if a.max_review_frames is not None:
        extra["max_review_frames"] = a.max_review_frames
    if a.review_priority_min is not None:
        extra["review_priority_min"] = a.review_priority_min
    session = ReviewSession(a.pkl, a.csv, ch_1or2=a.ch, **extra)
    print(f"{len(session.sets)} sets; API on http://127.0.0.1:{a.port}/api/")
    serve(RoiApi(session), a.port, background=False)


if __name__ == "__main__":
    main()
