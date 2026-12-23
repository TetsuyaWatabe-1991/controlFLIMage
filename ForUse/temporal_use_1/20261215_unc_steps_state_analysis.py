"""How many states can one spine hold? Analysis of an uncaging-steps session (20261214/auto1).

The same spine was uncaged with 1, 2, 4, 8, 16 and 32 pulses, 60 min apart
(tpem_low_high_spine_multi_respan_online_capped_unc_steps.py). The whole series of a spine is one
set with one Sonnet-drawn circle ROI (20261215_unc_steps_respan_quant.py, run ``sonnet_20261214``).

Two readouts per step, both relative to the spine before the first uncaging:

* transient = the first z-stack after the uncaging (response; 6-14 min later, ``transient_delay_min``).
  Changed after the first look at the data: the original window (<= 12 min) had no frame after step 1
  in three pos001 fields,
* sustained = mean of the z-stacks from ``SUSTAINED_FROM_MIN`` after the uncaging to the next one
  (what the spine still holds; only this one can be called a stored state).

Control: the other tracked spines of the same fields (never uncaged), measured with an automatic
circle on the same frames. They show how many "states" slow drift and noise produce without any
stimulus. The automatic circle is checked against the Sonnet ROI on the stimulated spines.

Number of states of a spine = the largest number of sustained plateaus that are pairwise different
given the frame-to-frame noise of that spine (two-sided, Bonferroni over all plateau pairs).

The volume stands in for synaptic strength: EPSCs cannot be recorded by patch clamp for this many hours.

Everything is written to <session>/unc_steps_analysis/ (data side).

    python 20261215_unc_steps_state_analysis.py            # full run
    python 20261215_unc_steps_state_analysis.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
CTRL = HERE.parents[1]
for p in (CTRL, CTRL / "gui_roi_analysis", CTRL / "ForUse"):
    sys.path.insert(0, str(p))

SESSION = Path(r"G:/ImagingData/Tetsuya/20261214/auto1")
RUN_DIR = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/sonnet_20261214")
OUT = SESSION / "unc_steps_analysis"
CSV_NAME = "combined_df_respan_intensity_lifetime_all_frames.csv"
PKL_NAME = "combined_df_respan.pkl"

SUSTAINED_FROM_MIN = 30.0
ALPHA = 0.05
#: Spine of the "what was done" figure, and the time after each train of its RFP image (30-60 min window).
EXAMPLE_GROUP = "cnt_pos001_pos1__highmag_6_"
EXAMPLE_IMAGE_MIN = 45.0
#: The only spine with four separable levels, shown in the same way with its levels marked.
FOUR_STATE_GROUP = "cnt_pos002_pos1__highmag_6_"
#: A spine counts as responding when F/F0 exceeds this within 1 s of the first pulse in any step.
GCAMP_MIN_FF0 = 2.0

UNC = "#e08a00"
STIM, NEIGH, INK, MUTED = "#c8372d", "#8a8a86", "#222222", "#6b6b68"
STEP_BLUES = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
SHAFT = "#4aa3df"
LEVEL_BLUES = ["#86b6ef", "#3f8ae0", "#1c5cab", "#0b2a55"]
UNASSIGNED = "#b5b5b0"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "legend.frameon": False})


# ------------------------------------------------------------------ pure helpers
def short_name(group: str) -> str:
    """cnt_pos001_pos1__highmag_3_ -> pos001 f3."""
    m = re.search(r"(pos\d+)_pos\d+__highmag_(\d+)", group)
    return f"{m.group(1)} f{m.group(2)}" if m else group


def window_table(t: np.ndarray, y: np.ndarray, unc_min: np.ndarray) -> pd.DataFrame:
    """Plateau table of one spine: step 0 (pre) and every uncaging step.

    Args:
        t: frame times in minutes from the first uncaging.
        y: volume relative to the pre mean.
        unc_min: uncaging times (minutes from the first uncaging), one per step.
    """
    y = np.maximum(y, 1e-3)  # a lost spine can reach the background level
    pre = y[t < unc_min[0]]
    rows = [dict(step=0, transient=np.nan, transient_delay_min=np.nan, sustained=np.mean(pre), log_level=np.mean(np.log(pre)),
                 log_sd=np.std(np.log(pre), ddof=1), n=len(pre))]
    edges = list(unc_min) + [np.inf]
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        first = np.flatnonzero((t > a) & (t < b))[0]
        late = y[(t >= a + SUSTAINED_FROM_MIN) & (t < b)]
        rows.append(dict(step=k, transient=y[first], transient_delay_min=t[first] - a, sustained=np.mean(late),
                         log_level=np.mean(np.log(late)), log_sd=np.std(np.log(late), ddof=1), n=len(late)))
    return pd.DataFrame(rows)


def bonferroni_z(n: int, alpha: float = ALPHA) -> float:
    """Critical z of a two-sided test over all pairs of n plateaus."""
    return float(stats.norm.ppf(1 - alpha / (n * (n - 1) / 2) / 2))


def comparison_half_width(se: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Half width (log units) of the bars drawn for a comparison by eye.

    Two bars of similar width stop overlapping when the difference becomes significant
    (exact for equal standard errors).
    """
    return bonferroni_z(len(se), alpha) * se / np.sqrt(2)


def uncorrected_alpha(n: int, alpha: float = ALPHA) -> float:
    """Alpha to pass to the Bonferroni helpers so that every single pair is tested at ``alpha``."""
    return alpha * n * (n - 1) / 2


def assign_levels(level: np.ndarray, se: np.ndarray, reps: list[int], alpha: float = ALPHA) -> list[int | None]:
    """Level (0 = lowest) of every plateau, None when it fits more than one of the representative plateaus."""
    z = bonferroni_z(len(level), alpha)
    out: list[int | None] = []
    for i in range(len(level)):
        fits = [k for k, j in enumerate(reps) if i == j or abs(level[i] - level[j]) <= z * np.hypot(se[i], se[j])]
        out.append(reps.index(i) if i in reps else (fits[0] if len(fits) == 1 else None))
    return out


def count_levels(level: np.ndarray, se: np.ndarray, alpha: float = ALPHA) -> tuple[int, list[int]]:
    """Largest set of plateaus that are pairwise different (Bonferroni z over all pairs).

    Returns the number of levels and the indices of the plateaus that represent them.
    """
    n = len(level)
    z = bonferroni_z(n, alpha)
    order = np.argsort(level)
    best: dict[int, list[int]] = {}
    for pos, i in enumerate(order):
        chain = [int(i)]
        for j in order[:pos]:
            prev = best[int(j)]
            if len(prev) + 1 > len(chain) and all(level[i] - level[k] > z * np.hypot(se[i], se[k]) for k in prev):
                chain = prev + [int(i)]
        best[int(i)] = chain
    longest = max(best.values(), key=len)
    return len(longest), longest


# ------------------------------------------------------------------ loading
def load_steps(group: str) -> pd.DataFrame:
    """uncaging_steps.csv of one field."""
    return pd.read_csv(SESSION / group.rstrip("_") / "uncaging_steps.csv").sort_values("step").reset_index(drop=True)


def file_times(df: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """File name -> acquisition start, for every file of the session table (uncaging files too)."""
    return {os.path.basename(str(f)).lower(): pd.Timestamp(d) for f, d in zip(df["file_path"], df["dt"])}


def ai_set_table() -> pd.DataFrame:
    """group, batch, folder, ai_rejected and confidence of every set of the Sonnet run."""
    rows = []
    for folder in sorted(glob.glob(str(RUN_DIR / "batch_[0-9][0-9]"))):
        df = pd.read_pickle(os.path.join(folder, PKL_NAME))
        rep = RUN_DIR / "agent_reports" / f"{os.path.basename(folder)}.md"
        text = rep.read_text(encoding="utf-8") if rep.exists() else ""
        for g, sdf in df[df["nth_set_label"] >= 0].groupby("group"):
            flag = glob.glob(os.path.join(folder, "tif", f"{g}_0.0_*_rejected.flag"))
            part = text.split(g, 1)[1] if g in text else ""
            part = re.split(r"\n\s*[-#*]*\s*\**Set \d", part)[0]
            m = re.search(r"confidence[^:\n]*:?\**:?\s*([^\n]+)", part, re.I)
            tiff = str(sdf["after_align_full_save_path"].dropna().iloc[0])
            rows.append(dict(group=g, set_label=0.0, run=RUN_DIR.name, batch=os.path.basename(folder), folder=folder,
                             tiff=tiff, ai_rejected=bool(flag), confidence=m.group(1).strip() if m else ""))
    return pd.DataFrame(rows)


def stim_trace(row: dict, unc0: pd.Timestamp) -> pd.DataFrame:
    """Background-subtracted spine and shaft intensity of the pre/post frames (Sonnet ROI)."""
    q = pd.read_csv(os.path.join(row["folder"], CSV_NAME))
    if not (q["group"] == row["group"]).any():  # excluded by the AI: show the automatic ROI of the session
        q = pd.read_csv(SESSION / CSV_NAME)
    q = q[(q["group"] == row["group"]) & q["phase"].isin(["pre", "post"])].copy()
    q["t_min"] = (pd.to_datetime(q["acq_time_str"]) - unc0).dt.total_seconds() / 60
    q = q.sort_values("t_min")
    for roi in ("Spine", "DendriticShaft"):
        q[roi] = (q[f"{roi}_Ch2_intensity"] - q["Background_Ch2_intensity"]) / q["nAveFrame"]
        q[roi + "_rel"] = q[roi] / q.loc[q["phase"] == "pre", roi].mean()
    return q[["file_path", "phase", "t_min", "Spine", "DendriticShaft", "Spine_rel", "DendriticShaft_rel"]]


def gcamp_steps(group: str) -> pd.DataFrame:
    """Online GCaMP F/F0 of the uncaged spine, one block per step (gcamp_steps.csv)."""
    g = pd.read_csv(SESSION / group.rstrip("_") / "respan_quant_cache" / "round_00" / "gcamp_steps.csv")
    return g[g["selected"].astype(str) == "True"].copy()


def gcamp_peak(g: pd.DataFrame) -> pd.Series:
    """Max F/F0 within 1 s of the first pulse, per step."""
    return g[(g["time_sec"] >= 0) & (g["time_sec"] <= 1.0)].groupby("step")["ff0"].max()


# ------------------------------------------------------------------ automatic circle (control spines)
def track_crop(img: np.ndarray, template: np.ndarray, y: int, x: int, half: int, search: int) -> tuple[int, int]:
    """Whole-pixel position near (y, x) where the crop correlates best with the template."""
    best, pos = -2.0, (y, x)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            yy, xx = y + dy, x + dx
            if yy - half < 0 or xx - half < 0 or yy + half >= img.shape[0] or xx + half >= img.shape[1]:
                continue
            crop = img[yy - half:yy + half + 1, xx - half:xx + half + 1]
            r = np.corrcoef(crop.ravel(), template.ravel())[0, 1]
            if r > best:
                best, pos = r, (yy, xx)
    return pos


def auto_circle_trace(sdf: pd.DataFrame, zyx_pre1: tuple[float, float, float], radius: float | None,
                      unc0: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    """Circle ROI mean (minus the 20th percentile) of one spine on every pre/post frame.

    The position is given on the first pre frame (raw pixels). Every frame is moved by the same
    registration as the Sonnet stacks, z = +-1 slice max projection at the spine's own plane; the
    remaining local motion is followed by correlating the crop with the mean pre crop (+-3 px).
    radius None = the rule of the Sonnet run (largest half-max head + 1.5 px, 3-6 px).
    """
    from flim_fast_io import load_flim_intensity
    from set_review_api import circle_mask, head_radius_halfmax, suggest_spine_radius

    rows = sdf[sdf["phase"].isin(["pre", "post"])].sort_values("dt")
    s1 = rows.iloc[0][["shift_z", "shift_y", "shift_x"]].astype(float).to_numpy()
    z1, y1, x1 = zyx_pre1
    y_head, x_head = int(round(y1)) + int(round(s1[1])), int(round(x1)) + int(round(s1[2]))
    imgs = []
    for r in rows.itertuples():
        vol, _ = load_flim_intensity(str(r.file_path), use_cache=True)
        zc = int(np.clip(round(z1 + s1[0] - float(r.shift_z)), 0, vol.shape[0] - 1))
        img = np.asarray(vol[max(0, zc - 1):zc + 2, 0, 1]).max(axis=0).astype(float)
        imgs.append((ndi.shift(img, (round(r.shift_y), round(r.shift_x)), order=0), float(np.percentile(img, 20))))
    half = 10
    y0, x0 = (int(np.clip(v, half + 3, imgs[0][0].shape[0] - half - 4)) for v in (y_head, x_head))
    smooth = [ndi.gaussian_filter(i, 1.0) for i, _ in imgs]
    n_pre = int((rows["phase"] == "pre").sum())
    template = np.mean([s[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1] for s in smooth[:n_pre]], axis=0)
    centres = [track_crop(s, template, y0, x0, half, 3) for s in smooth]
    # head centre inside the template crop: brightest smoothed pixel within 2 px of the RESPAN head
    ty, tx = y_head - y0 + half, x_head - x0 + half
    ya, xa = max(0, ty - 2), max(0, tx - 2)
    sub = template[ya:ty + 3, xa:tx + 3]
    oy, ox = np.unravel_index(np.argmax(sub), sub.shape)
    dy, dx = int(ya + oy - half), int(xa + ox - half)
    if radius is None:
        radii = [head_radius_halfmax(i, cy + dy, cx + dx, None) for (i, _), (cy, cx) in zip(imgs, centres)]
        clean = [r for r, leaked in radii if r is not None and not leaked]
        radius, _ = suggest_spine_radius(clean or [r for r, _ in radii])
    val = [i[circle_mask(i.shape, cy + dy, cx + dx, radius) > 0].mean() - bg
           for (i, bg), (cy, cx) in zip(imgs, centres)]
    out = pd.DataFrame(dict(file_path=rows["file_path"].to_numpy(), phase=rows["phase"].to_numpy(),
                            t_min=(rows["dt"] - unc0).dt.total_seconds().to_numpy() / 60, value=val,
                            cy=[c[0] + dy for c in centres], cx=[c[1] + dx for c in centres]))
    out["rel"] = out["value"] / out.loc[out["phase"] == "pre", "value"].mean()
    return out, float(radius)


# ------------------------------------------------------------------ figures
def style_steps(ax, unc_min: np.ndarray, pulses: list[int], color: str | None = None) -> None:
    """Vertical line and pulse count at every uncaging."""
    for k, (t, n) in enumerate(zip(unc_min, pulses)):
        ax.axvline(t, color=color or STEP_BLUES[k], lw=1.4, zorder=0)
        ax.annotate(f"{n}x", (t, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -1),
                    textcoords="offset points", va="top", fontsize=8, color=INK)


def style_time_axis(ax) -> None:
    """Data in minutes, axis in hours: a tick every 0.5 h, a label every 1 h."""
    ax.xaxis.set_major_locator(mticker.MultipleLocator(60))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda m, _: f"{m / 60:.0f}"))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(30))
    ax.tick_params(axis="x", which="major", length=5)
    ax.tick_params(axis="x", which="minor", length=3, color=INK)


def spine_figure(rec: dict, out_png: Path) -> None:
    """One page per spine: crops, full time course, GCaMP of every step, level per step."""
    tr, unc, pulses, w = rec["trace"], rec["unc_min"], rec["pulses"], rec["windows"]
    base = os.path.splitext(rec["tiff"])[0]
    fi = pd.read_csv(base + "_frame_info.csv")
    stack = tifffile.imread(rec["tiff"]).astype(float)
    spine = tifffile.imread(base + "_Spine_roi_mask.tif") > 0
    shaft = tifffile.imread(base + "_DendriticShaft_roi_mask.tif") > 0
    tmin = {os.path.basename(f).lower(): t for f, t in zip(tr["file_path"], tr["t_min"])}
    ft = np.array([tmin.get(str(f).lower(), np.nan) if not str(p).startswith("unc") else np.nan
                   for f, p in zip(fi["filename"], fi["phase"])])
    pre_idx = np.flatnonzero(ft < 0)
    picks = [(int(pre_idx[-1]), "pre")]
    edges = list(unc) + [np.nanmax(ft) + 1]
    for k in range(len(unc)):
        after = np.flatnonzero((ft > edges[k]) & (ft < edges[k + 1]))
        picks += [(int(after[0]), f"{pulses[k]}x  +{ft[after[0]] - edges[k]:.0f} min"),
                  (int(after[-1]), f"{pulses[k]}x  +{ft[after[-1]] - edges[k]:.0f} min")]
    fig = plt.figure(figsize=(17, 9.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 2.0, 1.25], hspace=0.36, left=0.045, right=0.99, top=0.91, bottom=0.06)
    g0 = gs[0].subgridspec(1, len(picks), wspace=0.05)
    ys, xs = np.nonzero(spine[picks[0][0]])
    half = 17
    cy = int(np.clip(round(ys.mean()), half, stack.shape[1] - half))
    cx = int(np.clip(round(xs.mean()), half, stack.shape[2] - half))
    box = np.s_[cy - half:cy + half, cx - half:cx + half]
    vmax = np.percentile(np.stack([stack[i][box] for i, _ in picks]), 99.5)
    for j, (i, lab) in enumerate(picks):
        ax = fig.add_subplot(g0[j])
        ax.imshow(stack[i][box], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        for mask, color in ((shaft[i][box], SHAFT), (spine[i][box], STIM)):
            if mask.any():
                ax.contour(mask.astype(float), [0.5], colors=color, linewidths=1.0)
        ax.set_title(lab, fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    ax = fig.add_subplot(gs[1])
    for n in rec["neighbours"]:
        ax.plot(n["trace"]["t_min"], n["trace"]["rel"], color=NEIGH, lw=1, alpha=0.75, zorder=1)
    ax.plot(tr["t_min"], tr["DendriticShaft_rel"], color=SHAFT, lw=1, alpha=0.8, zorder=2)
    ax.plot(tr["t_min"], tr["Spine_rel"], "-o", color=STIM, lw=1.8, ms=4.5, mec="white", mew=0.5, zorder=3)
    for k in range(len(unc)):
        hi = unc[k + 1] if k + 1 < len(unc) else tr["t_min"].max() + 2
        ax.plot([unc[k] + SUSTAINED_FROM_MIN, hi], [w["sustained"].iloc[k + 1]] * 2, color=INK, lw=2.4,
                solid_capstyle="butt", zorder=4)
    ax.axhline(1, color="#bbb", lw=0.8, zorder=0)
    style_steps(ax, unc, pulses)
    handles = [plt.Line2D([], [], color=STIM, marker="o", ms=4, label="uncaged spine " + ("(automatic ROI)" if rec["ai_rejected"] else "(Sonnet ROI)")),
               plt.Line2D([], [], color=SHAFT, label="dendritic shaft"),
               plt.Line2D([], [], color=INK, lw=2.4, label=f"sustained level (>= {SUSTAINED_FROM_MIN:.0f} min)")]
    if rec["neighbours"]:
        handles.insert(1, plt.Line2D([], [], color=NEIGH, label=f"other spines, not uncaged (n={len(rec['neighbours'])})"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    style_time_axis(ax)
    ax.set_xlabel("Time from the first uncaging (h)")
    ax.set_ylabel("Spine volume (tdTomato, pre = 1)")
    ax.set_xlim(tr["t_min"].min() - 5, tr["t_min"].max() + 5)
    ax.set_ylim(0, None)
    g2 = gs[2].subgridspec(1, len(unc) + 2, wspace=0.3, width_ratios=[1] * len(unc) + [0.05, 1.7])
    g = rec["gcamp"]
    gmax = max(2.0, g["ff0"].max() * 1.05)
    for k in range(len(unc)):
        ax = fig.add_subplot(g2[k])
        x = g[g["step"] == k + 1]
        for t in x.loc[x["pulse"].astype(str) == "True", "time_sec"]:
            ax.axvline(t, color="#f0c27b", lw=0.8, zorder=0)
        ax.plot(x["time_sec"], x["ff0"], color="#2e8b57", lw=1.2)
        ax.set_ylim(0, gmax)
        ax.set_title(f"{pulses[k]}x", fontsize=8)
        ax.set_xlabel("s", fontsize=8)
        if k == 0:
            ax.set_ylabel("GCaMP6s F/F0 (spine)")
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(g2[-1])
    xk = np.arange(len(w))
    ax.plot(xk[1:], w["transient"][1:], "-^", color=STIM, lw=1.2, ms=6, mfc="white",
            label="transient (first stack)")
    ax.errorbar(xk, w["sustained"], yerr=w["sustained"] * rec["log_noise"] / np.sqrt(w["n"]), fmt="-o", color=INK,
                lw=1.6, ms=5, capsize=2, label="sustained (+- SEM)")
    ax.axhline(1, color="#bbb", lw=0.8, zorder=0)
    ax.set_xticks(xk, ["pre"] + [f"{n}x" for n in pulses])
    ax.set_ylabel("Volume (pre = 1)")
    ax.legend(fontsize=7, loc="upper left")
    extra = "" if rec["responding"] else "   |   NO GCaMP RESPONSE"
    if rec["ai_rejected"]:
        extra += "   |   EXCLUDED BY SONNET"
    fig.suptitle(f"20261214 auto1   {rec['group'].rstrip('_')}   |   separable sustained levels: {rec['n_levels']}"
                 f"   |   frame noise (CV) {rec['log_noise'] * 100:.0f}%   |   ROI confidence: "
                 f"{rec['confidence'][:40] or 'n/a'}{extra}", fontsize=10.5, x=0.045, ha="left")
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def nearest_after(t: np.ndarray, start: float, end: float, delay: float) -> int:
    """Index of the frame closest to start + delay among the frames between two uncagings."""
    idx = np.flatnonzero((t > start) & (t < end))
    return int(idx[np.argmin(np.abs(t[idx] - start - delay))])


def example_figure(rec: dict, out_png: Path, show_levels: bool = False) -> None:
    """What was done, shown on one spine: GCaMP of every train, RFP image after it, volume time course.

    show_levels adds the sustained levels to the time course and names the level of every image.
    """
    from gui_roi_respan_seg_masks import uncaging_xy_in_tiff

    tr, unc, pulses, g = rec["trace"].reset_index(drop=True), rec["unc_min"], rec["pulses"], rec["gcamp"]
    t = tr["t_min"].to_numpy()
    edges = list(unc) + [np.inf]
    shown = [int(np.flatnonzero(t < unc[0])[-1])] + [
        nearest_after(t, edges[k], edges[k + 1], EXAMPLE_IMAGE_MIN) for k in range(len(unc))]
    base = os.path.splitext(rec["tiff"])[0]
    fi = pd.read_csv(base + "_frame_info.csv")
    row_of = {str(f).lower(): i for i, (f, p) in enumerate(zip(fi["filename"], fi["phase"])) if not str(p).startswith("unc")}
    stack = tifffile.imread(rec["tiff"]).astype(float)
    roi = tifffile.imread(base + "_Spine_roi_mask.tif") > 0
    frames = [row_of[os.path.basename(tr["file_path"].iloc[i]).lower()] for i in shown]
    df = pd.read_pickle(os.path.join(rec["folder"], PKL_NAME))
    sdf = df[(df["group"] == rec["group"]) & (df["nth_set_label"] == rec["set_label"])]
    um = float(sdf["x_um"].dropna().iloc[0])
    xy = uncaging_xy_in_tiff(sdf, rec["tiff"])

    w = rec["windows"]
    lev = w["log_level"].to_numpy()
    group = assign_levels(lev, rec["log_noise"] / np.sqrt(w["n"].to_numpy()), rec["level_steps"])
    level_colors = [UNASSIGNED if k is None else LEVEL_BLUES[k] for k in group]
    level_names = ["between levels" if k is None else f"level {k + 1}" for k in group]

    n_col = len(unc) + 1
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(3, n_col, height_ratios=[1.0, 1.25, 1.25], hspace=0.42, wspace=0.12,
                          left=0.055, right=0.99, top=0.87, bottom=0.07)
    # GCaMP, one panel per train
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    dt = float(np.median(np.diff(g.loc[(g["step"] == len(unc)) & (g["pulse"].astype(str) == "True"), "time_sec"])))
    ax.text(0, 0.98, "GCaMP6s of the uncaged\nspine during each train", transform=ax.transAxes, va="top", fontsize=9.5)
    ax.text(0, 0.60, f"orange: uncaging pulse\n(every {dt:.2f} s)\n+ in Pre: uncaging point", transform=ax.transAxes, va="top", fontsize=9, color="#a86500")
    top = g["ff0"].max() * 1.22
    for k in range(len(unc)):
        ax = fig.add_subplot(gs[0, k + 1])
        x = g[g["step"] == k + 1]
        tp = x.loc[x["pulse"].astype(str) == "True", "time_sec"]
        ax.vlines(tp, 0, top, color=UNC, lw=0.6, alpha=0.3, zorder=0)
        ax.vlines(tp, top * 0.92, top, color=UNC, lw=1.3)
        ax.plot(x["time_sec"], x["ff0"], color="#2e8b57", lw=1.5)
        ax.axhline(1, color="#bbb", lw=0.7, zorder=0)
        ax.set_ylim(0, top)
        ax.set_xlim(-2.5, 18.5)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xlabel("s from the first pulse", fontsize=8)
        ax.set_title(f"Train {k + 1}:  {pulses[k]} pulse{'s' if pulses[k] > 1 else ''}\nat {unc[k] / 60:.1f} h",
                     fontsize=10, fontweight="bold", color=INK)
        if k == 0:
            ax.set_ylabel("GCaMP6s F/F0")
        else:
            ax.set_yticklabels([])
    # RFP images, same display range
    m = roi[frames[0]]
    ys, xs = np.nonzero(m)
    half = 20
    cy = int(np.clip(round(ys.mean()), half, stack.shape[1] - half))
    cx = int(np.clip(round(xs.mean()), half, stack.shape[2] - half))
    box = np.s_[cy - half:cy + half, cx - half:cx + half]
    vmax = max(stack[i][roi[i]].max() for i in frames)
    for j, (i, f) in enumerate(zip(shown, frames)):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(stack[f][box], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        ax.contour(roi[f][box].astype(float), [0.5], colors=STIM, linewidths=1.1)
        ax.set_xticks([]), ax.set_yticks([])
        if j == 0:
            if xy is not None:
                ax.plot(xy[0] - (cx - half), xy[1] - (cy - half), "+", color=UNC, ms=11, mew=1.8)
            bar = 2.0 / um
            ax.plot([2, 2 + bar], [3] * 2, color="white", lw=3, solid_capstyle="butt")
            ax.text(2 + bar / 2, 4.2, "2 um", color="white", ha="center", va="top", fontsize=8.5)
            ax.set_ylabel("tdTomato (RFP)")
            ax.set_title("Pre", fontsize=9.5)
        else:
            ax.set_title(f"{t[i] - unc[j - 1]:.0f} min after train {j}", fontsize=9.5)
        ax.set_xlabel(f"volume {tr['Spine_rel'].iloc[i]:.2f}" + (f"\n{level_names[j]}" if show_levels else ""), fontsize=9)
    # volume time course
    ax = fig.add_subplot(gs[2, :])
    ax.plot(t, tr["Spine_rel"], "-o", color=STIM, lw=1.8, ms=4, zorder=3)
    if show_levels:
        spans = [(t.min() - 2, 0.0)] + [(a + SUSTAINED_FROM_MIN, b) for a, b in zip(unc, list(unc[1:]) + [t.max() + 2])]
        for (a, b), v, c, name in zip(spans, lev, level_colors, level_names):
            ax.plot([a, b], [np.exp(v)] * 2, color=c, lw=6, alpha=0.9, solid_capstyle="butt", zorder=2)
            ax.text((a + b) / 2, np.exp(v) - 0.17, name, ha="center", va="top", fontsize=9, color=INK)
    ax.plot(t[shown], tr["Spine_rel"].iloc[shown], "o", ms=11, mfc="none", mec=INK, mew=1.3, zorder=4, label="image shown above")
    for a, n in zip(unc, pulses):
        ax.axvline(a, color=UNC, lw=1.6, zorder=0)
        ax.annotate(f"{n}x", (a, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -1), textcoords="offset points",
                    va="top", fontsize=9)
    ax.axhline(1, color="#bbb", lw=0.8, zorder=0)
    ax.set_ylim(0, tr["Spine_rel"].max() * 1.16)
    ax.set_xlim(t.min() - 5, t.max() + 5)
    style_time_axis(ax)
    ax.set_xlabel("Time from the first uncaging (h)")
    ax.set_ylabel("Spine volume (pre = 1)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), fontsize=9)
    fig.suptitle(f"{'Spine with ' + str(rec['n_levels']) + ' separable levels' if show_levels else 'Example spine'} "
                 f"({short_name(rec['group'])}): the same spine is uncaged with 1, 2, 4, 8, 16 and 32 pulses, "
                 "about 1 h apart", x=0.055, ha="left", fontsize=12.5)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def overview_figure(recs: list[dict], out_png: Path) -> None:
    """All spines on one page, same y axis."""
    fig, axes = plt.subplots(5, 3, figsize=(17, 17), sharex=True, sharey=True)
    for ax, rec in zip(axes.ravel(), recs):
        for n in rec["neighbours"]:
            ax.plot(n["trace"]["t_min"], n["trace"]["rel"], color=NEIGH, lw=0.9, alpha=0.7)
        ax.plot(rec["trace"]["t_min"], rec["trace"]["Spine_rel"], "-o", color=STIM, ms=3, lw=1.4)
        style_steps(ax, rec["unc_min"], rec["pulses"])
        ax.axhline(1, color="#bbb", lw=0.8, zorder=0)
        style_time_axis(ax)
        note = "  (excluded: spine not identifiable)" if rec["ai_rejected"] else (
            "" if rec["responding"] else "  (excluded: no GCaMP response, spine lost)")
        ax.set_title(short_name(rec["group"]) + note, fontsize=10, loc="left", pad=8)
    for ax in axes.ravel()[len(recs):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Volume (pre = 1)")
    for ax in axes.ravel()[max(0, len(recs) - 3):len(recs)]:
        ax.set_xlabel("Time from the first uncaging (h)")
        ax.tick_params(labelbottom=True)
    axes[0, 0].set_ylim(0, None)
    fig.legend(handles=[plt.Line2D([], [], color=STIM, marker="o", ms=4, label="uncaged spine"),
                        plt.Line2D([], [], color=NEIGH, label="other spines of the same field (not uncaged)")],
               loc="upper right", ncol=2)
    fig.suptitle("20261214 auto1: one spine uncaged 1, 2, 4, 8, 16, 32 times, 60 min apart", x=0.04, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def pick_state_examples(used: list[dict], neigh: list[dict], per_state: int = 2) -> dict[int, list[dict]]:
    """Examples per number of levels: best ROI confidence first, then lowest frame noise.

    Uncaged spines come first; a spine that was not uncaged fills a gap only for the one-level case,
    where "nothing changes" is what it should show.
    """
    rank = {"high": 0, "medium": 1, "low": 2}
    out = {}
    for n in range(1, max(r["n_levels"] for r in used) + 1):
        a = sorted((r for r in used if r["n_levels"] == n),
                   key=lambda r: (rank.get(r["confidence"].split()[0].lower(), 3), r["log_noise"]))
        b = sorted((r for r in neigh if r["n_levels"] == 1), key=lambda r: r["log_noise"]) if n == 1 else []
        out[n] = (a + b)[:per_state]
    return out


def state_examples_figure(examples: dict[int, list[dict]], n_used: dict[int, int], pulses: list[int], out_png: Path) -> None:
    """Two spines per number of states: time course with the levels, and the comparison that separates them."""
    fig = plt.figure(figsize=(17, 3.75 * len(examples) + 1.0))
    outer = fig.add_gridspec(len(examples), 2, hspace=0.5, wspace=0.15, left=0.085, right=0.975,
                             top=1 - 1.15 / (3.75 * len(examples) + 1.0), bottom=0.04)
    for row, (n, items) in enumerate(examples.items()):
        for col in range(2):
            gs = outer[row, col].subgridspec(1, 2, width_ratios=[2.5, 1], wspace=0.05)
            ax = fig.add_subplot(gs[0])
            if col == 0:
                ax.text(-0.2, 0.5, f"{n} state{'s' if n > 1 else ''}\n{n_used[n]} of {sum(n_used.values())}\nspines",
                        transform=ax.transAxes, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
            if col >= len(items):
                ax.axis("off")
                ax.text(0.3, 0.5, f"no second example: only {n_used[n]} uncaged spine\nhad {n} separable levels",
                        transform=ax.transAxes, fontsize=10, color=MUTED, va="center")
                continue
            it = items[col]
            w, unc = it["windows"], it["unc_min"]
            lev, se = w["log_level"].to_numpy(), it["log_noise"] / np.sqrt(w["n"].to_numpy())
            group = assign_levels(lev, se, it["level_steps"])
            colors = [UNASSIGNED if k is None else LEVEL_BLUES[k] for k in group]
            tr = it["trace"]
            t, y = tr["t_min"].to_numpy(), tr[it["col"]].to_numpy()
            ax.plot(t, y, "-o", color="#c9c9c5", lw=1.2, ms=3, zorder=1)
            hi = list(unc[1:]) + [t.max() + 2]
            spans = [(t.min() - 2, 0.0)] + [(a + SUSTAINED_FROM_MIN, b) for a, b in zip(unc, hi)]
            for (a, b), v, c in zip(spans, lev, colors):
                inside = (t >= a) & (t < b if b > 0 else t < 0)
                ax.plot(t[inside], y[inside], "o", color=c, ms=4, zorder=2)
                ax.plot([a, b], [np.exp(v)] * 2, color=c, lw=4, solid_capstyle="butt", zorder=3)
            style_steps(ax, unc, pulses, color=UNC)
            ax.set_ylim(0, max(2.0, np.percentile(y, 100) * 1.12))
            ax.set_xlim(t.min() - 5, t.max() + 5)
            style_time_axis(ax)
            ax.set_xlabel("Time from the first uncaging (h)")
            ax.set_ylabel("Spine volume (pre = 1)")
            who = (f"ROI confidence {it['confidence'].split()[0]}" if it["kind"] == "uncaged" else "NOT uncaged, automatic ROI")
            ax.set_title(f"{short_name(it['group'])}   ({who}, frame noise {it['log_noise'] * 100:.0f}%)", fontsize=10, loc="left", pad=6)
            bx = fig.add_subplot(gs[1], sharey=ax)
            half = comparison_half_width(se)
            for k, j in enumerate(it["level_steps"] if n > 1 else []):
                bx.axhspan(np.exp(lev[j] - half[j]), np.exp(lev[j] + half[j]), color=LEVEL_BLUES[k], alpha=0.16, lw=0)
                bx.text(1.02, np.exp(lev[j]), f"L{k + 1}", transform=bx.get_yaxis_transform(), va="center", fontsize=9, color=INK)
            for i in range(len(lev)):
                v = np.exp(lev[i])
                bx.errorbar(i, v, yerr=[[v - np.exp(lev[i] - half[i])], [np.exp(lev[i] + half[i]) - v]], fmt="o",
                            color=colors[i], ms=6, lw=2, capsize=3)
            bx.set_xticks(range(len(lev)), ["pre"] + [str(p) for p in pulses], fontsize=8)
            bx.set_xlim(-0.6, len(lev) - 0.4)
            bx.set_xlabel("pulses", fontsize=8.5)
            bx.tick_params(labelleft=False)
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.32 / h, "How many volume states were held? Examples for each number of separable sustained levels", fontsize=13)
    fig.text(0.02, 1 - 0.60 / h, "Bars: mean volume from 30 min after a train to the next train. Same blue = same level; grey bar = fits more than one level; orange = uncaging.  "
             "Right panels: intervals that do not overlap are significantly different (p < 0.05, Bonferroni over 21 pairs).",
             fontsize=9.5, color=MUTED)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def draw_count(ax, lev: np.ndarray, noise: float, n_frames: np.ndarray, names: list[str], state_names: bool = True,
               alpha: float = ALPHA, colors: list[str] = LEVEL_BLUES) -> int:
    """Plateaus sorted by volume with their comparison bars, coloured by state. Returns the number of states."""
    se = noise / np.sqrt(n_frames)
    half = comparison_half_width(se, alpha)
    n, reps = count_levels(lev, se, alpha)
    group = assign_levels(lev, se, reps, alpha)
    order = np.argsort(lev)
    for k, j in enumerate(reps):
        ax.axhspan(np.exp(lev[j] - half[j]), np.exp(lev[j] + half[j]), color=colors[k], alpha=0.17, lw=0)
        if state_names:
            ax.text(1.015, np.exp(lev[j]), f"State {k + 1}", transform=ax.get_yaxis_transform(), va="center", fontsize=11,
                    fontweight="bold", color=INK)
    for x, i in enumerate(order):
        v, c = np.exp(lev[i]), UNASSIGNED if group[i] is None else colors[group[i]]
        ax.plot([x, x], [np.exp(lev[i] - half[i]), np.exp(lev[i] + half[i])], color=c, lw=7, alpha=0.55, solid_capstyle="butt")
        ax.plot(x, v, "o", color=c, ms=8, mec="white", mew=1.2)
        if i in reps:
            ax.plot(x, v, "o", ms=15, mfc="none", mec=INK, mew=1.3)
    ax.set_xticks(range(len(lev)), [names[i] for i in order])
    ax.set_xlim(-0.6, len(lev) - 0.4)
    return n


def definition_figure(rec: dict, pulses: list[int], typical_noise: float, out_png: Path) -> None:
    """How the number of states is defined, step by step, on the measured data of one spine."""
    w, unc = rec["windows"], rec["unc_min"]
    lev, n_fr, noise = w["log_level"].to_numpy(), w["n"].to_numpy(), rec["log_noise"]
    se = noise / np.sqrt(n_fr)
    half = comparison_half_width(se)
    names = ["pre"] + [f"{p}x" for p in pulses]
    # The figure says "bars overlap = same": make sure this equals the test for every pair shown.
    for i in range(len(lev)):
        for j in range(i):
            d = abs(lev[i] - lev[j])
            assert (d > half[i] + half[j]) == (d > bonferroni_z(len(lev)) * np.hypot(se[i], se[j])), (names[i], names[j])
    t, y = rec["trace"]["t_min"].to_numpy(), rec["trace"][rec["col"]].to_numpy()
    spans = [(t.min() - 2, 0.0)] + [(a + SUSTAINED_FROM_MIN, b) for a, b in zip(unc, list(unc[1:]) + [t.max() + 2])]
    frames = [y[(t >= a) & (t < b)] for a, b in spans]

    fig = plt.figure(figsize=(16, 14.2))
    top = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], left=0.06, right=0.97, top=0.895, bottom=0.675, wspace=0.16)
    mid = fig.add_gridspec(1, 3, width_ratios=[0.62, 0.62, 1.75], left=0.06, right=0.91, top=0.575, bottom=0.345, wspace=0.2)
    low = fig.add_gridspec(1, 3, left=0.06, right=0.97, top=0.215, bottom=0.05, wspace=0.14)
    ylim = (0.78, 2.02)

    def head(ax, title: str, text: str) -> None:
        ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 27), textcoords="offset points", fontsize=12.5,
                    fontweight="bold", color=INK)
        ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, 11), textcoords="offset points", fontsize=10, color=MUTED)

    ax = fig.add_subplot(top[0])
    ax.plot(t, y, "-o", color="#c9c9c5", lw=1.2, ms=3.5, zorder=1)
    for (a, b), f, v, name in zip(spans, frames, lev, names):
        ax.axvspan(a, b, color="#f0efe9", lw=0, zorder=-1)
        ax.plot(t[(t >= a) & (t < b)], f, "o", color=MUTED, ms=5, zorder=2)
        ax.plot([a, b], [np.exp(v)] * 2, color=INK, lw=4, solid_capstyle="butt", zorder=3)
        ax.text((a + b) / 2, 0.66, name if name == "pre" else f"after {name}", ha="center", fontsize=9, color=INK)
    style_steps(ax, unc, pulses, color=UNC)
    ax.set_ylim(0.6, max(y) * 1.12)
    ax.set_xlim(t.min() - 5, t.max() + 5)
    style_time_axis(ax)
    ax.set_xlabel("Time from the first uncaging (h)")
    ax.set_ylabel("Spine volume (pre = 1)")
    head(ax, "1  Read the volume that is HELD after each train",
         "Shaded = from 30 min after a train to the next train. Black line = mean there: 7 held volumes. Orange = uncaging.")

    ax = fig.add_subplot(top[1])
    for i, f in enumerate(frames):
        v = np.exp(lev[i])
        ax.plot([i, i], [np.exp(lev[i] - half[i]), np.exp(lev[i] + half[i])], color="#9a9a95", lw=9, alpha=0.5, solid_capstyle="butt")
        ax.plot(i + np.linspace(-0.2, 0.2, len(f)), f, "o", color=MUTED, ms=4)
        ax.plot([i - 0.3, i + 0.3], [v, v], color=INK, lw=3)
    ax.set_xticks(range(len(lev)), names)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Held volume (pre = 1)")
    head(ax, "2  Give each held volume an uncertainty bar",
         f"Dots = single z-stacks; their scatter is the noise ({noise * 100:.0f}% here). More noise = longer grey bar.")

    for col, (i, j) in enumerate([(1, 2), (3, 4)]):
        ax = fig.add_subplot(mid[col])
        apart = abs(lev[i] - lev[j]) > half[i] + half[j]
        lo, hi = sorted((i, j), key=lambda k: lev[k])
        edge_lo, edge_hi = np.exp(lev[lo] + half[lo]), np.exp(lev[hi] - half[hi])
        ax.axhspan(min(edge_lo, edge_hi), max(edge_lo, edge_hi), color="#f6dfb5" if not apart else "#e4f0df", lw=0)
        for x, k in enumerate((i, j)):
            c = LEVEL_BLUES[0] if apart and k == lo else LEVEL_BLUES[1] if apart else LEVEL_BLUES[2]
            ax.plot([x, x], [np.exp(lev[k] - half[k]), np.exp(lev[k] + half[k])], color=c, lw=16, alpha=0.5, solid_capstyle="butt")
            ax.plot([x - 0.2, x + 0.2], [np.exp(lev[k])] * 2, color=c, lw=3.5)
        ax.text(0.5, np.exp((lev[i] + lev[j]) / 2), "gap" if apart else "overlap", ha="center", va="center", fontsize=10.5, color=INK)
        ax.set_xticks([0, 1], [names[i], names[j]])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(*ylim)
        ax.text(0.5, 0.93, "DIFFERENT states" if apart else "counted as SAME state", transform=ax.transAxes, ha="center", fontsize=11.5,
                fontweight="bold", color=INK)
        if col == 0:
            ax.set_ylabel("Held volume (pre = 1)")
            head(ax, "3  Compare two held volumes", "Bars do not overlap = different states. Bars overlap = cannot be told apart.")

    ax = fig.add_subplot(mid[2])
    n = draw_count(ax, lev, noise, n_fr, names)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Held volumes, sorted from small to large")
    reps = count_levels(lev, se)[1]
    loose = [i for i, g in enumerate(assign_levels(lev, se, reps)) if g is None]
    for i in loose:
        x = int(np.flatnonzero(np.argsort(lev) == i)[0])
        ax.annotate("overlaps two states:\nadds no new state", (x, np.exp(lev[i] - half[i])), xytext=(x, 1.16), ha="center",
                    va="top", fontsize=9.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
    head(ax, f"4  Count: the most bars that can be picked with NO overlap = number of states = {n}",
         "Circled = the picked ones. Same blue = same state.")

    lev_noise = [noise, 0.11, typical_noise]
    labels = [f"{noise * 100:.0f}% noise (as measured)", "11% noise", f"{typical_noise * 100:.0f}% noise (average of all used spines)"]
    for col, (s, label) in enumerate(zip(lev_noise, labels)):
        ax = fig.add_subplot(low[col])
        k = draw_count(ax, lev, s, n_fr, names, state_names=False)
        ax.set_ylim(0.7, 2.25)
        ax.set_title(f"{label}:  {k} state{'s' if k > 1 else ''}", fontsize=11.5, loc="left", color=INK)
        if col == 0:
            ax.set_ylabel("Held volume (pre = 1)")
    fig.text(0.06, 0.258, "The count depends on the noise: same 7 held volumes, only the noise is changed", fontsize=12.5,
             fontweight="bold", color=INK)
    fig.text(0.06, 0.242, "Left = measured. Middle and right = recalculated with a higher noise value, not measured. "
             "The count is the number of levels that can be TOLD APART, not proof of stored states.", fontsize=10, color=MUTED)
    fig.text(0.06, 0.972, f"How the number of states is counted (example: {short_name(rec['group'])})", fontsize=16, color=INK)
    fig.text(0.06, 0.953, "Bar length: bars stop overlapping when the difference is significant (p < 0.05, Bonferroni over the 21 pairs of 7 held volumes).",
             fontsize=10, color=MUTED)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def bonferroni_figure(rec: dict, pulses: list[int], out_png: Path, step: int = 2) -> None:
    """How the Bonferroni correction changes the length of the comparison bars and the count, on one spine.

    Args:
        rec: spine record.
        pulses: pulse number of every step.
        out_png: output file.
        step: plateau used to show the bar lengths.
    """
    w = rec["windows"]
    lev, n_fr, noise = w["log_level"].to_numpy(), w["n"].to_numpy(), rec["log_noise"]
    n, se, names = len(lev), noise / np.sqrt(n_fr), ["pre"] + [f"{p}x" for p in pulses]
    n_pairs, loose = n * (n - 1) // 2, uncorrected_alpha(n)
    z = {a: bonferroni_z(n, a) for a in (loose, ALPHA)}
    for a in z:  # "bars do not overlap" must equal the test for every pair drawn
        h = comparison_half_width(se, a)
        for i in range(n):
            for j in range(i):
                d = abs(lev[i] - lev[j])
                assert (d > h[i] + h[j]) == (d > z[a] * np.hypot(se[i], se[j])), (names[i], names[j], a)
    plain, strict, grey = "#4fa58c", "#5b4b9a", "#b5b5b0"

    fig = plt.figure(figsize=(16, 11.2))
    top = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], left=0.06, right=0.97, top=0.845, bottom=0.555, wspace=0.16)
    low = fig.add_gridspec(1, 2, left=0.06, right=0.93, top=0.415, bottom=0.07, wspace=0.2)

    def head(ax, title: str, text: str) -> None:
        for dy, txt, size, weight, color in ((27, title, 12.5, "bold", INK), (11, text, 10, "normal", MUTED)):
            ax.annotate(txt, (0, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points", fontsize=size,
                        fontweight=weight, color=color)

    ax = fig.add_subplot(top[0])
    t, y, unc = rec["trace"]["t_min"].to_numpy(), rec["trace"][rec["col"]].to_numpy(), rec["unc_min"]
    f = y[(t >= unc[step - 1] + SUSTAINED_FROM_MIN) & (t < (unc[step] if step < len(unc) else np.inf))]
    v = np.exp(lev[step])
    ax.axhline(v, color=INK, lw=1, ls=":", zorder=0)
    ax.plot(np.linspace(-0.15, 0.15, len(f)), f, "o", color=MUTED, ms=7)
    for x, half, color, txt in ((1, se[step], grey, "1 x SEM"), (2, comparison_half_width(se, loose)[step], plain, f"{z[loose] / np.sqrt(2):.2f} x SEM"),
                                (3, comparison_half_width(se)[step], strict, f"{z[ALPHA] / np.sqrt(2):.2f} x SEM")):
        lo, hi = np.exp(lev[step] - half), np.exp(lev[step] + half)
        ax.plot([x, x], [lo, hi], color=color, lw=26, solid_capstyle="butt")
        ax.plot([x - 0.2, x + 0.2], [v, v], color=INK, lw=3)
        ax.text(x + 0.24, v + 0.004, f"{txt}\n= \u00b1{half * 100:.1f}%", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(range(4), [f"single z-stacks\n(noise {noise * 100:.0f}%, {len(f)} stacks)", "SEM of the mean\n(noise / \u221astacks)",
                             "comparison bar\nNO correction", "comparison bar\nWITH Bonferroni (used)"], fontsize=10.5)
    ax.set_xlim(-0.5, 3.75)
    ax.set_ylim(min(f.min(), np.exp(lev[step] - comparison_half_width(se)[step])) - 0.03, f.max() + 0.03)
    ax.set_ylabel("Held volume (pre = 1)")
    head(ax, f"1  The bar gets {z[ALPHA] / z[loose]:.2f} times longer", f"One held volume ({names[step]}). The measurement is the same; only the required certainty changes.")

    ax = fig.add_subplot(top[1])
    # Equal true volumes and equal errors: the largest of all pair differences follows the studentized range.
    risk = [ALPHA] + [float(stats.studentized_range.sf(z[a] * np.sqrt(2), n, np.inf)) for a in (loose, ALPHA)]
    bars = ax.bar(range(3), [100 * r for r in risk], 0.6, color=[grey, plain, strict])
    ax.bar_label(bars, [f"{100 * r:.0f}%" for r in risk], fontsize=12, color=INK, padding=3)
    ax.set_xticks(range(3), ["1 pair\nNO correction", f"{n_pairs} pairs\nNO correction", f"{n_pairs} pairs\nWITH Bonferroni (used)"], fontsize=10.5)
    ax.set_ylim(0, 100 * max(risk) * 1.18)
    ax.set_ylabel("Chance of a false difference (%)")
    head(ax, f"2  Why: {n} held volumes make {n_pairs} pairs to compare", "Calculated chance that at least one pair looks different although nothing changed.")

    groups = {}
    for a in z:
        groups[a] = count_levels(lev, se, a)[1]
    changed = [i for i, g in enumerate(assign_levels(lev, se, groups[ALPHA])) if g is None and i in groups[loose]]
    order = list(np.argsort(lev))
    for col, (a, txt, color) in enumerate(((loose, "NO correction", plain), (ALPHA, "WITH Bonferroni (used)", strict))):
        ax = fig.add_subplot(low[col])
        k = draw_count(ax, lev, noise, n_fr, names, alpha=a, colors=STEP_BLUES[1:] if a == loose else LEVEL_BLUES)
        ax.set_ylim(0.86, 1.98)
        ax.set_xlabel("Held volumes, sorted from small to large")
        if col == 0:
            ax.set_ylabel("Held volume (pre = 1)")
        half = comparison_half_width(se, a)
        for i in changed:
            x = order.index(i)
            ax.annotate("short bar: touches no other\ncircled bar, so it is counted" if a == loose else "longer bar: overlaps two\ncircled bars, so not counted",
                        (x, np.exp(lev[i] - half[i])), xytext=(x, 1.13), ha="center", va="top", fontsize=10, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
        head(ax, f"{'3  Effect on the count: ' if col == 0 else ''}{txt} = {k} states",
             f"Two volumes must differ by about {100 * (np.exp(2 * np.median(half)) - 1):.0f}% to be different states. Circled = counted.")
    fig.text(0.06, 0.963, f"What the Bonferroni correction does to the bars (example: {short_name(rec['group'])})", fontsize=16, color=INK)
    fig.text(0.06, 0.938, "All comparison bars are drawn so that two bars just touch when the difference is just significant. "
             "Stricter test = longer bars = fewer states.", fontsize=10, color=MUTED)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"false-difference chance: {[round(r, 3) for r in risk]}")


def mean_sem_figure(recs: list[dict], neigh: list[dict], out_png: Path) -> None:
    """Mean +- SEM time course; frames are numbered within each step, so spines line up."""
    fig, ax = plt.subplots(figsize=(11, 4.4))

    def binned(items: list[dict]) -> pd.DataFrame:
        frames = []
        for it in items:
            t, y = it["trace"]["t_min"].to_numpy(), it["trace"][it["col"]].to_numpy()
            edges = [-np.inf] + list(it["unc_min"]) + [np.inf]
            for k in range(len(edges) - 1):
                for j, i in enumerate(np.flatnonzero((t > edges[k]) & (t < edges[k + 1]))):
                    frames.append(dict(step=k, j=j, t=t[i], y=y[i]))
        f = pd.DataFrame(frames).groupby(["step", "j"]).agg(t=("t", "mean"), m=("y", "mean"), s=("y", "sem"), n=("y", "size"))
        return f[f["n"] >= 0.7 * len(items)].sort_values("t")

    for items, color, lab in ((neigh, NEIGH, "not uncaged, same fields"), (recs, STIM, "uncaged")):
        b = binned(items)
        ax.fill_between(b["t"], b["m"] - b["s"], b["m"] + b["s"], color=color, alpha=0.22, lw=0)
        ax.plot(b["t"], b["m"], "-o", color=color, ms=3.5, lw=1.8, label=f"{lab} (n={len(items)} spines)")
    style_steps(ax, np.mean([r["unc_min"] for r in recs], axis=0), recs[0]["pulses"])
    ax.axhline(1, color="#bbb", lw=0.8, zorder=0)
    style_time_axis(ax)
    ax.set_xlabel("Time from the first uncaging (h)")
    ax.set_ylabel("Spine volume (pre = 1), mean +- SEM")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def dose_figure(win: pd.DataFrame, pulses: list[int], out_png: Path) -> None:
    """Transient and sustained volume per step, every spine as a thin line."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, key, title in ((axes[0], "transient", "Transient (first z-stack after uncaging, 6-14 min)"),
                           (axes[1], "sustained", f"Sustained (>= {SUSTAINED_FROM_MIN:.0f} min, until the next uncaging)")):
        for kind, color, dx in (("neighbour", NEIGH, 0.06), ("uncaged", STIM, -0.06)):
            p = win[(win["kind"] == kind) & (win["step"] > 0)].pivot(index="spine", columns="step", values=key)
            ax.plot(p.columns + dx, p.T.to_numpy(), color=color, lw=0.7, alpha=0.35)
            ax.errorbar(p.columns + dx, p.mean(), yerr=p.sem(), fmt="-o", color=color, lw=2.2, ms=6, capsize=3,
                        label=f"{'uncaged' if kind == 'uncaged' else 'not uncaged'} (n={len(p)})")
        ax.axhline(1, color="#bbb", lw=0.8, zorder=0)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(range(1, len(pulses) + 1), [f"{n}x" for n in pulses])
        ax.set_xlabel("Pulses in this step (given in this order)")
    axes[0].set_ylabel("Spine volume (pre = 1)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def states_figure(levels: pd.DataFrame, out_png: Path) -> None:
    """Share of spines with each number of states, uncaged and not uncaged."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ks = np.arange(1, max(int(levels["n_levels"].max()), 4) + 1)
    for kind, color, dx, lab in (("uncaged", STIM, -0.2, "uncaged"), ("neighbour", NEIGH, 0.2, "not uncaged")):
        v = levels.loc[levels["kind"] == kind, "n_levels"]
        bars = ax.bar(ks + dx, [100 * (v == k).mean() for k in ks], 0.36, color=color,
                      label=f"{lab} (n={len(v)} spines, mean {v.mean():.1f})")
        ax.bar_label(bars, [str(int((v == k).sum())) if (v == k).any() else "" for k in ks], fontsize=9, color=MUTED)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of states of a spine (held volumes that can be told apart, out of 7)")
    ax.set_ylabel("Spines (%)")
    ax.set_title("Number of states per spine (number above a bar = spines)", fontsize=11, loc="left")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def spine_record(kind: str, spine: str, group: str, t: np.ndarray, y: np.ndarray, unc_min: np.ndarray) -> dict:
    """Windows, pooled frame noise (log SD) and separable levels of one spine."""
    w = window_table(t, y, unc_min)
    noise = float(np.sqrt(np.average(w["log_sd"] ** 2, weights=w["n"] - 1)))
    n, idx = count_levels(w["log_level"].to_numpy(), noise / np.sqrt(w["n"].to_numpy()))
    return dict(kind=kind, spine=spine, group=group, unc_min=unc_min, windows=w, log_noise=noise, n_levels=n, level_steps=idx)


def build_records() -> tuple[list[dict], list[dict], pd.DataFrame, pd.DataFrame]:
    """Records of the uncaged spines and of the other spines, the set table, and the ROI check."""
    df = pd.read_pickle(SESSION / PKL_NAME)
    times = file_times(df)
    sets = ai_set_table().sort_values("group").reset_index(drop=True)
    recs, neigh, checks = [], [], []
    for row in sets.to_dict("records"):
        g = row["group"]
        steps = load_steps(g)
        unc_t = [times[os.path.basename(f).lower()] for f in steps["uncaging_flim"]]
        unc0 = unc_t[0]
        unc_min = np.array([(u - unc0).total_seconds() / 60 for u in unc_t])
        tr = stim_trace(row, unc0)
        rec = spine_record("uncaged", g, g, tr["t_min"].to_numpy(), tr["Spine_rel"].to_numpy(), unc_min)
        gc = gcamp_steps(g)
        peak = gcamp_peak(gc)
        rec.update(row, trace=tr, col="Spine_rel", gcamp=gc, gcamp_peak=peak,
                   pulses=steps["n_uncaging"].astype(int).tolist(),
                   responding=bool(peak.max() >= GCAMP_MIN_FF0), neighbours=[])
        sdf = df[(df["group"] == g) & (df["nth_set_label"] == 0)].copy()
        sdf["dt"] = pd.to_datetime(sdf["dt"])
        dec_path = SESSION / g.rstrip("_") / "respan_online" / "round_00" / "respan_online_decision.json"
        mask = tifffile.imread(os.path.splitext(row["tiff"])[0] + "_Spine_roi_mask.tif")[0] > 0
        for m in json.loads(dec_path.read_text())["matches"]:
            rr = m["respan_row"]
            zyx = (float(rr["z"]), float(rr["y"]), float(rr["x"]))
            stim = int(m["respan_spine_id"]) == int(steps["respan_spine_id"].iloc[0])
            at, r = auto_circle_trace(sdf, zyx, float(np.sqrt(mask.sum() / np.pi)) if stim else None, unc0)
            if stim:
                a, s = at["rel"].to_numpy(), tr["Spine_rel"].to_numpy()
                checks.append(dict(group=g, r=np.corrcoef(a, s)[0, 1], mean_abs_diff=np.mean(np.abs(a - s)),
                                   final_auto=a[-5:].mean(), final_sonnet=s[-5:].mean(), radius=r))
                rec["auto"] = at
            else:
                n = spine_record("neighbour", f"{g}id{int(m['respan_spine_id']):03d}", g, at["t_min"].to_numpy(),
                                 at["rel"].to_numpy(), unc_min)
                n.update(trace=at, col="rel", radius=r)
                rec["neighbours"].append(n)
                neigh.append(n)
        recs.append(rec)
        print(f"{short_name(g)}: levels {rec['n_levels']}, noise {rec['log_noise']:.2f}, GCaMP max {peak.max():.1f}, "
              f"{len(rec['neighbours'])} other spines", flush=True)
    return recs, neigh, sets, pd.DataFrame(checks)


def step_tests(win: pd.DataFrame, pulses: list[int]) -> pd.DataFrame:
    """Per step: uncaged vs other spines (Mann-Whitney) and uncaged vs pre (Wilcoxon), uncorrected p."""
    rows = []
    for read in ("transient", "sustained"):
        for s in range(1, len(pulses) + 1):
            x = win[win["step"] == s]
            a, b = (x.loc[x["kind"] == k, read].to_numpy() for k in ("uncaged", "neighbour"))
            rows.append(dict(readout=read, step=s, pulses=pulses[s - 1], uncaged=a.mean(), uncaged_sem=stats.sem(a),
                             other=b.mean(), other_sem=stats.sem(b), mannwhitney_p=stats.mannwhitneyu(a, b).pvalue,
                             wilcoxon_vs_pre_p=stats.wilcoxon(np.log(a)).pvalue))
    return pd.DataFrame(rows)


def run() -> None:
    """Full analysis; see the module docstring."""
    (OUT / "individual").mkdir(parents=True, exist_ok=True)
    recs, neigh, sets, checks = build_records()
    for rec in recs:
        spine_figure(rec, OUT / "individual" / f"{rec['group'].rstrip('_')}.png")
    example_figure(next(r for r in recs if r["group"] == EXAMPLE_GROUP), OUT / "example_experiment.png")
    example_figure(next(r for r in recs if r["group"] == FOUR_STATE_GROUP), OUT / "example_4_states.png", show_levels=True)
    overview_figure(recs, OUT / "all_spines_overview.png")
    used = [r for r in recs if r["responding"] and not r["ai_rejected"]]
    pulses = recs[0]["pulses"]
    table = sets.drop(columns=["folder", "tiff"])
    table["responding"] = [r["responding"] for r in recs]
    table["reason"] = np.select([table["ai_rejected"], ~table["responding"]], ["ai_excluded", "no_gcamp_response"], "used")
    table["used"] = table["reason"] == "used"
    table.to_csv(OUT / "set_selection.csv", index=False)

    #: Sensitivity subset: without the spines whose ROI the AI itself rated "low".
    sure = [r for r in used if not r["confidence"].lower().startswith("low")]

    used_ids = {id(r) for r in used}
    win, levels = [], []
    for it in recs + neigh:
        is_used = it["kind"] == "neighbour" or id(it) in used_ids
        w = it["windows"].assign(kind=it["kind"], spine=it["spine"], pulses=[0] + pulses, used=is_used)
        win.append(w)
        levels.append(dict(kind=it["kind"], spine=it["spine"], group=it["group"], n_levels=it["n_levels"],
                           levels_at_steps=" ".join(map(str, it["level_steps"])), log_noise=it["log_noise"],
                           spearman_step=stats.spearmanr(w["step"], w["sustained"])[0],
                           final_sustained=w["sustained"].iloc[-1], used=is_used,
                           n_levels_uncorrected=count_levels(w["log_level"].to_numpy(), it["log_noise"] / np.sqrt(w["n"].to_numpy()),
                                                             uncorrected_alpha(len(w)))[0]))
    win, levels = pd.concat(win, ignore_index=True), pd.DataFrame(levels)
    win.to_csv(OUT / "step_windows.csv", index=False)
    levels.to_csv(OUT / "separable_levels.csv", index=False)
    checks.to_csv(OUT / "auto_circle_vs_sonnet.csv", index=False)
    pd.concat([it["trace"].assign(kind=it["kind"], spine=it["spine"]) for it in recs + neigh]).to_csv(
        OUT / "traces.csv", index=False)
    pd.DataFrame({r["group"]: r["gcamp_peak"] for r in recs}).T.to_csv(OUT / "gcamp_peak_per_step.csv")

    u_win, u_lev = win[win["used"]], levels[levels["used"]]
    sure_ids = {r["spine"] for r in sure}
    sure_win = u_win[(u_win["kind"] == "neighbour") | u_win["spine"].isin(sure_ids)]
    tests = pd.concat([step_tests(u_win, pulses).assign(subset=f"all used (n={len(used)})"),
                       step_tests(sure_win, pulses).assign(subset=f"no low-confidence ROI (n={len(sure)})")])
    tests.to_csv(OUT / "step_tests.csv", index=False)
    n_used = {k: sum(x["n_levels"] == k for x in used) for k in range(1, max(x["n_levels"] for x in used) + 1)}
    state_examples_figure(pick_state_examples(used, neigh), n_used, pulses, OUT / "state_examples.png")
    definition_figure(next(r for r in recs if r["group"] == FOUR_STATE_GROUP), pulses,
                      float(np.mean([r["log_noise"] for r in used])), OUT / "state_definition.png")
    bonferroni_figure(next(r for r in recs if r["group"] == FOUR_STATE_GROUP), pulses, OUT / "bonferroni_bars.png")
    mean_sem_figure(used, neigh, OUT / "mean_time_course.png")
    dose_figure(u_win, pulses, OUT / "transient_vs_sustained.png")
    states_figure(u_lev, OUT / "states_per_spine.png")
    pd.set_option("display.width", 220)
    print(checks.round(3).to_string(), "\n", tests.round(3).to_string())
    print(u_lev.groupby("kind")[["n_levels", "log_noise", "spearman_step", "final_sustained"]].mean().round(2).to_string())
    a, b = (u_lev[u_lev["kind"] == k] for k in ("uncaged", "neighbour"))
    for col in ("n_levels", "spearman_step", "final_sustained"):
        print(col, "uncaged vs other, Mann-Whitney p =", round(stats.mannwhitneyu(a[col], b[col]).pvalue, 4))
    print("->", OUT)


def self_test() -> None:
    """Known answers for the estimators."""
    se = np.full(7, 0.02)
    assert count_levels(np.array([0, 0.01, -0.01, 0.0, 0.02, 0.0, 0.01]), se)[0] == 1
    assert count_levels(np.array([0, 0, 0.5, 0.5, 1.0, 1.0, 1.0]), se)[0] == 3
    assert count_levels(np.arange(7) * 0.5, se)[0] == 7
    lv = np.array([0, 0.02, 0.5, 0.25, 0.52, 0.0, 0.5])
    assert count_levels(lv, np.full(7, 0.05))[0] == 3
    _, reps = count_levels(lv, np.full(7, 0.08))  # critical difference 0.34: 0.25 fits both levels
    assert len(reps) == 2 and assign_levels(lv, np.full(7, 0.08), reps) == [0, 0, 1, None, 1, 0, 1]
    h = comparison_half_width(np.full(7, 0.05))  # equal errors: bars touch exactly at the critical difference
    assert np.isclose(2 * h[0], bonferroni_z(7) * np.hypot(0.05, 0.05))
    assert np.isclose(bonferroni_z(7, uncorrected_alpha(7)), 1.959964) and np.isclose(bonferroni_z(7), 3.038074)
    t = np.arange(-30, 130, 6.0)
    w = window_table(t, np.where(t < 0, 1.0, np.where(t < 60, 1.5, 2.0)), np.array([0.0, 60.0]))
    assert w["sustained"].round(6).tolist() == [1.0, 1.5, 2.0] and w["n"].iloc[1] == 5
    assert w["transient"].iloc[1:].tolist() == [1.5, 2.0] and w["transient_delay_min"].iloc[1:].tolist() == [6.0, 6.0]
    assert nearest_after(np.array([-5.0, 10, 40, 47, 58, 70]), 0.0, 60.0, 45.0) == 3
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    self_test() if ap.parse_args().self_test else run()
