"""Quantify spine GCaMP for every uncaging protocol tried in the 20261118 session.

Reads all uncaging grabs of the session (manual tests and ``auto1``), takes the protocol from the
.flim headers, and measures GCaMP6s (Ch1) in a circle on the stimulated spine and on the adjacent
dendritic shaft. Frames that overlap an uncaging train are never used, because the uncaging light
itself raises both channels.

Outputs (next to the data): per-grab table, per-frame traces, post-stack table and figures.

Run:
    python 20261215_1118_GCaMP_protocol_quant.py [--session DIR] [--out DIR] [--cache DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from FLIMageFileReader2 import FileReader  # noqa: E402

SESSION = Path(r"G:/ImagingData/Tetsuya/20261118")
POWERMETER = Path(r"//RY-LAB-WS04/Users/yasudalab/Documents/Tetsuya_Imaging/powermeter/202611181805.json")
THORLABS_TO_COHERENT = 1 / 3
#: Reference recordings with the standard protocol (1 pulse every 0.512 s, 30 times), taken the day before in the same
#: slice batch: the 3 spines of the water and DMSO wells whose peak is closest to the median of all 49 spines of these
#: wells that were the first one uncaged in their field (see reference_session_spines.csv). Mg is not written in the notebook.
REFERENCE_DIR = Path(r"G:/ImagingData/Tetsuya/20261117/auto1")
REFERENCE_POWERMETER = POWERMETER.with_name("202611171906.json")
REFERENCE_XY = {"DMSO_23_pos1__highmag_4_006": (48, 35), "water_7_pos1__highmag_2_006": (14, 59),
                "water_3_pos1__highmag_1_006": (104, 85)}
N_PRE = 16            # frames before the first train in every 20261118 protocol
SPINE_R_UM = 0.5
FOV_UM = 273.0        # field of view at zoom 1

#: Spine head (x, y) px on the mean tdTomato image of the 16 pre frames. Placed on the head nearest
#: to the uncaging point after visual inspection; refined to the local centroid in the code.
SPINE_XY = {
    "test1_002": (82, 52), "test1_006": (94, 12), "test1_011": (43, 74), "test1_013": (44, 73),
    "test2_002": (47, 73), "test2_005": (20, 60), "test3_002": (73, 73), "test4_002": (66, 55),
    "test5_002": (89, 80), "teston_1_002": (67, 56), "teston_2_002": (59, 59), "teston_3_002": (57, 58),
    "teston_3_005": (56, 58), "teston_4_003": (56, 75), "teston_4_004": (55, 75), "teston_5_002": (56, 90),
    "teston_5_003": (56, 90), "teston_5_004": (56, 89), "teston_6_002": (31, 40), "teston_6_005": (61, 57),
    "teston_6_008": (62, 55), "teston_7_002": (76, 22), "teston_8_002": (60, 47), "teston_9_002": (54, 66),
    "teston_9_005": (55, 64), "teston_11_002": (61, 45), "teston_11_005": (62, 46), "teston_11_006": (63, 45),
    "teston_11_007": (64, 46), "teston_13_002": (83, 82), "teston_14_002": (60, 95), "teston_15_002": (63, 47),
    "teston_16_002": (54, 84), "teston_16_003": (54, 83), "teston_167_002": (69, 41), "teston_18_002": (78, 67),
    "teston_18_005": (78, 64), "2_pos1__highmag_2_009": (105, 60), "2_pos1__highmag_3_009": (47, 106),
    "2_pos1__highmag_4_009": (48, 38), "2_pos1__highmag_6_009": (59, 114), "3_pos1__highmag_6_009": (66, 25),
    "3_pos1__highmag_4_009": (87, 106), "3_pos1__highmag_3_009": (66, 55), "3_pos1__highmag_2_009": (71, 78),
    "3_pos1__highmag_1_009": (87, 39), "5_pos1__highmag_2_009": (51, 84), "5_pos1__highmag_8_009": (70, 96),
    "5_pos1__highmag_1_009": (74, 66), "5_pos1__highmag_4_009": (40, 31), "6_pos1__highmag_2_004": (55, 49),
    "2_pos1__highmag_3_046": (44, 51),
} | REFERENCE_XY
#: Shaft (x, y) px where the automatic choice landed on another spine, a junction or another dendrite.
SHAFT_XY = {
    "test1_011": (44, 66), "test1_013": (45, 65), "test4_002": (56, 54), "teston_3_002": (49, 50),
    "teston_3_005": (48, 50), "teston_9_002": (52, 54), "teston_9_005": (54, 52), "3_pos1__highmag_6_009": (75, 25),
    "5_pos1__highmag_4_009": (49, 31), "6_pos1__highmag_2_004": (61, 40), "2_pos1__highmag_3_046": (52, 57),
    "water_7_pos1__highmag_2_006": (19, 66), "water_3_pos1__highmag_1_006": (95, 89),
}
EXCLUDED = {
    "3_pos1__highmag_7_009": "GCaMP channel recorded no photons",
    "3_pos1__highmag_6_028": "GCaMP channel recorded no photons",
    "3_pos1__highmag_4_028": "GCaMP channel recorded no photons",
    "6_pos1__highmag_5_004": "no spine near the uncaging point; grab also stopped at frame 60",
}
#: Grabs on a spine that had already been stimulated minutes before.
RESTIMULATED = {"test1_013", "teston_3_005", "teston_4_004", "teston_5_003", "teston_5_004", "teston_6_008",
                "teston_9_005", "teston_11_005", "teston_11_006", "teston_11_007", "teston_16_003", "teston_18_005"}
#: Post stacks where the circle is no longer on the spine (other field, drift or distortion).
BAD_POST = {"test1_009", "test1_010", "test1_014", "test1_015", "test1_016", "test5_004", "teston_4_006",
            "teston_9_006", "teston_9_007", "teston_9_008"}
BLUE, ORANGE = "#257de0", "#f47230"
POWER_COLOR = {45: "#84b9f3", 66: "#338ced", 80: "#1b64be", 88: "#0f4a96", 100: "#191919"}
INK2, GRID = "#666666", "#e7e7e7"
YY, XX = np.mgrid[:128, :128]


def load(path: Path, cache: Path | None) -> tuple[np.ndarray, dict]:
    """Return photon counts (T, C, Y, X) and the header fields that define the protocol."""
    r = FileReader()
    r.read_imageFile(str(path), False)
    a, u = r.State.Acq, r.State.Uncaging
    h = dict(time=a.triggerTime, pages=r.n_images, n_frames=a.nFrames, zoom=float(a.zoom),
             frame_ms=a.linesPerFrame * a.msPerLine, unc=bool(u.uncage_whileImage), power=int(u.Power),
             n_pulses=int(u.nPulses), width=float(u.pulseWidth), isi=float(u.pulseISI), trains=int(u.trainRepeat),
             interval=float(u.trainInterval), before=int(u.FramesBeforeUncage), delay=float(u.pulseDelay),
             pos=[float(v) * 128 for v in u.Position])
    npz = cache / f"{'auto1' if path.parent.name == 'auto1' else 'manual'}_{path.stem}.npz" if cache else None
    if npz and npz.exists():
        return np.load(npz)["I"].astype(float), h
    r.read_imageFile(str(path), True)
    im = np.array(r.image)
    return im.reshape(im.shape[0], -1, *im.shape[-3:]).sum(-1).astype(float), h


def light_frames(h: dict, n: int) -> tuple[np.ndarray, list[int]]:
    """Frames overlapping a train, and the last light frame of each train (requested protocol)."""
    light, ends = np.zeros(n, bool), []
    for k in range(h["trains"]):
        t0 = h["before"] * h["frame_ms"] + h["delay"] + k * h["interval"]
        t1 = t0 + (h["n_pulses"] - 1) * h["isi"] + h["width"]
        a, b = int(t0 // h["frame_ms"]), int(t1 // h["frame_ms"])
        light[a:b + 1] = True
        ends.append(b)
    return light, ends


def shift_between(img: np.ndarray, ref: np.ndarray) -> tuple[int, int]:
    """Integer (dy, dx) of img relative to ref from the cross-correlation peak."""
    w = np.hanning(128)[:, None] * np.hanning(128)
    fa, fb = np.fft.fft2((img - img.mean()) * w), np.fft.fft2((ref - ref.mean()) * w)
    p = np.unravel_index(np.fft.ifft2(fa * np.conj(fb)).real.argmax(), img.shape)
    return tuple(int(q - 128 if q > 64 else q) for q in p)


def disc(x: float, y: float, r: float) -> np.ndarray:
    """Boolean circle mask."""
    return (YY - y) ** 2 + (XX - x) ** 2 <= r * r


def place_rois(name: str, base: np.ndarray, h: dict) -> dict:
    """Spine circle at the head centroid; shaft circle on the brightest dendrite point behind the spine."""
    px = FOV_UM / h["zoom"] / 128
    x, y = SPINE_XY[name]
    m = disc(x, y, 0.35 / px)
    w = np.clip(base - base[m].min(), 0, None) * m
    x, y = (w * XX).sum() / w.sum(), (w * YY).sum() / w.sum()
    r = SPINE_R_UM / px
    dist = np.hypot(XX - x, YY - y)
    v = np.array([x - h["pos"][0], y - h["pos"][1]])
    v /= np.hypot(*v) + 1e-9
    cos = ((XX - x) * v[0] + (YY - y) * v[1]) / (dist + 1e-9)
    ok = (dist > 2 * r) & (dist < 2.8 / px) & (cos > 0.3)
    smooth = gaussian_filter(base, 0.25 / px) * ok
    sy, sx = np.unravel_index(smooth.argmax(), smooth.shape)
    sx, sy = SHAFT_XY.get(name, (sx, sy))
    return dict(x=x, y=y, r=r, sx=float(sx), sy=float(sy), px=px,
                unc_dist_um=float(np.hypot(x - h["pos"][0], y - h["pos"][1]) * px))


def measure(z: np.ndarray, h: dict, roi: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Per-frame background-subtracted traces, summary numbers (GCaMP values are F/F0) and the frames behind them."""
    n = len(z)
    n_pre = h["before"]
    light, ends = light_frames(h, n)
    base = gaussian_filter(z[:n_pre, 1].mean(0), 1)
    low = base <= np.percentile(base, 20)
    m_sp, m_sh = disc(roi["x"], roi["y"], roi["r"]), disc(roi["sx"], roi["sy"], roi["r"])
    bg = z[:, :, low].mean(2)
    t = pd.DataFrame({"frame": range(n), "light": light})
    t["time_s"] = (t.frame - h["before"]) * h["frame_ms"] / 1000
    for lab, m in (("spine", m_sp), ("shaft", m_sh)):
        for c, ch in ((0, "gcamp"), (1, "tdt")):
            v = z[:, c][:, m].mean(1) - bg[:, c]
            t[f"{lab}_{ch}_F"] = v
            t[f"{lab}_{ch}"] = v / v[:n_pre].mean()
    dead = np.where(z[:, 0].sum((1, 2)) == 0)[0]
    n_ok = int(dead[0]) if len(dead) else n
    t["valid"] = (~light) & (t.frame < n_ok)
    gaps = [e + 1 for e in ends if e + 1 < n_ok and not light[min(e + 1, n - 1)]]
    out = dict(delivered=sum(1 for e in ends if e < n_ok), F0_photons=round(z[:n_pre, 0][:, m_sp].sum()))
    for lab in ("spine", "shaft"):
        d = t[f"{lab}_gcamp"].to_numpy()[gaps]
        run = np.convolve(d, np.ones(3) / 3, "valid") if len(d) >= 3 else d
        out[f"{lab}_first"], out[f"{lab}_peak"], out[f"{lab}_last3"] = d[0], run.max(), d[-3:].mean()
        if lab == "spine":
            k = int(run.argmax())
            frames = dict(peak=gaps[k:k + 3] if len(d) >= 3 else gaps)
        last = ends[-1]
        out[f"{lab}_after5s"] = t[f"{lab}_gcamp"][last + 16:last + 24].mean() if last + 23 < n_ok else np.nan
    out["tdt_last3"] = t["spine_tdt"].to_numpy()[gaps][-3:].mean()
    lit = z[:, 1].sum((1, 2)) > 1.15 * z[:n_pre, 1].sum((1, 2)).mean()
    out["unpredicted_light"] = int((lit & ~light).sum())
    out["complete"] = ends[-1] < n_ok
    frames["after"] = list(range(ends[-1] + 16, ends[-1] + 24)) if ends[-1] + 23 < n_ok else []
    return t, out, frames


def ff0_maps(z: np.ndarray, roi: dict, frames: dict, n_pre: int = N_PRE) -> dict:
    """Pixel-wise GCaMP F/F0 of the frames used for the quantification, cropped around the spine.

    Background is subtracted and both images are smoothed (sigma 0.12 um) before the division. Pixels whose
    baseline tdTomato or GCaMP is below 35 % of the spine mean are masked, because the ratio is undefined there.
    ``check`` holds the F/F0 of the spine circle from the same averaged frames, without smoothing.
    """
    sig = 0.12 / roi["px"]
    tdt = z[:n_pre, 1].mean(0)
    base = gaussian_filter(tdt, 1)
    low, sp = base <= np.percentile(base, 20), disc(roi["x"], roi["y"], roi["r"])

    def mean_image(idx: list[int]) -> np.ndarray:
        im = z[idx, 0].mean(0)
        return im - im[low].mean()

    f0 = mean_image(list(range(n_pre)))
    f0s, tds = gaussian_filter(f0, sig), gaussian_filter(tdt - tdt[low].mean(), sig)
    mask = (tds > 0.35 * tds[sp].mean()) & (f0s > 0.35 * f0s[sp].mean())
    half = 3.2 / roi["px"]
    x0, y0 = int(max(roi["x"] - half, 0)), int(max(roi["y"] - half, 0))
    cut = np.s_[y0:int(roi["y"] + half) + 1, x0:int(roi["x"] + half) + 1]
    out = dict(tdt=tdt[cut], x0=x0, y0=y0, half=half, **{k: roi[k] for k in ("x", "y", "r", "sx", "sy", "px")})
    for name, idx in (("before", list(range(n_pre - 3, n_pre))), ("peak", frames["peak"]), ("after", frames["after"])):
        if not idx:
            continue
        im = mean_image(idx)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where(mask, gaussian_filter(im, sig) / f0s, np.nan)[cut].astype(np.float32)
        out[f"check_{name}"] = im[sp].mean() / f0[sp].mean()
    return out


def protocol_label(h: dict) -> str:
    """Readable protocol, e.g. '10 p, 50 Hz, every 1.02 s, x30'."""
    return f"{h['n_pulses']} p at {1000 / h['isi']:.0f} Hz, every {h['interval'] / 1000:.2f} s, x{h['trains']}"


def style(ax) -> None:
    """Recessive axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=8)


def smooth_trace(t: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    """3-frame mean of the light-free frames; long gaps are broken instead of bridged."""
    v = t[col].where(t.valid)
    seg = (t.valid != t.valid.shift()).cumsum()
    runs = t[t.valid & (t.time_s > 0)].groupby(seg).size()
    if len(runs) and runs.min() >= 10:
        y = v.groupby(seg).transform(lambda q: q.rolling(3, center=True, min_periods=1).mean())
        return t.time_s.to_numpy(), y.where(t.valid).to_numpy()
    g = t[t.valid]
    y = g[col].rolling(3, center=True, min_periods=1).mean()
    return g.time_s.to_numpy(), y.to_numpy()


def fig_traces(df: pd.DataFrame, traces: dict, path: Path, ncol: int = 5) -> None:
    """One panel per grab: spine and shaft F/F0 in light-free frames, common linear axis."""
    nrow = math.ceil(len(df) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.05 * nrow + 0.5), sharey=True)
    for ax in axes.flat[len(df):]:
        ax.axis("off")
    for i, (ax, r) in enumerate(zip(axes.flat, df.itertuples())):
        t = traces[r.grab]
        end = t.time_s[t.light].max()
        ax.axvspan(0, end, color="#f2f2f2", lw=0)
        ax.axhline(1, color="#c2c2c2", lw=0.7)
        for lab, c in (("shaft", ORANGE), ("spine", BLUE)):
            x, y = smooth_trace(t, f"{lab}_gcamp")
            ax.plot(x, y, color=c, lw=1.4, label=lab)
        ax.set_ylim(0, 18)
        ax.set_yticks([1, 5, 10, 15])
        ax.set_title(f"{r.grab.replace('__highmag', ' hm')}{' (re-stim)' if r.restimulated else ''}"
                     f"{'' if r.complete else ' (incomplete)'}\n{r.n_pulses}p {r.hz} Hz /{r.interval_s:.2f} s "
                     f"x{r.trains}, {r.power_mW:.1f} mW", fontsize=7.5, color="#191919")
        style(ax)
        if i == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.supxlabel("Time from first pulse (s)", fontsize=9)
    fig.supylabel("GCaMP F/F0", fontsize=9, x=0.004)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def fig_summary(df: pd.DataFrame, path: Path) -> None:
    """Peak spine F/F0 per grab, one row per protocol, ordered by pulses per second."""
    d = df.copy()
    d["row"] = d.protocol
    order = (d.groupby("row").agg(rate=("pulses_per_s", "first"), hz=("hz", "first"), n=("n_pulses", "first"))
             .sort_values(["rate", "n", "hz"]).index.tolist())
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(order) + 1.3))
    for y, row in enumerate(order):
        g = d[d.row == row].sort_values("peak")
        for j, r in enumerate(g.itertuples()):
            c = POWER_COLOR[r.power]
            jit = 0.0 if len(g) == 1 else (j % 3 - 1) * 0.2
            ax.plot(r.peak, y + jit, "s" if r.session == "auto1" else "o", ms=8, mec="white" if not r.restimulated else c,
                    mfc=c if not r.restimulated else "white", mew=1.0 if not r.restimulated else 1.6, zorder=3)
    ax.set_yticks(range(len(order)), [f"{o}   ({d[d.row == o].pulses_per_s.iloc[0]:.1f} p/s)" for o in order], fontsize=8)
    ax.set_xlim(0, 18)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlabel("Peak spine GCaMP F/F0 (best 3 consecutive gaps, light-free frames)", color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax)
    mw = df.groupby("power").power_mW.first()
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, color=POWER_COLOR[p], label=f"{p} % ({mw[p]:.1f} mW)") for p in mw.index]
    hs += [plt.Line2D([], [], marker="s", ls="", ms=7, color=INK2, label="square: auto1"),
           plt.Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=INK2, label="open: spine stimulated before")]
    ax.legend(handles=hs, fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def common_protocol(df: pd.DataFrame) -> pd.DataFrame:
    """The only condition with many spines: 10 pulses every 1.02 s, 30 trains, 66 %, 50 or 100 Hz."""
    return df[(df.n_pulses == 10) & (df.interval_s.round(2) == 1.02) & (df.trains == 30) & (df.power == 66)
              & (df.excluded.fillna("") == "")]


def fig_distance(df: pd.DataFrame, path: Path) -> None:
    """Peak GCaMP against the distance from the uncaging point to the spine centre."""
    d = common_protocol(df)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for hz, c, mk in ((50, BLUE, "o"), (100, ORANGE, "s")):
        g = d[d.hz == hz]
        ax.plot(g.unc_dist_um, g.spine_peak, mk, color=c, ms=8, mec="white", label=f"10 pulses at {hz} Hz (n={len(g)})")
    ax.set_ylim(0, 11)
    ax.set_yticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("Uncaging point to spine centre, XY (um)", color=INK2, fontsize=9)
    ax.set_ylabel("Peak spine GCaMP F/F0", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def roi_key(fig, items: str = "spine shaft uncaging", **where) -> None:
    """Meaning of the circles and the cross, drawn inside the figure."""
    from matplotlib.lines import Line2D
    look = {"spine": ("o", BLUE, "stimulated spine"), "shaft": ("o", ORANGE, "dendritic shaft"), "uncaging": ("+", "#c9a800", "uncaging point")}
    marks = [Line2D([], [], ls="", marker=look[k][0], mfc="none", mec=look[k][1], mew=1.6, ms=7, label=look[k][2]) for k in items.split()]
    fig.legend(handles=marks, ncols=len(marks), frameon=False, handletextpad=0.1, columnspacing=1.0, borderpad=0, **where)


def fig_rois(df: pd.DataFrame, imgs: dict, rois: dict, path: Path, ncol: int = 9, names: dict | None = None) -> None:
    """ROI placement of every quantified grab on the mean pre tdTomato image."""
    nrow = math.ceil(len(df) / ncol)
    height = 1.95 * nrow + 0.3
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.75 * ncol, height))
    for ax in axes.flat:
        ax.axis("off")
    for ax, g in zip(axes.flat, df.grab):
        im, r, pos = imgs[g][0], rois[g], imgs[g][1]
        half = 3.2 / r["px"]
        x0, y0 = np.clip(r["x"], half, 127 - half), np.clip(r["y"], half, 127 - half)
        c = im[int(y0 - half):int(y0 + half), int(x0 - half):int(x0 + half)]
        ax.imshow(im, cmap="gray", vmax=np.percentile(c, 99.5))
        ax.add_patch(plt.Circle((r["x"], r["y"]), r["r"], fill=False, ec=BLUE, lw=1.5))
        ax.add_patch(plt.Circle((r["sx"], r["sy"]), r["r"], fill=False, ec=ORANGE, lw=1.5))
        ax.plot(*pos, "+", color="yellow", ms=8)
        ax.set_xlim(x0 - half, x0 + half)
        ax.set_ylim(y0 + half, y0 - half)
        ax.set_title((names or {}).get(g, g.replace("__highmag", " hm")), fontsize=8)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 1 - 0.28 / height))
    roi_key(fig, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.06 / height), fontsize=9)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def post_stacks(session: Path, df: pd.DataFrame, rois: dict, imgs: dict, cache: Path | None) -> pd.DataFrame:
    """GCaMP and tdTomato in the spine circle in the z-stacks after each manual grab, relative to the last pre stack."""
    files = sorted((p for p in session.glob("*.flim")), key=lambda p: (p.stem.rsplit("_", 1)[0], p.stem))
    rows = []
    for series in {p.stem.rsplit("_", 1)[0] for p in files}:
        fs = [p for p in files if p.stem.rsplit("_", 1)[0] == series]
        data = [load(p, cache) for p in fs]
        is_unc = [h["unc"] for _, h in data]
        for u, p in enumerate(fs):
            if not is_unc[u] or p.stem not in rois:
                continue
            roi = rois[p.stem]
            pre = [i for i in range(u) if not is_unc[i] and data[i][1]["pages"] == 7][-1:]
            post = []
            for i in range(u + 1, len(fs)):
                if is_unc[i]:
                    break
                if data[i][1]["pages"] == 7:
                    post.append(i)
            val = {}
            for i in pre + post:
                s = data[i][0]
                dy, dx = shift_between(gaussian_filter(s[:, 1].max(0), 1), gaussian_filter(imgs[p.stem][0], 1))
                tdt = s[:, 1].sum(0)
                low = tdt <= np.percentile(tdt, 20)
                m = disc(roi["x"] + dx, roi["y"] + dy, roi["r"])
                val[i] = [(s[:, c].sum(0) - s[:, c].sum(0)[low].mean())[m].sum() for c in (0, 1)]
            for i in post:
                if not pre:
                    continue
                dt = (pd.Timestamp(data[i][1]["time"]) - pd.Timestamp(data[u][1]["time"])).total_seconds() / 60
                rows.append(dict(grab=p.stem, stack=fs[i].stem, pre_stack=fs[pre[0]].stem, minutes=round(dt, 1),
                                 gcamp_ratio=val[i][0] / val[pre[0]][0], tdt_ratio=val[i][1] / val[pre[0]][1],
                                 usable=fs[i].stem not in BAD_POST))
    return pd.DataFrame(rows).sort_values(["grab", "minutes"])


def fig_overload(session: Path, post: pd.DataFrame, rois: dict, imgs: dict, df: pd.DataFrame, cache: Path | None, path: Path) -> None:
    """tdTomato and GCaMP before and after for spines that did and did not recover."""
    names = ["teston_1_002", "teston_3_005", "teston_8_002", "teston_13_002", "teston_15_002"]
    fig, axes = plt.subplots(len(names), 4, figsize=(8.6, 2.15 * len(names)))
    for row, g in zip(axes, names):
        q = post[(post.grab == g) & post.usable].iloc[-1]
        roi, half = rois[g], 4.5 / rois[g]["px"]
        ims, pos = [], []
        for f in (q.pre_stack, q.stack):
            s = load(session / f"{f}.flim", cache)[0]
            dy, dx = shift_between(gaussian_filter(s[:, 1].max(0), 1), gaussian_filter(imgs[g][0], 1))
            ims.append((s[:, 1].max(0), gaussian_filter(s[:, 0].sum(0), 0.7)))
            pos.append((roi["x"] + dx, roi["y"] + dy))
        h = df.set_index("grab").loc[g]
        for k, ax in enumerate(row):
            c, j = divmod(k, 2)
            ref = ims[0][c]
            top = np.percentile(ref, 99.5) * (3 if c else 1)
            ax.imshow(ims[j][c], cmap="gray", vmin=0, vmax=top)
            ax.add_patch(plt.Circle(pos[j], roi["r"], fill=False, ec=BLUE, lw=1.3))
            ax.set_xlim(pos[j][0] - half, pos[j][0] + half)
            ax.set_ylim(pos[j][1] + half, pos[j][1] - half)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{'GCaMP' if c else 'tdTomato'} {'before' if j == 0 else f'{q.minutes:.1f} min after'}", fontsize=9)
        row[0].set_ylabel(f"{g}\n{h.n_pulses} pulses at {h.hz} Hz,\nevery {h.interval_s:.1f} s, {h.power_mW:.1f} mW", fontsize=8.5)
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.977))
    roi_key(fig, "spine", loc="upper left", bbox_to_anchor=(0.06, 0.996), fontsize=9.5)
    fig.savefig(path, dpi=125)
    plt.close(fig)


def read_calibration(path: Path) -> tuple[float, float, float]:
    """Slope and intercept of mW (Coherent scale) against % for the uncaging laser, and the highest calibrated %."""
    cal = json.loads(path.read_text())["Laser2"]
    slope, icpt = np.polyfit([float(k) for k in cal], list(cal.values()), 1)
    return slope * THORLABS_TO_COHERENT, icpt * THORLABS_TO_COHERENT, max(float(k) for k in cal)


def describe(p: Path, h: dict, n: int, cal: tuple[float, float, float]) -> dict:
    """Protocol columns of the per-grab table."""
    return dict(grab=p.stem, session="auto1" if p.parent.name == "auto1" else "manual", time=h["time"],
                power=h["power"], power_mW=round(cal[0] * h["power"] + cal[1], 2),
                power_extrapolated=h["power"] > cal[2], n_pulses=h["n_pulses"],
                hz=round(1000 / h["isi"]), interval_s=h["interval"] / 1000, trains=h["trains"],
                pulses_per_s=h["n_pulses"] / h["interval"] * 1000, protocol=protocol_label(h), frames=n,
                restimulated=p.stem in RESTIMULATED, excluded=EXCLUDED.get(p.stem, ""))


def reference_session(out: Path) -> None:
    """F/F0 of all water and DMSO spines of the reference session, from its own ROI table (median = basis of the choice)."""
    d = pd.read_csv(REFERENCE_DIR / "combined_df_respan_intensity_lifetime_all_frames.csv", low_memory=False)
    d = d[(d.phase == "unc") & d.group.str.match("water|DMSO")]
    rows = []
    for (f, k), g in d.groupby(["file_path", "set_label"]):
        g = g.sort_values("frame")
        row = dict(grab=Path(f).stem, first_in_field=k == 0)
        for lab, col in (("spine", "Spine"), ("shaft", "DendriticShaft")):
            v = (g[f"{col}_Ch1_intensity"] - g.Background_Ch1_intensity).to_numpy()
            gaps = (v / v[:8].mean())[np.arange(9, 68, 2)]     # frames between the pulses; pulses fall on frames 8, 10, ..., 66
            row[f"{lab}_first"], row[f"{lab}_peak"] = gaps[0], np.convolve(gaps, np.ones(3) / 3, "valid").max()
        rows.append(row)
    t = pd.DataFrame(rows)
    first = t[t.first_in_field]
    t["distance_to_median"] = (t.spine_peak - first.spine_peak.median()).abs().where(t.first_in_field)
    t.sort_values("distance_to_median").round(3).to_csv(out / "reference_session_spines.csv", index=False)


def reference(out: Path) -> None:
    """Same measurement for the reference recordings; written to reference_* files."""
    reference_session(out)
    cal = read_calibration(REFERENCE_POWERMETER)
    rows, traces, rois, imgs, maps = [], {}, {}, {}, {}
    for g in REFERENCE_XY:
        p = REFERENCE_DIR / f"{g}.flim"
        z, h = load(p, None)
        img = z[:h["before"], 1].mean(0)
        rois[g], imgs[g] = place_rois(g, gaussian_filter(img, 1), h), (img, h["pos"])
        traces[g], res, frames = measure(z, h, rois[g])
        maps.update({f"{g}|{k}": v for k, v in ff0_maps(z, rois[g], frames, h["before"]).items()})
        maps[f"{g}|ux"], maps[f"{g}|uy"] = h["pos"]
        rows.append(describe(p, h, len(z), cal) | res | dict(unc_dist_um=rois[g]["unc_dist_um"]))
    df = pd.DataFrame(rows)
    df.round(3).to_csv(out / "reference_per_grab.csv", index=False)
    pd.concat([t.assign(grab=g) for g, t in traces.items()]).round(4).to_csv(out / "reference_per_frame_traces.csv", index=False)
    np.savez_compressed(out / "reference_ff0_maps.npz", **maps)
    fig_rois(df, imgs, rois, out / "reference_roi_placement.png", ncol=3,
             names={g: f"Reference {k}" for k, g in zip("ABC", REFERENCE_XY)})
    print(df.round(2).T.to_string())


def main() -> None:
    """Run the quantification and write all outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=Path, default=SESSION)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--reference-only", action="store_true", help="only redo the reference recordings")
    a = ap.parse_args()
    out = a.out or a.session / "gcamp_protocol_summary"
    out.mkdir(exist_ok=True)
    reference(out)
    if a.reference_only:
        return
    cal = read_calibration(POWERMETER)
    rows, traces, rois, imgs, maps = [], {}, {}, {}, {}
    for p in sorted(a.session.glob("*.flim")) + sorted((a.session / "auto1").glob("*.flim")):
        if p.stem not in SPINE_XY and p.stem not in EXCLUDED:
            r = FileReader()
            r.read_imageFile(str(p), False)
            assert not r.State.Uncaging.uncage_whileImage, f"uncaging grab without a spine position: {p.name}"
            continue
        z, h = load(p, a.cache)
        row = describe(p, h, len(z), cal)
        if p.stem in SPINE_XY:
            img = z[:N_PRE, 1].mean(0)
            rois[p.stem] = place_rois(p.stem, gaussian_filter(img, 1), h)
            imgs[p.stem] = (img, h["pos"])
            traces[p.stem], res, frames = measure(z, h, rois[p.stem])
            maps.update({f"{p.stem}|{k}": v for k, v in ff0_maps(z, rois[p.stem], frames).items()})
            maps[f"{p.stem}|ux"], maps[f"{p.stem}|uy"] = h["pos"][0], h["pos"][1]
            row.update(res, unc_dist_um=rois[p.stem]["unc_dist_um"])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    df["peak"] = df.spine_peak
    df.drop(columns="peak").round(3).to_csv(out / "per_grab.csv", index=False)
    pd.concat([t.assign(grab=g) for g, t in traces.items()]).round(4).to_csv(out / "per_frame_traces.csv", index=False)
    np.savez_compressed(out / "ff0_maps.npz", **maps)
    used = df[df.excluded == ""].copy()
    used["complete"] = used["complete"].astype(bool)
    post = post_stacks(a.session, used, rois, imgs, a.cache)
    post.round(3).to_csv(out / "post_stacks.csv", index=False)
    fig_traces(used[used.session == "manual"], traces, out / "traces_manual.png")
    fig_traces(used[used.session == "auto1"], traces, out / "traces_auto1.png")
    fig_summary(used, out / "peak_by_protocol.png")
    fig_distance(used, out / "peak_vs_uncaging_distance.png")
    fig_rois(used, imgs, rois, out / "roi_placement.png")
    fig_overload(a.session, post, rois, imgs, used, a.cache, out / "before_after_examples.png")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 99)
    print(used[["grab", "power_mW", "protocol", "delivered", "F0_photons", "spine_first", "spine_peak", "spine_last3",
                "spine_after5s", "shaft_first", "shaft_peak", "shaft_after5s", "tdt_last3", "unpredicted_light",
                "complete"]].round(2).to_string())
    print("outputs:", out)


if __name__ == "__main__":
    main()
