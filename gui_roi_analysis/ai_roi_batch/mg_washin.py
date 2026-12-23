"""Spine stability in one field before and after adding 0.1 mM Mg (20250623, ``dend_test``).

The notebook pages of 2025-06-23 and 2026-01-22 report that adding 0.1 mM Mg to the 0 Mg buffer
steadies the spines of one field. This script measures that series again from the raw .flim files
with the same read-out as ``unstim_stability.py``: confident spines only, each at its own focus.

50 stacks, one per minute: frames 1-20 in 0 Mg, Mg added in the gap, frames 21-50 in 0.1 mM Mg.
Nothing was uncaged in this series.

Run:
    python mg_washin.py prepare    # align the stacks, candidates and contact sheets
    python mg_washin.py quantify   # after the votes are in votes/A.json and votes/B.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import unstim_stability as us

DATA = Path(r"Z:\User-Personal\Tetsuya_Zdrive\Data\inverted_data\20250623")
OUT_DIR = us.OUT_DIR / "mg_washin_20250623"
#: 290.6 um field at zoom 1, zoom 23, 128 pixels.
PX_UM = 290.6 / 23 / 128
#: Size of the survey's pixel measured in pixels of this series.
SCALE = us.PX_UM / PX_UM
N_BEFORE = 20
#: First frame (1-based) of the steady Mg period; the notebook used the same limits.
FIRST_MG = 26
#: Same limit as in the survey: a swelling exceeds the spine's own median by this factor.
SWELL = us.SWELL
#: Accepted picks removed on the image. No. 20 is by far the dimmest spine (4 photons per pixel, the
#: others 9-24), and in the frame where it seems to swell its circle lies on the dendrite.
LEFT_OUT = (20,)


def load_series() -> dict:
    """Aligned tdTomato stacks of the series, cached in ``OUT_DIR``.

    Returns:
        ``stacks`` (frame, z, y, x) with vacated pixels as NaN, ``minutes`` from the first frame and
        the integer ``shifts`` that were applied.
    """
    from flimage_lab.ai_spine_roi import core

    cache = OUT_DIR / "series.npz"
    if not cache.exists():
        files = [p for p in sorted(DATA.glob("dend_test_0*.flim")) if p.stem[-3:].isdigit()]
        with ThreadPoolExecutor(8) as pool:
            raw = [one[:, 1] for one in pool.map(core.read_intensity, files)]
            times = [info.acq_time for info in pool.map(core.read_header, files)]
        target = raw[N_BEFORE - 1]
        for _ in range(3):  # onto the running mean, so that no single frame is the reference
            shifts = [core.register_shift(target, one) for one in raw]
            stacks = np.stack([core.apply_shift(o, s, (0, 1, 2)) for o, s in zip(raw, shifts)])
            target = stacks.mean(axis=0)
        np.savez_compressed(cache, stacks=us.blank_vacated(stacks, np.array(shifts)),
                            shifts=np.array(shifts),
                            minutes=[(t - times[0]).total_seconds() / 60 for t in times])
    with np.load(cache) as data:
        return {key: data[key] for key in data.files}


def mean_stack(stacks: np.ndarray) -> np.ndarray:
    """Mean stack in which the 0 Mg and the Mg period count equally."""
    return np.stack([stacks[:N_BEFORE].mean(axis=0), stacks[N_BEFORE:].mean(axis=0)]).mean(axis=0)


def find_candidates(mean: np.ndarray) -> pd.DataFrame:
    """Generous list of roundish blobs for the agents to accept or reject."""
    from scipy import ndimage as ndi

    valid = np.isfinite(mean).all(axis=0)
    filled = np.nan_to_num(mean)
    blob = np.stack([-ndi.gaussian_laplace(one, 2.0 * SCALE) for one in filled])
    peaks = (blob == ndi.maximum_filter(blob, (3, 9, 9))) & (blob > 0)
    yy, xx = np.mgrid[0:mean.shape[1], 0:mean.shape[2]]
    rows = []
    for z, y, x in zip(*np.nonzero(peaks)):
        radius_max = 6.0 * SCALE
        if not valid[np.hypot(xx - x, yy - y) <= radius_max].all() \
                or min(x, y, 127 - x, 127 - y) < radius_max:
            continue
        smooth = ndi.gaussian_filter(filled[z], 0.8)
        floor = np.percentile(filled[z][valid], 20)
        near = smooth * (np.hypot(xx - x, yy - y) <= 4 * SCALE)
        level = floor + 0.5 * (smooth[y, x] - floor)
        labels, _ = ndi.label(near > level)
        head = labels == labels[y, x]
        radius = float(np.clip(np.sqrt(head.sum() / np.pi) + 1.0, 3.5 * SCALE, radius_max))
        # The filter peak leans away from the dendrite; centre the circle on the light of the head.
        cy, cx = ndi.center_of_mass(near * (near > 0.75 * smooth[y, x]) * (np.hypot(xx - x, yy - y) <= 3))
        if smooth[y, x] > 2 * floor + 2:
            rows.append(dict(x=round(cx, 1), y=round(cy, 1), z=int(z), radius_px=round(radius, 1),
                             score=float(blob[z, y, x] / (floor + 1))))
    rows.sort(key=lambda r: -r["score"])
    kept: list[dict] = []
    for one in rows:
        if all(np.hypot(one["x"] - k["x"], one["y"] - k["y"]) > 5 for k in kept):
            kept.append(one)
    return pd.DataFrame(kept)


def prepare() -> None:
    """Contact sheets of the candidates on the mean image of both periods, in random order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (OUT_DIR / "votes").mkdir(parents=True, exist_ok=True)
    mean = mean_stack(load_series()["stacks"])
    table = find_candidates(mean).sample(frac=1, random_state=us.SEED).reset_index(drop=True)
    table.insert(0, "candidate", np.arange(1, len(table) + 1))
    table.to_csv(OUT_DIR / "candidates.csv", index=False)
    print(len(table), "candidates")
    deep = np.nan_to_num(mean).max(axis=0)
    for start in range(0, len(table), us.PER_SHEET):
        fig, axes = plt.subplots(3, 8, figsize=(20, 8.1))
        for ax in axes.ravel():
            ax.axis("off")
        for k, c in enumerate(table.iloc[start:start + us.PER_SHEET].itertuples()):
            row, col = divmod(k, 4)
            for step, image in enumerate((mean[c.z], deep)):
                ax = axes[row, 2 * col + step]
                near = np.hypot(*(np.mgrid[0:128, 0:128] - np.array([c.y, c.x])[:, None, None])) < 4
                ax.imshow(image, cmap="gray", vmin=np.nanpercentile(image, 5),
                          vmax=1.2 * np.nanmax(image[near]), interpolation="nearest")
                ax.set(xlim=(c.x - 26, c.x + 26), ylim=(c.y + 26, c.y - 26))
                if step == 0:
                    ax.add_patch(plt.Circle((c.x, c.y), c.radius_px, fill=False, ec="c", lw=1.4))
                    ax.set_title(f"No. {c.candidate}  (in focus)", fontsize=12, fontweight="bold")
                else:
                    ax.plot([c.x - 13, c.x - 10], [c.y, c.y], c="c", lw=1)
                    ax.plot([c.x + 10, c.x + 13], [c.y, c.y], c="c", lw=1)
                    ax.set_title("all depths", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"sheet_{start // us.PER_SHEET + 1:02d}.png", dpi=72)
        plt.close(fig)


def load_picks() -> pd.DataFrame:
    """Candidates with both votes; ``kept`` when both agents accepted."""
    table = pd.read_csv(OUT_DIR / "candidates.csv")
    for rater in "AB":
        vote = json.loads((OUT_DIR / "votes" / f"{rater}.json").read_text(encoding="utf-8"))
        if set(vote["accept"]) | set(vote["reject"]) != set(table["candidate"]):
            raise ValueError(f"rater {rater} did not judge every candidate")
        table[f"rater_{rater}"] = table["candidate"].isin(vote["accept"])
    table["kept"] = table["rater_A"] & table["rater_B"]
    return table


def measure(series: dict, picks: pd.DataFrame) -> pd.DataFrame:
    """Intensity of every picked spine in every frame, read as in the survey.

    The circle follows the spine by up to ``us.TRACK_RANGE_PX`` px. The template is the mean of both
    periods, so neither period is favoured. ``still`` is the value without following.
    """
    stacks = series["stacks"]
    mean = np.nan_to_num(mean_stack(stacks))
    yy, xx = np.mgrid[0:stacks.shape[2], 0:stacks.shape[3]]
    steps = range(-us.TRACK_RANGE_PX, us.TRACK_RANGE_PX + 1)
    half = int(round(10 * SCALE))
    pad = half + us.TRACK_RANGE_PX + 2

    def patch(image: np.ndarray, x: float, y: float) -> np.ndarray:
        cx, cy = int(round(x)) + pad, int(round(y)) + pad
        return image[cy - half:cy + half + 1, cx - half:cx + half + 1].ravel()

    def padded(image: np.ndarray) -> np.ndarray:
        return np.pad(np.nan_to_num(image), pad)

    rows = []
    for p in picks.itertuples():
        circle = np.hypot(xx - p.x, yy - p.y) <= p.radius_px
        profile = mean[:, circle].mean(axis=1)
        around = slice(max(1, p.z - 1), min(len(profile) - 1, p.z + 2))
        peak = around.start + int(np.argmax(profile[around]))
        depth = slice(max(0, peak - us.FOCUS_RANGE), peak + us.FOCUS_RANGE + 1)
        target = patch(padded(mean[depth].max(axis=0)), p.x, p.y)
        for k, minute in enumerate(series["minutes"]):
            near = padded(np.nan_to_num(stacks[k][depth]).max(axis=0))
            r, _, dx, dy = max((np.corrcoef(target, patch(near, p.x + dx, p.y + dy))[0, 1],
                                -np.hypot(dx, dy), dx, dy) for dx in steps for dy in steps)
            here = np.hypot(xx - p.x - dx, yy - p.y - dy) <= p.radius_px
            rows.append(dict(
                candidate=p.candidate, frame=k + 1, minute=float(minute),
                period="0 Mg" if k < N_BEFORE else "0.1 mM Mg",
                steady=k < N_BEFORE or k + 1 >= FIRST_MG,
                focus=us.focused_mean(stacks[k][:, here].mean(axis=1), peak),
                still=us.focused_mean(stacks[k][:, circle].mean(axis=1), peak),
                track_r=float(r), dx=dx, dy=dy, peak_slice=peak))
    return pd.DataFrame(rows)


def summarise(traces: pd.DataFrame, value: str = "focus") -> pd.DataFrame:
    """CV and number of swollen frames per spine in each period (steady frames only)."""
    rows = []
    for candidate, t in traces[traces["steady"]].groupby("candidate"):
        row: dict = dict(candidate=candidate)
        for period, name in (("0 Mg", "zero"), ("0.1 mM Mg", "mg")):
            v = t.loc[t["period"] == period, value].dropna().to_numpy()
            row |= {f"cv_{name}": v.std(ddof=1) / v.mean(), f"max_{name}": v.max() / np.median(v),
                    f"swollen_{name}": int((v > SWELL * np.median(v)).sum()), f"n_{name}": len(v)}
        rows.append(row)
    return pd.DataFrame(rows)


def quantify() -> None:
    """Measure the accepted spines and write ``traces.csv`` and ``spines.csv``."""
    from scipy import stats

    picks = load_picks()
    picks.to_csv(OUT_DIR / "picks_all.csv", index=False)
    traces = measure(load_series(), picks[picks["kept"]])
    spines = picks[picks["kept"]].merge(summarise(traces), on="candidate")
    spines["used"] = ~spines["candidate"].isin(LEFT_OUT)
    # Numbers for the figure: left dendrite first, each from top to bottom.
    order = spines[spines["used"]].assign(right=lambda d: d["x"] > 70).sort_values(["right", "y"])
    spines["number"] = spines["candidate"].map({c: k + 1 for k, c in enumerate(order["candidate"])})
    traces = traces.merge(spines[["candidate", "used", "number"]], on="candidate")
    traces.to_csv(OUT_DIR / "traces.csv", index=False)
    spines.to_csv(OUT_DIR / "spines.csv", index=False)
    print(spines.round(2).to_string())
    for value in ("focus", "still"):
        s = summarise(traces, value)
        print(value, s[["cv_zero", "cv_mg"]].agg(["mean", "median"]).round(3).to_dict(), "p",
              stats.wilcoxon(s["cv_zero"], s["cv_mg"]).pvalue)


if __name__ == "__main__":
    {"prepare": prepare, "quantify": quantify}[sys.argv[1]]()
