# %%
"""Does the calcium signal during uncaging predict the size of the sLTP?

Per set, the GCaMP6s (Ch1) response measured on the uncaging acquisition is plotted against the
spine volume change (tdTomato, Ch2) in a late window, for the 20261119 (0.1 mM Mg) and 20261120
(0.1 mM Mg + forskolin 50 uM) sessions quantified with Sonnet-drawn, human-reviewed ROIs.

Two GCaMP read-outs are given because they answer different questions:

* ``first train``  - the peak of the first train only. Clean: no bleaching, no accumulation, and
  the spine is still the one the ROI was drawn on.
* ``whole train``  - the mean over the entire uncaging acquisition, excluding the frames that
  carry uncaging light. This is closer to the total calcium the spine actually saw.

Both are delta F/F0 with F0 the mean of the frames before the first train. Frames with uncaging
light (the first three of every train cycle) are excluded from both, because the 720 nm light
leaks into Ch1 and would be read as calcium.

The two sessions use different uncaging protocols and are never pooled in a statistic; they are
drawn in one axis only so their ranges can be compared by eye.

Output (data side): ``OUT_DIR``/gcamp_vs_ltp.png and gcamp_vs_ltp.csv.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

RUN_ROOT = r"\\RY-LAB-WS04\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy"
#: Analysis outputs live next to the data, never beside this script.
OUT_DIR = os.path.join(RUN_ROOT, "gcamp_vs_ltp_1119_1120")

CSV_NAME = "combined_df_respan_intensity_lifetime_all_frames.csv"
SUMMARY_REL = os.path.join("summary", "summary_df.csv")

#: Slice of the first frame that carries uncaging light; the frames before it make F0.
FIRST_LIGHT_SLICE = 16
#: Slice taken as t = 0 of the uncaging, matching the group analysis (``time_zero``).
UNC_TIME_ZERO_SLICE = 15
#: Frames per train cycle and frames of uncaging light at the start of each cycle, by protocol.
#: 20261119: trains every 5.12 s; 20261120/21: every 2.048 s; frame interval 0.256 s. The light
#: counts are the ones the group analysis uses: read-out from slice 19 (304) and 18 (280, 96).
PROTOCOLS = {
    304: dict(cycle=20, light=3),
    280: dict(cycle=8, light=2),
    96: dict(cycle=8, light=2),
}

#: Minutes after the start of uncaging, lo < t < hi.
LTP_WINDOWS = {"25-35 min": (25.0, 35.0), "50-60 min": (50.0, 60.0)}
#: (label, folder under RUN_ROOT, colour, marker)
DATASETS = [
    ("20261119, 0.1 mM Mg\n12 x 20 pulses",
     r"ai_roi_quant_20261119\Mg01_all", "tab:blue", "o"),
    ("20261120, +FSK 50 uM\n30 x 10 pulses",
     r"ai_roi_quant_20261120\FSK_strong_all", "tab:red", "s"),
    ("20261121, +FSK 50 uM\n10 x 4 pulses",
     r"ai_roi_quant_20261120\FSK_weak_all", "tab:orange", "^"),
]

#: Column of the table, label on the figure.
GCAMP_MEASURES = [
    ("spine_first_train", "Spine GCaMP\nfirst train peak"),
    ("spine_whole_train", "Spine GCaMP\nwhole protocol mean"),
    ("shaft_first_train", "Shaft GCaMP\nfirst train peak"),
    ("shaft_whole_train", "Shaft GCaMP\nwhole protocol mean"),
]


def light_free(slices: np.ndarray, cycle: int, light: int) -> np.ndarray:
    """True for uncaging frames that carry no uncaging light.

    The uncaging light is on for the first ``light`` frames of every ``cycle``-frame train.
    Frames before the first train are not uncaging frames and are False here.
    """
    after = slices - FIRST_LIGHT_SLICE
    return (after >= 0) & ((after % cycle) >= light)


def gcamp_of_set(unc: pd.DataFrame, roi: str) -> tuple[float, float]:
    """Peak delta F/F0 of the first train and the mean over the whole acquisition."""
    unc = unc.sort_values("slice")
    slices = unc["slice"].to_numpy()
    signal = (unc[f"{roi}_Ch1_intensity"] / unc["nAveFrame"]).to_numpy(dtype=float)
    protocol = PROTOCOLS.get(len(unc))
    if protocol is None or (slices < FIRST_LIGHT_SLICE).sum() < 8:
        return float("nan"), float("nan")
    cycle, light = protocol["cycle"], protocol["light"]
    f0 = np.nanmean(signal[slices < FIRST_LIGHT_SLICE])
    if not np.isfinite(f0) or f0 <= 0:
        return float("nan"), float("nan")
    delta = signal / f0 - 1.0
    usable = light_free(slices, cycle, light)
    first = usable & (slices < FIRST_LIGHT_SLICE + cycle)
    whole = usable
    peak = float(np.nanmax(delta[first])) if first.any() else float("nan")
    mean = float(np.nanmean(delta[whole])) if whole.any() else float("nan")
    return peak, mean


def ltp_of_set(one: pd.DataFrame) -> dict[str, float]:
    """Spine and shaft tdTomato delta F/F0 in each LTP window, versus the pre mean."""
    unc = one[one["phase"] == "unc"].sort_values("slice")
    if unc.empty:
        return {}
    zero = unc["elapsed_time_sec"].to_numpy()[min(UNC_TIME_ZERO_SLICE, len(unc) - 1)]
    minutes = (one["elapsed_time_sec"] - zero) / 60.0
    pre, post = one["phase"] == "pre", one["phase"] == "post"
    out: dict[str, float] = {}
    for roi in ("Spine", "DendriticShaft"):
        signal = one[f"{roi}_Ch2_intensity"] / one["nAveFrame"]
        base = signal[pre].mean()
        for name, (lo, hi) in LTP_WINDOWS.items():
            sel = post & (minutes > lo) & (minutes < hi)
            key = f"{'spine' if roi == 'Spine' else 'shaft'}_ltp_{name.split()[0]}"
            out[key] = signal[sel].mean() / base - 1.0 if sel.any() and base else np.nan
    return out


def table_of_dataset(folder: str) -> pd.DataFrame:
    """One row per set kept by the group analysis of that folder."""
    df = pd.read_csv(os.path.join(folder, CSV_NAME))
    if "ignore_frame" in df.columns:
        df = df[~df["ignore_frame"].fillna(False).astype(bool)]
    kept = pd.read_csv(os.path.join(folder, SUMMARY_REL))[["group", "set_label"]]
    kept["set_label"] = kept["set_label"].astype(float)
    rows = []
    for (group, label), one in df.groupby(["group", "set_label"]):
        row = dict(group=group, set_label=float(label))
        unc = one[one["phase"] == "unc"]
        for roi, short in (("Spine", "spine"), ("DendriticShaft", "shaft")):
            row[f"{short}_first_train"], row[f"{short}_whole_train"] = gcamp_of_set(unc, roi)
        row.update(ltp_of_set(one))
        row["n_unc_frames"] = int(len(unc))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["set_label"] = out["set_label"].astype(float)
    return out.merge(kept.assign(kept=True), on=["group", "set_label"], how="inner")


def annotate(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, line_y: float) -> None:
    """Spearman correlation of one dataset, drawn in its own colour."""
    box = dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.0)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        ax.text(0.03, line_y, f"n={int(ok.sum())}, too few", transform=ax.transAxes,
                fontsize=7, color=color, va="top", bbox=box)
        return
    rho, p = stats.spearmanr(x[ok], y[ok])
    ax.text(0.03, line_y, f"n={int(ok.sum())}  rho={rho:+.2f}  p={p:.3f}",
            transform=ax.transAxes, fontsize=7, color=color, va="top", bbox=box,
            fontweight="bold" if p < 0.05 else "normal")
    if p < 0.05:  # only draw a line where there is something to see
        fit = np.polyfit(x[ok], y[ok], 1)
        xs = np.linspace(np.min(x[ok]), np.max(x[ok]), 10)
        ax.plot(xs, np.polyval(fit, xs), color=color, lw=1.0, ls="--", alpha=0.8)


def make_figure(table: pd.DataFrame, out_dir: str) -> str:
    """Grid of GCaMP read-out (columns) against LTP window (rows)."""
    windows = list(LTP_WINDOWS)
    fig, axes = plt.subplots(len(windows), len(GCAMP_MEASURES),
                             figsize=(4.0 * len(GCAMP_MEASURES), 3.9 * len(windows)),
                             squeeze=False)
    for r, window in enumerate(windows):
        ycol = f"spine_ltp_{window.split()[0]}"
        for c, (xcol, xlabel) in enumerate(GCAMP_MEASURES):
            ax = axes[r][c]
            for i, (label, _folder, color, marker) in enumerate(DATASETS):
                sel = table[table["dataset"] == label]
                if sel.empty:
                    continue
                ax.scatter(sel[xcol], sel[ycol], s=28, c=color, marker=marker,
                           alpha=0.8, edgecolors="none", label=label)
                annotate(ax, sel[xcol].to_numpy(float), sel[ycol].to_numpy(float),
                         color, 0.97 - 0.07 * i)
            ax.axhline(0, color="gray", lw=0.6, ls=":")
            ax.set_xlabel(f"{xlabel}  (delta F/F0)", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"Spine volume delta F/F0\n{window}", fontsize=9)
            ax.tick_params(labelsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [l.replace("\n", ", ") for l in labels], fontsize=8, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 0.955), frameon=False)
    fig.suptitle("Calcium during uncaging versus the sLTP that follows "
                 "(Sonnet ROIs, human-reviewed)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    path = os.path.join(out_dir, "gcamp_vs_ltp.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_shaft_figure(table: pd.DataFrame, out_dir: str) -> str:
    """The same question for the shaft volume, as a specificity control."""
    windows = list(LTP_WINDOWS)
    fig, axes = plt.subplots(len(windows), 2, figsize=(8.0, 3.9 * len(windows)), squeeze=False)
    for r, window in enumerate(windows):
        ycol = f"shaft_ltp_{window.split()[0]}"
        for c, (xcol, xlabel) in enumerate(
                [m for m in GCAMP_MEASURES if m[0].startswith("spine")]):
            ax = axes[r][c]
            for i, (label, _folder, color, marker) in enumerate(DATASETS):
                sel = table[table["dataset"] == label]
                if sel.empty:
                    continue
                ax.scatter(sel[xcol], sel[ycol], s=28, c=color, marker=marker, alpha=0.8,
                           edgecolors="none", label=label)
                annotate(ax, sel[xcol].to_numpy(float), sel[ycol].to_numpy(float),
                         color, 0.97 - 0.07 * i)
            ax.axhline(0, color="gray", lw=0.6, ls=":")
            ax.set_xlabel(f"{xlabel}  (delta F/F0)", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"Shaft volume delta F/F0\n{window}", fontsize=9)
            ax.tick_params(labelsize=8)
    fig.suptitle("Control: the same calcium read-out against the dendritic shaft", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(out_dir, "gcamp_vs_shaft.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run(out_dir: str) -> pd.DataFrame:
    """Build the table, write it and both figures, print the correlations."""
    os.makedirs(out_dir, exist_ok=True)
    parts = []
    for label, folder, _color, _marker in DATASETS:
        path = os.path.join(RUN_ROOT, folder)
        if not os.path.exists(os.path.join(path, SUMMARY_REL)):
            print(f"skipped (no summary): {path}")
            continue
        part = table_of_dataset(path)
        part.insert(0, "dataset", label)
        parts.append(part)
        print(f"{label.splitlines()[0]}: {len(part)} sets, "
              f"{sorted(set(part['n_unc_frames']))} uncaging frames")
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(os.path.join(out_dir, "gcamp_vs_ltp.csv"), index=False)

    rows = []
    for label in table["dataset"].unique():
        sel = table[table["dataset"] == label]
        for xcol, _ in GCAMP_MEASURES:
            for roi in ("spine", "shaft"):
                for window in LTP_WINDOWS:
                    ycol = f"{roi}_ltp_{window.split()[0]}"
                    x, y = sel[xcol].to_numpy(float), sel[ycol].to_numpy(float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    rho, p = (stats.spearmanr(x[ok], y[ok]) if ok.sum() >= 5
                              else (np.nan, np.nan))
                    rows.append(dict(dataset=label.splitlines()[0], gcamp=xcol, ltp_roi=roi,
                                     window=window, n=int(ok.sum()), spearman_rho=rho,
                                     p_value=p))
    stat = pd.DataFrame(rows)
    stat.to_csv(os.path.join(out_dir, "gcamp_vs_ltp_spearman.csv"), index=False)
    print(stat[stat["ltp_roi"] == "spine"].round(3).to_string(index=False))
    print("figure ->", make_figure(table, out_dir))
    print("figure ->", make_shaft_figure(table, out_dir))
    return table


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT_DIR, help="output folder (data side)")
    run(parser.parse_args().out)
