# %%
"""sLTP summary of 20261119/auto1 (0.1 mM MgCl2, well A3) with Sonnet-drawn ROIs.

Notebook (Daily report 20261119): B6 wt slices prepared 2026-10-13 (APV culture), AAV tdTomato +
GCaMP6s on 2026-10-21, E4 MNI buffer with 4 mM Ca, 1 uM TTX, GPT 1 U/ml, Na pyruvate 3 mM.
Every uncaging of auto1 used the same protocol: 12 trains of 20 pulses (30 Hz, 6 ms), one train
every 5.12 s, 304 frames, power 67 %. There is one condition only (no 0.3 mM Mg sets in auto1).

Outputs (data side, ``OUT_ROOT``), for the variants ``all`` (AI-excluded sets dropped) and
``confident`` (also drops low-confidence sets):

* ``Mg01_<variant>\\summary``      - the standard group analysis (25-35 min window),
* ``Mg01_all\\set_timeseries``     - per-set review sheet,
* ``Mg01_<variant>\\persistence``  - spine and shaft delta in an early, the standard and a late
  window (is the increase kept for 1 h?), split by first / repeated stimulation of the field.

Frames whose photons are gone (``photon_quality_filter``) are removed before the analysis.
The helpers of ``20261213_meropenem_AIroi_quant.py`` are reused with this session's constants.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "ai_roi_quant_base", os.path.join(HERE, "20261213_meropenem_AIroi_quant.py"))
base = importlib.util.module_from_spec(_spec)
sys.modules["ai_roi_quant_base"] = base
_spec.loader.exec_module(base)

NAME = "Mg01"
SESSION = r"G:/ImagingData/Tetsuya/20261119/auto1"
base.RUN = "sonnet_20261119"
base.SESSION = SESSION
base.OUT_ROOT = os.path.join(base.RUN_ROOT, "ai_roi_quant_20261119")
#: t = 0 of the session: the annotated overview image in the parent folder,
#: 20261119\20261119_172406_annotated.png.
base.ACQ_START = "2026-11-19T17:24:06.000"
base.CONDITION_PREFIX_MAP = {"A3_": "0.1 mM Mg"}
base.CONDITION_ORDER = ["0.1 mM Mg"]
base.SHEET_FOR = (NAME, "all")
#: Per-set decisions from the review sheet ("Download decisions CSV"); None = not reviewed yet.
base.DECISIONS_CSV = r"\\RY-LAB-WS04\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy\ai_roi_quant_20261119\Mg01_all\set_timeseries\set_decisions_2026-12-16T18-24-14.csv"
#: Pre/post frames were taken every ~119 s: pin the bin to the nominal 2 min, so that
#: every set reaches every bin instead of about half of them.
base.TIME_BIN_SEC = 120.0
base.quant.mean_sem_xlim_pre_min = -15.0
base.quant.mean_sem_xlim_post_min = 72.0
ANALYSIS = base.AnalysisSpec(NAME, days=["2026-11-19", "2026-11-20"], prefixes=["A3_"])

#: GCaMP read-out windows (frame ranges) by number of uncaging frames. They must be written next to
#: the merged pickle, otherwise the group analysis falls back to its default window, which is the
#: frame with the uncaging light on. 304 frames: the 20-pulse train lasts about 0.66 s, so frames
#: 16-18 contain uncaging light (visible in Ch2) and the read-out starts at frame 19.
GCAMP_WINDOWS = {"304": {"baseline": [0, 16], "response": [19, 21], "time_zero": 15}}

#: Labels of the persistence figure (overridden by the 20261120 driver that reuses this module).
FIG_TITLE = "20261119 auto1, 0.1 mM Mg"
HOURS_LABEL = "Hours after the start of the session (2026-11-19 17:24)"

#: Minutes after the start of uncaging (lo < t < hi).
WINDOWS = {"early 2-10 min": (2, 10), "standard 25-35 min": (25, 35), "late 50-65 min": (50, 65)}

_build_merged = base.conf.build_merged


def build_merged_without_dead_frames(table: pd.DataFrame) -> tuple[str, str]:
    """``build_merged``, then drop the frames that the photon filter marked as unusable."""
    pkl_path, csv_path = _build_merged(table)
    frames = pd.read_csv(os.path.join(SESSION, "photon_quality_filter", "frames_quality.csv"))
    dead = {os.path.basename(p).lower() for p in frames.loc[frames["frame_bad"].astype(bool), "file_path"]}
    for path, read, write in ((csv_path, pd.read_csv, lambda d: d.to_csv(csv_path, index=False)),
                              (pkl_path, pd.read_pickle, lambda d: d.to_pickle(pkl_path))):
        df = read(path)
        bad = df["file_path"].map(lambda p: os.path.basename(str(p)).lower() in dead)
        write(df[~bad].reset_index(drop=True))
        print(f"dead frames removed from {os.path.basename(path)}: {int(bad.sum())}")
    with open(pkl_path.replace(".pkl", "_gcamp_windows.json"), "w", encoding="utf-8") as f:
        json.dump(GCAMP_WINDOWS, f, indent=2)
    return pkl_path, csv_path


base.conf.build_merged = build_merged_without_dead_frames


def window_deltas(folder: str) -> pd.DataFrame:
    """Spine and shaft delta F/F0 per set and window, for the sets kept by the standard analysis."""
    df = pd.read_csv(os.path.join(folder, "combined_df_respan_intensity_lifetime_all_frames.csv"))
    if "ignore_frame" in df.columns:
        df = df[~df["ignore_frame"].fillna(False).astype(bool)]
    kept = pd.read_csv(os.path.join(folder, "summary", "summary_df.csv"))
    rows = []
    for (group, label), one in df.groupby(["group", "set_label"]):
        unc = one[one["phase"] == "unc"].sort_values("slice")
        minutes = (one["elapsed_time_sec"] - unc["elapsed_time_sec"].iloc[15]) / 60
        pre, post = one["phase"] == "pre", one["phase"] == "post"
        row = dict(group=group, set_label=float(label), uncaging_time=unc["acq_time_str"].iloc[0])
        for roi in ("Spine", "DendriticShaft"):
            signal = one[f"{roi}_Ch2_intensity"] / one["nAveFrame"]
            for name, (lo, hi) in WINDOWS.items():
                sel = post & (minutes > lo) & (minutes < hi)
                row[f"{roi} {name}"] = signal[sel].mean() / signal[pre].mean() - 1 if sel.any() else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("uncaging_time").reset_index(drop=True)
    key = kept[["group", "set_label"]].astype({"set_label": float}).assign(in_summary=True)
    out = out.merge(key, on=["group", "set_label"], how="left")
    out["in_summary"] = out["in_summary"].fillna(False).astype(bool)
    out["nth_stim_in_field"] = out["set_label"].astype(int) + 1
    out["hours"] = (pd.to_datetime(out["uncaging_time"]) - pd.Timestamp(base.ACQ_START)).dt.total_seconds() / 3600
    return out


def persistence(variant: str, name: str | None = None) -> None:
    """Early / standard / late windows: table, paired tests and figure."""
    folder = os.path.join(base.OUT_ROOT, f"{name or NAME}_{variant}")
    out_dir = os.path.join(folder, "persistence")
    os.makedirs(out_dir, exist_ok=True)
    table = window_deltas(folder)
    table.to_csv(os.path.join(out_dir, "window_deltas.csv"), index=False)
    used = table[table["in_summary"]]
    rows = []
    for roi in ("Spine", "DendriticShaft"):
        for name in WINDOWS:
            v = used[f"{roi} {name}"].dropna()
            rows.append(dict(roi=roi, window=name, n=len(v), mean=v.mean(), sem=v.sem(), median=v.median(),
                             frac_above_0p2=(v > 0.2).mean(), wilcoxon_vs_0=stats.wilcoxon(v).pvalue))
    stat = pd.DataFrame(rows)
    stat.to_csv(os.path.join(out_dir, "window_stats.csv"), index=False)
    print(stat.round(4).to_string(index=False))
    early, std, late = (f"Spine {n}" for n in WINDOWS)
    tests = []
    for a, b in ((early, std), (std, late), (early, late)):
        p = used[[a, b]].dropna()
        tests.append(dict(a=a, b=b, n=len(p), mean_a=p[a].mean(), mean_b=p[b].mean(),
                          wilcoxon_p=stats.wilcoxon(p[a], p[b]).pvalue))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(out_dir, "window_paired_tests.csv"), index=False)
    print(tests.round(4).to_string(index=False))
    by_stim = used.assign(stim=np.where(used["nth_stim_in_field"] == 1, "first", "repeated")).groupby("stim")[
        [early, std, late]].agg(["count", "mean", "sem"])
    by_stim.to_csv(os.path.join(out_dir, "by_stimulation_order.csv"))
    print(by_stim.round(3).to_string())
    print("delta 25-35 min vs hours, Spearman:", stats.spearmanr(used["hours"], used[std], nan_policy="omit"))

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, roi in zip(axes, ("Spine", "DendriticShaft")):
        cols = [f"{roi} {n}" for n in WINDOWS]
        vals = used[cols].to_numpy()
        ax.plot(range(3), vals.T, color="0.75", lw=0.7)
        ax.errorbar(range(3), np.nanmean(vals, axis=0), yerr=stats.sem(vals, axis=0, nan_policy="omit"),
                    color="k", marker="o", lw=2, capsize=3)
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set_xticks(range(3), [n.replace(" ", "\n", 1) for n in WINDOWS], fontsize=8)
        ax.set_ylabel(f"{'Spine volume' if roi == 'Spine' else 'Shaft'} delta F/F0 (tdTomato)")
        ax.set_title(f"{roi}, n={len(used)} sets", fontsize=9)
    axes[1].set_ylim(axes[0].get_ylim())
    for stim, color in ((1, "k"), (2, "tab:blue"), (3, "tab:orange")):
        sel = used[used["nth_stim_in_field"] == stim]
        axes[2].scatter(sel["hours"], sel[std], s=16, color=color, label=f"stimulation {stim} of the field")
    axes[2].axhline(0, color="gray", lw=0.6, ls=":")
    axes[2].set_xlabel(HOURS_LABEL)
    axes[2].set_ylabel("Spine delta F/F0, 25-35 min")
    axes[2].legend(fontsize=7)
    fig.suptitle(f"{FIG_TITLE}, Sonnet ROIs, {variant}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "persistence.png"), dpi=160)
    plt.close(fig)
    print(f"persistence -> {out_dir}")


# %%
if __name__ == "__main__":
    for variant_name in ("all", "confident"):
        base.run_variant(ANALYSIS, variant_name)
        persistence(variant_name)
