# %%
"""sLTP summary of 20261221/auto1 with Sonnet-drawn ROIs.

One session folder holds three acquisition runs (``run_scripts`` of the session). Every run
used the same uncaging laser (4.0 mW = 42 %, 6 ms) and the same init file
(``uncaging_2Hz30pulses.txt``: 80 uncaging frames, FramesBeforeUncage 8, one pulse every
2 frames), so the runs are told apart by the time of their uncaging, not by group name:

* ``capped_1_3h`` - ``tpem_low_high_spine_multi_respan_online_capped.py`` started
  2026-12-21 18:48:46. One uncaging per spine (30 pulses, 2 Hz), followed for 25 min.
* ``unc_steps``   - ``..._capped_unc_steps.py`` started 2026-12-21 20:26:45. The same spine is
  uncaged seven times, 60 min apart, with 4, 4, 4, 4, 30, 30 and 30 pulses
  (``<highmag folder>/uncaging_steps.csv``). Each uncaging is its own set, so ``set_label`` is
  the step index (0-6) and ``split_by_uncaging_protocol`` separates the 4-pulse from the
  30-pulse steps on its own.
* ``capped_19_21h`` - the capped script again, started 2026-12-22 12:43:46, stopped 14:26.

Analyses (each with an ``all`` variant - AI-excluded sets dropped - and a ``confident``
variant that also drops sets whose self-reported confidence contains "low"):

* ``capped``        - both capped runs pooled: the sLTP read-out of the day.
* ``capped_1_3h`` / ``capped_19_21h`` - the same, split by how long the slice had been in
  the imaging buffer, as a check that pooling is fair.
* ``unc_steps``     - the repeated-uncaging run; :func:`step_summary` adds the per-step table.
* ``all_sets``      - everything; the per-set review sheet is built here.

Conditions are the two slice preparations in the session, from the group-name prefix
(``1201slice_`` / ``1208slice_``).

No ``gcamp_windows`` entry is written: both pulse counts record 80 uncaging frames, so one
entry could not serve both, and the header fallback (FramesBeforeUncage = 8) applies to each
file on its own. The spine volume, not GCaMP, is the read-out of this session.

Outputs go to the data side (``OUT_ROOT``); the session folder is only read.
"""
from __future__ import annotations

import importlib.util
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

SESSION = r"G:/ImagingData/Tetsuya/20261221/auto1"
base.RUN = "sonnet_20261221"
base.SESSION = SESSION
base.OUT_ROOT = os.path.join(base.RUN_ROOT, "ai_roi_quant_20261221")
#: t = 0 of the session: the first ImgClick overview of 20261221 (17:38:36).
base.ACQ_START = "2026-12-21T17:38:36.000"
# Labels must not contain "/" (they become file names).
base.CONDITION_PREFIX_MAP = {"1201slice_": "slice 1201", "1208slice_": "slice 1208"}
base.CONDITION_ORDER = ["slice 1201", "slice 1208"]
base.SHEET_FOR = ("all_sets", "all")
#: A 7-step field runs for ~6 h; thin the post series evenly instead of filling the panel
#: with the first 35 min.
base.SHEET_PRIORITY_MIN = float("inf")
#: Let assign_binned_min_everymin estimate the bin width from the data (median pre/post
#: interval, rounded to the nearest minute). Several fields are imaged in a loop here, so the
#: z-stack interval is 4.4 min in the capped runs and 5.5 min in the unc_steps run, not the
#: ~2 min of a single-field session. A bin narrower than the interval holds only part of the
#: sets and the mean zig-zags between different subsets.
base.TIME_BIN_SEC = None
#: Per-set decisions from the review sheet ("Download decisions CSV"); None = not reviewed yet.
base.DECISIONS_CSV = None

#: Start of each run, from ``<session>/run_scripts/<time>_<script>/run_info.json``.
#: A set belongs to the last run that had started when its first uncaging frame was taken.
RUN_STARTS = [
    ("capped_1_3h", "2026-12-21T18:48:46"),
    ("unc_steps", "2026-12-21T20:26:45"),
    ("capped_19_21h", "2026-12-22T12:43:46"),
]

_CAPPED = ["capped_1_3h", "capped_19_21h"]
#: Labels for figures and tables: hours in the imaging buffer when the spine was uncaged.
#: The clock starts at the 4x overview image of that slice
#: (20261221_173836_ImgClick_1201slice.tif, 20261221_173938_ImgClick_1208slice.tif),
#: which is taken right after the slice goes into the buffer.
RUN_LABEL = {"capped_1_3h": "1-3 h in buffer", "capped_19_21h": "19-21 h in buffer"}
_ALL_RUNS = [name for name, _ in RUN_STARTS]
_PREFIXES = tuple(base.CONDITION_PREFIX_MAP)


def acquisition_run(uncaging_dt: pd.Series) -> pd.Series:
    """Name of the acquisition run each uncaging time falls into."""
    out = pd.Series([pd.NA] * len(uncaging_dt), index=uncaging_dt.index, dtype="object")
    for name, start in RUN_STARTS:
        out[uncaging_dt >= pd.Timestamp(start)] = name
    return out


#: The per-step preparation's table. It was moved out of the session root on 2026-12-23 so that
#: the whole-series preparation (one set per spine, for the p063 state analysis) could write its
#: own combined_df_respan.pkl there without a GUI prompt. This analysis needs the per-step one.
PREP_PKL = os.path.join(SESSION, "_per_step_prep_backup", "combined_df_respan.pkl")

#: 4x overview image of each slice, taken right after it goes into the imaging buffer. The time in
#: its file name is the zero of ``hours_in_buffer``.
BUFFER_IN = {
    "1201slice": pd.Timestamp("2026-12-21T17:38:36"),
    "1208slice": pd.Timestamp("2026-12-21T17:39:38"),
}


def hours_in_buffer(group: pd.Series, uncaging_dt: pd.Series) -> pd.Series:
    """Hours between the slice going into the imaging buffer and each uncaging."""
    slice_name = group.str.extract(r"^(\d+slice)", expand=False)
    start = slice_name.map(BUFFER_IN)
    return (uncaging_dt - start).dt.total_seconds() / 3600.0


def uncaging_times() -> pd.DataFrame:
    """``base.uncaging_times`` with the acquisition run in place of the uncaging day.

    ``base.run_variant`` filters on ``unc_day``; here the three runs share one calendar day
    boundary in the middle of ``unc_steps``, so the run name is what has to be matched.
    """
    df = pd.read_pickle(PREP_PKL)
    unc = df[(df["uncaging_frame"] == True) & (df["nth_set_label"] >= 0)]  # noqa: E712
    out = unc.groupby(["group", "nth_set_label"])["dt"].min().reset_index()
    out = out.rename(columns={"nth_set_label": "set_label", "dt": "uncaging_dt"})
    out["uncaging_dt"] = pd.to_datetime(out["uncaging_dt"])
    out["set_label"] = out["set_label"].astype(float)
    out["unc_day"] = acquisition_run(out["uncaging_dt"])
    out["hours_in_buffer"] = hours_in_buffer(out["group"], out["uncaging_dt"])
    return out


base.uncaging_times = uncaging_times

ANALYSES = [
    base.AnalysisSpec("capped", days=_CAPPED, prefixes=_PREFIXES),
    base.AnalysisSpec("capped_1_3h", days=["capped_1_3h"], prefixes=_PREFIXES),
    base.AnalysisSpec("capped_19_21h", days=["capped_19_21h"], prefixes=_PREFIXES),
    base.AnalysisSpec("unc_steps", days=["unc_steps"], prefixes=_PREFIXES),
    base.AnalysisSpec("all_sets", days=_ALL_RUNS, prefixes=_PREFIXES),
]


def capped_day_summary(variant: str) -> None:
    """Is pooling the two capped runs fair? Delta per run, with a Welch and a MWU test."""
    folder = os.path.join(base.OUT_ROOT, f"capped_{variant}")
    summary = pd.read_csv(os.path.join(folder, "summary", "summary_df.csv"))
    summary["set_label"] = summary["set_label"].astype(float)
    summary = summary.merge(uncaging_times(), on=["group", "set_label"], how="left")
    col = "delta_FF0_intensity_ch2"
    data = {run: summary.loc[summary["unc_day"] == run, col].dropna().to_numpy() for run in _CAPPED}

    rows = [dict(run=run, n=len(v), mean=np.mean(v), sd=np.std(v, ddof=1), median=np.median(v))
            for run, v in data.items() if len(v)]
    tests = []
    a, b = (data[r] for r in _CAPPED)
    if len(a) > 2 and len(b) > 2:
        tests.append(dict(a=_CAPPED[0], b=_CAPPED[1],
                          welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue,
                          mannwhitney_p=stats.mannwhitneyu(a, b).pvalue))
    out_dir = os.path.join(base.OUT_ROOT, f"capped_by_run_{variant}")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "run_stats.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(out_dir, "run_tests.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "per_set_delta.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    if tests:
        print(pd.DataFrame(tests).to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.6, 4))
    rng = np.random.default_rng(0)
    for i, run in enumerate(_CAPPED):
        v = data[run]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=["k", "r"][i], alpha=0.6)
        if len(v):
            ax.errorbar(i + 0.3, np.mean(v), yerr=np.std(v, ddof=1), fmt="o", color=["k", "r"][i],
                        capsize=3)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xticks(range(len(_CAPPED)),
                  [f"{RUN_LABEL[r]}\n(n={len(data[r])})" for r in _CAPPED], fontsize=8)
    ax.set_ylabel("Spine volume delta F/F0 (25-35 min)")
    ax.set_title(f"20261221 auto1 capped runs, {variant}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_by_run.png"), dpi=150)
    plt.close(fig)
    print(f"capped-by-run summary -> {out_dir}")


#: Minutes after the start of a step's uncaging that its delta is read in (lo < t < hi).
#: A step is followed for 60 min, so the window of the capped runs (25-35 min) fits in every step.
STEP_WINDOW = (25, 35)


def step_table() -> pd.DataFrame:
    """Spine and shaft delta per set of the ``unc_steps`` run, with the step's pulse count."""
    folder = os.path.join(base.OUT_ROOT, "unc_steps_all")
    df = pd.read_csv(os.path.join(folder, "combined_df_respan_intensity_lifetime_all_frames.csv"))
    if "ignore_frame" in df.columns:
        df = df[~df["ignore_frame"].fillna(False).astype(bool)]
    kept = pd.read_csv(os.path.join(folder, "summary", "summary_df.csv"))
    records = step_records()
    lo, hi = STEP_WINDOW
    rows = []
    for (group, label), one in df.groupby(["group", "set_label"]):
        unc = one[one["phase"] == "unc"].sort_values("slice")
        if unc.empty:
            continue
        minutes = (one["elapsed_time_sec"] - unc["elapsed_time_sec"].iloc[0]) / 60
        pre, post = one["phase"] == "pre", one["phase"] == "post"
        uncaging_time = unc["acq_time_str"].iloc[0]
        step, n_uncaging = step_of(records, group, uncaging_time)
        row = dict(group=group, set_label=float(label), step=step,
                   uncaging_time=uncaging_time, n_uncaging=n_uncaging)
        for roi in ("Spine", "DendriticShaft"):
            signal = one[f"{roi}_Ch2_intensity"] / one["nAveFrame"]
            sel = post & (minutes > lo) & (minutes < hi)
            row[f"{roi}_delta"] = signal[sel].mean() / signal[pre].mean() - 1 if sel.any() else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["group", "step"]).reset_index(drop=True)
    key = kept[["group", "set_label"]].astype({"set_label": float}).assign(in_summary=True)
    out = out.merge(key, on=["group", "set_label"], how="left")
    out["in_summary"] = out["in_summary"].fillna(False).astype(bool)
    out["slice_prep"] = out["group"].str.split("slice_").str[0] + "slice"
    return out


#: Largest gap allowed between a set's uncaging frame and the step record of
#: uncaging_steps.csv that is matched to it. Steps are 60 min apart, so this is generous.
STEP_MATCH_TOLERANCE_MIN = 10.0


def step_records() -> dict[str, pd.DataFrame]:
    """group -> the field's uncaging_steps.csv (datetime, step, n_uncaging), sorted by time.

    The step index cannot be read off ``set_label``: ``nth_set_label`` counts the uncaging
    sets of a group over the whole session folder, so a field that was also uncaged in the
    capped run of 2026-12-21 starts its step series at label 1. Steps are therefore matched
    to a set by the time of its uncaging (see :func:`step_of`).
    """
    import glob

    out: dict[str, pd.DataFrame] = {}
    for path in glob.glob(os.path.join(SESSION, "*", "uncaging_steps.csv")):
        field = os.path.basename(os.path.dirname(path))
        table = pd.read_csv(path)[["datetime", "step", "n_uncaging"]].copy()
        table["datetime"] = pd.to_datetime(table["datetime"])
        out[f"{field}_"] = table.sort_values("datetime").reset_index(drop=True)
    return out


def step_of(records: dict[str, pd.DataFrame], group: str,
            uncaging_time: str) -> tuple[float, float]:
    """(step, n_uncaging) of the step record closest in time, or (nan, nan) if none fits."""
    table = records.get(group)
    if table is None:
        return (np.nan, np.nan)
    gap = (table["datetime"] - pd.to_datetime(uncaging_time)).abs()
    i = gap.idxmin()
    if gap[i] > pd.Timedelta(minutes=STEP_MATCH_TOLERANCE_MIN):
        return (np.nan, np.nan)
    return (float(table.loc[i, "step"]), float(table.loc[i, "n_uncaging"]))


def step_summary() -> None:
    """Per-step table and figure of the repeated-uncaging run."""
    table = step_table()
    out_dir = os.path.join(base.OUT_ROOT, "unc_steps_by_step")
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "per_step_delta.csv"), index=False)

    kept = table[table["in_summary"]]
    stats_rows = []
    for step, one in kept.groupby("step"):
        v = one["Spine_delta"].dropna().to_numpy()
        stats_rows.append(dict(step=int(step), n_uncaging=one["n_uncaging"].dropna().max(),
                               n=len(v), mean=np.mean(v) if len(v) else np.nan,
                               sd=np.std(v, ddof=1) if len(v) > 1 else np.nan,
                               median=np.median(v) if len(v) else np.nan))
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(os.path.join(out_dir, "step_stats.csv"), index=False)
    print(stats_df.to_string(index=False))

    four = kept.loc[kept["n_uncaging"] == 4, "Spine_delta"].dropna().to_numpy()
    thirty = kept.loc[kept["n_uncaging"] == 30, "Spine_delta"].dropna().to_numpy()
    tests = []
    if len(four) > 2 and len(thirty) > 2:
        tests.append(dict(a="4 pulses", n_a=len(four), b="30 pulses", n_b=len(thirty),
                          welch_p=stats.ttest_ind(four, thirty, equal_var=False).pvalue,
                          mannwhitney_p=stats.mannwhitneyu(four, thirty).pvalue))
        pd.DataFrame(tests).to_csv(os.path.join(out_dir, "pulse_count_tests.csv"), index=False)
        print(pd.DataFrame(tests).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    rng = np.random.default_rng(0)
    ax = axes[0]
    for _, one in kept.groupby("group"):
        one = one.sort_values("step")
        ax.plot(one["step"], one["Spine_delta"], color="0.75", lw=0.8, marker="o", ms=2.5)
    if len(stats_df):
        ax.errorbar(stats_df["step"], stats_df["mean"], yerr=stats_df["sd"], fmt="o-",
                    color="k", capsize=3, lw=1.5)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("Uncaging step (1-4: 4 pulses, 5-7: 30 pulses)")
    ax.set_ylabel(f"Spine volume delta F/F0 ({STEP_WINDOW[0]}-{STEP_WINDOW[1]} min)")
    ax.set_title("20261221 auto1, repeated uncaging", fontsize=9)

    ax = axes[1]
    for i, (name, v) in enumerate((("4 pulses", four), ("30 pulses", thirty))):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=["k", "r"][i], alpha=0.6)
        if len(v):
            ax.errorbar(i + 0.3, np.mean(v), yerr=np.std(v, ddof=1), fmt="o", color=["k", "r"][i],
                    capsize=3)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xticks([0, 1], [f"4 pulses\n(n={len(four)})", f"30 pulses\n(n={len(thirty)})"], fontsize=8)
    ax.set_ylabel("Spine volume delta F/F0")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_by_step.png"), dpi=150)
    plt.close(fig)
    print(f"per-step summary -> {out_dir}")


# %%
if __name__ == "__main__":
    for analysis in ANALYSES:
        for variant_name in ("all", "confident"):
            base.run_variant(analysis, variant_name)
    for variant_name in ("all", "confident"):
        capped_day_summary(variant_name)
    step_summary()
