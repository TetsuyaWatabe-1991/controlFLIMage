# %%
"""sLTP summary of 20261210/auto1 (water control vs meropenem 20 ug/mL) with Sonnet-drawn ROIs.

Aim of the experiment (notebook, Daily report 20261210): bacterial contamination of the MNI
imaging buffer kills slices overnight; meropenem (20 ug/mL, 500x stock) is tested as an
antibiotic that should leave sLTP intact. Slices: prep 2026-10-27, AAV tdTomato + GCaMP6s.

Acquisition (``run_scripts`` of the session):

* run 1, started 2026-12-11 00:02: alternating ``none_`` (water) and ``meropenem20ugml_``
  positions, uncaging 2026-12-11 00:21-16:19.
* run 2, started 2026-12-13 01:17: ``meropenem20ugml_`` positions only (the water slices had
  died), uncaging 2026-12-13 00:xx-07:47, appended to the same high-mag fields.

Because run 2 adds sets to the same group names, the day is taken from each set's uncaging
time, not from the group name. Analyses:

* ``day1_water_vs_meropenem`` - sets uncaged on 2026-12-11 only (the fair comparison).
* ``day3_meropenem``          - meropenem sets uncaged on 2026-12-13.
* ``all_sets``                - everything; the per-set review sheet is built here.

Each has an ``all`` variant (AI-excluded sets dropped) and a ``confident`` variant (also
drops sets whose self-reported confidence contains "low"). A three-group summary
(day-1 water, day-1 meropenem, day-3 meropenem) with statistics and a delta-vs-time plot is
written by :func:`three_group_summary`.

Outputs go to the data side (``OUT_ROOT``); the session folder is only read.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FORUSE_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(FORUSE_DIR))
sys.path.insert(0, FORUSE_DIR)

from ltp_group_analysis import LTPGroupAnalysisConfig, run_ltp_group_analysis  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(FORUSE_DIR), "gui_roi_analysis", "ai_roi_batch"))
import render_set_timeseries as render_sheet  # noqa: E402

_SUMMARY_PATH = os.path.join(HERE, "20261210_1031_1102_AIroi_quant_summary.py")
_spec = importlib.util.spec_from_file_location("ai_roi_quant_1031_1102", _SUMMARY_PATH)
quant = importlib.util.module_from_spec(_spec)
sys.modules["ai_roi_quant_1031_1102"] = quant
_spec.loader.exec_module(quant)

conf = quant.conf
RUN_ROOT = quant.RUN_ROOT
RUN = "sonnet_20261210"
SESSION = r"G:/ImagingData/Tetsuya/20261210/auto1"
OUT_ROOT = os.path.join(RUN_ROOT, "ai_roi_quant_20261210")
#: Imaging buffer / first image of the session (ImgClick files 2026-12-10 22:33).
ACQ_START = "2026-12-10T22:30:00.000"

# Labels must not contain "/" (they become file names).
CONDITION_PREFIX_MAP = {"none_": "water", "meropenem20ugml_": "meropenem 20ugml"}
CONDITION_ORDER = ["water", "meropenem 20ugml"]

#: Per-set decisions from the review sheet ("Download decisions CSV"); None = not reviewed yet.
DECISIONS_CSV: Optional[str] = None
DECISIONS_REDRAW_DONE = False
PROTECTED_REASONS = {"uncaging_not_delivered"}
SHEET_FOR = ("all_sets", "all")

#: Width of the mean+/-SEM time bins, in seconds; None estimates it from the imaging interval.
#: Pin it when the sets were imaged on a nominal interval the estimate can land either side of.
TIME_BIN_SEC: Optional[float] = None

#: Tiles per review panel. The module default (18) only reaches about 35 min of a long post
#: series, so a 1 h recovery is invisible on the sheet; 36 tiles cover the whole run.
SHEET_MAX_FRAMES = 36
SHEET_PRIORITY_MIN = render_sheet.REVIEW_PRIORITY_MIN


@dataclass(frozen=True)
class AnalysisSpec:
    """One output folder and the uncaging days it keeps."""

    name: str
    days: Sequence[str]  # "2026-12-11", "2026-12-13"
    prefixes: Sequence[str] = ("none_", "meropenem20ugml_")


ANALYSES = [
    AnalysisSpec("day1_water_vs_meropenem", days=["2026-12-11"]),
    AnalysisSpec("day3_meropenem", days=["2026-12-13"], prefixes=["meropenem20ugml_"]),
    AnalysisSpec("all_sets", days=["2026-12-11", "2026-12-13"]),
]


def uncaging_times() -> pd.DataFrame:
    """Uncaging time (first uncaging frame) of every set of the session."""
    df = pd.read_pickle(os.path.join(SESSION, "combined_df_respan.pkl"))
    unc = df[(df["uncaging_frame"] == True) & (df["nth_set_label"] >= 0)]  # noqa: E712
    out = unc.groupby(["group", "nth_set_label"])["dt"].min().reset_index()
    out = out.rename(columns={"nth_set_label": "set_label", "dt": "uncaging_dt"})
    out["uncaging_dt"] = pd.to_datetime(out["uncaging_dt"])
    out["set_label"] = out["set_label"].astype(float)
    out["unc_day"] = out["uncaging_dt"].dt.strftime("%Y-%m-%d")
    return out


def apply_quality_gates(table: pd.DataFrame) -> pd.DataFrame:
    """Drop sets whose uncaging pulse was not delivered or whose frames lost their photons."""
    table = table.copy()
    audit = pd.read_csv(os.path.join(SESSION, "uncaging_audit", "uncaging_audit.csv"))
    photon = pd.read_csv(os.path.join(SESSION, "photon_quality_filter", "sets_quality.csv"))
    for frame in (audit, photon, table):
        frame["set_label"] = frame["set_label"].astype(float)
    key = ["group", "set_label"]
    table = table.merge(audit[key + ["delivered"]], on=key, how="left")
    table = table.merge(photon[key + ["set_excluded"]].rename(columns={"set_excluded": "photon_excluded"}),
                        on=key, how="left")
    table.loc[table["used"] & (table["photon_excluded"] == True), "reason"] = "photon_quality"  # noqa: E712
    table.loc[table["used"] & (table["delivered"] == False), "reason"] = "uncaging_not_delivered"  # noqa: E712
    table.loc[table["used"] & (table["delivered"].isna() | table["photon_excluded"].isna()),
              "reason"] = "quality_unknown"
    table["used"] = table["reason"] == "used"
    return table


def apply_human_review(table: pd.DataFrame) -> pd.DataFrame:
    """Apply the experimenter's sheet decisions; header-based gates cannot be overturned."""
    if not DECISIONS_CSV or not os.path.exists(DECISIONS_CSV):
        table["human_decision"] = ""
        return table
    before = table["reason"].copy()
    reviewed = render_sheet.apply_decisions(table, pd.read_csv(DECISIONS_CSV),
                                            redraw_done=DECISIONS_REDRAW_DONE)
    protected = before.isin(PROTECTED_REASONS).to_numpy() & (reviewed["human_decision"] == "keep").to_numpy()
    reviewed.loc[protected, "used"] = False
    reviewed.loc[protected, "reason"] = before[protected].to_numpy()
    return reviewed


def build_table(variant: str) -> pd.DataFrame:
    """Every set of the run with ``used`` / ``reason`` for one variant, plus its uncaging day."""
    table = conf.select_confident(quant.collect_run_sets(RUN))
    if variant == "all":
        table["used"] = ~table["ai_rejected"]
        table.loc[table["used"], "reason"] = "used"
        table.loc[table["ai_rejected"], "reason"] = "ai_excluded"
    table["set_label"] = table["set_label"].astype(float)
    table = table.merge(uncaging_times(), on=["group", "set_label"], how="left")
    return apply_human_review(apply_quality_gates(table))


def _cfg(pkl_path: str, csv_path: str, prefixes: Sequence[str]) -> LTPGroupAnalysisConfig:
    prefix_map = {p: CONDITION_PREFIX_MAP[p] for p in prefixes}
    return LTPGroupAnalysisConfig(
        df_save_path=pkl_path,
        out_csv_path=csv_path,
        acquisition_start_datetime_str=ACQ_START,
        condition_prefix_map=prefix_map,
        condition_order=[c for c in CONDITION_ORDER if c in prefix_map.values()],
        split_by_uncaging_protocol=True,
        condition_styles=["k", "r"],
        mean_sem_indiv_lightness=0.65,
        spine_volume_delta_ff0_min=quant.spine_volume_delta_ff0_min,
        spine_volume_delta_ff0_max=quant.spine_volume_delta_ff0_max,
        binned_time_xlim_min=quant.mean_sem_xlim_pre_min,
        binned_time_xlim_max=quant.mean_sem_xlim_post_min,
        plot_uncaging_on_mean_intensity=False,
        time_bin_sec=TIME_BIN_SEC,
        pre_instability_max_min_ratio_threshold=quant.pre_instability_max_min_ratio_threshold,
        ch_1or2=2,
        signal="intensity",
    )


def run_variant(spec: AnalysisSpec, variant: str) -> str:
    """Merge the used sets of one analysis/variant, run the group analysis, return its folder."""
    table = build_table(variant)
    in_scope = table["unc_day"].isin(spec.days) & table["group"].str.startswith(tuple(spec.prefixes))
    table = table[in_scope].reset_index(drop=True)
    folder = os.path.join(OUT_ROOT, f"{spec.name}_{variant}")
    conf.MERGED_DIR = folder
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "set_selection.csv"), index=False)
    print(f"[{spec.name} {variant}] sets by reason:")
    print(table["reason"].value_counts().to_string())
    used = table[table["used"]]
    print(used.groupby([used["group"].str.split("_pos").str[0], "unc_day"]).size().to_string())
    pkl_path, csv_path = conf.build_merged(table)
    print(f"  saved -> {run_ltp_group_analysis(_cfg(pkl_path, csv_path, spec.prefixes))}")
    if (spec.name, variant) == SHEET_FOR:
        index, n_ok, n_failed = render_sheet.run(
            os.path.join(folder, "set_selection.csv"), os.path.join(folder, "set_timeseries"),
            RUN_ROOT, dict(CONDITION_PREFIX_MAP),
            max_frames=SHEET_MAX_FRAMES, priority_min=SHEET_PRIORITY_MIN)
        print(f"review sheet: {n_ok} panels, {n_failed} failed -> {index}")
    return folder


def three_group_summary(variant: str) -> None:
    """Day-1 water / day-1 meropenem / day-3 meropenem: stats table and two figures."""
    folder = os.path.join(OUT_ROOT, f"all_sets_{variant}")
    summary = pd.read_csv(os.path.join(folder, "summary", "summary_df.csv"))
    summary["set_label"] = summary["set_label"].astype(float)
    summary = summary.merge(uncaging_times(), on=["group", "set_label"], how="left")
    summary["cond"] = np.where(summary["group"].str.startswith("none_"), "water", "meropenem")
    summary["group3"] = summary["cond"] + " " + np.where(summary["unc_day"] == "2026-12-11", "12/11", "12/13")
    order = ["water 12/11", "meropenem 12/11", "meropenem 12/13"]
    colors = {"water 12/11": "k", "meropenem 12/11": "r", "meropenem 12/13": "#E69F00"}
    col = "delta_FF0_intensity_ch2"
    data = {g: summary.loc[summary["group3"] == g, col].dropna().to_numpy() for g in order}

    rows = [dict(group=g, n=len(v), mean=np.mean(v), sem=stats.sem(v), median=np.median(v))
            for g, v in data.items() if len(v)]
    pairs = [("water 12/11", "meropenem 12/11"), ("meropenem 12/11", "meropenem 12/13"),
             ("water 12/11", "meropenem 12/13")]
    tests = []
    for a, b in pairs:
        if len(data[a]) > 2 and len(data[b]) > 2:
            tests.append(dict(a=a, b=b,
                              welch_p=stats.ttest_ind(data[a], data[b], equal_var=False).pvalue,
                              mannwhitney_p=stats.mannwhitneyu(data[a], data[b]).pvalue))
    out_dir = os.path.join(OUT_ROOT, f"three_groups_{variant}")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "group_stats.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(out_dir, "pairwise_tests.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "per_set_delta.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))

    fig, ax = plt.subplots(figsize=(4.2, 4))
    rng = np.random.default_rng(0)
    for i, g in enumerate(order):
        v = data[g]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=colors[g], alpha=0.6)
        if len(v):
            ax.errorbar(i + 0.3, np.mean(v), yerr=stats.sem(v), fmt="o", color=colors[g], capsize=3)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xticks(range(len(order)), [f"{g}\n(n={len(data[g])})" for g in order], fontsize=8)
    ax.set_ylabel("Spine volume delta F/F0 (25-35 min)")
    ax.set_title(f"20261210 auto1, {variant}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_three_groups.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    t0 = pd.Timestamp(ACQ_START)
    for g in order:
        sel = summary[summary["group3"] == g]
        hours = (sel["uncaging_dt"] - t0).dt.total_seconds() / 3600
        ax.scatter(hours, sel[col], s=12, color=colors[g], alpha=0.7, label=g)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("Hours after start of imaging (2026-12-10 22:30)")
    ax.set_ylabel("Spine volume delta F/F0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_vs_time.png"), dpi=150)
    plt.close(fig)
    print(f"three-group summary -> {out_dir}")


# %%
if __name__ == "__main__":
    for analysis in ANALYSES:
        for variant_name in ("all", "confident"):
            run_variant(analysis, variant_name)
    for variant_name in ("all", "confident"):
        three_group_summary(variant_name)
