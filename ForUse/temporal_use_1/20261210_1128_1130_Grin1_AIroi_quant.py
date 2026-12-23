# %%
"""Combined sLTP summary of 20261128/auto1 and 20261130/auto1 with Sonnet-drawn ROIs.

Both sessions come from the same slice batch (CAG-Cas9 mice, slices 2026-10-19; AAV
FLEX-tdTomato-U6-gRNA + FLEX-GCaMP6s + CaMKII-Cre on 2026-10-28), imaged on two different
days, so their sets are pooled into three groups taken from the file-name prefix:

* ``cnt_``    - control gRNA
* ``grin1_``  - Grin1 gRNA
* ``camkii_`` - CaMKII gRNA (20261128 only)

Two per-session problems are filtered out before anything is quantified:

1. **Uncaging not delivered.** On 20261130 the uncaging parameters were often not sent to
   FLIMage, so about half the grabs fired no pulse at all (``uncaging_audit.py``). Only sets
   whose uncaging grab has ``delivered == True`` are used.
2. **Photon-starved frames.** On 20261128 many frames lost nearly all photons
   (``photon_quality_filter.py``). Sets flagged ``set_excluded`` there are dropped.

On top of that, each variant drops sets the AI excluded, and

* ``all``       - keeps every remaining set Sonnet drew,
* ``confident`` - additionally drops sets whose self-reported confidence contains "low".

Outputs go to the data side (``OUT_ROOT``); the session folders are only read.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FORUSE_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(FORUSE_DIR))
sys.path.insert(0, FORUSE_DIR)

from ltp_group_analysis import LTPGroupAnalysisConfig, run_ltp_group_analysis  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(FORUSE_DIR), "gui_roi_analysis", "ai_roi_batch"))
import render_set_timeseries as render_sheet  # noqa: E402

import importlib.util  # noqa: E402

_SUMMARY_PATH = os.path.join(HERE, "20261210_1031_1102_AIroi_quant_summary.py")
_spec = importlib.util.spec_from_file_location("ai_roi_quant_1031_1102", _SUMMARY_PATH)
quant = importlib.util.module_from_spec(_spec)
sys.modules["ai_roi_quant_1031_1102"] = quant
_spec.loader.exec_module(quant)

conf = quant.conf
RUN_ROOT = quant.RUN_ROOT
OUT_ROOT = os.path.join(RUN_ROOT, "ai_roi_quant_1128_1130")

CONDITION_PREFIX_MAP = {"cnt_": "control gRNA", "grin1_": "Grin1 gRNA", "camkii_": "CaMKII gRNA"}
CONDITION_ORDER = ["control gRNA", "Grin1 gRNA", "CaMKII gRNA"]

#: Per-set decisions the experimenter made in the set_timeseries sheet
#: (render_set_timeseries.py, "Download decisions CSV"). None skips the review step.
DECISIONS_CSV = os.path.join(
    quant.RUN_ROOT, "ai_roi_quant_1128_1130", "note_1128_1130",
    "set_decisions_2026-12-11T16-07-41.csv")
#: The sets marked "redraw" in that CSV have since had their ROIs redrawn in the sandbox
#: (sonnet_20261128/batch_21 index 1 and sonnet_20261130_uncaged/batch_05 index 0,
#: 2026-12-11), so they rejoin the analysis instead of waiting for a redraw.
DECISIONS_REDRAW_DONE = True
#: Gates a human "include" must not override. The uncaging audit reads the FLIM header:
#: Power=0 and nPulses=0 mean the pulse was never programmed, so the spine received no
#: stimulus at all and cannot belong in an sLTP group however good its images look.
#: Empty this set to let the sheet's decisions win everywhere.
PROTECTED_REASONS = {"uncaging_not_delivered"}
#: (analysis, variant) the per-set review sheet is built for. It holds every set of both
#: runs, so the other folders are subsets of it and need no sheet of their own.
SHEET_FOR = ("1128_1130_combined", "all")
#: Image tiles per set in the review sheet, and the post minutes kept in full before the
#: rest are thinned. With the panel default (18) a ~70 min run spends every tile on the
#: frames within 35 min, so the late frames -- where an ROI that does not follow the drift
#: leaves the spine -- are never shown. 36 tiles keep every frame inside the window and
#: spread the later ones over the rest of the run.
SHEET_MAX_FRAMES = 36
SHEET_PRIORITY_MIN = render_sheet.REVIEW_PRIORITY_MIN


@dataclass(frozen=True)
class SessionSpec:
    """One imaging session, its Sonnet run folder and its quality tables."""

    run: str
    session: str
    acquisition_start_datetime_str: str


SESSIONS: dict[str, SessionSpec] = {
    "sonnet_20261128": SessionSpec(
        run="sonnet_20261128",
        session=r"G:/ImagingData/Tetsuya/20261128/auto1",
        acquisition_start_datetime_str="2026-11-28T17:00:00.000",
    ),
    "sonnet_20261130_uncaged": SessionSpec(
        run="sonnet_20261130_uncaged",
        session=r"G:/ImagingData/Tetsuya/20261130/auto1",
        acquisition_start_datetime_str="2026-11-30T15:00:00.000",
    ),
}


@dataclass(frozen=True)
class AnalysisSpec:
    """One output folder: the runs pooled into it and the time origin of its plots."""

    name: str
    runs: Sequence[str]
    acquisition_start_datetime_str: str
    condition_prefix_map: Mapping[str, str] = field(default_factory=lambda: dict(CONDITION_PREFIX_MAP))
    condition_order: Sequence[str] = field(default_factory=lambda: list(CONDITION_ORDER))
    #: Decimals kept on the uncaging power. The two sessions were run at 64 % and 67 %
    #: (4.0 and 4.1 coherent mW), which the pipeline would otherwise plot as two separate
    #: power groups, i.e. one per day. 0 pools them; a single-session analysis keeps 1.
    uncaging_power_decimals: int = 1


ANALYSES: list[AnalysisSpec] = [
    AnalysisSpec(
        name="1128_1130_combined",
        runs=["sonnet_20261128", "sonnet_20261130_uncaged"],
        # Only the "incubation time" panels use this; with two days pooled they are not
        # meaningful and the per-session folders below should be read instead.
        acquisition_start_datetime_str=SESSIONS["sonnet_20261128"].acquisition_start_datetime_str,
        uncaging_power_decimals=0,  # pool 4.0 mW (11/28) and 4.1 mW (11/30) into one group
    ),
    AnalysisSpec(
        name="20261128_auto1",
        runs=["sonnet_20261128"],
        acquisition_start_datetime_str=SESSIONS["sonnet_20261128"].acquisition_start_datetime_str,
    ),
    AnalysisSpec(
        name="20261130_auto1",
        runs=["sonnet_20261130_uncaged"],
        acquisition_start_datetime_str=SESSIONS["sonnet_20261130_uncaged"].acquisition_start_datetime_str,
    ),
]


def _cfg(pkl_path: str, csv_path: str, spec: AnalysisSpec) -> LTPGroupAnalysisConfig:
    return LTPGroupAnalysisConfig(
        df_save_path=pkl_path,
        out_csv_path=csv_path,
        acquisition_start_datetime_str=spec.acquisition_start_datetime_str,
        condition_prefix_map=dict(spec.condition_prefix_map),
        condition_order=list(spec.condition_order),
        split_by_uncaging_protocol=True,
        condition_styles=["k", "r", "b"],
        mean_sem_indiv_lightness=0.65,
        spine_volume_delta_ff0_min=quant.spine_volume_delta_ff0_min,
        spine_volume_delta_ff0_max=quant.spine_volume_delta_ff0_max,
        binned_time_xlim_min=quant.mean_sem_xlim_pre_min,
        binned_time_xlim_max=quant.mean_sem_xlim_post_min,
        plot_uncaging_on_mean_intensity=False,
        pre_instability_max_min_ratio_threshold=quant.pre_instability_max_min_ratio_threshold,
        ch_1or2=2,
        signal="intensity",
        uncaging_power_decimals=spec.uncaging_power_decimals,
    )


def _quality_tables(session: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the uncaging audit and the photon quality table of one session."""
    audit = pd.read_csv(os.path.join(session, "uncaging_audit", "uncaging_audit.csv"))
    photon = pd.read_csv(os.path.join(session, "photon_quality_filter", "sets_quality.csv"))
    audit["set_label"] = audit["set_label"].astype(float)
    photon["set_label"] = photon["set_label"].astype(float)
    return audit, photon


def apply_quality_gates(table: pd.DataFrame) -> pd.DataFrame:
    """Drop sets whose uncaging never fired or whose frames lost their photons.

    Adds ``delivered``, ``photon_excluded`` and ``session`` columns and rewrites ``used`` /
    ``reason`` for the sets these gates remove. Sets missing from a quality table keep their
    previous decision and are reported as ``quality_unknown``.
    """
    table = table.copy()
    table["session"] = table["run"].map(lambda r: SESSIONS[r].session)
    table["set_label"] = table["set_label"].astype(float)
    table["delivered"] = pd.NA
    table["photon_excluded"] = pd.NA
    for run, block in table.groupby("run"):
        audit, photon = _quality_tables(SESSIONS[run].session)
        key = ["group", "set_label"]
        delivered = block[key].merge(audit[key + ["delivered"]], on=key, how="left")["delivered"]
        excluded = block[key].merge(photon[key + ["set_excluded"]], on=key, how="left")["set_excluded"]
        table.loc[block.index, "delivered"] = delivered.to_numpy()
        table.loc[block.index, "photon_excluded"] = excluded.to_numpy()
    not_fired = table["delivered"] == False  # noqa: E712 - pd.NA must not match
    bad_photons = table["photon_excluded"] == True  # noqa: E712
    unknown = table["delivered"].isna() | table["photon_excluded"].isna()
    table.loc[table["used"] & bad_photons, "reason"] = "photon_quality"
    table.loc[table["used"] & not_fired, "reason"] = "uncaging_not_delivered"
    table.loc[table["used"] & unknown, "reason"] = "quality_unknown"
    table["used"] = table["reason"] == "used"
    return table


def apply_human_review(table: pd.DataFrame) -> pd.DataFrame:
    """Apply the experimenter's per-set decisions from the set_timeseries sheet.

    A decision wins over the automatic gates, except for the reasons in
    ``PROTECTED_REASONS``: those rest on the FLIM header rather than on how the images
    look, so an "include" cannot overturn them. Every such case is printed.
    """
    if not DECISIONS_CSV or not os.path.exists(DECISIONS_CSV):
        table["human_decision"] = ""
        return table
    decisions = pd.read_csv(DECISIONS_CSV)
    before = table[["run", "batch", "group", "set_label", "reason"]].copy()
    reviewed = render_sheet.apply_decisions(table, decisions,
                                            redraw_done=DECISIONS_REDRAW_DONE)
    protected = before["reason"].isin(PROTECTED_REASONS).to_numpy()
    overruled = protected & (reviewed["human_decision"] == "keep").to_numpy()
    if overruled.any():
        print(f"human 'include' NOT applied to {int(overruled.sum())} set(s) "
              f"whose uncaging pulse was never delivered:")
        print(reviewed.loc[overruled, ["run", "group", "set_label"]].to_string(index=False))
        reviewed.loc[overruled, "used"] = False
        reviewed.loc[overruled, "reason"] = before.loc[overruled, "reason"].to_numpy()
    changed = (reviewed["human_decision"] != "")
    if changed.any():
        print("human decisions applied:")
        print(reviewed.loc[changed, "human_decision"].value_counts().to_string())
    return reviewed


def build_table(runs: Sequence[str], variant: str) -> pd.DataFrame:
    """Set table of the given runs with ``used`` / ``reason`` for one variant."""
    table = pd.concat([quant.collect_run_sets(run) for run in runs], ignore_index=True)
    table = conf.select_confident(table)
    if variant == "all":
        # Keep low-confidence sets; only AI exclusions (and missing reports) are dropped.
        table["used"] = ~table["ai_rejected"]
        table.loc[table["used"], "reason"] = "used"
        table.loc[table["ai_rejected"], "reason"] = "ai_excluded"
    return apply_human_review(apply_quality_gates(table))


def run_variant(spec: AnalysisSpec, variant: str) -> None:
    """Merge the used sets of one analysis/variant and run the group analysis."""
    table = build_table(spec.runs, variant)
    folder = os.path.join(OUT_ROOT, f"{spec.name}_{variant}")
    conf.MERGED_DIR = folder
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "set_selection.csv"), index=False)
    print(f"[{spec.name} {variant}] sets by reason:")
    print(table["reason"].value_counts().to_string())
    used = table[table["used"]].copy()
    used["condition"] = used["group"].str.split("_pos").str[0]
    print("used sets per run and condition:")
    print(used.groupby(["run", "condition"]).size().to_string())
    pkl_path, csv_path = conf.build_merged(table)
    print(f"  saved -> {run_ltp_group_analysis(_cfg(pkl_path, csv_path, spec))}")
    if (spec.name, variant) == SHEET_FOR:
        render_review_sheet(folder)


def render_review_sheet(folder: str) -> None:
    """Build the per-set review sheet next to the analysis it belongs to.

    The experimenter asked for this sheet with every Sonnet ROI run, so it is part of the
    driver rather than a separate step that can be forgotten. It is built once, for the
    analysis that contains every set; the other folders are subsets of it.
    """
    selection = os.path.join(folder, "set_selection.csv")
    out_dir = os.path.join(folder, "set_timeseries")
    index, n_ok, n_failed = render_sheet.run(
        selection, out_dir, quant.RUN_ROOT, dict(CONDITION_PREFIX_MAP),
        max_frames=SHEET_MAX_FRAMES, priority_min=SHEET_PRIORITY_MIN)
    print(f"review sheet: {n_ok} panels, {n_failed} failed -> {index}")


# %%
if __name__ == "__main__":
    only: str | None = None  # e.g. "1128_1130_combined"
    for analysis in ANALYSES:
        if only is not None and analysis.name != only:
            continue
        for variant_name in ("all", "confident"):
            run_variant(analysis, variant_name)
