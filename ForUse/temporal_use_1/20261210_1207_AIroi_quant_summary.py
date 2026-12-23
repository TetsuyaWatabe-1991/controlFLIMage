# %%
"""Intensity summary of 20261207/auto1 (Talin1/2 gRNA vs control gRNA) with Sonnet-drawn ROIs.

The session was redrawn by Sonnet sub-agents in ``sonnet_20261207`` (see
``controlFLIMage/gui_roi_analysis/ai_roi_batch/RESUME.md``). For each variant

* ``all``       - every set Sonnet drew (AI-excluded sets dropped),
* ``confident`` - additionally drops sets whose self-reported confidence contains "low",

the batch sandboxes are merged into one folder (``combined_df_respan.pkl`` + the all-frames
CSV) and the standard LTP group analysis is run on it. Conditions come from the file-name
prefix: ``cnt_`` = control gRNA, ``Tln12_`` = Talin1/2 gRNA.

Outputs go to the data side (``OUT_ROOT``); the original session folder is only read.
"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FORUSE_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(FORUSE_DIR))
sys.path.insert(0, FORUSE_DIR)

from ltp_group_analysis import LTPGroupAnalysisConfig, run_ltp_group_analysis  # noqa: E402

_SUMMARY_PATH = os.path.join(HERE, "20261210_1031_1102_AIroi_quant_summary.py")
_spec = importlib.util.spec_from_file_location("ai_roi_quant_1031_1102", _SUMMARY_PATH)
quant = importlib.util.module_from_spec(_spec)
sys.modules["ai_roi_quant_1031_1102"] = quant
_spec.loader.exec_module(quant)

conf = quant.conf
RUN_ROOT = quant.RUN_ROOT
OUT_ROOT = os.path.join(RUN_ROOT, "ai_roi_quant_20261207")

SPEC = quant.RunSpec(
    name="20261207_auto1",
    run="sonnet_20261207",
    acquisition_start_datetime_str="2026-12-07T19:50:00.000",
    condition_prefix_map={"cnt_": "control gRNA", "Tln12_": "Talin1-2 gRNA"},
    condition_order=["control gRNA", "Talin1-2 gRNA"],
)


def _cfg(pkl_path: str, csv_path: str, spec) -> LTPGroupAnalysisConfig:
    return LTPGroupAnalysisConfig(
        df_save_path=pkl_path,
        out_csv_path=csv_path,
        acquisition_start_datetime_str=spec.acquisition_start_datetime_str,
        condition_prefix_map=dict(spec.condition_prefix_map),
        condition_order=list(spec.condition_order),
        split_by_uncaging_protocol=True,
        condition_styles=["k", "r"],
        mean_sem_indiv_lightness=0.65,
        spine_volume_delta_ff0_min=quant.spine_volume_delta_ff0_min,
        spine_volume_delta_ff0_max=quant.spine_volume_delta_ff0_max,
        binned_time_xlim_min=quant.mean_sem_xlim_pre_min,
        binned_time_xlim_max=quant.mean_sem_xlim_post_min,
        plot_uncaging_on_mean_intensity=False,
        pre_instability_max_min_ratio_threshold=quant.pre_instability_max_min_ratio_threshold,
        ch_1or2=2,
        signal="intensity",
    )


def run_variant(variant: str) -> None:
    """Merge the used sets of one variant and run the group analysis."""
    table = conf.select_confident(quant.collect_run_sets(SPEC.run))
    if variant == "all":
        table["used"] = ~table["ai_rejected"]
        table.loc[table["used"], "reason"] = "used"
        table.loc[table["ai_rejected"], "reason"] = "ai_excluded"
    folder = os.path.join(OUT_ROOT, f"{SPEC.name}_{variant}")
    conf.MERGED_DIR = folder
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "set_selection.csv"), index=False)
    print(f"[{SPEC.name} {variant}] sets by reason:")
    print(table["reason"].value_counts().to_string())
    print(table.groupby([table["group"].str.split("_pos").str[0], "used"]).size().to_string())
    pkl_path, csv_path = conf.build_merged(table)
    print(f"  saved -> {run_ltp_group_analysis(_cfg(pkl_path, csv_path, SPEC))}")


# %%
if __name__ == "__main__":
    for variant_name in ("all", "confident"):
        run_variant(variant_name)
