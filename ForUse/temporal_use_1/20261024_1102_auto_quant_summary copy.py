# %%
"""Auto-quant summary for recent respan sessions (intensity only).

Same pattern as ``20261002_Ins2CKO.py``. Does not open the ROI review GUI.
Condition labels below are **candidates from filename headers** — edit and re-run.

Sessions covered (successful batch prep; 20261027/auto1 omitted: no uncaging sets):
  20261024/auto1, 20261029/auto1, 20261030/auto1, 20261030/auto2,
  20261031/auto2, 20261102/auto1
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Mapping, Sequence

FORUSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROLFLIMAGE_DIR = os.path.dirname(FORUSE_DIR)
sys.path.insert(0, CONTROLFLIMAGE_DIR)
sys.path.insert(0, FORUSE_DIR)

from ltp_group_analysis import LTPGroupAnalysisConfig, run_ltp_group_analysis  # noqa: E402

# %% shared plot / filter settings (intensity summary only)
spine_volume_delta_ff0_min = -2.0
spine_volume_delta_ff0_max = 4.0
mean_sem_xlim_pre_min = -20.0
mean_sem_xlim_post_min = 35.0
ch_1or2 = 2
split_by_uncaging_protocol = True
pre_instability_max_min_ratio_threshold = 1.5


@dataclass(frozen=True)
class SessionSpec:
    """One combined_df_respan session + candidate filename-prefix labels."""

    name: str
    df_save_path: str
    out_csv_path: str
    acquisition_start_datetime_str: str
    condition_prefix_map: Mapping[str, str]
    condition_order: Sequence[str]
    note: str = ""


# Longer prefixes must win (matcher sorts by length). Well IDs are provisional
# labels until a plate map is pasted in.

SESSIONS: list[SessionSpec] = [
    # --- 2026-10-24: pharmacology headers ---
    # SessionSpec(
    #     name="20261024_auto1",
    #     df_save_path=r"G:/ImagingData/Tetsuya/20261024/auto1/combined_df_respan.pkl",
    #     out_csv_path=(
    #         r"G:/ImagingData/Tetsuya/20261024/auto1/"
    #         r"combined_df_respan_intensity_lifetime_all_frames.csv"
    #     ),
    #     acquisition_start_datetime_str="2026-10-24T18:00:00.000",
    #     condition_prefix_map={
    #         "CM_": "Culture media",
    #         "Celex_": "Celecoxib",
    #         "AP5_": "AP5",
    #     },
    #     condition_order=["Culture media", "Celecoxib", "AP5"],
    #     note="Clear drug prefixes in filenames.",
    # ),
    # --- 2026-10-29: cnt vs Tln ---
    SessionSpec(
        name="20261029_auto1",
        df_save_path=r"G:/ImagingData/Tetsuya/20261029/auto1/combined_df_respan.pkl",
        out_csv_path=(
            r"G:/ImagingData/Tetsuya/20261029/auto1/"
            r"combined_df_respan_intensity_lifetime_all_frames.csv"
        ),
        acquisition_start_datetime_str="2026-10-29T22:50:00.000",
        condition_prefix_map={
            "cnt_": "Control",
            "Tln_": "Talin",  # candidate: Talin KD / Talin-related
        },
        condition_order=["Control", "Talin"],
        note="cnt_ vs Tln_ headers.",
    ),
    # # --- 2026-10-30 auto1: all positions are cnt_gRNA ---
    # SessionSpec(
    #     name="20261030_auto1",
    #     df_save_path=r"G:/ImagingData/Tetsuya/20261030/auto1/combined_df_respan.pkl",
    #     out_csv_path=(
    #         r"G:/ImagingData/Tetsuya/20261030/auto1/"
    #         r"combined_df_respan_intensity_lifetime_all_frames.csv"
    #     ),
    #     acquisition_start_datetime_str="2026-10-30T11:00:00.000",
    #     condition_prefix_map={
    #         # Filenames are 2_pos1 / 3_pos1 / 7_pos1; every position is cnt_gRNA.
    #         "": "cnt_gRNA",
    #     },
    #     condition_order=["cnt_gRNA"],
    #     note="All positions labeled cnt_gRNA.",
    # ),
    # # --- 2026-10-30 auto2: DMSO / U6cnt / well IDs ---
    # SessionSpec(
    #     name="20261030_auto2",
    #     df_save_path=r"G:/ImagingData/Tetsuya/20261030/auto2/combined_df_respan.pkl",
    #     out_csv_path=(
    #         r"G:/ImagingData/Tetsuya/20261030/auto2/"
    #         r"combined_df_respan_intensity_lifetime_all_frames.csv"
    #     ),
    #     acquisition_start_datetime_str="2026-10-30T18:40:00.000",
    #     condition_prefix_map={
    #         "DMSO_": "DMSO",
    #         "U6cnt_": "U6 control",
    #         # Well IDs as stand-ins (plate map TBD).
    #         "A3_": "well A3",
    #         "A8_": "well A8",
    #     },
    #     condition_order=["DMSO", "U6 control", "well A3", "well A8"],
    #     note="DMSO_/U6cnt_ clear; A3_/A8_ are well-code candidates.",
    # ),
    # # --- 2026-10-31 auto2: DMSO + wells ---
    # SessionSpec(
    #     name="20261031_auto2",
    #     df_save_path=r"G:/ImagingData/Tetsuya/20261031/auto2/combined_df_respan.pkl",
    #     out_csv_path=(
    #         r"G:/ImagingData/Tetsuya/20261031/auto2/"
    #         r"combined_df_respan_intensity_lifetime_all_frames.csv"
    #     ),
    #     acquisition_start_datetime_str="2026-10-31T23:00:00.000",
    #     condition_prefix_map={
    #         "DMSO_": "DMSO",
    #         "A10_": "well A10",
    #         "B3_": "well B3",
    #         "B5_": "well B5",
    #     },
    #     condition_order=["DMSO", "well A10", "well B3", "well B5"],
    #     note="Well codes provisional; replace with genotype/drug from plate map.",
    # ),
    # # --- 2026-11-02 auto1: DMSO + wells ---
    # SessionSpec(
    #     name="20261102_auto1",
    #     df_save_path=r"G:/ImagingData/Tetsuya/20261102/auto1/combined_df_respan.pkl",
    #     out_csv_path=(
    #         r"G:/ImagingData/Tetsuya/20261102/auto1/"
    #         r"combined_df_respan_intensity_lifetime_all_frames.csv"
    #     ),
    #     acquisition_start_datetime_str="2026-11-02T16:30:00.000",
    #     condition_prefix_map={
    #         "DMSO_": "DMSO",
    #         # Longer well tokens first (B10 before B1 if added later).
    #         "B10_": "well B10",
    #         "B5_": "well B5",
    #         "B6_": "well B6",
    #         "B7_": "well B7",
    #         "B8_": "well B8",
    #     },
    #     condition_order=[
    #         "DMSO",
    #         "well B5",
    #         "well B6",
    #         "well B7",
    #         "well B8",
    #         "well B10",
    #     ],
    #     note="Well codes provisional; same style as 20261031.",
    # ),
]


def _cfg_for(session: SessionSpec) -> LTPGroupAnalysisConfig:
    return LTPGroupAnalysisConfig(
        df_save_path=session.df_save_path,
        out_csv_path=session.out_csv_path,
        acquisition_start_datetime_str=session.acquisition_start_datetime_str,
        condition_prefix_map=dict(session.condition_prefix_map),
        condition_order=list(session.condition_order),
        split_by_uncaging_protocol=split_by_uncaging_protocol,
        condition_styles=["k", "b", "g", "r", "m", "c", "#E69F00", "#56B4E9"],
        mean_sem_indiv_lightness=0.65,
        spine_volume_delta_ff0_min=spine_volume_delta_ff0_min,
        spine_volume_delta_ff0_max=spine_volume_delta_ff0_max,
        binned_time_xlim_min=mean_sem_xlim_pre_min,
        binned_time_xlim_max=mean_sem_xlim_post_min,
        plot_uncaging_on_mean_intensity=False,
        pre_instability_max_min_ratio_threshold=pre_instability_max_min_ratio_threshold,
        ch_1or2=ch_1or2,
        signal="intensity",
    )


# %%
if __name__ == "__main__":
    # Set to a session name to run one, or None to run all.
    only: str | None = None  # e.g. "20261102_auto1"

    for session in SESSIONS:
        if only is not None and session.name != only:
            continue
        print("=" * 72)
        print(f"[{session.name}] {session.note}")
        print(f"  labels: {dict(session.condition_prefix_map)}")
        assert os.path.exists(session.df_save_path), session.df_save_path
        assert os.path.exists(session.out_csv_path), session.out_csv_path
        save_folder = run_ltp_group_analysis(_cfg_for(session))
        print(f"  saved -> {save_folder}")
