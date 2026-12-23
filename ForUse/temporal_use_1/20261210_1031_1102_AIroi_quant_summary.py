# %%
"""Intensity summary of 20261031/auto2 and 20261102/auto1 with Sonnet-drawn ROIs.

Both sessions were redrawn by Sonnet sub-agents (``sonnet_20261031``,
``sonnet_20261102``; see ``controlFLIMage/gui_roi_analysis/ai_roi_batch/RESUME.md``).
For each session and each variant

* ``all``       - every set Sonnet drew (AI-excluded sets dropped),
* ``confident`` - additionally drops sets whose self-reported confidence contains "low",

this script merges the batch sandboxes into one folder (``combined_df_respan.pkl`` +
the all-frames CSV) and runs the same pipeline as
``20261024_1102_auto_quant_summary copy.py``. Condition labels are the provisional
well codes of that script.

The merged files and plots are written to the data side (``OUT_ROOT``); the original
session folders are only read.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Mapping, Sequence

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FORUSE_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(FORUSE_DIR))
sys.path.insert(0, FORUSE_DIR)

from ltp_group_analysis import LTPGroupAnalysisConfig, run_ltp_group_analysis  # noqa: E402

# Reuse the set collection / confidence parsing of the NMDAR-antagonist script.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ai_roi_confident", os.path.join(HERE, "20261210_DrugNMDARi_AIroi_confident.py")
)
conf = importlib.util.module_from_spec(_spec)
sys.modules["ai_roi_confident"] = conf
_spec.loader.exec_module(conf)

RUN_ROOT = conf.RUN_ROOT
OUT_ROOT = os.path.join(RUN_ROOT, "ai_roi_quant_1031_1102")

spine_volume_delta_ff0_min = -2.0
spine_volume_delta_ff0_max = 4.0
mean_sem_xlim_pre_min = -20.0
mean_sem_xlim_post_min = 35.0
pre_instability_max_min_ratio_threshold = 1.5


@dataclass(frozen=True)
class RunSpec:
    """One Sonnet run folder plus the labels of its session."""

    name: str
    run: str
    acquisition_start_datetime_str: str
    condition_prefix_map: Mapping[str, str]
    condition_order: Sequence[str]
    exclude_prefixes: Sequence[str] = ()  # group-name prefixes left out of the analysis


RUNS: list[RunSpec] = [
    RunSpec(
        name="20261031_auto2",
        run="sonnet_20261031",
        acquisition_start_datetime_str="2026-10-31T23:00:00.000",
        condition_prefix_map={"DMSO_": "DMSO", "A10_": "well A10", "B3_": "well B3", "B5_": "well B5"},
        condition_order=["DMSO", "well A10", "well B3", "well B5"],
    ),
    RunSpec(
        name="20261102_auto1",
        run="sonnet_20261102",
        acquisition_start_datetime_str="2026-11-02T16:30:00.000",
        condition_prefix_map={
            "DMSO_": "DMSO", "B10_": "well B10", "B5_": "well B5", "B6_": "well B6",
            "B7_": "well B7", "B8_": "well B8",
        },
        condition_order=["DMSO", "well B5", "well B6", "well B7", "well B8", "well B10"],
    ),
]


def _cfg(pkl_path: str, csv_path: str, spec: RunSpec) -> LTPGroupAnalysisConfig:
    return LTPGroupAnalysisConfig(
        df_save_path=pkl_path,
        out_csv_path=csv_path,
        acquisition_start_datetime_str=spec.acquisition_start_datetime_str,
        condition_prefix_map=dict(spec.condition_prefix_map),
        condition_order=list(spec.condition_order),
        split_by_uncaging_protocol=True,
        condition_styles=["k", "b", "g", "r", "m", "c", "#E69F00", "#56B4E9"],
        mean_sem_indiv_lightness=0.65,
        spine_volume_delta_ff0_min=spine_volume_delta_ff0_min,
        spine_volume_delta_ff0_max=spine_volume_delta_ff0_max,
        binned_time_xlim_min=mean_sem_xlim_pre_min,
        binned_time_xlim_max=mean_sem_xlim_post_min,
        plot_uncaging_on_mean_intensity=False,
        pre_instability_max_min_ratio_threshold=pre_instability_max_min_ratio_threshold,
        ch_1or2=2,
        signal="intensity",
    )


def collect_run_sets(run: str) -> pd.DataFrame:
    """One row per set of a run: AI exclusion from the API log, confidence from the agent report.

    The exclusion is read from the last ``set_reject`` action of each batch's
    ``set_review_api_log.csv``. Sandboxes prefilled from session masks (20260925) also carry a
    ``reject`` column in their pickle; a set flagged there that the agent left rejected has no
    log entry, so that column is honoured too.
    """
    import glob
    import json

    rows: list[dict] = []
    for batch_dir in sorted(glob.glob(f"{RUN_ROOT}/{run}/batch_*")):
        batch = os.path.basename(batch_dir)
        sets = pd.read_csv(f"{batch_dir}/batch_sets.csv")
        log = pd.read_csv(f"{batch_dir}/set_review_api_log.csv")
        log = log[log["action"] == "set_reject"]
        pkl = pd.read_pickle(f"{batch_dir}/combined_df_respan.pkl")
        pkl_reject = (
            pkl.groupby(["group", "nth_set_label"])["reject"].max() if "reject" in pkl.columns else None
        )
        with open(f"{RUN_ROOT}/{run}/agent_reports/{batch}.md", encoding="utf-8") as handle:
            report = handle.read()
        starts = sorted((report.index(name), name) for name in sets["group"].unique() if name in report)
        blocks = {}
        for i, (pos, name) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(report)
            blocks[name] = report[pos:end]
        for group, label in sets[["group", "set_label"]].itertuples(index=False):
            sel = log[(log["group"] == group) & (log["set_label"].astype(float) == float(label))]
            if len(sel):  # the agent's last explicit decision wins
                rejected = bool(json.loads(sel["params"].iloc[-1]).get("rejected"))
            elif pkl_reject is not None:
                rejected = bool(pkl_reject.get((group, float(label)), 0) >= 1)
            else:
                rejected = False
            rows.append({
                "run": run, "batch": batch, "group": group, "set_label": int(label),
                "ai_rejected": rejected, "confidence": conf.parse_block_confidence(blocks.get(group, "")),
            })
    return pd.DataFrame(rows)


def run_variant(spec: RunSpec, variant: str) -> None:
    """Merge the used sets of one run/variant and run the group analysis."""
    table = conf.select_confident(collect_run_sets(spec.run))
    if variant == "all":
        # Keep low-confidence sets; only AI exclusions (and missing reports) are dropped.
        table["used"] = ~table["ai_rejected"]
        table.loc[table["used"], "reason"] = "used"
        table.loc[table["ai_rejected"], "reason"] = "ai_excluded"
    if spec.exclude_prefixes:
        dropped = table["group"].str.startswith(tuple(spec.exclude_prefixes))
        table.loc[dropped, "used"] = False
        table.loc[dropped, "reason"] = "condition_excluded"
    folder = os.path.join(OUT_ROOT, f"{spec.name}_{variant}")
    conf.MERGED_DIR = folder
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "set_selection.csv"), index=False)
    print(f"[{spec.name} {variant}] sets by reason:")
    print(table["reason"].value_counts().to_string())
    pkl_path, csv_path = conf.build_merged(table)
    print(f"  saved -> {run_ltp_group_analysis(_cfg(pkl_path, csv_path, spec))}")


# %%
if __name__ == "__main__":
    only_run: str | None = None  # e.g. "20261102_auto1"
    for run_spec in RUNS:
        if only_run is not None and run_spec.name != only_run:
            continue
        for variant_name in ("all", "confident"):
            run_variant(run_spec, variant_name)
