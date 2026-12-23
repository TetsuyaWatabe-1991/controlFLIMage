# %%
"""NMDAR-antagonist session (20261117 auto1) analysed with AI-drawn ROIs, confident sets only.

Every set of the session was redrawn by Sonnet sub-agents in three runs
(``sonnet40``, ``sonnet100``, ``sonnet_rest``; see
``controlFLIMage/gui_roi_analysis/ai_roi_batch/RESUME.md``). This script

1. collects the sets of the three runs (``sonnet100`` wins over ``sonnet40``
   when both drew the same set),
2. drops sets the AI excluded and sets whose self-reported confidence contains
   "low" (``low``, ``low-medium``, ``medium-low``),
3. merges the remaining sets of the batch sandboxes into one session folder
   (``combined_df_respan.pkl`` + the all-frames CSV),
4. runs the same intensity pipeline as ``20261119_DrugNMDARi.py`` and the
   within-solvent statistics of ``20261119_DrugNMDARi_group_stats.py`` on it.

The original session folder is only read. All outputs go to the data side
(``MERGED_DIR``).
"""
from __future__ import annotations

import glob
import importlib.util
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FORUSE_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(FORUSE_DIR))
sys.path.insert(0, FORUSE_DIR)

RUN_ROOT = r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy"
MERGED_DIR = os.path.join(RUN_ROOT, "ai_roi_confident_all")
# Later entries lose to earlier ones when the same set was drawn twice.
RUN_PRIORITY = ["sonnet_rest", "sonnet100", "sonnet40"]
# A confidence word containing one of these is treated as "low".
LOW_TOKENS = ("low",)

CONF_PATTERN = re.compile(
    r"confidence[^A-Za-z]{0,6}\**\s*(high|medium|low)(?:\s*(?:-|to|/)\s*(high|medium|low))?",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"(high|medium|low)(?:\s*-\s*(high|medium|low))?", re.IGNORECASE)


def parse_block_confidence(block: str) -> str | None:
    """Return the first confidence rating in one set's report text, lower case.

    Handles prose ("Confidence: medium-high") and a markdown table whose last
    cell is the confidence.
    """
    match = CONF_PATTERN.search(block)
    if match:
        return "-".join(part for part in match.groups() if part).lower()
    for line in block.splitlines():
        # The block starts at the group name, i.e. in the middle of a table row.
        if line.count("|") >= 3:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            word = WORD_PATTERN.match(cells[-1]) if cells else None
            if word:
                return "-".join(part for part in word.groups() if part).lower()
    return None


def collect_sets() -> pd.DataFrame:
    """One row per drawn set across all runs, with AI exclusion and confidence."""
    rows: list[dict] = []
    for run in RUN_PRIORITY:
        for batch_dir in sorted(glob.glob(f"{RUN_ROOT}/{run}/batch_*")):
            batch = os.path.basename(batch_dir)
            pkl = pd.read_pickle(f"{batch_dir}/combined_df_respan.pkl")
            sets = pkl.loc[pkl["nth_set_label"] >= 0, ["group", "nth_set_label"]].drop_duplicates()
            rejected = pkl.groupby(["group", "nth_set_label"])["reject"].max()
            with open(f"{RUN_ROOT}/{run}/agent_reports/{batch}.md", encoding="utf-8") as handle:
                report = handle.read()
            starts = sorted((report.index(name), name) for name in sets["group"].unique())
            blocks = {}
            for i, (pos, name) in enumerate(starts):
                end = starts[i + 1][0] if i + 1 < len(starts) else len(report)
                blocks[name] = report[pos:end]
            for group, label in sets.itertuples(index=False):
                rows.append({
                    "run": run,
                    "batch": batch,
                    "group": group,
                    "set_label": int(label),
                    "ai_rejected": bool(rejected[(group, label)] >= 1),
                    "confidence": parse_block_confidence(blocks[group]),
                })
    table = pd.DataFrame(rows)
    # One row per set; the run listed first in RUN_PRIORITY wins.
    table["priority"] = table["run"].map({run: i for i, run in enumerate(RUN_PRIORITY)})
    table = table.sort_values("priority").drop_duplicates(["group", "set_label"], keep="first")
    # sonnet100 is newer than sonnet40, so it must win over sonnet40 as well.
    return table.drop(columns="priority").reset_index(drop=True)


def select_confident(table: pd.DataFrame) -> pd.DataFrame:
    """Add ``used`` (drawn, not excluded, confidence not low) and ``reason`` columns."""
    table = table.copy()
    low = table["confidence"].fillna("").map(lambda text: any(tok in text for tok in LOW_TOKENS))
    missing = table["confidence"].isna() & ~table["ai_rejected"]
    table["reason"] = "used"
    table.loc[low, "reason"] = "low_confidence"
    table.loc[missing, "reason"] = "confidence_missing"
    table.loc[table["ai_rejected"], "reason"] = "ai_excluded"
    table["used"] = table["reason"] == "used"
    return table


def build_merged(table: pd.DataFrame) -> tuple[str, str]:
    """Write the merged pkl and all-frames CSV for the used sets; return their paths."""
    os.makedirs(MERGED_DIR, exist_ok=True)
    pkl_parts: list[pd.DataFrame] = []
    csv_parts: list[pd.DataFrame] = []
    for (run, batch), block in table[table["used"]].groupby(["run", "batch"]):
        folder = f"{RUN_ROOT}/{run}/{batch}"
        pkl = pd.read_pickle(f"{folder}/combined_df_respan.pkl")
        csv = pd.read_csv(f"{folder}/combined_df_respan_intensity_lifetime_all_frames.csv")
        for group, label in block[["group", "set_label"]].itertuples(index=False):
            # nth_set_label -1 rows are the pre-set frames of the same file.
            keep = (pkl["group"] == group) & pkl["nth_set_label"].isin([label, -1])
            pkl_parts.append(pkl[keep])
            csv_parts.append(csv[(csv["group"] == group) & (csv["set_label"] == label)])
    merged_pkl = pd.concat(pkl_parts, ignore_index=True)
    merged_pkl = merged_pkl.drop_duplicates(["file_path", "nth_set_label"]).reset_index(drop=True)
    merged_csv = pd.concat(csv_parts, ignore_index=True)
    pkl_path = os.path.join(MERGED_DIR, "combined_df_respan.pkl")
    csv_path = os.path.join(MERGED_DIR, "combined_df_respan_intensity_lifetime_all_frames.csv")
    merged_pkl.to_pickle(pkl_path)
    merged_csv.to_csv(csv_path, index=False)
    print(f"merged pkl rows {len(merged_pkl)}, csv rows {len(merged_csv)}")
    return pkl_path, csv_path


def load_module(filename: str, name: str):
    """Import a sibling script whose file name starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    table = select_confident(collect_sets())
    os.makedirs(MERGED_DIR, exist_ok=True)
    table.to_csv(os.path.join(MERGED_DIR, "set_selection.csv"), index=False)
    print(table["reason"].value_counts().to_string())
    print(table.loc[table["used"], "confidence"].value_counts().to_string())
    pkl_path, csv_path = build_merged(table)

    drug = load_module("20261119_DrugNMDARi.py", "drug_nmdari")
    base = drug.SESSIONS[0]
    session = drug.SessionSpec(
        name="20261117_auto1_AIroi_confident",
        df_save_path=pkl_path,
        out_csv_path=csv_path,
        acquisition_start_datetime_str=base.acquisition_start_datetime_str,
        condition_prefix_map=base.condition_prefix_map,
        condition_order=base.condition_order,
        note="AI-drawn ROIs, confident sets only.",
    )
    drug.SESSIONS = [session]
    print(f"saved -> {drug.run_ltp_group_analysis(drug._cfg_for(session))}")

    stats_module = load_module("20261119_DrugNMDARi_group_stats.py", "drug_nmdari_group_stats")
    stats_module.load_session_module = lambda: drug
    stats_module.main()


if __name__ == "__main__":
    main()
