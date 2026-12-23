"""Headless RESPAN ROI quantification for an uncaging-steps session (one set per spine).

Sessions taken with tpem_low_high_spine_multi_respan_online_capped_unc_steps.py uncage the same
spine several times (e.g. 1, 2, 4, 8, 16, 32 pulses, 60 min apart). The standard pipeline would
cut such a series into one set per uncaging file, each with its own ROI. Here the whole series of
one spine is ONE set, so one Spine circle with one radius is used from the first pre frame to the
last post frame and the plateaus of all steps can be compared:

* pre  = the ``N_PRE`` z-stacks before the first uncaging,
* unc  = the first uncaging file (step 1),
* post = every later z-stack (all steps),
* the uncaging files of steps 2.. are left out of the set (label -1); their times are in
  ``<highmag folder>/uncaging_steps.csv`` and their GCaMP response in ``gcamp_steps.csv``.

Everything else (alignment to Pre 1, RESPAN-tracked Spine prefill, p20 background, intensity
only) is the same as 20261210_run_respan_quant_20261207.py. Only the fields that have an
uncaging_steps.csv and all steps done are used.

Example:
    python 20261215_unc_steps_respan_quant.py G:/ImagingData/Tetsuya/20261214/auto1 --prefix cnt_pos001_ cnt_pos002_
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path(r"C:\Users\yasudalab\Documents\Tetsuya_GIT")
sys.path.insert(0, str(REPO / "controlFLIMage"))
sys.path.insert(0, str(REPO / "controlFLIMage" / "gui_roi_analysis"))
sys.path.insert(0, str(REPO / "controlFLIMage" / "ForUse"))

#: Z-stacks right before the first uncaging that are the baseline (003-008 in this protocol).
N_PRE = 6
UNC_FRAME_NUM = [33, 34, 35, 36, 55, 80, 144, 264, 280]


def whole_series_labels(group_df: pd.DataFrame, n_pre: int = N_PRE) -> pd.DataFrame:
    """Relabel one field: one set (label 0) from ``n_pre`` frames before the first uncaging to the end.

    Args:
        group_df: rows of one field from get_uncaging_pos_multiple (one per FLIM file).
        n_pre: z-stacks before the first uncaging used as pre.

    Returns:
        Copy with nth_set_label / phase / relative_time_* set. A field without uncaging gets -1.
    """
    df = group_df.copy()
    df["nth_set_label"] = -1.0  # float as in the standard pipeline: files are named "<group>_0.0_..."
    df["phase"] = "None"
    df["relative_time_sec"] = None
    df["relative_time_min"] = float("nan")
    unc = df[df["uncaging_frame"].astype(bool)].sort_values("nth")
    if not len(unc):
        return df
    first = unc.iloc[0]
    stack = ~(df["uncaging_frame"].astype(bool) | df["titration_frame"].astype(bool)
              | df["unknown_frame"].astype(bool))
    pre = stack & (df["nth"] < first["nth"]) & (df["nth"] >= first["nth"] - n_pre)
    post = stack & (df["nth"] > first["nth"])
    for mask, phase in ((pre, "pre"), (post, "post"), (df["nth"] == first["nth"], "unc")):
        df.loc[mask, "phase"] = phase
        df.loc[mask, "nth_set_label"] = 0.0
    used = df["nth_set_label"] == 0
    rel = (df.loc[used, "dt"] - first["dt"]).dt.total_seconds()
    df.loc[used, "relative_time_sec"] = rel
    df.loc[used, "relative_time_min"] = (rel / 60).round(1)
    return df


def fields_with_all_steps(session: Path, prefixes: list[str]) -> list[str]:
    """Field names whose uncaging_steps.csv holds every step (n_steps) as applied."""
    out = []
    for csv_path in sorted(session.glob("*_highmag_*/uncaging_steps.csv")):
        name = csv_path.parent.name
        if prefixes and not name.startswith(tuple(prefixes)):
            continue
        steps = pd.read_csv(csv_path)
        steps = steps[steps["uncaging_applied"].astype(bool)]
        if len(steps) and steps["step"].nunique() == int(steps["n_steps"].max()):
            out.append(name)
    return out


def run(session: Path, prefixes: list[str], *, reuse_masks: bool = False,
        predefined_df: str | None = None) -> tuple[str, str]:
    """Build the whole-series sets and run the RESPAN ROI workflow on them.

    Args:
        session: session folder holding the .flim files.
        prefixes: only fields whose name starts with one of these are used; empty means all.
        reuse_masks: keep ROI masks that are already on disk. Off by default, because a session
            that was first prepared one set per step leaves a DendriticShaft mask as long as one
            step (e.g. 89 frames). Reusing it against a whole-series set (e.g. 167 frames) makes
            quantification fail with an IndexError once the post frames pass the end of the mask.
        predefined_df: combined_df_respan.pkl to reuse instead of rebuilding from the FLIM files.
            Also skips the GUI prompt that otherwise appears when the session already holds one,
            which would block a headless run.
    """
    import gui_integration
    from gui_roi_respan_seg_masks import run_tiff_uncaging_roi_respan

    fields = fields_with_all_steps(session, prefixes)
    if not fields:
        raise SystemExit(f"no field with all uncaging steps in {session}")
    print(f"{len(fields)} fields with all steps:", *fields, sep="\n  ")
    original = gui_integration.get_uncaging_pos_multiple

    def whole_series(one_of_file_list, **kwargs):
        wanted = [p for p in one_of_file_list if os.path.basename(p)[:-len("_002.flim")] in fields]
        df = original(wanted, **kwargs)
        parts = [whole_series_labels(g) for _, g in df.groupby("group", sort=False)]
        return pd.concat(parts, ignore_index=True)

    gui_integration.get_uncaging_pos_multiple = whole_series
    try:
        return run_tiff_uncaging_roi_respan(
            ch_1or2=2,
            z_plus_minus=1,
            pre_length=N_PRE,
            global_align_method="highpass",
            local_align_mode="A",
            local_crop_half_size=60,
            uncaging_frame_num=UNC_FRAME_NUM,
            uncaging_roi_keyframe_count=3,
            overwrite_seg_roi_masks=not reuse_masks,
            skip_lifetime_analysis=True,
            uncaging_lifetime_bin_frames=8,
            photon_threshold=15,
            total_photon_threshold=300,
            fast_mode=True,
            spine_roi_source="respan_tracked",
            time_window_min=None,
            align_reference="pre1",
            reject_sets_without_uncaging=True,
            skip_roi_gui=True,
            flim_path=str(session / f"{fields[0]}_002.flim"),
            predefined_df_path=predefined_df,
        )
    finally:
        gui_integration.get_uncaging_pos_multiple = original


def self_test() -> None:
    """Labels of a small synthetic field (no data needed)."""
    t0 = pd.Timestamp("2026-01-01")
    n = 14
    unc = [7, 10]
    df = pd.DataFrame(dict(nth=range(n), group="g", uncaging_frame=[i in unc for i in range(n)],
                           titration_frame=False, unknown_frame=False,
                           dt=[t0 + pd.Timedelta(minutes=i) for i in range(n)]))
    out = whole_series_labels(df, n_pre=6)
    assert out["phase"].tolist() == ["None"] + ["pre"] * 6 + ["unc", "post", "post", "None", "post", "post", "post"]
    assert out.loc[out["phase"] == "None", "nth_set_label"].eq(-1).all()
    assert str(out.loc[8, "nth_set_label"]) == "0.0"
    assert out.loc[8, "relative_time_min"] == 1.0 and out.loc[1, "relative_time_min"] == -6.0
    assert whole_series_labels(df.assign(uncaging_frame=False))["nth_set_label"].eq(-1).all()
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?")
    ap.add_argument("--prefix", nargs="*", default=[])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--reuse-masks", action="store_true",
                    help="keep ROI masks already on disk (see run()); unsafe after a per-step prep")
    ap.add_argument("--predefined-df", default=None,
                    help="combined_df_respan.pkl to reuse instead of rebuilding from the FLIM files")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        print(*run(Path(args.session), args.prefix, reuse_masks=args.reuse_masks,
                   predefined_df=args.predefined_df), sep="\n")
