"""Self-tests for the mean+/-SEM time binning of ltp_group_analysis.

Run: python test_time_bin_width.py   (no hardware, no session data)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ltp_group_analysis import (  # noqa: E402
    LTPGroupAnalysisConfig, assign_binned_min_everymin)


def frames(interval_sec: float, n_sets: int = 6, n_frames: int = 20,
           jitter_sec: float = 0.0) -> pd.DataFrame:
    """``n_sets`` sets imaged every ``interval_sec``, each starting at its own offset."""
    rows = []
    rng = np.random.default_rng(0)
    for s in range(n_sets):
        start = 37.0 * s  # the sets are not synchronised, as in a real run
        for k in range(n_frames):
            t = start + k * interval_sec + rng.normal(0.0, jitter_sec)
            rows.append(dict(group_set_id=f"set{s}", phase="pre" if k < 3 else "post",
                             aligned_time_sec=t))
    return pd.DataFrame(rows)


def width_of(df: pd.DataFrame) -> float:
    """Bin width actually used, read back from the binned column."""
    edges = np.unique(df["binned_sec"].dropna().to_numpy())
    return float(np.min(np.diff(edges))) if len(edges) > 1 else float("nan")


def test_an_interval_just_under_two_minutes_gives_two_minute_bins() -> None:
    """The 20261119 case: 118.8 s used to floor to 60 s, half the imaging interval."""
    out = assign_binned_min_everymin(frames(118.8))
    assert width_of(out) == 120.0, width_of(out)


def test_a_one_minute_interval_still_gives_one_minute_bins() -> None:
    """Rounding must not widen the bins of the runs that were already correct."""
    assert width_of(assign_binned_min_everymin(frames(60.0))) == 60.0
    assert width_of(assign_binned_min_everymin(frames(121.5))) == 120.0


def test_every_set_reaches_every_bin_once_the_width_matches_the_interval() -> None:
    """The point of the fix: a bin holds all sets instead of about half of them."""
    df = frames(118.8, n_sets=6, n_frames=20)
    good = assign_binned_min_everymin(df)
    per_bin = good.groupby("binned_sec")["group_set_id"].nunique()
    inner = per_bin.iloc[2:-2]  # the first and last bins are partly outside the run
    assert inner.min() == 6, per_bin.to_dict()
    narrow = assign_binned_min_everymin(df, bin_sec_override=60.0)
    halved = narrow.groupby("binned_sec")["group_set_id"].nunique()
    assert halved.iloc[2:-2].min() < 6, "a 60 s bin should split the sets"


def test_the_caller_can_set_the_width_itself() -> None:
    """``bin_sec_override`` wins over the estimate, and 0 or None falls back to it."""
    df = frames(60.0)
    assert width_of(assign_binned_min_everymin(df, bin_sec_override=180.0)) == 180.0
    assert width_of(assign_binned_min_everymin(df, bin_sec_override=None)) == 60.0
    assert width_of(assign_binned_min_everymin(df, bin_sec_override=0.0)) == 60.0


def test_the_config_carries_the_override_and_defaults_to_automatic() -> None:
    """Existing drivers that do not set it must keep the estimated width."""
    common = dict(df_save_path="x.pkl", out_csv_path="x.csv",
                  acquisition_start_datetime_str="2026-11-19T18:24:00.000",
                  condition_prefix_map={"a_": "A"}, condition_order=["A"])
    assert LTPGroupAnalysisConfig(**common).time_bin_sec is None
    assert LTPGroupAnalysisConfig(**common, time_bin_sec=120.0).time_bin_sec == 120.0


def test_jittered_intervals_still_give_the_nominal_width() -> None:
    """A few seconds of jitter per frame must not change the bin width."""
    assert width_of(assign_binned_min_everymin(frames(118.8, jitter_sec=3.0))) == 120.0


def main() -> None:
    tests = [
        test_an_interval_just_under_two_minutes_gives_two_minute_bins,
        test_a_one_minute_interval_still_gives_one_minute_bins,
        test_every_set_reaches_every_bin_once_the_width_matches_the_interval,
        test_the_caller_can_set_the_width_itself,
        test_the_config_carries_the_override_and_defaults_to_automatic,
        test_jittered_intervals_still_give_the_nominal_width,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"FAIL {test.__name__}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
