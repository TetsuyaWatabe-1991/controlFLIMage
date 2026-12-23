# -*- coding: utf-8 -*-
"""Photon-count quality filter for uncaging time courses.

Some acquisitions contain post frames that are blank, pure noise, or taken with the
sample out of the z-stack. In those frames the dendritic shaft - a structure that does
not change with uncaging - collapses to a tiny fraction of its baseline intensity,
while a genuinely shrinking spine does not drag the shaft down with it. The shaft is
therefore used as the quality reference, not the spine.

A frame is unusable when

    DendriticShaft_Ch<n>_intensity / median(pre-frame DendriticShaft_Ch<n>_intensity)

falls below ``ratio_threshold``, or when the value is missing. A set is dropped when any
pre frame is unusable (no trustworthy baseline) or when too few post frames survive.

Measured on G:\\ImagingData\\Tetsuya\\20261128\\auto1 the ratio is strongly bimodal:
106 of 1059 pre+post frames sit at or below 0.05 and 825 sit above 0.8, with a sparse
valley in between, so the default threshold of 0.3 sits inside that valley.

Usage::

    python photon_quality_filter.py --csv <session>\\combined_df_respan_intensity_lifetime_all_frames.csv
    python photon_quality_filter.py --self-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_RATIO_THRESHOLD = 0.3
DEFAULT_MIN_GOOD_POST = 3
SET_KEYS = ["group", "set_label"]


def shaft_column(df: pd.DataFrame, channel: int) -> str:
    """Return the dendritic shaft intensity column name for a channel.

    Parameters
    ----------
    df : pandas.DataFrame
        Per-frame quantification table.
    channel : int
        Acquisition channel, 1 or 2.

    Returns
    -------
    str
        Column name.

    Raises
    ------
    KeyError
        If the column is absent from ``df``.
    """
    col = f"DendriticShaft_Ch{channel}_intensity"
    if col not in df.columns:
        raise KeyError(f"{col} not in the quantification table")
    return col


def add_frame_quality(
    df: pd.DataFrame,
    channel: int = 2,
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
) -> pd.DataFrame:
    """Flag unusable pre/post frames by shaft intensity relative to the pre baseline.

    Uncaging ("unc") frames are acquired with different settings and are never flagged;
    they carry ``shaft_ratio`` NaN and ``frame_bad`` False.

    Parameters
    ----------
    df : pandas.DataFrame
        Per-frame table with ``group``, ``set_label``, ``phase`` and the shaft column.
    channel : int, optional
        Acquisition channel used for quantification, by default 2.
    ratio_threshold : float, optional
        Frames below this fraction of the per-set pre baseline are unusable.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with ``shaft_pre_median``, ``shaft_ratio`` and ``frame_bad``.
    """
    col = shaft_column(df, channel)
    out = df.copy()
    pre = out[out["phase"] == "pre"]
    baseline = pre.groupby(SET_KEYS)[col].median().rename("shaft_pre_median")
    out = out.join(baseline, on=SET_KEYS)
    out["shaft_ratio"] = out[col] / out["shaft_pre_median"]
    scored = out["phase"].isin(["pre", "post"])
    out.loc[~scored, "shaft_ratio"] = pd.NA
    out["frame_bad"] = scored & (out["shaft_ratio"].isna() | (out["shaft_ratio"] < ratio_threshold))
    return out


def summarize_sets(
    df: pd.DataFrame,
    min_good_post: int = DEFAULT_MIN_GOOD_POST,
) -> pd.DataFrame:
    """Count usable frames per set and decide which sets to drop.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of :func:`add_frame_quality`.
    min_good_post : int, optional
        Minimum number of usable post frames a set must keep.

    Returns
    -------
    pandas.DataFrame
        One row per set with frame counts, ``set_excluded`` and ``exclusion_reason``.
    """
    is_pre = df["phase"] == "pre"
    is_post = df["phase"] == "post"
    bad = df["frame_bad"]
    rows = (
        df.assign(
            _n_pre=is_pre.astype(int),
            _n_pre_bad=(is_pre & bad).astype(int),
            _n_post=is_post.astype(int),
            _n_post_bad=(is_post & bad).astype(int),
        )
        .groupby(SET_KEYS, as_index=False)[["_n_pre", "_n_pre_bad", "_n_post", "_n_post_bad"]]
        .sum()
        .rename(
            columns={
                "_n_pre": "n_pre",
                "_n_pre_bad": "n_pre_bad",
                "_n_post": "n_post",
                "_n_post_bad": "n_post_bad",
            }
        )
    )
    rows["n_post_good"] = rows["n_post"] - rows["n_post_bad"]
    bad_pre = rows["n_pre_bad"] > 0
    few_post = rows["n_post_good"] < min_good_post
    rows["set_excluded"] = bad_pre | few_post
    rows["exclusion_reason"] = ""
    rows.loc[bad_pre, "exclusion_reason"] = "bad_pre_frame"
    rows.loc[~bad_pre & few_post, "exclusion_reason"] = "few_good_post_frames"
    return rows


def apply_filter(
    df: pd.DataFrame,
    channel: int = 2,
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
    min_good_post: int = DEFAULT_MIN_GOOD_POST,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score frames and sets in one call.

    Returns
    -------
    tuple of pandas.DataFrame
        ``(frames, sets)``: the per-frame table with quality columns and a
        ``set_excluded`` column joined in, and the per-set summary.
    """
    frames = add_frame_quality(df, channel=channel, ratio_threshold=ratio_threshold)
    sets = summarize_sets(frames, min_good_post=min_good_post)
    frames = frames.merge(sets[SET_KEYS + ["set_excluded"]], on=SET_KEYS, how="left")
    return frames, sets


def _self_test() -> int:
    """Run headless checks on synthetic tables. Returns a process exit code."""
    failures: list[str] = []
    n_checks = 0

    def check(name: str, cond: bool) -> None:
        nonlocal n_checks
        n_checks += 1
        if not cond:
            failures.append(name)

    def make(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"group": g, "set_label": 0.0, "phase": p, "frame": i,
                 "DendriticShaft_Ch2_intensity": v, "Spine_Ch2_intensity": s}
                for i, (g, p, v, s) in enumerate(rows)
            ]
        )

    # A clean set: 3 pre + 5 post, shaft stable.
    clean = make([("a", "pre", 20.0, 8.0)] * 3 + [("a", "post", 21.0, 12.0)] * 5)
    frames, sets = apply_filter(clean)
    check("clean set keeps every frame", not frames["frame_bad"].any())
    check("clean set is kept", not bool(sets["set_excluded"].iloc[0]))
    check("clean set counts 5 good post", int(sets["n_post_good"].iloc[0]) == 5)

    # Blank post frames collapse the shaft; only 1 usable post frame remains.
    blanked = make(
        [("b", "pre", 20.0, 8.0)] * 3
        + [("b", "post", 21.0, 12.0)]
        + [("b", "post", 0.19, 0.14), ("b", "post", 0.11, 0.0), ("b", "post", 0.08, 0.07)]
    )
    frames, sets = apply_filter(blanked)
    check("blank post frames are flagged", int(frames["frame_bad"].sum()) == 3)
    check("blank-post set is dropped", bool(sets["set_excluded"].iloc[0]))
    check("blank-post reason", sets["exclusion_reason"].iloc[0] == "few_good_post_frames")

    # A shrinking spine with a stable shaft must survive.
    shrink = make([("c", "pre", 20.0, 10.0)] * 3 + [("c", "post", 19.5, 2.0)] * 5)
    frames, sets = apply_filter(shrink)
    check("spine shrinkage is not filtered", not frames["frame_bad"].any())
    check("shrinking set is kept", not bool(sets["set_excluded"].iloc[0]))

    # A missing shaft value counts as unusable.
    missing = make([("d", "pre", 20.0, 8.0)] * 3 + [("d", "post", 21.0, 9.0)] * 4)
    missing.loc[missing.index[-1], "DendriticShaft_Ch2_intensity"] = float("nan")
    frames, sets = apply_filter(missing)
    check("NaN shaft is flagged", int(frames["frame_bad"].sum()) == 1)
    check("set with 3 good post is kept", not bool(sets["set_excluded"].iloc[0]))

    # A bad pre frame invalidates the baseline.
    bad_pre = make(
        [("e", "pre", 20.0, 8.0), ("e", "pre", 20.0, 8.0), ("e", "pre", 0.1, 0.05)]
        + [("e", "post", 21.0, 12.0)] * 5
    )
    frames, sets = apply_filter(bad_pre)
    check("bad pre frame drops the set", bool(sets["set_excluded"].iloc[0]))
    check("bad pre reason", sets["exclusion_reason"].iloc[0] == "bad_pre_frame")

    # Uncaging frames are never scored.
    with_unc = make(
        [("f", "pre", 20.0, 8.0)] * 3
        + [("f", "unc", 5.0, 1.5)] * 4
        + [("f", "post", 21.0, 12.0)] * 5
    )
    frames, sets = apply_filter(with_unc)
    check("unc frames are not flagged", not frames.loc[frames["phase"] == "unc", "frame_bad"].any())
    check("set with unc frames is kept", not bool(sets["set_excluded"].iloc[0]))

    # min_good_post is honoured.
    _, sets4 = apply_filter(missing, min_good_post=4)
    check("min_good_post=4 drops the 3-post set", bool(sets4["set_excluded"].iloc[0]))

    for name in failures:
        print(f"FAIL: {name}")
    print(f"self-test: {n_checks - len(failures)}/{n_checks} checks passed")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--csv",
        help="combined_df_respan_intensity_lifetime_all_frames.csv of one session",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output folder; defaults to <session folder>/photon_quality_filter "
             "(next to the data, never beside the code)",
    )
    parser.add_argument("--channel", type=int, default=2)
    parser.add_argument("--ratio-threshold", type=float, default=DEFAULT_RATIO_THRESHOLD)
    parser.add_argument("--min-good-post", type=int, default=DEFAULT_MIN_GOOD_POST)
    parser.add_argument("--self-test", action="store_true", help="run headless checks and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.csv:
        parser.error("--csv is required unless --self-test is given")

    csv_path = Path(args.csv)
    out_dir = Path(args.out) if args.out else csv_path.parent / "photon_quality_filter"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    frames, sets = apply_filter(
        df,
        channel=args.channel,
        ratio_threshold=args.ratio_threshold,
        min_good_post=args.min_good_post,
    )
    frames.to_csv(out_dir / "frames_quality.csv", index=False)
    sets.to_csv(out_dir / "sets_quality.csv", index=False)

    n_sets = len(sets)
    n_drop = int(sets["set_excluded"].sum())
    scored = frames["phase"].isin(["pre", "post"])
    print(f"csv:  {csv_path}")
    print(f"out:  {out_dir}")
    print(f"ratio_threshold={args.ratio_threshold}  min_good_post={args.min_good_post}")
    print(f"frames (pre+post): {int(scored.sum())}, unusable {int(frames['frame_bad'].sum())}")
    print(f"sets: {n_sets}, excluded {n_drop}, kept {n_sets - n_drop}")
    print(sets["exclusion_reason"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
