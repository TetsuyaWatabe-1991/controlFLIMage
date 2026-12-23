"""Tests for which frames the set-review panel draws (no GUI, no data files).

Run: python test_set_review_panel.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import set_review_panel as p  # noqa: E402


def test_evenly_spaced_keeps_ends_and_count() -> None:
    assert p.evenly_spaced(10, 3) == [0, 5, 9]
    four = p.evenly_spaced(5, 4)
    assert four[0] == 0 and four[-1] == 4 and len(four) == len(set(four)) == 4
    assert p.evenly_spaced(4, 10) == [0, 1, 2, 3]
    assert p.evenly_spaced(6, 1) == [0]
    assert p.evenly_spaced(0, 3) == []


def test_short_set_shows_every_frame() -> None:
    pre, unc, post = [0, 1, 2], [3, 10], [11, 12, 13]
    times = {11: 5.0, 12: 20.0, 13: 50.0}
    picks = p.select_review_picks(pre, unc, post, times, max_frames=18)
    assert [i for i, _ in picks] == [0, 1, 2, 3, 10, 11, 12, 13]
    assert [label for _, label in picks] == [
        "Pre 1", "Pre 2", "Pre 3", "Unc first", "Unc last", "Post 1", "Post 2", "Post 3",
    ]


def test_priority_window_is_kept_and_later_posts_fill_the_rest() -> None:
    pre, unc = [0, 1, 2], [3, 4]
    post = list(range(10, 30))  # 20 posts
    times = {i: 4.0 * (k + 1) for k, i in enumerate(post)}  # 4, 8, ... 80
    early = [i for i in post if times[i] <= 35]  # 4..32 -> 8 frames
    picks = p.select_review_picks(pre, unc, post, times, max_frames=18)
    shown = [i for i, _ in picks]
    assert shown[:5] == [0, 1, 2, 3, 4]
    assert early == shown[5:5 + len(early)]
    late_shown = shown[5 + len(early):]
    assert len(picks) == 18
    assert late_shown[0] == post[len(early)] or late_shown[0] > early[-1]
    assert late_shown[-1] == post[-1]
    assert len(late_shown) == 18 - 5 - len(early)


def test_early_posts_are_thinned_when_the_priority_window_does_not_fit() -> None:
    pre, unc = [0], [1, 2]
    post = list(range(10, 40))  # 30 posts, all at or before 35 min
    times = {i: 1.0 * k for k, i in enumerate(post)}
    picks = p.select_review_picks(pre, unc, post, times, max_frames=18)
    shown = [i for i, _ in picks]
    assert shown[:3] == [0, 1, 2]
    post_shown = shown[3:]
    assert len(picks) == 18
    assert post_shown[0] == post[0] and post_shown[-1] == post[-1]
    assert all(times[i] <= 35 for i in post_shown)
    # original post numbers, so a gap stays visible
    labels = [label for _, label in picks if label.startswith("Post")]
    assert labels[0] == "Post 1" and labels[-1] == "Post 30"
    assert len(labels) < 30


def test_one_uncaging_frame_is_not_repeated() -> None:
    picks = p.select_review_picks([0], [5], [6], {6: 10.0}, max_frames=18)
    assert [label for _, label in picks] == ["Pre 1", "Unc first", "Post 1"]


def test_missing_time_stays_in_the_priority_window() -> None:
    post = [10, 11, 12]
    picks = p.select_review_picks([], [], post, {12: 80.0}, max_frames=2)
    shown = [i for i, _ in picks]
    assert 12 not in shown
    assert shown == [10, 11]


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()


def _long_run() -> tuple[list[int], list[int], list[int], dict[int, float]]:
    """3 pre, 2 uncaging and 34 post frames over 70 min: a 20261119 set."""
    pre, unc = [0, 1, 2], [3, 4]
    post = list(range(5, 39))
    times = {i: 2.0 * k for k, i in enumerate(post)}  # 0, 2, ... 66 min
    return pre, unc, post, times


def test_long_run_shows_nothing_after_the_priority_window_by_default() -> None:
    # The sheet's complaint: 18 tiles are used up by the posts within 35 min.
    pre, unc, post, times = _long_run()
    picks = p.select_review_picks(pre, unc, post, times, max_frames=18)
    post_shown = [i for i, label in picks if label.startswith("Post")]
    assert len(picks) == 18
    assert max(times[i] for i in post_shown) <= 35


def test_infinite_priority_window_spreads_the_posts_over_the_whole_run() -> None:
    pre, unc, post, times = _long_run()
    picks = p.select_review_picks(pre, unc, post, times, max_frames=18,
                                  priority_min=float("inf"))
    post_shown = [i for i, label in picks if label.startswith("Post")]
    assert len(picks) == 18
    assert post_shown[0] == post[0] and post_shown[-1] == post[-1]
    assert max(times[i] for i in post_shown) == times[post[-1]]
    assert sum(times[i] > 35 for i in post_shown) >= 5


def test_more_tiles_reach_the_late_frames_with_the_default_window() -> None:
    pre, unc, post, times = _long_run()
    picks = p.select_review_picks(pre, unc, post, times, max_frames=36)
    post_shown = [i for i, label in picks if label.startswith("Post")]
    assert len(picks) == 36
    # Every post within the window, plus the later ones thinned into the free tiles.
    assert all(i in post_shown for i in post if times[i] <= 35)
    assert max(times[i] for i in post_shown) == times[post[-1]]


def _write_long_set(folder: str) -> str:
    """A set on disk with 3 pre, 2 uncaging and 34 post frames: a 20261119 time course."""
    import numpy as np
    import pandas as pd
    import tifffile

    n_pre, n_unc, n_post = 3, 2, 34
    phases = ["pre"] * n_pre + ["unc"] * n_unc + ["post"] * n_post
    n = len(phases)
    rng = np.random.default_rng(0)
    stack = rng.normal(100, 5, (n, 32, 32)).astype("float32")
    stack[:, 14:18, 14:18] += 500  # a spine to crop around
    tiff = os.path.join(folder, "set.tif")
    tifffile.imwrite(tiff, stack)
    mask = np.zeros((n, 32, 32), dtype="uint8")
    mask[:, 14:18, 14:18] = 1
    for roi in ("Spine", "DendriticShaft"):
        tifffile.imwrite(os.path.join(folder, f"set_{roi}_roi_mask.tif"), mask)
    files = [f"f{i:03d}.flim" for i in range(n)]
    pd.DataFrame({"filename": files, "phase": phases}).to_csv(
        os.path.join(folder, "set_frame_info.csv"), index=False)
    # 2 min a frame: the post series runs to ~68 min after uncaging.
    quant = pd.DataFrame({
        "phase": phases,
        "elapsed_time_sec": [i * 120 for i in range(n)],
        "file_path": [os.path.join(folder, f) for f in files],
        "nAveFrame": [1] * n,
        "Spine_Ch2_intensity": [100.0] * n,
        "DendriticShaft_Ch2_intensity": [100.0] * n,
    })
    return tiff, quant


def test_long_set_view_reaches_the_last_frames_only_with_more_tiles() -> None:
    """The 20261119 regression: the served view stopped at the priority window."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tiff, quant = _write_long_set(td)
        default = p.load_set_review(tiff, quant)
        wide = p.load_set_review(tiff, quant, max_frames=36)
        def shows_last_post(review) -> bool:
            return any(f.label.startswith("Post 34") for f in review.frames)

        assert len(default.frames) == p.MAX_REVIEW_FRAMES
        assert not shows_last_post(default)  # the end of the run is not shown
        assert default.frames[-1].label.endswith("+34 min")  # it stops at the priority window
        assert len(wide.frames) == 36
        assert shows_last_post(wide)
        spread = p.load_set_review(tiff, quant, priority_min=float("inf"))
        assert shows_last_post(spread)
