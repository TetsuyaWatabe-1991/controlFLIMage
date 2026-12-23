"""Unit tests for the pure classification logic of classify_manual_roi_edits (no data needed)."""

import numpy as np

from classify_manual_roi_edits import (
    classify_frame,
    classify_set,
    frame_features,
    int_shift,
    is_pure_translation,
)

XY_UM = 0.15  # 2 px = 0.30 um (small-move limit), 4 px = 0.60 um


def _disk(cy: int, cx: int, r: int = 3, shape=(64, 64)) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_unchanged():
    a = _disk(30, 30)
    f = frame_features(a, a.copy(), None, np.array([[30.0, 30.0]]), 0, XY_UM)
    assert classify_frame(f, "tracked") == "unchanged"


def test_small_translation_is_noise():
    a = _disk(30, 30)
    m = int_shift(a, 1, 1)
    f = frame_features(a, m, None, np.array([[30.0, 30.0]]), 0, XY_UM)
    assert f["pure"]
    assert classify_frame(f, "tracked") == "noise"


def test_swap_to_neighbour():
    a = _disk(30, 30)
    m = int_shift(a, 0, 8)  # onto the neighbour at x=38
    dets = np.array([[30.0, 30.0], [30.0, 38.0]])
    f = frame_features(a, m, None, dets, 0, XY_UM)
    assert f["manual_det"] == 1 and f["auto_det"] == 0
    assert classify_frame(f, "tracked") == "swap"


def test_close_second_detection_is_split_not_swap():
    a = _disk(30, 30)
    m = int_shift(a, 0, 4)  # 0.60 um move onto a detection only 0.45 um from the tracked one
    dets = np.array([[30.0, 31.0], [30.0, 34.0]])
    f = frame_features(a, m, None, dets, 0, XY_UM)
    assert f["manual_det"] == 1 and f["det_sep_um"] < 0.8
    assert classify_frame(f, "tracked") == "split_det"


def test_move_away_from_and_toward_dendrite():
    dend = np.zeros((64, 64), bool)
    dend[:, 10:16] = True
    a = _disk(30, 26)
    away = frame_features(a, int_shift(a, 0, 5), None, np.zeros((0, 2)), None, XY_UM, dendrite=dend)
    toward = frame_features(a, int_shift(a, 0, -5), None, np.zeros((0, 2)), None, XY_UM, dendrite=dend)
    assert away["away_um"] > 0 > toward["away_um"]
    assert classify_frame(away, "tracked") == "shaft_away"
    assert classify_frame(toward, "tracked") == "shaft_toward"


def test_csv_nan_detection_is_none():
    f = dict(identical=False, move_um=0.6, manual_det=float("nan"), auto_det=0.0, det_sep_um=float("nan"),
             shaft_ov_auto=0, shaft_ov_manual=0)
    assert classify_frame(f, "tracked") == "large_other"


def test_large_move_without_neighbour_is_large_other_or_lost():
    a = _disk(30, 30)
    m = int_shift(a, 0, 6)
    dets = np.array([[30.0, 30.0]])
    f = frame_features(a, m, None, dets, 0, XY_UM)
    assert f["manual_det"] is None
    assert classify_frame(f, "tracked") == "large_other"
    assert classify_frame(f, "lost") == "lost"


def test_shaft_pull_back():
    shaft = np.zeros((64, 64), bool)
    shaft[:, 20:26] = True
    a = _disk(30, 26)            # overlaps the shaft
    m = int_shift(a, 0, 3)       # pulled away from it
    f = frame_features(a, m, shaft, np.array([[30.0, 27.0]]), 0, XY_UM)
    assert f["shaft_ov_auto"] > 0 and f["shaft_ov_manual"] < f["shaft_ov_auto"]
    assert classify_frame(f, "tracked") == "shaft_away"


def test_shrunk_shape_same_place_is_shape_only():
    a = _disk(30, 30, 3)
    m = _disk(30, 30, 2)
    f = frame_features(a, m, None, np.array([[30.0, 30.0]]), 0, XY_UM)
    assert not f["pure"] and not is_pure_translation(a, m)
    assert f["move_um"] == 0
    assert classify_frame(f, "tracked") == "shape_only"


def test_shrunk_and_moved_counts_the_move():
    a = _disk(30, 30, 4)
    m = _disk(30, 37, 3)  # smaller and 7 px away (> small-move limit)
    f = frame_features(a, m, None, np.array([[30.0, 30.0]]), 0, XY_UM)
    assert abs(f["dx_px"] - 7) <= 1 and abs(f["dy_px"]) <= 1
    assert classify_frame(f, "tracked") == "large_other"


def test_trim_on_shaft_side_is_negative():
    shaft = np.zeros((64, 64), bool)
    shaft[:, 20:24] = True
    a = _disk(30, 30, 4)
    m = a.copy()
    m[:, :28] = False  # pixels removed on the shaft side
    f = frame_features(a, m, shaft, np.array([[30.0, 30.0]]), 0, XY_UM)
    assert f["shaft_side_trim_px"] < 0


def test_set_priority_and_wrong_site():
    assert classify_set(["noise", "swap", "shaft_away"], 0.1) == "swap"
    assert classify_set(["noise", "shaft_away"], 0.1) == "shaft_away"
    assert classify_set(["unchanged", "noise"], 0.0) == "noise"
    assert classify_set(["unchanged", "shape_only"], 0.0) == "shape_only"
    assert classify_set(["noise"], 1.2, 1.0, 0.2) == "wrong_pick"
    assert classify_set(["noise"], 1.2, 0.2, 1.0) == "uncaging_off"
    assert classify_set(["noise"], 1.2) == "uncaging_off"
    assert classify_set([], float("nan")) == "unchanged"


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
