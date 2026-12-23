"""Synthetic-data tests for ``unstim_stability``. Run: ``python test_unstim_stability.py``."""
from __future__ import annotations

import numpy as np
import pandas as pd

import unstim_stability as us


def _field(depths: list[float], sizes: list[float], x: float = 90.0, y: float = 90.0) -> dict:
    """Field with one Gaussian spine whose depth and total brightness change per frame."""
    zz, yy, xx = np.mgrid[0:11, 0:128, 0:128]
    rng = np.random.default_rng(0)
    stacks = []
    for depth, size in zip(depths, sizes):
        spine = 200 * size * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8 - (zz - depth) ** 2 / 4)
        shaft = 150 * np.exp(-((yy - 60) ** 2) / 10 - (zz - 5) ** 2 / 4)
        stacks.append(spine + shaft + rng.normal(5, 0.5, zz.shape))
    minutes = np.array([-9.0, -6.0, -0.4, 10.0, 20.0, 30.0])
    return dict(stacks=np.array(stacks, np.float32), minutes=minutes, plane=5,
                shifts=np.zeros((6, 3), int), ux=20.0, uy=30.0)


PICK = pd.DataFrame([dict(field_id="F001", spine=1, x=90.0, y=90.0, z=7, radius_px=5.0)])


def _change(field: dict) -> pd.Series:
    traces = pd.DataFrame(us.measure_field(field, PICK)).assign(ok=True)
    return us.summarise(traces).iloc[0]


def test_focus_shift_is_not_a_size_change() -> None:
    """A spine that only moves in depth reads as stable at its focus, not in fixed slices."""
    got = _change(_field([7, 7, 7, 8, 8, 9], [1] * 6))
    assert abs(got["single"]) < 0.05 and abs(got["window"]) < 0.05
    assert got["fixed"] < -0.2


def test_real_growth_is_found() -> None:
    """A spine that doubles is read as doubled."""
    got = _change(_field([7] * 6, [1, 1, 1, 1, 2, 2]))
    assert 0.8 < got["single"] < 1.05 and 0.8 < got["window"] < 1.05


def test_tracking_follows_a_drift() -> None:
    """A spine that drifts 3 px sideways keeps its value."""
    field = _field([7] * 6, [1] * 6)
    field["stacks"][5] = np.roll(field["stacks"][5], 3, axis=2)
    assert abs(_change(field)["single"]) < 0.05


def test_vacated_pixels_become_nan() -> None:
    """Only the rows, columns and slices emptied by the alignment are blanked."""
    out = us.blank_vacated(np.ones((1, 4, 5, 6), np.float32), np.array([[1, -2, 0]]))
    assert np.isnan(out[0, 0]).all() and np.isnan(out[0, :, -2:]).all()
    assert np.isfinite(out[0, 1:, :-2]).all()


def test_focused_mean_ignores_far_structures() -> None:
    """A brighter structure outside the allowed range is not picked up."""
    profile = np.array([1, 1, 5, 9, 5, 1, 1, 1, 50, 50, 50], float)
    assert np.isclose(us.focused_mean(profile, 3), 19 / 3)


def test_compare_finds_a_difference_in_spread_only() -> None:
    """Twice the spread is found; equal spread is not."""
    rng = np.random.default_rng(1)
    base = dict(field_id=[f"F{k // 2:03d}" for k in range(200)],
                buffer=["Mg"] * 100 + ["0 Mg"] * 100)
    noise = rng.normal(0, 0.1, 200)
    wide = np.where(np.array(base["buffer"]) == "0 Mg", 2 * noise, noise)
    for values, low in ((wide, True), (noise, False)):
        d = pd.DataFrame(dict(base, single=values, window=values, fixed=values, normalised=values))
        assert (us.compare(d, n_perm=500)["p_perm"].iloc[0] < 0.05) == low


def test_head_offset_flags_a_roi_that_reads_the_dendrite() -> None:
    """Near zero on a head at the centre, near one when the bright structure is at the rim."""
    yy, xx = np.mgrid[0:128, 0:128]
    head = np.exp(-((xx - 90) ** 2 + (yy - 90) ** 2) / 8)
    dendrite = np.exp(-((xx - 95) ** 2) / 8)
    assert us.head_offset(head, 90, 90, 5) < 0.25
    assert us.head_offset(0.2 * head + dendrite, 90, 90, 5) > us.MAX_HEAD_OFFSET


def _trace(minutes: np.ndarray, values: np.ndarray, condition: str, field_id: str) -> pd.DataFrame:
    return pd.DataFrame(dict(field_id=field_id, spine=1, minute=minutes, focus=values, ok=True,
                             condition=condition))


def test_short_term_sees_a_swelling_that_is_over_by_30_min() -> None:
    """A spine that doubles for a few minutes is flagged; a steady one reads zero."""
    minutes = np.arange(-15.0, 40.0)
    bump = np.where((minutes > 8) & (minutes < 14), 2.0, 1.0)
    steady = us.short_term(_trace(minutes, np.ones(55), "0 Mg", "A"))["short"].iloc[0]
    swollen = us.short_term(_trace(minutes, bump, "0 Mg", "A"))["short"].iloc[0]
    assert steady < 1e-9 and swollen > 0.2


def test_thinning_gives_dense_fields_no_extra_chances() -> None:
    """A swelling between the 0 Mg imaging times is not counted in a densely imaged field."""
    sparse, dense = np.array([-9.0, -1, 13, 20, 27, 34]), np.arange(-15.0, 40.0)
    for at, expected in ((6.0, 0.0), (20.0, 1.0)):
        traces = pd.concat([_trace(sparse, np.ones(6), "0 Mg", "A"),
                            _trace(dense, np.where(dense == at, 3.0, 1.0), "2 mM Mg", "B")])
        assert us.thinned(traces).set_index("field_id").loc["B", "swells"] == expected


def test_against_zero_compares_each_condition_separately() -> None:
    """A quiet condition differs from 0 Mg while another one with equal spread does not."""
    rng = np.random.default_rng(2)
    frames = [pd.DataFrame(dict(condition=c, field_id=[f"{c}{k // 2}" for k in range(80)],
                                single=rng.normal(0, size, 80)))
              for c, size in zip(us.CONDITIONS, (0.2, 0.2, 0.2, 0.05))]
    p = us.against_zero(pd.concat(frames), "single", True, n_perm=400).set_index("condition")["p"]
    assert p["2 mM Mg"] < 0.01 and p["0.1 mM Mg"] > 0.05


def test_washin_summary_uses_steady_frames_only() -> None:
    """Frames between the addition of Mg and frame 26 do not enter the CV."""
    import mg_washin

    frame = np.arange(1, 51)
    focus = np.where((frame > 20) & (frame < mg_washin.FIRST_MG), 9.0, 1.0)
    focus[4] = 3.0
    t = pd.DataFrame(dict(candidate=1, frame=frame, focus=focus,
                          period=np.where(frame <= 20, "0 Mg", "0.1 mM Mg"),
                          steady=(frame <= 20) | (frame >= mg_washin.FIRST_MG)))
    got = mg_washin.summarise(t).iloc[0]
    assert got["swollen_zero"] == 1 and got["cv_mg"] == 0 and got["n_mg"] == 25


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, func in tests:
        func()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
