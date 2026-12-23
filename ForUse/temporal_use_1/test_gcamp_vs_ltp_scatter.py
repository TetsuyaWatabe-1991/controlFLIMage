"""Self-tests for 20261216_gcamp_vs_ltp_scatter.py: no hardware and no session data needed."""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "gcamp_vs_ltp", os.path.join(HERE, "20261216_gcamp_vs_ltp_scatter.py"))
g = importlib.util.module_from_spec(_spec)
sys.modules["gcamp_vs_ltp"] = g
_spec.loader.exec_module(g)


def test_light_frames_of_every_train_are_excluded() -> None:
    """Not only the first train: the light is on at the start of each cycle."""
    slices = np.arange(60)
    ok = g.light_free(slices, cycle=20, light=3)
    assert not ok[:16].any(), "the baseline frames are not uncaging frames"
    for start in (16, 36, 56):
        assert not ok[start:start + 3].any(), f"light frames of the train at {start}"
    assert ok[19:36].all() and ok[39:56].all()


def test_the_two_protocols_use_their_own_read_out_start() -> None:
    """304 frames read from slice 19, 280 and 96 from slice 18, as the group analysis does."""
    slices = np.arange(40)
    assert g.light_free(slices, **{k: g.PROTOCOLS[304][k] for k in ("cycle", "light")})[19]
    assert not g.light_free(slices, 20, 3)[18]
    assert g.light_free(slices, **{k: g.PROTOCOLS[280][k] for k in ("cycle", "light")})[18]
    assert not g.light_free(slices, 8, 2)[17]


def _uncaging_set(n: int, cycle: int, light: int, peak: float, later: float) -> pd.DataFrame:
    """One uncaging acquisition: F0 = 1, a given peak in train 1 and a flat later response."""
    signal = np.ones(n, dtype=float)
    for start in range(16, n, cycle):
        signal[start:start + light] = 99.0  # the uncaging light, which must be ignored
        value = peak if start == 16 else later
        signal[start + light:start + cycle] = 1.0 + value
    return pd.DataFrame({"slice": np.arange(n), "nAveFrame": 1,
                         "Spine_Ch1_intensity": signal,
                         "DendriticShaft_Ch1_intensity": signal})


def test_peak_and_mean_ignore_the_uncaging_light() -> None:
    """A 99-fold light artefact must not appear in either read-out."""
    unc = _uncaging_set(304, cycle=20, light=3, peak=2.0, later=1.0)
    peak, mean = g.gcamp_of_set(unc, "Spine")
    assert np.isclose(peak, 2.0), peak
    assert mean < 2.0 and mean > 0.9, mean  # train 1 is 2.0, the other 11 are 1.0
    assert np.isclose(mean, (17 * 2.0 + 11 * 17 * 1.0) / (12 * 17), atol=0.02), mean


def test_an_unknown_frame_count_gives_nan_instead_of_a_wrong_number() -> None:
    """A protocol the table does not know must not be measured with the wrong train period."""
    unc = _uncaging_set(123, cycle=20, light=3, peak=2.0, later=1.0)
    assert all(np.isnan(v) for v in g.gcamp_of_set(unc, "Spine"))


def test_ltp_windows_use_the_time_of_the_first_uncaging_frame() -> None:
    """A post frame at 30 min lands in the 25-35 window, one at 55 min in the 50-60 window."""
    unc = _uncaging_set(304, cycle=20, light=3, peak=1.0, later=1.0)
    unc["phase"] = "unc"
    unc["elapsed_time_sec"] = 1000.0 + 0.256 * np.arange(len(unc))
    zero = 1000.0 + 0.256 * g.UNC_TIME_ZERO_SLICE
    pre = pd.DataFrame({"phase": ["pre"] * 3, "elapsed_time_sec": [0.0, 100.0, 200.0],
                        "nAveFrame": 1, "slice": [0, 1, 2],
                        "Spine_Ch2_intensity": [10.0, 10.0, 10.0],
                        "DendriticShaft_Ch2_intensity": [20.0, 20.0, 20.0]})
    post = pd.DataFrame({"phase": ["post"] * 2,
                         "elapsed_time_sec": [zero + 30 * 60, zero + 55 * 60],
                         "nAveFrame": 1, "slice": [0, 1],
                         "Spine_Ch2_intensity": [15.0, 12.0],
                         "DendriticShaft_Ch2_intensity": [20.0, 20.0]})
    unc["Spine_Ch2_intensity"] = np.nan
    unc["DendriticShaft_Ch2_intensity"] = np.nan
    one = pd.concat([pre, unc, post], ignore_index=True)
    out = g.ltp_of_set(one)
    assert np.isclose(out["spine_ltp_25-35"], 0.5), out
    assert np.isclose(out["spine_ltp_50-60"], 0.2), out
    assert np.isclose(out["shaft_ltp_25-35"], 0.0), out


def main() -> None:
    tests = [
        test_light_frames_of_every_train_are_excluded,
        test_the_two_protocols_use_their_own_read_out_start,
        test_peak_and_mean_ignore_the_uncaging_light,
        test_an_unknown_frame_count_gives_nan_instead_of_a_wrong_number,
        test_ltp_windows_use_the_time_of_the_first_uncaging_frame,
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
