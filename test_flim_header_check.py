"""Tests for flim_header_check and the header pre-check in flim_files_to_nparray.

Run:  python test_flim_header_check.py      (or: pytest test_flim_header_check.py)

Real-file tests use the 2026-11-30 session on G: and are skipped when it is missing:
  *_highmag_2_002 / _003   normal highmag z-stacks (11 slices x 3 frames, saved as 11 pages)
  *_highmag_2_015          z-stack grabbed with uncaging Acq (11 x 80 = 880 pages)
  cnt..._highmag_4_006     uncaging grab with the sent settings (Power 67, pulse 6 ms)
  grin1..._highmag_2_006   uncaging grab whose Uncaging fields were 0 (no pulse)
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flim_header_check import (  # noqa: E402
    GrabShape,
    expected_uncaging,
    grab_matches_reference,
    read_uncaging_setting,
    shape_mismatch,
    uncaging_mismatch,
    uncaging_was_applied,
)

SESSION = r"G:\ImagingData\Tetsuya\20261130\auto1"
REF = os.path.join(SESSION, "grin1__pos002_pos1__highmag_2_002.flim")
NORMAL = os.path.join(SESSION, "grin1__pos002_pos1__highmag_2_003.flim")
BROKEN = os.path.join(SESSION, "grin1__pos002_pos1__highmag_2_015.flim")
UNC_GOOD = os.path.join(SESSION, "cnt__pos001_pos1__highmag_4_006.flim")
UNC_BAD = os.path.join(SESSION, "grin1__pos002_pos1__highmag_2_006.flim")
UNC_SETTING = r"C:\Users\yasudalab\Documents\FLIMage\Init_Files\uncaging_2Hz30pulses.txt"

HAVE_DATA = all(os.path.isfile(p) for p in (REF, NORMAL, BROKEN, UNC_GOOD, UNC_BAD, UNC_SETTING))


def _skip_without_data() -> bool:
    if not HAVE_DATA:
        print("  (skipped: 2026-11-30 data or uncaging setting not found)")
    return not HAVE_DATA


# ---------------------------------------------------------------- pure logic

def test_shape_mismatch_logic():
    a = GrabShape(33, True, 11, 3, 128, 128)
    assert shape_mismatch(a, a) is None
    b = GrabShape(880, False, 11, 80, 128, 128)
    reason = shape_mismatch(a, b)
    assert "n_pages 33 -> 880" in reason
    # Same saved pages and image size but other frame settings (e.g. averaging):
    # the loaded arrays have the same shape, so this must not be rejected.
    c = GrabShape(33, True, 11, 1, 128, 128)
    assert shape_mismatch(a, c) is None
    d = GrabShape(33, True, 11, 3, 64, 64)
    assert "lines 128 -> 64" in shape_mismatch(a, d)


def test_setting_parse_and_uncaging_mismatch_logic():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "unc.txt")
        with open(path, "w") as f:
            f.write("State.Acq.nFrames = 80;\n"
                    "State.Uncaging.uncage_whileImage = True;\n"
                    "State.Uncaging.sync_withFrame = True;\n"
                    "State.Uncaging.sync_withSlice = False;\n"
                    "State.Uncaging.nPulses = 1;\n"
                    "State.Uncaging.trainRepeat = 30;\n"
                    "State.Uncaging.FramesBeforeUncage = 8;\n"
                    "State.Uncaging.Power = 34;\n"
                    'State.Uncaging.name = "pulse set";\n')
        parsed = read_uncaging_setting(path)
        assert parsed["nPulses"] == 1 and parsed["uncage_whileImage"] is True
        assert parsed["name"] == "pulse set"
        exp = expected_uncaging(path, power_percent=67, pulse_width_ms=6)
        assert exp["Power"] == 67.0 and exp["pulseWidth"] == 6.0  # overrides win over the file
        good = types.SimpleNamespace(uncage_whileImage=True, sync_withFrame=True,
                                     sync_withSlice=False, nPulses=1, trainRepeat=30,
                                     FramesBeforeUncage=8.0, Power=67, pulseWidth=6.0)
        assert uncaging_mismatch(good, exp) is None
        zeros = types.SimpleNamespace(**{**vars(good), "nPulses": 0, "pulseWidth": 0, "Power": 0})
        reason = uncaging_mismatch(zeros, exp)
        assert "nPulses=0" in reason and "Power=0" in reason and "pulseWidth=0" in reason


# ---------------------------------------------------------------- real files

def test_layout_check_on_real_files():
    if _skip_without_data():
        return
    ok, reason = grab_matches_reference(REF, NORMAL)
    assert ok, reason
    t0 = time.perf_counter()
    ok, reason = grab_matches_reference(REF, BROKEN)
    dt = time.perf_counter() - t0
    assert not ok and "n_pages 11 -> 880" in reason, reason
    print(f"  broken z-stack detected from header in {dt:.2f} s: {reason}")


def test_uncaging_check_on_real_files():
    if _skip_without_data():
        return
    exp = expected_uncaging(UNC_SETTING, power_percent=67, pulse_width_ms=6)
    ok, reason = uncaging_was_applied(UNC_GOOD, exp)
    assert ok, reason
    ok, reason = uncaging_was_applied(UNC_BAD, exp)
    assert not ok and "Power=0" in reason, reason
    print("  failed uncaging detected:", reason)
    ok, reason = uncaging_was_applied(os.path.join(SESSION, "does_not_exist.flim"), exp)
    assert not ok and "missing" in reason


def test_flim_files_to_nparray_skips_broken_without_loading():
    """The 3.4 GiB file must be skipped from its header, not loaded."""
    if _skip_without_data():
        return
    import tracemalloc

    from FLIMageAlignment import flim_files_to_nparray

    tracemalloc.start()
    arr, _, _ = flim_files_to_nparray([REF, BROKEN], ch=1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert arr.shape[0] == 1, arr.shape
    print(f"  array shape {arr.shape}, peak traced memory {peak / 2**20:.0f} MiB")
    assert peak < 1 * 2**30, peak
    arr2, _, _ = flim_files_to_nparray([REF, NORMAL], ch=1)
    assert arr2.shape[0] == 2, arr2.shape


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(exc))
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
