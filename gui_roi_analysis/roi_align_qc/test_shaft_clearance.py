"""Unit tests for shaft_clearance (no data needed). Run: python test_shaft_clearance.py"""

import numpy as np

from shaft_clearance import clearance_shift, int_shift


def _disk(cy: int, cx: int, r: int = 3, shape=(48, 48)) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _shaft(shape=(48, 48)) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[:, 10:16] = True
    return m


def test_no_overlap_no_move():
    assert clearance_shift(_disk(24, 30), _shaft()) == (0, 0, "clear")


def test_none_forbidden_is_clear():
    assert clearance_shift(_disk(24, 30), None) == (0, 0, "clear")


def test_two_px_overlap_moves_two_px_away():
    roi = _disk(24, 17)  # x from 14 to 20, overlaps columns 14-15
    dy, dx, st = clearance_shift(roi, _shaft())
    assert st == "moved" and (dy, dx) == (0, 2)
    assert not (int_shift(roi, dy, dx) & _shaft()).any()


def test_tie_broken_by_intensity():
    forbidden = np.zeros((48, 48), bool)
    forbidden[24, 24] = True  # single pixel in the middle of the ROI: up or down are equally short
    roi = _disk(24, 24, 1)
    img = np.zeros((48, 48))
    img[26:, :] = 10.0  # bright below
    dy, dx, st = clearance_shift(roi, forbidden, img)
    assert st == "moved" and dy > 0


def test_no_solution_within_limit():
    forbidden = np.ones((48, 48), bool)
    assert clearance_shift(_disk(24, 24), forbidden, max_px=3) == (0, 0, "no_solution")


def test_stable_dendrite_removes_noise_and_thin_protrusion():
    from shaft_clearance import stable_dendrite_mask

    base = _shaft()
    protruding = base.copy()
    protruding[24, 16:26] = True  # 1 px wide protrusion sticking out toward a spine
    noisy = base.copy()
    noisy[40, 40] = True  # isolated noise pixel in one dim frame
    masks = [protruding, protruding, noisy, base, None]
    out = stable_dendrite_mask(masks)
    assert out[24, 12]           # shaft kept
    assert not out[24, 18:26].any()  # thin protrusion removed
    assert not out[40, 40]       # noise removed
    assert stable_dendrite_mask([None]) is None


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
