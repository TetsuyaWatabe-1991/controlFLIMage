"""Unit tests for multi_spine_tracking (synthetic detections). Run: python test_multi_spine_tracking.py"""

import numpy as np

from multi_spine_tracking import choose_target, link_tracks, target_positions

XY = 0.15  # um / px


def _frames(*pos_lists):
    return [np.array(p, dtype=float).reshape(-1, 3) for p in pos_lists]


def test_neighbour_keeps_its_identity_when_target_moves_toward_it():
    # target A at x=20 moves 6 px (0.9 um) toward neighbour B at x=30; nearest-candidate tracking
    # from A's old position would still be fine, but B must stay B and A must stay A.
    dets = _frames([[5, 20, 20], [5, 20, 30]],
                   [[5, 20, 26], [5, 20, 30]],
                   [[5, 20, 27], [5, 20, 31]])
    tracks = link_tracks(dets, XY)
    assert len(tracks) == 2
    a = next(t for t in tracks if t.det_of_frame[0] == 0)
    assert a.det_of_frame == {0: 0, 1: 0, 2: 0}


def test_missing_target_does_not_take_neighbour():
    # Frame 1: target A (x=20) is not detected; neighbour B (x=26, 0.9 um away) is.
    # Nearest-candidate tracking from A would jump to B; joint assignment leaves A unlinked.
    dets = _frames([[5, 20, 20], [5, 20, 26]],
                   [[5, 20, 26]],
                   [[5, 20, 21], [5, 20, 26]])
    tracks = link_tracks(dets, XY)
    a = next(t for t in tracks if t.det_of_frame[0] == 0)
    b = next(t for t in tracks if t.det_of_frame[0] == 1)
    assert 1 not in a.det_of_frame and b.det_of_frame[1] == 0
    assert a.det_of_frame[2] == 0 and b.det_of_frame[2] == 1


def test_z_limit_blocks_link():
    dets = _frames([[2, 20, 20]], [[8, 20, 21]])  # 6 slices apart
    assert len(link_tracks(dets, XY, max_dz=3)) == 2
    assert len(link_tracks(dets, XY, max_dz=None, z_weight_um=0.01)) == 1


def test_gap_closing_and_interpolation():
    dets = _frames([[5, 20, 20]], [], [[5, 20, 24]])
    tracks = link_tracks(dets, XY)
    assert len(tracks) == 1
    pos, status = target_positions(tracks[0], dets)
    assert status == ["tracked", "interpolated", "tracked"]
    assert abs(pos[1, 2] - 22) < 1e-9


def test_stitch_after_long_gap():
    from multi_spine_tracking import stitch_target

    # target missed for 4 frames (longer than the linker gap), neighbour continuous at x=40
    dets = _frames([[5, 20, 20], [5, 20, 40]], [[5, 20, 40]], [[5, 20, 40]], [[5, 20, 40]], [[5, 20, 40]],
                   [[5, 20, 22], [5, 20, 40]])
    tracks = link_tracks(dets, XY)
    tgt = next(t for t in tracks if t.det_of_frame.get(0) == 0)
    assert max(tgt.det_of_frame) == 0  # not linked by the linker
    merged, joins = stitch_target(tgt, tracks, dets, XY)
    assert joins == 1 and merged.det_of_frame.get(5) == 0
    pos, status = target_positions(merged, dets)
    assert status[1:5] == ["interpolated"] * 4


def test_too_far_starts_new_track():
    dets = _frames([[5, 20, 20]], [[5, 20, 40]])  # 20 px = 3 um > max link
    assert len(link_tracks(dets, XY)) == 2


def test_choose_target_and_ambiguity():
    dets = _frames([[5, 20, 20], [5, 20, 23]])
    tracks = link_tracks(dets, XY)
    tgt, info = choose_target(tracks, dets, 0, np.array([5, 20, 21.0]), XY)
    assert tgt is not None and tgt.det_of_frame[0] == 0
    assert info["ambiguous"]  # second spine only 2 px from the anchor
    tgt, info = choose_target(tracks, dets, 0, np.array([5, 20, 20.0]), XY)
    assert not info["ambiguous"]  # anchor on spine 0, spine 1 is 0.45 um away
    tgt, info = choose_target(tracks, dets, 0, np.array([5, 20, 40.0]), XY)
    assert tgt is None and info["status"] == "anchor_far"


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
