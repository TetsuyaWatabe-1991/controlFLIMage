"""Unit tests for the pure logic of build_review_sheet. Run: python test_build_review_sheet.py"""

import pandas as pd

from build_review_sheet import LOST_FRAMES_FLAG, flag_reasons, select_for_review


def test_no_flags():
    assert flag_reasons({"status": "ok", "ambiguous": False}, 0, 0, 0) == []


def test_each_flag():
    assert flag_reasons({"status": "ok"}, 2, 0, 0) == ["tracker_disagree"]
    assert flag_reasons({"status": "ok", "ambiguous": True}, 0, 0, 0) == ["ambiguous_target"]
    assert flag_reasons({"status": "anchor_far"}, 0, 0, 0) == ["target_anchor_far"]
    assert flag_reasons({"status": "ok"}, 0, 1, 0) == ["no_clear_position"]
    assert flag_reasons({"status": "ok"}, 0, 0, LOST_FRAMES_FLAG) == ["many_lost_frames"]
    assert flag_reasons({"status": "ok"}, 0, 0, LOST_FRAMES_FLAG - 1) == []


def test_selection_is_blind_and_complete():
    df = pd.DataFrame({"set_label": range(100), "flagged": [i < 10 for i in range(100)]})
    sel = select_for_review(df, n_random=20, seed=0)
    assert len(sel) == 30 and int(sel.flagged.sum()) == 10
    assert list(sel.review_id[:3]) == ["R001", "R002", "R003"]
    assert not sel.flagged.iloc[:10].all()  # shuffled, flagged sets are not all first
    assert sel.equals(select_for_review(df, n_random=20, seed=0))  # reproducible


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
