"""Self-tests for render_set_timeseries.py. No hardware, no user interaction.

Run:  python test_render_set_timeseries.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import render_set_timeseries as r  # noqa: E402

GROUP = "cnt_pos001__highmag_1_"
SET_LABEL = 0.0
#: Uncaging position in the raw uncaging image, and the drift of the uncaging frames.
UNC_XY = (30.0, 26.0)
UNC_SHIFT = (2.0, -1.0)  # (shift_y, shift_x)


def build_sandbox(root: str, *, with_uncaging_position: bool = True) -> str:
    """Write a minimal run/batch sandbox (TIFF, masks, frame info, pkl, CSV)."""
    folder = os.path.join(root, "run_x", "batch_01")
    tif_dir = os.path.join(folder, "tif")
    os.makedirs(tif_dir, exist_ok=True)
    phases = ["pre", "pre", "unc", "post", "post", "post"]
    names = [f"frame_{i:03d}.flim" for i in range(len(phases))]
    rng = np.random.default_rng(0)
    stack = rng.integers(0, 40, size=(len(phases), 64, 64)).astype(np.uint16)
    stack[:, 24:32, 24:32] += 300  # a bright "spine" near the uncaging position
    tiff = os.path.join(tif_dir, "set0_after_align_full.tif")
    tifffile.imwrite(tiff, stack)
    base = os.path.splitext(tiff)[0]

    spine = np.zeros_like(stack, dtype=np.uint8)
    spine[:, 25:31, 25:31] = 1
    shaft = np.zeros_like(stack, dtype=np.uint8)
    shaft[:, 40:46, 20:44] = 1
    tifffile.imwrite(f"{base}_Spine_roi_mask.tif", spine)
    tifffile.imwrite(f"{base}_DendriticShaft_roi_mask.tif", shaft)

    pd.DataFrame({
        "filename": names,
        "phase": phases,
        "z_center": [5.0] * len(phases),
        "n_z": [11] * len(phases),
        "shift_y": [0.0, 0.0, UNC_SHIFT[0], 0.0, 0.0, 0.0],
        "shift_x": [0.0, 0.0, UNC_SHIFT[1], 0.0, 0.0, 0.0],
    }).to_csv(f"{base}_frame_info.csv", index=False)

    df = pd.DataFrame({
        "group": GROUP,
        "nth_set_label": SET_LABEL,
        "phase": phases,
        "file_path": names,
        "after_align_full_save_path": tiff,
    })
    if with_uncaging_position:
        df["center_x"] = UNC_XY[0]
        df["center_y"] = UNC_XY[1]
    df.to_pickle(os.path.join(folder, r.PKL_NAME))

    pd.DataFrame({
        "group": GROUP,
        "set_label": SET_LABEL,
        "phase": phases,
        "file_path": names,
        "elapsed_time_sec": [0.0, 60.0, 120.0, 180.0, 600.0, 1800.0],
        "nAveFrame": 3,
        "Spine_Ch2_intensity": [100.0, 100.0, np.nan, 180.0, 170.0, 160.0],
        "DendriticShaft_Ch2_intensity": [200.0, 200.0, np.nan, 205.0, 198.0, 201.0],
    }).to_csv(os.path.join(folder, r.CSV_NAME), index=False)
    return folder


def write_selection(root: str, *, used: bool = True, reason: str = "used") -> str:
    """A one-row set_selection.csv pointing at the sandbox built above."""
    out = os.path.join(root, "analysis")
    os.makedirs(os.path.join(out, "summary"), exist_ok=True)
    path = os.path.join(out, "set_selection.csv")
    pd.DataFrame([{
        "run": "run_x", "batch": "batch_01", "group": GROUP, "set_label": SET_LABEL,
        "ai_rejected": not used, "confidence": "high", "reason": reason, "used": used,
    }]).to_csv(path, index=False)
    pd.DataFrame([{
        "group": GROUP, "set_label": SET_LABEL, "condition": "control gRNA",
        r.DELTA_COL: 0.75,
    }]).to_csv(os.path.join(out, r.SUMMARY_REL), index=False)
    return path


# ------------------------------------------------------------------ pure helpers
def test_parse_condition_map() -> None:
    assert r.parse_condition_map("cnt_=control gRNA, grin1_=Grin1 gRNA") == {
        "cnt_": "control gRNA", "grin1_": "Grin1 gRNA"}
    assert r.parse_condition_map(None) == {}
    try:
        r.parse_condition_map("broken")
    except ValueError:
        pass
    else:
        raise AssertionError("an entry without '=' must be rejected")


def test_condition_of_prefers_the_longest_prefix() -> None:
    cmap = {"cnt_": "control", "cnt_special_": "special"}
    assert r.condition_of("cnt_special_pos1__highmag_1_", cmap) == "special"
    assert r.condition_of("cnt_pos1__highmag_1_", cmap) == "control"
    # No map entry: the part before _pos is the condition.
    assert r.condition_of("other_pos3__highmag_2_", {}) == "other"


def test_jobs_sort_used_first_then_by_delta() -> None:
    selection = pd.DataFrame([
        {"run": "a", "batch": "b1", "group": "cnt_pos1_", "set_label": 0, "used": True,
         "reason": "used", "confidence": ""},
        {"run": "a", "batch": "b1", "group": "cnt_pos2_", "set_label": 0, "used": True,
         "reason": "used", "confidence": ""},
        {"run": "a", "batch": "b1", "group": "cnt_pos3_", "set_label": 0, "used": False,
         "reason": "ai_excluded", "confidence": ""},
        {"run": "a", "batch": "b1", "group": "grin1_pos1_", "set_label": 0, "used": True,
         "reason": "used", "confidence": ""},
    ])
    summary = pd.DataFrame([
        {"group": "cnt_pos1_", "set_label": 0, r.DELTA_COL: 0.2},
        {"group": "cnt_pos2_", "set_label": 0, r.DELTA_COL: 1.5},
        {"group": "grin1_pos1_", "set_label": 0, r.DELTA_COL: 0.4},
    ])
    cmap = {"cnt_": "control gRNA", "grin1_": "Grin1 gRNA"}
    jobs = r.build_jobs(selection, summary, cmap, only_used=False)
    assert [j.group for j in jobs] == ["cnt_pos2_", "cnt_pos1_", "cnt_pos3_", "grin1_pos1_"], \
        [j.group for j in jobs]
    assert [j.condition for j in jobs][:3] == ["control gRNA"] * 3
    assert not np.isfinite(jobs[2].delta)
    used_only = r.build_jobs(selection, summary, cmap, only_used=True)
    assert len(used_only) == 3 and all(j.used for j in used_only)


def test_png_names_are_unique_and_safe() -> None:
    selection = pd.DataFrame([
        {"run": "a", "batch": "b1", "group": "cnt_pos1_", "set_label": 0, "used": True,
         "reason": "used", "confidence": ""},
        {"run": "a", "batch": "b1", "group": "cnt_pos1_", "set_label": 1, "used": True,
         "reason": "used", "confidence": ""},
    ])
    jobs = r.build_jobs(selection, pd.DataFrame(), {"cnt_": "control gRNA"}, only_used=False)
    names = [j.png_name for j in jobs]
    assert len(set(names)) == 2, names
    assert all(not set(n) & set('\\/:*?"<>| ') for n in names), names


def test_uncaging_offset_px() -> None:
    """0 inside the ROI, the true distance outside it, NaN when something is missing."""
    with tempfile.TemporaryDirectory() as root:
        folder = build_sandbox(root)
        tiff = os.path.join(folder, "tif", "set0_after_align_full.tif")
        # The mask built above is rows/cols 25..30 on every frame.
        assert r.uncaging_offset_px(tiff, (27.0, 27.0)) == 0.0
        # Three columns to the left of column 25, same row -> 3 px.
        assert np.isclose(r.uncaging_offset_px(tiff, (22.0, 27.0)), 3.0)
        # Diagonally off the corner (25, 25): 4 px left and 3 px up -> 5 px.
        assert np.isclose(r.uncaging_offset_px(tiff, (21.0, 22.0)), 5.0)
        assert np.isnan(r.uncaging_offset_px(tiff, None))
        assert np.isnan(r.uncaging_offset_px(os.path.join(folder, "missing.tif"), (27.0, 27.0)))


def test_offset_is_flagged_in_the_index() -> None:
    """A set whose cross is far from the ROI is marked in the sheet and the table."""
    with tempfile.TemporaryDirectory() as root:
        folder = build_sandbox(root)
        df = pd.read_pickle(os.path.join(folder, r.PKL_NAME))
        df["center_x"] = 5.0  # far from the mask at 25..30
        df["center_y"] = 5.0
        df.to_pickle(os.path.join(folder, r.PKL_NAME))
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, _ = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        assert n_ok == 1
        table = pd.read_csv(os.path.join(out_dir, "set_timeseries_index.csv"))
        assert bool(table.uncaging_offset_flagged.iloc[0])
        assert table.uncaging_offset_px.iloc[0] > r.UNCAGING_OFFSET_FLAG_PX
        text = open(index, encoding="utf-8").read()
        assert "class='flag'" in text and "cross-to-ROI" in text


# ------------------------------------------------------------------ rendering
def test_render_marks_uncaging_on_every_tile() -> None:
    """The cross must appear on all tiles, at the drift-corrected position."""
    import matplotlib.pyplot as plt

    from set_review_panel import draw_set_review, load_set_review

    with tempfile.TemporaryDirectory() as root:
        folder = build_sandbox(root)
        tiff = os.path.join(folder, "tif", "set0_after_align_full.tif")
        quant = pd.read_csv(os.path.join(folder, r.CSV_NAME))
        review = load_set_review(tiff, quant, title="t", ch=2)
        review.uncaging_xy = (UNC_XY[0] + UNC_SHIFT[1], UNC_XY[1] + UNC_SHIFT[0])
        fig = plt.figure(figsize=(16, 4))
        crop_axes = draw_set_review(fig, review)
        before = [len(ax.lines) for ax, _ in crop_axes]
        r.mark_uncaging_everywhere(crop_axes, review)
        after = [len(ax.lines) for ax, _ in crop_axes]
        for (ax, frame), b, a in zip(crop_axes, before, after):
            if str(frame.phase).startswith("unc"):
                assert a == b, "the uncaging tile already has its own cross"
            else:
                assert a == b + 1, f"{frame.label}: no cross added"
        # Position: TIFF pixel minus the crop origin.
        marker = [ax.lines[-1] for ax, f in crop_axes if not str(f.phase).startswith("unc")][0]
        y0, _, x0, _ = review.crop_box
        assert np.isclose(marker.get_xdata()[0], review.uncaging_xy[0] - x0)
        assert np.isclose(marker.get_ydata()[0], review.uncaging_xy[1] - y0)
        plt.close(fig)


def test_run_writes_png_index_and_table() -> None:
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, n_failed = r.run(selection, out_dir, root,
                                      {"cnt_": "control gRNA"}, dpi=60)
        assert (n_ok, n_failed) == (1, 0), (n_ok, n_failed)
        pngs = [f for f in os.listdir(out_dir) if f.endswith(".png")]
        assert len(pngs) == 1 and os.path.getsize(os.path.join(out_dir, pngs[0])) > 5000
        text = open(index, encoding="utf-8").read()
        assert "control gRNA" in text and "1 used, 0 excluded" in text
        assert pngs[0] in text and "delta +0.75" in text
        table = pd.read_csv(os.path.join(out_dir, "set_timeseries_index.csv"))
        assert len(table) == 1 and bool(table.rendered.iloc[0])
        assert table.condition.iloc[0] == "control gRNA"


def test_excluded_set_is_rendered_and_labelled() -> None:
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root, used=False, reason="uncaging_not_delivered")
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, n_failed = r.run(selection, out_dir, root,
                                      {"cnt_": "control gRNA"}, dpi=60)
        assert (n_ok, n_failed) == (1, 0)
        text = open(index, encoding="utf-8").read()
        assert "excluded: uncaging_not_delivered" in text
        assert "0 used, 1 excluded" in text
        # --only-used must then render nothing.
        out2 = os.path.join(root, "analysis", "set_timeseries_used")
        _, n_ok2, _ = r.run(selection, out2, root, {"cnt_": "control gRNA"},
                            only_used=True, dpi=60)
        assert n_ok2 == 0


def test_missing_set_is_reported_not_raised() -> None:
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root)
        table = pd.read_csv(selection)
        table.loc[0, "set_label"] = 99.0  # not in the sandbox
        table.to_csv(selection, index=False)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, n_failed = r.run(selection, out_dir, root,
                                      {"cnt_": "control gRNA"}, dpi=60)
        assert (n_ok, n_failed) == (0, 1)
        text = open(index, encoding="utf-8").read()
        assert "Not rendered" in text and "KeyError" in text
        assert not pd.read_csv(os.path.join(out_dir, "set_timeseries_index.csv")).rendered.iloc[0]


def test_set_without_uncaging_position_still_renders() -> None:
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root, with_uncaging_position=False)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        _, n_ok, n_failed = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        assert (n_ok, n_failed) == (1, 0)


# ------------------------------------------------------------------ review controls
def test_index_carries_the_review_controls() -> None:
    """Buttons, keyboard handler and the export rows are all in the sheet."""
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, _ = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        assert n_ok == 1
        text = open(index, encoding="utf-8").read()
        for act in ("keep", "exclude", "redraw", "clear"):
            assert f"data-act='{act}'" in text, act
        assert "addEventListener(\"keydown\"" in text
        assert "Download decisions CSV" in text
        assert "id='download'" in text and "id='filter'" in text and "id='restore'" in text
        assert "localStorage" in text
        # The export table must name the set, not only the PNG.
        assert f'"group": "{GROUP}"' in text
        assert "data-id='control_gRNA__run_x__" in text
        # Browsing must still work without scripting: the plain image and link stay.
        png = [f for f in os.listdir(out_dir) if f.endswith(".png")][0]
        assert f"<img loading='lazy' src='{png}'>" in text
        assert f"<a href='{png}'>" in text


def test_sheet_javascript_parses() -> None:
    """node --check the real script. Skipped (reported) when node is absent."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        print("    (node not installed: JS syntax not checked)")
        return
    script = r.INDEX_JS.replace("__ROWS__", "[]").replace("__KEY__", '"k"')
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "sheet.js")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(script)
        done = subprocess.run([node, "--check", path], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


def test_every_element_the_script_looks_up_exists_in_the_sheet() -> None:
    """Guard against a renamed id or class silently breaking the controls.

    The page and the script are written in different places in this file, so a typo in
    either would only show up in a browser. Here every ``getElementById`` and every
    class/attribute selector the script uses is checked against the real output.
    """
    import re

    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, _ = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        assert n_ok == 1
        text = open(index, encoding="utf-8").read()

    ids = set(re.findall(r'getElementById\("([^"]+)"\)', r.INDEX_JS))
    assert ids, "the script must look elements up by id"
    for name in sorted(ids):
        assert f"id='{name}'" in text, f"the sheet has no element with id {name!r}"

    selectors = set(re.findall(r'querySelector(?:All)?\("([^"]+)"\)', r.INDEX_JS))
    wanted = {".card": "class='card'", ".bar button[data-act]": "data-act=",
              ".dec": "class='dec'", "section": "<section>"}
    for selector, marker in wanted.items():
        assert selector in selectors, f"{selector} is no longer used by the script"
        assert marker in text, f"the sheet never emits {marker!r} for {selector}"


def test_index_rows_json_only_lists_rendered_sets() -> None:
    jobs = [
        r.SetJob(run="a", batch="b1", group="g1", set_label=0.0, used=True, reason="used",
                 confidence="", condition="c", delta=0.5, png_name="a.png"),
        r.SetJob(run="a", batch="b1", group="g2", set_label=1.0, used=False,
                 reason="ai_excluded", confidence="", condition="c", delta=float("nan"),
                 png_name="b.png"),
    ]
    rows = json.loads(r.index_rows_json(jobs, {"a.png": "x"}))
    assert [row["png"] for row in rows] == ["a.png"]
    assert rows[0]["set_label"] == "0" and rows[0]["used"] is True


def test_apply_decisions_rewrites_used_and_reason() -> None:
    selection = pd.DataFrame([
        {"run": "a", "batch": "b1", "group": "g1", "set_label": 0, "used": False,
         "reason": "ai_excluded"},
        {"run": "a", "batch": "b1", "group": "g2", "set_label": 0, "used": True,
         "reason": "used"},
        {"run": "a", "batch": "b1", "group": "g3", "set_label": 0, "used": True,
         "reason": "used"},
        {"run": "a", "batch": "b1", "group": "g4", "set_label": 0, "used": True,
         "reason": "used"},
    ])
    decisions = pd.DataFrame([
        {"run": "a", "batch": "b1", "group": "g1", "set_label": 0, "png": "1.png",
         "decision": "keep"},
        {"run": "a", "batch": "b1", "group": "g2", "set_label": 0, "png": "2.png",
         "decision": "exclude"},
        {"run": "a", "batch": "b1", "group": "g3", "set_label": 0, "png": "3.png",
         "decision": "redraw"},
        {"run": "a", "batch": "b1", "group": "g4", "set_label": 0, "png": "4.png",
         "decision": ""},  # looked at, no decision: the analysis setting stands
    ])
    out = r.apply_decisions(selection, decisions)
    assert list(out["used"]) == [True, False, False, True]
    assert list(out["reason"]) == ["human_included", "human_excluded", "needs_human_roi", "used"]
    assert list(out["human_decision"]) == ["keep", "exclude", "redraw", ""]
    assert len(out) == len(selection), "no row may be dropped"


def test_apply_decisions_redraw_done_puts_the_set_back_in() -> None:
    """Second pass: once the ROI is redrawn the set rejoins the analysis."""
    selection = pd.DataFrame([{"run": "a", "batch": "b1", "group": "g1", "set_label": 0,
                               "used": True, "reason": "used"}])
    decisions = pd.DataFrame([{"run": "a", "batch": "b1", "group": "g1", "set_label": 0,
                               "decision": "redraw"}])
    waiting = r.apply_decisions(selection, decisions)
    assert list(waiting["used"]) == [False] and list(waiting["reason"]) == ["needs_human_roi"]
    done = r.apply_decisions(selection, decisions, redraw_done=True)
    assert list(done["used"]) == [True] and list(done["reason"]) == ["roi_redrawn"]
    # The other decisions are unaffected by the flag.
    other = pd.DataFrame([{"run": "a", "batch": "b1", "group": "g1", "set_label": 0,
                           "decision": "exclude"}])
    assert list(r.apply_decisions(selection, other, redraw_done=True)["used"]) == [False]


def test_apply_decisions_takes_the_last_export_of_a_set() -> None:
    selection = pd.DataFrame([{"run": "a", "batch": "b1", "group": "g1", "set_label": 0,
                               "used": True, "reason": "used"}])
    decisions = pd.DataFrame([
        {"run": "a", "batch": "b1", "group": "g1", "set_label": 0, "decision": "exclude"},
        {"run": "a", "batch": "b1", "group": "g1", "set_label": 0, "decision": "keep"},
    ])
    out = r.apply_decisions(selection, decisions)
    assert list(out["used"]) == [True] and list(out["reason"]) == ["human_included"]


def test_apply_decisions_with_nothing_decided_changes_nothing() -> None:
    selection = pd.DataFrame([{"run": "a", "batch": "b1", "group": "g1", "set_label": 0,
                               "used": True, "reason": "used"}])
    empty = pd.DataFrame(columns=["run", "batch", "group", "set_label", "decision"])
    out = r.apply_decisions(selection, empty)
    assert list(out["used"]) == [True] and list(out["reason"]) == ["used"]
    assert list(out["human_decision"]) == [""]


def test_apply_decisions_file_writes_beside_the_selection() -> None:
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root)
        decisions = os.path.join(root, "decisions.csv")
        pd.DataFrame([{"run": "run_x", "batch": "batch_01", "group": GROUP,
                       "set_label": SET_LABEL, "png": "x.png", "decision": "redraw"}]
                     ).to_csv(decisions, index=False)
        out = r.apply_decisions_file(selection, decisions)
        assert out.endswith("set_selection_reviewed.csv") and os.path.exists(out)
        table = pd.read_csv(out)
        assert bool(table.used.iloc[0]) is False
        assert table.reason.iloc[0] == "needs_human_roi"
        # The original table must be untouched.
        assert pd.read_csv(selection).reason.iloc[0] == "used"
# ------------------------------------------------- distance to the experimenter's own ROI
def write_manual_reference(root: str, *, shift: int = 0, late_only: bool = False) -> str:
    """The experimenter's Spine mask of the sandbox set, optionally moved by ``shift`` columns.

    ``late_only`` leaves the pre frames alone and moves the rest, which is what a set that
    starts on the right spine and then walks off during the run looks like.
    """
    folder = os.path.join(root, "run_x", r.MANUAL_REFERENCE_DIR)
    os.makedirs(folder, exist_ok=True)
    mask = np.zeros((6, 64, 64), dtype=np.uint8)
    for i in range(len(mask)):
        moved = shift if (not late_only or i >= 2) else 0
        mask[i, 25:31, 25 + moved:31 + moved] = 1
    path = os.path.join(folder, f"set0_after_align_full{r.MANUAL_REFERENCE_SUFFIX}")
    tifffile.imwrite(path, mask)
    return path


def test_manual_offset_px_is_the_gap_to_the_experimenter_roi() -> None:
    """Zero for the same ROI, the true shift for a moved one, NaN without a reference."""
    with tempfile.TemporaryDirectory() as root:
        folder = build_sandbox(root)
        tiff = os.path.join(folder, "tif", "set0_after_align_full.tif")
        assert all(np.isnan(v) for v in r.manual_offset_px(tiff, root, "run_x"))
        write_manual_reference(root, shift=0)
        assert r.manual_offset_px(tiff, root, "run_x") == (0.0, 0.0)
        write_manual_reference(root, shift=6)
        last_pre, median = r.manual_offset_px(tiff, root, "run_x")
        assert np.isclose(last_pre, 6.0) and np.isclose(median, 6.0)


def test_a_late_walk_off_is_caught_by_the_median_not_the_last_pre_frame() -> None:
    """The two numbers exist because they catch different failures."""
    with tempfile.TemporaryDirectory() as root:
        folder = build_sandbox(root)
        tiff = os.path.join(folder, "tif", "set0_after_align_full.tif")
        write_manual_reference(root, shift=8, late_only=True)
        last_pre, median = r.manual_offset_px(tiff, root, "run_x")
        assert last_pre == 0.0, "the pre frames agree"
        assert np.isclose(median, 8.0), "most frames disagree"
        job = r.SetJob(run="run_x", batch="batch_01", group=GROUP, set_label=SET_LABEL,
                       used=True, reason="used", confidence="high", condition="c",
                       delta=0.5, png_name="x.png",
                       manual_offset_last_pre_px=last_pre, manual_offset_median_px=median)
        assert job.manual_offset_flagged


def test_a_set_that_differs_from_the_manual_roi_is_flagged_in_the_sheet() -> None:
    """The flag reaches the index table, the card and the filter the experimenter uses."""
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        write_manual_reference(root, shift=9)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, _ = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        assert n_ok == 1
        table = pd.read_csv(os.path.join(out_dir, "set_timeseries_index.csv"))
        assert bool(table.manual_offset_flagged.iloc[0])
        assert table.manual_offset_median_px.iloc[0] > r.MANUAL_OFFSET_FLAG_PX
        text = open(index, encoding="utf-8").read()
        assert "data-manualflag='1'" in text
        assert "value='manualflag'" in text
        assert "vs manual" in text


def test_a_set_that_matches_the_manual_roi_is_not_flagged() -> None:
    """Agreement must stay quiet, otherwise the filter is useless."""
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        write_manual_reference(root, shift=1)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, _, _ = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        table = pd.read_csv(os.path.join(out_dir, "set_timeseries_index.csv"))
        assert not bool(table.manual_offset_flagged.iloc[0])
        assert "data-manualflag='0'" in open(index, encoding="utf-8").read()


def test_a_run_without_reference_masks_still_builds_the_sheet() -> None:
    """Older runs have no manual_reference folder; the sheet must not break on them."""
    with tempfile.TemporaryDirectory() as root:
        build_sandbox(root)
        selection = write_selection(root)
        out_dir = os.path.join(root, "analysis", "set_timeseries")
        index, n_ok, n_failed = r.run(selection, out_dir, root, {"cnt_": "control gRNA"}, dpi=60)
        assert (n_ok, n_failed) == (1, 0)
        table = pd.read_csv(os.path.join(out_dir, "set_timeseries_index.csv"))
        assert not bool(table.manual_offset_flagged.iloc[0])
        assert np.isnan(table.manual_offset_median_px.iloc[0])
        assert "vs manual n/a" in open(index, encoding="utf-8").read()




def main() -> None:
    tests = [
        test_parse_condition_map,
        test_condition_of_prefers_the_longest_prefix,
        test_jobs_sort_used_first_then_by_delta,
        test_png_names_are_unique_and_safe,
        test_uncaging_offset_px,
        test_offset_is_flagged_in_the_index,
        test_render_marks_uncaging_on_every_tile,
        test_run_writes_png_index_and_table,
        test_excluded_set_is_rendered_and_labelled,
        test_missing_set_is_reported_not_raised,
        test_set_without_uncaging_position_still_renders,
        test_index_carries_the_review_controls,
        test_sheet_javascript_parses,
        test_every_element_the_script_looks_up_exists_in_the_sheet,
        test_index_rows_json_only_lists_rendered_sets,
        test_apply_decisions_rewrites_used_and_reason,
        test_apply_decisions_redraw_done_puts_the_set_back_in,
        test_apply_decisions_takes_the_last_export_of_a_set,
        test_apply_decisions_with_nothing_decided_changes_nothing,
        test_apply_decisions_file_writes_beside_the_selection,
        test_manual_offset_px_is_the_gap_to_the_experimenter_roi,
        test_a_late_walk_off_is_caught_by_the_median_not_the_last_pre_frame,
        test_a_set_that_differs_from_the_manual_roi_is_flagged_in_the_sheet,
        test_a_set_that_matches_the_manual_roi_is_not_flagged,
        test_a_run_without_reference_masks_still_builds_the_sheet,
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
