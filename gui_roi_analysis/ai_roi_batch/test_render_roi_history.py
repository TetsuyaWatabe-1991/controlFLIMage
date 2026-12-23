"""Tests for render_roi_history.py. No hardware, no network, no user interaction.

Run:
    python test_render_roi_history.py
    python render_roi_history.py --self-test
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_roi_history as rh  # noqa: E402

SHAPE = (24, 32)
N_FRAMES = 6


def disc(cy: int, cx: int, r: float) -> np.ndarray:
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).astype(np.uint8) * 255


def build_sandbox(tmp: Path, actions: list[tuple[str, dict]]) -> dict:
    """A miniature run folder: one set, a prefill mask, a log, and the final mask the log implies.

    The final mask is produced by the same replay the module uses, so a test that compares the two
    would be circular; the fidelity test instead writes a final mask that is deliberately wrong.
    """
    run, batch, group, sl = "runX", "batch_01", "demo_pos1__highmag_1_", 0.0
    tif = tmp / run / batch / "tif"
    tif.mkdir(parents=True)
    stem = f"{group}_{sl:.1f}_after_align_full"
    rng = np.random.default_rng(0)
    image = rng.normal(40, 3, (N_FRAMES, *SHAPE)).clip(0) + disc(12, 16, 3) * 0.3
    tifffile.imwrite(tif / f"{stem}.tif", image.astype(np.float32))
    phases = ["pre", "pre", "unc", "post", "post", "post"]
    pd.DataFrame({"phase": phases,
                  "elapsed_time_sec": [0, 60, 120, 180, 1860, 2100]}).to_csv(
        tif / f"{stem}_frame_info.csv", index=False)

    spine = np.stack([disc(12, 16, 3) for _ in range(N_FRAMES)])
    shaft = np.stack([disc(17, 16, 2) for _ in range(N_FRAMES)])
    tifffile.imwrite(tif / f"{stem}_Spine_roi_mask.bak_api_20261209_120000.tif", spine)
    tifffile.imwrite(tif / f"{stem}_DendriticShaft_roi_mask.bak_api_20261209_120000.tif", shaft)

    rows = [{"time": f"2026-12-09T12:0{i}:00", "actor": "ai-sonnet", "group": group, "set_label": sl,
             "action": a, "params": json.dumps(p), "result": "ok"} for i, (a, p) in enumerate(actions)]
    pd.DataFrame(rows).to_csv(tmp / run / batch / "set_review_api_log.csv", index=False)

    stacks = {"Spine": spine.copy(), "DendriticShaft": shaft.copy()}
    for a, p in actions:
        rh.apply_action(stacks, phases, a, p)
    for roi in rh.ROI_TYPES:
        tifffile.imwrite(tif / f"{stem}_{roi}_roi_mask.tif", stacks[roi])
    ref = tmp / run / "manual_reference"
    ref.mkdir(parents=True)
    tifffile.imwrite(ref / f"{stem}_Spine_roi_mask_manual_reference.tif",
                     np.stack([disc(12, 17, 3) for _ in range(N_FRAMES)]))
    (tmp / run / "agent_reports").mkdir(parents=True)
    (tmp / run / "agent_reports" / f"{batch}.md").write_text(
        f"- Set 0, {group} 0: drawn. Head (12,16). Confidence medium.\n", encoding="utf-8")
    return dict(root=tmp, run=run, batch=batch, group=group, set_label=sl, tif=tif, stem=stem,
                phases=phases)


CIRCLE_THEN_MOVE = [("set_circle", {"radius": 4.0, "cy": 12, "cx": 16, "frames": "all",
                                    "roi_type": "Spine", "uniform": True, "reason": "head centre"}),
                    ("set_circle", {"radius": 4.0, "cy": 12, "cx": 17, "frames": "post",
                                    "roi_type": "Spine", "uniform": True, "reason": "head moved"}),
                    ("set_rectangle", {"length": 10, "width": 4, "angle_deg": 0, "cy": 18, "cx": 16,
                                       "frames": "all", "roi_type": "DendriticShaft", "reason": "shaft"}),
                    ("move_roi", {"dy": -1, "dx": 0, "frames": "all", "roi_type": "Spine",
                                  "reason": "clear shaft overlap"})]


# --------------------------------------------------------------------------- tests


def test_apply_action_ignores_non_edits():
    stacks = {"Spine": np.stack([disc(12, 16, 3)] * N_FRAMES),
              "DendriticShaft": np.stack([disc(17, 16, 2)] * N_FRAMES)}
    before = stacks["Spine"].copy()
    assert rh.apply_action(stacks, ["pre"] * N_FRAMES, "goto", {}) is None
    assert rh.apply_action(stacks, ["pre"] * N_FRAMES, "set_reject", {"rejected": True}) is None
    assert np.array_equal(stacks["Spine"], before), "a non-edit must not change the mask"


def test_apply_action_circle_matches_the_api_geometry():
    stacks = {"Spine": np.stack([disc(12, 16, 3)] * N_FRAMES)}
    rh.apply_action(stacks, ["pre"] * N_FRAMES, "set_circle",
                    {"radius": 4.0, "cy": 10, "cx": 20, "frames": "all", "roi_type": "Spine",
                     "uniform": True, "reason": ""})
    from set_review_api import circle_mask

    want = circle_mask(SHAPE, 10, 20, 4.0) > 0
    assert np.array_equal(stacks["Spine"][0] > 0, want), "circle must match the API helper exactly"


def test_apply_action_circle_without_centre_keeps_each_frame_centre():
    spine = np.stack([disc(12, 16, 3), disc(12, 20, 3)] + [disc(12, 16, 3)] * (N_FRAMES - 2))
    stacks = {"Spine": spine}
    rh.apply_action(stacks, ["pre"] * N_FRAMES, "set_circle",
                    {"radius": 2.0, "cy": None, "cx": None, "frames": "all", "roi_type": "Spine",
                     "uniform": True, "reason": ""})
    c0 = np.argwhere(stacks["Spine"][0] > 0).mean(0)
    c1 = np.argwhere(stacks["Spine"][1] > 0).mean(0)
    assert abs(c0[1] - 16) < 0.6 and abs(c1[1] - 20) < 0.6, "tracking centres must be kept"


def test_apply_action_uniform_redraws_frames_outside_the_selection():
    spine = np.stack([disc(12, 16, 3)] * N_FRAMES)
    stacks = {"Spine": spine}
    rh.apply_action(stacks, ["pre", "pre", "unc", "post", "post", "post"], "set_circle",
                    {"radius": 5.0, "cy": 12, "cx": 16, "frames": "post", "roi_type": "Spine",
                     "uniform": True, "reason": ""})
    areas = [(stacks["Spine"][t] > 0).sum() for t in range(N_FRAMES)]
    assert len(set(areas)) == 1, f"uniform=True must give every frame the same area, got {areas}"


def test_apply_action_move_shifts_only_the_selected_frames():
    spine = np.stack([disc(12, 16, 3)] * N_FRAMES)
    stacks = {"Spine": spine}
    rh.apply_action(stacks, ["pre", "pre", "unc", "post", "post", "post"], "move_roi",
                    {"dy": 2, "dx": 0, "frames": "post", "roi_type": "Spine", "reason": ""})
    assert np.argwhere(stacks["Spine"][3] > 0).mean(0)[0] > np.argwhere(stacks["Spine"][0] > 0).mean(0)[0]
    assert np.array_equal(stacks["Spine"][0], disc(12, 16, 3)), "pre frames must be untouched"


def test_build_steps_lists_the_prefill_then_one_step_per_edit():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        steps = rh.build_steps(s["root"], s["run"], s["batch"], s["group"], s["set_label"])
        assert len(steps) == 1 + len(CIRCLE_THEN_MOVE), f"got {len(steps)} steps"
        assert steps[0].action == "prefill"
        assert [x.action for x in steps[1:]] == [a for a, _ in CIRCLE_THEN_MOVE]
        assert steps[1].reason == "head centre", "the agent's reason must be carried through"


def test_build_steps_skips_logged_actions_that_are_not_edits():
    with tempfile.TemporaryDirectory() as td:
        actions = [("goto", {"index": 0}), *CIRCLE_THEN_MOVE,
                   ("set_reject", {"rejected": False, "reason": "kept"})]
        s = build_sandbox(Path(td), actions)
        steps = rh.build_steps(s["root"], s["run"], s["batch"], s["group"], s["set_label"])
        assert len(steps) == 1 + len(CIRCLE_THEN_MOVE), "only edits become steps"


def test_verify_replay_is_exact_for_a_faithful_log():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        steps = rh.build_steps(s["root"], s["run"], s["batch"], s["group"], s["set_label"])
        fid = rh.verify_replay(s["root"], s["run"], s["batch"], s["group"], s["set_label"], steps)
        assert all(v == 1.0 for v in fid.values()), fid


def test_verify_replay_catches_a_final_mask_the_log_does_not_explain():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        # An edit made outside the API would leave the log short of the mask on disk.
        tifffile.imwrite(s["tif"] / f"{s['stem']}_Spine_roi_mask.tif",
                         np.stack([disc(4, 5, 3)] * N_FRAMES))
        steps = rh.build_steps(s["root"], s["run"], s["batch"], s["group"], s["set_label"])
        fid = rh.verify_replay(s["root"], s["run"], s["batch"], s["group"], s["set_label"], steps)
        assert fid["Spine"] < 0.5, f"an unexplained mask must not verify, got {fid}"


def test_measure_set_reports_three_delta_values_and_the_gain():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        steps = rh.build_steps(s["root"], s["run"], s["batch"], s["group"], s["set_label"])
        m = rh.measure_set(s["root"], s["run"], s["batch"], s["group"], s["set_label"], steps)
        for k in ("d_respan", "d_sonnet", "d_human", "iou_respan_human", "iou_sonnet_human"):
            assert np.isfinite(m[k]), f"{k} is not finite"
        assert m["n_steps"] == len(CIRCLE_THEN_MOVE)
        want = abs(m["d_respan"] - m["d_human"]) - abs(m["d_sonnet"] - m["d_human"])
        assert abs(m["closer_to_human"] - want) < 1e-12


def test_representative_frames_walks_the_time_axis():
    info = pd.DataFrame({"phase": ["pre", "pre", "pre", "unc"] + ["post"] * 6,
                         "elapsed_time_sec": [0, 60, 120, 180, 240, 900, 1500, 1680, 1860, 2040]})
    got = rh.representative_frames(info)
    names = [n.split("\n")[0] for _, n in got]
    assert names[:2] == ["Pre 1", "Pre last (n=3)"], names
    assert names[2:] == ["Post 1", "Post mid", "Post last of 25-35 min"], names
    frames = [f for f, _ in got]
    assert frames[0] == 0 and frames[1] == 2 and frames[2] == 4
    # 25-35 min after the uncaging frame (t=180 s) is 1680-2280 s: frames 7, 8, 9.
    assert frames[-1] == 9, frames


def test_representative_frames_never_repeats_a_frame():
    info = pd.DataFrame({"phase": ["pre", "unc", "post"], "elapsed_time_sec": [0, 60, 1800]})
    got = rh.representative_frames(info)
    assert len({f for f, _ in got}) == len(got), got


def test_describe_change_reports_a_radius_increase():
    prev = np.stack([disc(12, 16, 3) > 0] * 3)
    cur = np.stack([disc(12, 16, 5) > 0] * 3)
    text = rh.describe_change(prev, cur)
    assert "3 of 3 frames changed" in text, text
    assert "radius" in text and "+" in text, text
    assert "centre unchanged" in text, text


def test_describe_change_reports_a_move():
    prev = np.stack([disc(12, 16, 3) > 0] * 3)
    cur = np.stack([disc(14, 16, 3) > 0] * 3)
    text = rh.describe_change(prev, cur)
    assert "centre moved" in text and "dy=+2" in text, text
    assert "radius" not in text, "a pure translation must not be reported as a size change"


def test_describe_change_says_nothing_changed():
    same = np.stack([disc(12, 16, 3) > 0] * 3)
    assert rh.describe_change(same, same.copy()) == "no pixel changed"


def test_describe_change_counts_only_the_frames_that_differ():
    prev = np.stack([disc(12, 16, 3) > 0] * 4)
    cur = prev.copy()
    cur[2] = disc(12, 16, 5) > 0
    assert "1 of 4 frames changed" in rh.describe_change(prev, cur)


def test_mean_iou_ignores_frames_where_both_masks_are_empty():
    a = np.stack([disc(12, 16, 3) > 0, np.zeros(SHAPE, bool)])
    b = np.stack([disc(12, 16, 3) > 0, np.zeros(SHAPE, bool)])
    assert rh.mean_iou(a, b) == 1.0


def test_geometry_and_frames_text_describe_the_call():
    st = rh.Step(index=1, label="", action="set_circle", roi_type="Spine",
                 params={"radius": 4.0, "cy": 12, "cx": 16, "frames": "post"}, frames=[3, 4, 5])
    assert "r=4.0" in st.geometry_text and "y=12" in st.geometry_text
    assert "post" in st.frames_text and "3 frames" in st.frames_text
    tracked = rh.Step(index=2, label="", action="set_circle", roi_type="Spine",
                      params={"radius": None, "cy": None, "cx": None, "frames": "all"}, frames=[0])
    assert "keep each frame's centre" in tracked.geometry_text
    assert "largest current radius" in tracked.geometry_text


def test_agent_report_lines_returns_only_this_set():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        (s["root"] / s["run"] / "agent_reports" / f"{s['batch']}.md").write_text(
            "- Set 0, demo_pos1__highmag_1 0: drawn.\n- Set 1, other_pos1__highmag_9 0: EXCLUDED.\n",
            encoding="utf-8")
        text = rh.agent_report_lines(s["root"], s["run"], s["batch"], s["group"])
        assert "demo_pos1__highmag_1" in text and "other_pos1" not in text


def test_build_report_writes_html_png_and_csv():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        out = Path(td) / "out"
        path = rh.build_report([dict(run=s["run"], batch=s["batch"], group=s["group"],
                                     set_label=s["set_label"], note="a note")],
                               out, s["root"], title="T")
        assert path.exists() and path.stat().st_size > 5000
        page = path.read_text(encoding="utf-8")
        for needle in ("head centre", "clear shaft overlap", "Agent's stated reason",
                       "data:image/png;base64", "a note", "Human reference",
                       "rows are the edits in the order"):
            assert needle in page, f"{needle!r} missing from the report"
        assert (out / "roi_history_summary.csv").exists()
        assert len(list(out.glob("history_*.png"))) == 1
        df = pd.read_csv(out / "roi_history_summary.csv")
        assert df.loc[0, "fidelity_spine"] == 1.0 and df.loc[0, "n_steps"] == len(CIRCLE_THEN_MOVE)


def test_report_flags_a_history_it_could_not_reproduce():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        tifffile.imwrite(s["tif"] / f"{s['stem']}_Spine_roi_mask.tif",
                         np.stack([disc(4, 5, 3)] * N_FRAMES))
        out = Path(td) / "out"
        page = rh.build_report([dict(run=s["run"], batch=s["batch"], group=s["group"],
                                     set_label=s["set_label"])], out, s["root"]).read_text(encoding="utf-8")
        assert "not exact" in page, "an unverified replay must say so in the report"


def test_spine_traces_normalise_to_the_pre_mean_and_drop_the_uncaging_frames():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        image = tifffile.imread(str(s["tif"] / f"{s['stem']}.tif")).astype(float)
        info = pd.read_csv(s["tif"] / f"{s['stem']}_frame_info.csv")
        spine = np.stack([disc(12, 16, 3) > 0] * N_FRAMES)
        shaft = np.stack([disc(17, 16, 2) > 0] * N_FRAMES)
        tr = rh.spine_traces(image, info, spine, shaft)
        # phases are pre, pre, unc, post, post, post -> 5 plotted points, the unc frame dropped
        assert len(tr["minutes"]) == 5 and len(tr["ff0"]) == 5, tr["minutes"]
        assert abs(np.nanmean(tr["ff0"][:2]) - 1.0) < 1e-9, "the pre points must average to 1.0"
        assert abs(np.nanmean(tr["ratio"][:2]) - 1.0) < 1e-9
        assert tr["minutes"][0] < 0 < tr["minutes"][-1], "time is measured from the uncaging frame"


def test_spine_traces_without_a_shaft_mask_give_nan_ratios():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        image = tifffile.imread(str(s["tif"] / f"{s['stem']}.tif")).astype(float)
        info = pd.read_csv(s["tif"] / f"{s['stem']}_frame_info.csv")
        tr = rh.spine_traces(image, info, np.stack([disc(12, 16, 3) > 0] * N_FRAMES), None)
        assert np.isnan(tr["ratio"]).all() and np.isfinite(tr["ff0"]).any()


def test_step_deltas_give_one_value_per_state():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        steps = rh.build_steps(s["root"], s["run"], s["batch"], s["group"], s["set_label"])
        d = rh.step_deltas(s["root"], s["run"], s["batch"], s["group"], s["set_label"], steps)
        assert len(d) == len(steps), (len(d), len(steps))
        m = rh.measure_set(s["root"], s["run"], s["batch"], s["group"], s["set_label"], steps)
        assert abs(d[0] - m["d_respan"]) < 1e-12, "step 0 must be the RESPAN value"
        assert abs(d[-1] - m["d_sonnet"]) < 1e-12, "the last step must be the final AI value"


def test_report_carries_the_trace_figure_and_the_per_step_delta():
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        out = Path(td) / "out"
        page = rh.build_report([dict(run=s["run"], batch=s["batch"], group=s["group"],
                                     set_label=s["set_label"])], out, s["root"]).read_text(encoding="utf-8")
        assert len(list(out.glob("trace_*.png"))) == 1, list(out.iterdir())
        assert "Spine / DendriticShaft" in page
        assert "if it had stopped here" in page, "the step table must show the running delta"


def test_step_table_without_deltas_has_no_delta_column():
    steps = [rh.Step(index=0, label="", action="prefill", roi_type="both")]
    assert "if it had stopped here" not in rh.step_table_html(steps)


def test_crop_box_stays_inside_the_image():
    box = rh.crop_box([disc(2, 2, 2) > 0], SHAPE, pad=20)
    y0, y1, x0, x1 = box
    assert 0 <= y0 < y1 <= SHAPE[0] and 0 <= x0 < x1 <= SHAPE[1], box


def test_cli_single_set(tmp_root: Path | None = None):
    with tempfile.TemporaryDirectory() as td:
        s = build_sandbox(Path(td), CIRCLE_THEN_MOVE)
        out = Path(td) / "cli_out"
        rc = rh.main(["--root", str(s["root"]), "--run", s["run"], "--batch", s["batch"],
                      "--group", s["group"], "--set-label", "0", "--out", str(out)])
        assert rc == 0 and (out / "roi_history_report.html").exists()


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
