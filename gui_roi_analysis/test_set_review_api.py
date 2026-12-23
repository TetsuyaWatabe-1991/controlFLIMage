"""Headless tests for set_review_api.py and set_review_mcp_server.py (synthetic data, no FLIM files).

Run:
    python test_set_review_api.py
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
import tempfile
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import set_review_api as api_mod  # noqa: E402
import set_review_mcp_server as mcp  # noqa: E402

PHASES = ["pre", "pre", "unc", "post", "post"]


class FakeSession:
    """Minimal stand-in for set_review_viewer.ReviewSession."""

    def __init__(self, td: str):
        self.pkl_path = os.path.join(td, "combined.pkl")
        open(self.pkl_path, "wb").close()
        self.tiff = os.path.join(td, "set_after_align_full.tif")
        rng = np.random.default_rng(0)
        tifffile.imwrite(self.tiff, rng.integers(0, 100, (5, 32, 32)).astype(np.float32), photometric="minisblack")
        base = os.path.splitext(self.tiff)[0]
        pd.DataFrame({"phase": PHASES, "filename": [f"f{i}.flim" for i in range(5)]}).to_csv(
            base + "_frame_info.csv", index=False)
        spine = np.zeros((5, 32, 32), np.uint8)
        spine[:, 10:14, 10:14] = 255
        shaft = np.zeros((5, 32, 32), np.uint8)
        shaft[:, :, 16:20] = 255
        tifffile.imwrite(base + "_Spine_roi_mask.tif", spine, photometric="minisblack")
        tifffile.imwrite(base + "_DendriticShaft_roi_mask.tif", shaft, photometric="minisblack")
        self.sets = [("g", 1.0, self.tiff), ("g", 2.0, self.tiff)]
        self.i = 0
        self.rej = False
        self.n_requant = 0
        self.ignored = set()

    @property
    def current(self):
        return self.sets[self.i]

    def rejected(self, k=None):
        return self.rej

    def toggle_reject(self):
        self.rej = not self.rej
        return self.rej

    def toggle_ignore_frame(self, name):
        on = name not in self.ignored
        (self.ignored.add if on else self.ignored.discard)(name)
        return on

    def requantify_current(self):
        self.n_requant += 1
        return 5

    def uncaging_xy(self):
        return (12.0, 9.0)


def _spine(s: FakeSession) -> np.ndarray:
    return tifffile.imread(os.path.splitext(s.tiff)[0] + "_Spine_roi_mask.tif")


def test_pure_helpers():
    m = np.zeros((6, 6), np.uint8)
    m[1, 1] = 1
    assert api_mod.shift_mask(m, 2, 3)[3, 4] == 1 and api_mod.shift_mask(m, 2, 3).sum() == 1
    assert api_mod.shift_mask(m, -2, 0).sum() == 0
    assert api_mod.select_frames(PHASES, "post") == [3, 4]
    assert api_mod.select_frames(PHASES, "pre+post") == [0, 1, 3, 4]
    assert api_mod.select_frames(PHASES, "all") == [0, 1, 2, 3, 4]
    assert api_mod.select_frames(PHASES, [4, 0]) == [0, 4]
    assert api_mod.select_frames(PHASES, {"start": 3}) == [3, 4]
    for bad in ("later", [9]):
        try:
            api_mod.select_frames(PHASES, bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    assert api_mod.mask_stats(m > 0) == dict(area=1, centroid_y=1.0, centroid_x=1.0)


def test_shape_rasterizers_and_geometry():
    shape = (64, 64)
    c = api_mod.circle_mask(shape, 30, 30, 5)
    assert abs(c.sum() - np.pi * 25) < 10
    h = api_mod.rectangle_mask(shape, 30, 30, 20, 4, 0)
    ys, xs = np.nonzero(h)
    assert (xs.max() - xs.min()) > (ys.max() - ys.min())  # 0 deg = horizontal
    v = api_mod.rectangle_mask(shape, 30, 30, 20, 4, 90)
    ys, xs = np.nonzero(v)
    assert (ys.max() - ys.min()) > (xs.max() - xs.min())  # 90 deg = vertical
    assert api_mod.snap_angle(47) == 45 and api_mod.snap_angle(178) == 0 and api_mod.snap_angle(-30) == 150
    g = api_mod.roi_geometry_2d(api_mod.rectangle_mask(shape, 30, 30, 24, 6, 45) > 0)
    assert g["angle_deg"] == 45 and abs(g["length"] - 24) <= 2 and abs(g["width"] - 6) <= 2
    g = api_mod.roi_geometry_2d(api_mod.rectangle_mask(shape, 30, 30, 24, 6, 135) > 0)
    assert g["angle_deg"] == 135  # CCW on screen: up-left to down-right
    tri = api_mod.polygon_mask(shape, np.array([[10, 10], [10, 30], [30, 10]]))
    assert tri[12, 12] and not tri[28, 28] and 150 < tri.sum() < 260
    assert api_mod.roi_geometry_2d(np.zeros(shape, bool))["centroid_y"] is None


def test_set_circle_keeps_per_frame_centres_and_undo():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        a.move_roi(dy=2, dx=0, frames=[4])  # frame 4 tracked elsewhere
        before = _spine(s).copy()
        res = a.set_circle(radius=3, frames="all")
        after = _spine(s)
        c0 = api_mod.roi_geometry_2d(after[0] > 0)
        c4 = api_mod.roi_geometry_2d(after[4] > 0)
        # centres follow each frame (11.5 / 13.5 snapped to whole pixels)
        assert c0["centroid_y"] == 12 and c4["centroid_y"] == 14
        assert abs(c0["area"] - np.pi * 9) < 8 and res["circles"][0]["radius"] == 3
        a.set_circle(radius=2, frames="all")  # resize
        assert (_spine(s)[0] > 0).sum() < (after[0] > 0).sum()
        a.undo()
        a.undo()
        assert np.array_equal(_spine(s), before)
        try:
            a.set_circle(radius=50)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_circle_area_same_at_any_centre():
    shape = (40, 40)
    areas = {int(api_mod.circle_mask(shape, cy, cx, 3.5).sum())
             for cy, cx in ((20, 20), (20.5, 20), (19.5, 13.5), (24.4, 11.6))}
    assert len(areas) == 1, areas  # 3.5 px used to give 32 or 40 px depending on the centre


def test_set_circle_one_radius_on_every_frame():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        a.set_circle(radius=3, frames="pre", cy=11.5, cx=11.5)
        res = a.set_circle(radius=4, frames="post", cy=13, cx=12)
        areas = {int((m > 0).sum()) for m in _spine(s)}
        assert len(areas) == 1 and abs(areas.pop() - np.pi * 16) < 10  # pre/unc redrawn with r=4 too
        assert sorted(res["changed_frames"]) == [0, 1, 2, 3, 4]
        g3 = api_mod.roi_geometry_2d(_spine(s)[3] > 0)
        g0 = api_mod.roi_geometry_2d(_spine(s)[0] > 0)
        assert (g3["centroid_y"], g3["centroid_x"]) == (13, 12) and (g0["centroid_y"], g0["centroid_x"]) == (12, 12)
        a.set_circle(radius=2, frames=[0], uniform=False)  # explicit opt-out keeps other frames
        assert (_spine(s)[0] > 0).sum() < (_spine(s)[1] > 0).sum()
        a.set_circle(frames="all")  # radius omitted = largest current radius (4)
        assert len({int((m > 0).sum()) for m in _spine(s)}) == 1


def _blob(shape, cy, cx, sigma, amp=1000.0, base=20.0):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return base + amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))


def test_head_radius_and_suggestion():
    shape = (40, 40)
    small, _ = api_mod.head_radius_halfmax(_blob(shape, 20, 20, 1.5), 20, 20, smooth_sigma=0)
    big, leaked = api_mod.head_radius_halfmax(_blob(shape, 20, 20, 2.5), 21, 19, smooth_sigma=0)
    assert small < big and not leaked
    assert abs(big - 2.5 * np.sqrt(2 * np.log(2))) < 0.6  # half-max radius of a Gaussian
    band = _blob(shape, 20, 20, 1.5)
    band[:, 18:23] = 1000.0  # bright dendrite through the head
    _, leaked = api_mod.head_radius_halfmax(band, 20, 20, smooth_sigma=0)
    assert leaked
    shaft = np.zeros(shape, bool)
    shaft[:, 26:30] = True  # a shaft ROI away from the head does not change the result
    r2, _ = api_mod.head_radius_halfmax(_blob(shape, 20, 20, 2.5), 20, 20, forbidden=shaft, smooth_sigma=0)
    assert abs(r2 - big) < 0.6
    assert api_mod.suggest_spine_radius([2.0, 3.0, 3.6]) == (4.5, False)  # 2nd largest 3.0 + 1.5
    assert api_mod.suggest_spine_radius([5.0, 5.2]) == (6.0, True)
    assert api_mod.suggest_spine_radius([None]) == (None, False)


def test_spine_radius_follows_largest_head():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        sig = [1.2, 1.2, 1.2, 2.2, 2.2]  # head grows on post
        tifffile.imwrite(s.tiff, np.stack([_blob((32, 32), 11.5, 11.5, v) for v in sig]).astype(np.float32),
                         photometric="minisblack")
        out = api_mod.RoiApi(s).spine_radius()
        heads = {f["frame"]: f["head_radius"] for f in out["frames"]}
        assert heads[3] > heads[0] and out["largest_frame"] in (3, 4)
        assert out["suggested_radius"] >= heads[3] + 1.0 and not out["capped"]


def test_set_rectangle_changes_only_given_values():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        geo = a.roi_geometry("DendriticShaft", frames=[0])[0]
        assert geo["angle_deg"] == 90  # shaft fixture is a vertical band
        res = a.set_rectangle(angle_deg=87, width=3, frames="all")  # snapped to 85
        r0 = res["rectangles"][0]
        assert r0["angle_deg"] == 85 and r0["width"] == 3 and r0["length"] == geo["length"]
        g2 = a.roi_geometry("DendriticShaft", frames=[0])[0]
        assert g2["angle_deg"] == 85 and abs(g2["width"] - 3) <= 2


def test_set_polygon_absolute_and_relative():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        a.set_polygon([[5, 5], [5, 9], [9, 9], [9, 5]], frames=[0])
        assert (_spine(s)[0] > 0)[7, 7] and not (_spine(s)[0] > 0)[11, 11]
        a.set_polygon([[-2, -2], [-2, 2], [2, 2], [2, -2]], frames=[3], relative_to_centroid=True)
        g = api_mod.roi_geometry_2d(_spine(s)[3] > 0)
        assert abs(g["centroid_y"] - 11.5) <= 1 and abs(g["centroid_x"] - 11.5) <= 1
        try:
            a.set_polygon([[1, 1], [2, 2]])
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_state_numbers():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        st = api_mod.RoiApi(s).state()
        assert st["n_sets"] == 2 and len(st["frames"]) == 5
        f0 = st["frames"][0]
        assert f0["spine"] == dict(area=16, centroid_y=11.5, centroid_x=11.5)
        assert f0["spine_shaft_overlap_px"] == 0
        assert st["uncaging_xy"] == dict(x=12.0, y=9.0)


def test_move_selected_frames_backup_log_and_undo():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        changes = []
        a = api_mod.RoiApi(s, on_change=changes.append)
        before = _spine(s).copy()
        res = a.move_roi(dy=1, dx=3, frames="post", reason="test")
        after = _spine(s)
        assert res["moved_frames"] == [3, 4]
        assert np.array_equal(after[:3], before[:3])
        assert np.array_equal(after[3], api_mod.shift_mask(before[3], 1, 3))
        assert res["state"]["frames"][3]["spine_shaft_overlap_px"] == 4  # moved onto the shaft column 16
        assert s.n_requant == 1 and changes
        assert len(glob.glob(os.path.join(td, "*Spine_roi_mask.bak_api_*.tif"))) == 1
        with open(os.path.join(td, api_mod.LOG_NAME), encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert rows[-1]["actor"] == "ai" and rows[-1]["action"] == "move_roi"
        a.undo()
        assert np.array_equal(_spine(s), before) and s.n_requant == 2


def test_refuses_large_and_out_of_image_moves():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        for kw in (dict(dy=0, dx=21), dict(dy=-12, dx=0)):
            try:
                a.move_roi(**kw)
                raise AssertionError("expected ValueError")
            except ValueError:
                pass
        assert s.n_requant == 0


def test_render_frames_png():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        png = api_mod.RoiApi(s).render_frames_png(half=8)
        assert png[:4] == b"\x89PNG" and len(png) > 1000
        png2 = api_mod.RoiApi(s).render_frames_png(frames=[3], half=8)
        assert png2[:4] == b"\x89PNG"
        png3 = api_mod.RoiApi(s).render_frames_png(frames="pre", half=6, center_y=20, center_x=25)
        assert png3[:4] == b"\x89PNG"


def test_reject_and_ignore():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        assert a.set_reject(True)["rejected"] is True
        assert a.set_reject(True)["rejected"] is True  # idempotent
        assert a.set_reject(False)["rejected"] is False
        a.toggle_ignore_frame(3)
        assert "f3.flim" in s.ignored
        try:
            a.toggle_ignore_frame(2)  # uncaging frame
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_http_and_mcp_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        a = api_mod.RoiApi(s)
        a.render_png = lambda dpi=80: b"\x89PNG fake"
        server = api_mod.serve(a, 0)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            init = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-03-26"}}, url)
            assert init["result"]["protocolVersion"] == "2025-03-26"
            assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, url) is None
            names = {t["name"] for t in mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, url)["result"]["tools"]}
            assert {"review_view", "review_move_roi", "review_set_reject"} <= names

            def call(name, args=None):
                return mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                   "params": {"name": name, "arguments": args or {}}}, url)["result"]

            st = json.loads(call("review_state")["content"][0]["text"])
            assert st["frames"][0]["spine"]["area"] == 16
            img = call("review_view")["content"][0]
            assert img["type"] == "image" and img["mimeType"] == "image/png"
            zoom = call("review_view_frames", {"frames": "pre+post", "half": 8})["content"][0]
            assert zoom["type"] == "image" and zoom["mimeType"] == "image/png"
            moved = call("review_move_roi", {"dy": 0, "dx": -2, "frames": [0], "reason": "mcp test"})
            assert not moved["isError"] and json.loads(moved["content"][0]["text"])["moved_frames"] == [0]
            bad = call("review_move_roi", {"dy": 0, "dx": 99})
            assert bad["isError"]
            circ = call("review_set_circle", {"radius": 3, "reason": "crescent"})
            assert not circ["isError"], circ
            geo = json.loads(call("review_roi_geometry", {"frames": [0]})["content"][0]["text"])
            assert abs(geo[0]["equiv_radius"] - 3) < 0.6
            sr = call("review_spine_radius", {"frames": "pre+post"})
            assert not sr["isError"], sr
            assert "suggested_radius" in json.loads(sr["content"][0]["text"])
            rect = call("review_set_rectangle", {"angle_deg": 45})
            assert not rect["isError"], rect
            poly = call("review_set_polygon", {"points": [[2, 2], [2, 6], [6, 6]], "frames": [0]})
            assert not poly["isError"], poly
            goto = json.loads(call("review_goto", {"index": 1})["content"][0]["text"])
            assert goto["index"] == 1
            err = mcp.handle({"jsonrpc": "2.0", "id": 4, "method": "nope"}, url)
            assert err["error"]["code"] == -32601
        finally:
            server.shutdown()
        down = mcp.call_tool("review_state", {}, "http://127.0.0.1:1")
        assert down["isError"] and "cannot reach" in down["content"][0]["text"]


def test_viewer_api_runs_on_qt_main_thread():
    from PyQt5.QtCore import QCoreApplication

    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    class FakeViewer:
        def __init__(self):
            self.messages, self.threads = [], []

        def _fill_combo(self):
            pass

        def redraw(self, msg=""):
            self.messages.append(msg)
            self.threads.append(threading.current_thread() is threading.main_thread())

    with tempfile.TemporaryDirectory() as td:
        s = FakeSession(td)
        viewer = FakeViewer()
        server = api_mod.start_viewer_api(s, viewer, 0)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        box = {}
        t = threading.Thread(target=lambda: box.update(r=mcp.call_tool("review_move_roi", {"dy": 1, "dx": 0}, url)))
        t.start()
        while t.is_alive():
            app.processEvents()
        server.shutdown()
        assert not box["r"]["isError"], box["r"]
        assert viewer.messages and all(viewer.threads)


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()


def test_thin_to_keeps_both_ends_of_a_long_selection():
    """20261119: "pre+post" was truncated to its first frames, hiding the end of the run."""
    import set_review_api as api

    idx = list(range(37))  # 3 pre + 34 post
    out = api.thin_to(idx, 8)
    assert len(out) == 8
    assert out[0] == 0 and out[-1] == 36
    assert out == sorted(set(out))
    assert api.thin_to([1, 2, 3], 8) == [1, 2, 3]
    assert api.thin_to([1, 2, 3], 0) == [1, 2, 3]
