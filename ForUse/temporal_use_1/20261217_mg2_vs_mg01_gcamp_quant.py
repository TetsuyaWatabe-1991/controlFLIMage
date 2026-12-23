"""Measure spine GCaMP in 0.1 mM Mg (20261119, 20261120) exactly as in the 2 mM Mg survey of 20261118.

Only recordings whose uncaging resembles a 20261118 condition are used:

* 20261119 auto1: 20 pulses at 30 Hz every 5.12 s, 12 trains (the spines kept after the experimenter's ROI review)
* 20261120 auto1: 10 pulses at 30 Hz every 2.05 s, 30 trains, with forskolin (same kind of selection)
* 20261119 manual test A3_005: 10 pulses at 30 Hz every 5.12 s, 12 trains, no forskolin, one spine

The reviewed spine and shaft ROIs only give the positions. The measurement itself (0.5 um circles, light-free frames,
background) is the one of ``20261215_1118_GCaMP_protocol_quant.py``. The reviewed ROIs are also measured as a check.

Outputs go to the 20261118 summary folder as ``mg01_*`` files.

Run:
    python 20261217_mg2_vs_mg01_gcamp_quant.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import gaussian_filter

spec = importlib.util.spec_from_file_location("quant_1118", Path(__file__).with_name("20261215_1118_GCaMP_protocol_quant.py"))
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)

OUT = Q.SESSION / "gcamp_protocol_summary"
RUNS = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy")
SETS = {"20261119": RUNS / "ai_roi_quant_20261119" / "Mg01_all", "20261120": RUNS / "ai_roi_quant_20261120" / "FSK_strong_all"}
LATER_MAX_MIN = 5      # "later" = last z-stack within this time, comparable with the manual grabs of 20261118
CSV_NAME = "combined_df_respan_intensity_lifetime_all_frames.csv"
#: Manual test without forskolin: spine (x, y) and shaft (x, y) px, placed by Claude on the mean tdTomato image.
MANUAL = {"A3_test_pos1_d1_005": (Path(r"G:/ImagingData/Tetsuya/20261119"), (53, 51.5), (60, 50))}
Q.RESTIMULATED.add("A3_test_pos1_d1_005")   # got 1-pulse and 5-pulse trains 5 min earlier


def centroid(mask: np.ndarray) -> np.ndarray:
    """(x, y) of a mask."""
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()])


def reviewed_positions(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Spine and shaft position of a reviewed set in the pixels of the raw uncaging recording."""
    stem = str(Path(row.after_align_save_path).with_suffix(""))
    info = pd.read_csv(stem + "_frame_info.csv")
    k = info.index[info.phase == "uncaging"][0]
    shift = info.loc[k, ["shift_x", "shift_y"]].to_numpy(float)
    return tuple(centroid(tifffile.imread(f"{stem}_{roi}_roi_mask.tif")[k]) - shift for roi in ("Spine", "DendriticShaft"))


def reviewed_roi_numbers(frames: pd.DataFrame, gaps: list[int], n_pre: int) -> dict:
    """The same numbers from the reviewed ROIs, plus GCaMP in the z-stacks after uncaging (ratio to the stacks before)."""
    unc = frames[frames.phase == "unc"].sort_values("slice")
    out = {}
    for roi, lab in (("Spine", "spine"), ("DendriticShaft", "shaft")):
        v = ((unc[f"{roi}_Ch1_intensity"] - unc.Background_Ch1_intensity) / unc.nAveFrame).to_numpy()
        f = v / v[:n_pre].mean()
        out[f"review_{lab}_first"] = f[gaps[0]]
        out[f"review_{lab}_peak"] = np.convolve(f[gaps], np.ones(3) / 3, "valid").max()
    stack = (frames.Spine_Ch1_intensity - frames.Background_Ch1_intensity) / frames.nAveFrame
    end = unc.elapsed_time_sec.iloc[0]
    minutes = (frames.elapsed_time_sec - end) / 60
    pre = stack[frames.phase == "pre"].mean()
    post = frames.index[(frames.phase == "post")]
    ok = [i for i in post if 0 < minutes[i] <= LATER_MAX_MIN]
    if ok:
        out["later"], out["later_min"] = stack[ok[-1]] / pre, minutes[ok[-1]]
        out["stacks"] = ";".join(f"{minutes[i]:.1f}:{stack[i] / pre:.2f}" for i in ok)
    return out


def main() -> None:
    """Measure all spines and write the tables."""
    cals = {"20261119": "202611191711.json", "20261120": "202611201605.json"}
    cals = {day: Q.read_calibration(Q.POWERMETER.with_name(name)) for day, name in cals.items()}
    jobs = []
    for day, folder in SETS.items():
        d = pd.read_pickle(folder / "combined_df_respan.pkl")
        table = pd.read_csv(folder / CSV_NAME, low_memory=False)
        for _, r in d[d.phase == "unc"].iterrows():
            f = table[(table.group == r.group) & (table.set_label == r.nth_set_label)].reset_index(drop=True)
            jobs.append((day, Path(r.file_path), *reviewed_positions(r), f))
    for name, (folder, spine, shaft) in MANUAL.items():
        if spine:
            jobs.append(("20261119 manual", folder / f"{name}.flim", np.array(spine, float), np.array(shaft, float), None))
    rows, traces, rois, imgs, maps = [], {}, {}, {}, {}
    for day, path, spine, shaft, frames in jobs:
        z, h = Q.load(path, None)
        g = path.stem
        Q.SPINE_XY[g], Q.SHAFT_XY[g] = tuple(spine), tuple(shaft)
        img = z[:h["before"], 1].mean(0)
        rois[g], imgs[g] = Q.place_rois(g, gaussian_filter(img, 1), h), (img, h["pos"])
        if frames is not None:      # keep the centre of the reviewed ROI, no automatic re-centring
            rois[g].update(x=float(spine[0]), y=float(spine[1]),
                           unc_dist_um=float(np.hypot(spine[0] - h["pos"][0], spine[1] - h["pos"][1]) * rois[g]["px"]))
        traces[g], res, used = Q.measure(z, h, rois[g])
        maps.update({f"{g}|{k}": v for k, v in Q.ff0_maps(z, rois[g], used, h["before"]).items()})
        maps[f"{g}|ux"], maps[f"{g}|uy"] = h["pos"]
        row = Q.describe(path, h, len(z), cals[day[:8]]) | res | dict(unc_dist_um=rois[g]["unc_dist_um"])
        row["session"] = day
        if frames is not None:
            light, ends = Q.light_frames(h, len(z))
            row |= reviewed_roi_numbers(frames, [e + 1 for e in ends if e + 1 < len(z)], h["before"])
        rows.append(row)
        print(g, {k: round(row[k], 2) for k in ("spine_first", "spine_peak", "unc_dist_um")}, flush=True)
    df = pd.DataFrame(rows)
    df.round(3).to_csv(OUT / "mg01_per_grab.csv", index=False)
    pd.concat([t.assign(grab=g) for g, t in traces.items()]).round(4).to_csv(OUT / "mg01_per_frame_traces.csv", index=False)
    np.savez_compressed(OUT / "mg01_ff0_maps.npz", **maps)
    Q.fig_rois(df, imgs, rois, OUT / "mg01_roi_placement.png")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(df.groupby("session")[["spine_first", "spine_peak", "spine_after5s", "shaft_first", "shaft_peak", "unc_dist_um", "tdt_last3",
                                 "review_spine_first", "review_spine_peak", "later", "later_min", "F0_photons"]].describe().loc[:, (slice(None), ["count", "min", "50%", "max"])].T.round(2).to_string())


if __name__ == "__main__":
    main()
