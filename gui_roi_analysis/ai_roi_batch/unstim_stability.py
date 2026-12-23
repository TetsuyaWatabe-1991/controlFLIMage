"""Stability of unstimulated spines with and without Mg, recomputed from the raw .flim files.

This replaces the 2026-12-15 survey. Four things are done differently:

* 0 Mg fields come from vehicle wells only (water, DMSO); those sessions also hold drug wells.
* Every spine is read at its own focus. The survey read a fixed set of slices around the uncaging
  plane, so a spine at another depth could seem to change size.
* Only spines that a Claude Sonnet agent was highly confident about are used. Agents saw anonymous
  images in random order, so they could not know the session or the buffer.
* The main read-out compares one frame with one frame the same time apart in both buffers, so it
  does not depend on how densely a session was imaged.

Steps (each caches its output in ``OUT_DIR``):
    python unstim_stability.py prepare    # pick fields, align raw stacks
    python unstim_stability.py sheets     # anonymous images for the ROI agents
    python unstim_stability.py quantify   # after the votes exist

The figures are drawn by ``fig_unstim_stability.py``.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

KIT = Path(__file__).resolve().parents[3] / "flimage_lab" / "src"
sys.path.insert(0, str(KIT))

OUT_DIR = Path(r"\\RY-LAB-WS04\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy"
               r"\unstimulated_stability_20261217")
DATA = Path(r"\\RY-LAB-WS04\ImagingData\Tetsuya")
#: (session, buffer label, group of the comparison, folder, group-name prefixes, max fields)
SESSIONS = [
    ("11/18", "2 mM Mg", "Mg", DATA / "20261118" / "auto1", ("",), None),
    ("11/19", "0.1 mM Mg", "Mg", DATA / "20261119" / "auto1", ("A3_Mg01",), None),
    ("11/20", "0.1 mM Mg + FSK", "Mg", DATA / "20261120" / "auto1", ("pos3__", "pos5__"), None),
    ("11/17", "0 Mg", "0 Mg", DATA / "20261117" / "auto1", ("water_", "DMSO_"), 18),
    ("11/02", "0 Mg", "0 Mg", DATA / "20261102" / "auto1", ("DMSO_",), 18),
    ("10/31", "0 Mg", "0 Mg", DATA / "20261031" / "auto2", ("DMSO_",), 18),
]
PX_UM = 0.1422
MIN_SEPARATION_PX = 35.0
EDGE_PX = 8.0
WINDOW_MIN = (25.0, 35.0)
#: Imaging frames kept before the first uncaging, in minutes.
PRE_SPAN_MIN = 60.0
TRACK_RANGE_PX = 4
FOCUS_SLICES = 3
FOCUS_RANGE = 2
#: A frame is dropped for a spine when its surroundings no longer match the reference.
MIN_TRACK_R = 0.5
#: A frame is dropped when the whole field lost its photons.
MIN_FIELD_BRIGHTNESS = 0.5
#: The brightest point inside a ROI must be a spine head near its centre. Beyond this share of the
#: radius the ROI is reading a neighbouring structure at its rim, usually the dendrite.
MAX_HEAD_OFFSET = 0.5
SEED = 20261217
#: Candidates shown to the agents per field and per contact sheet.
MAX_CANDIDATES = 8
PER_SHEET = 12


def choose_fields() -> pd.DataFrame:
    """First uncaging of every eligible field; 0 Mg sessions are randomly thinned.

    Returns:
        One row per field with its file list, in random order with an anonymous ``field_id``.
    """
    from concurrent.futures import ThreadPoolExecutor

    from flimage_lab.ai_spine_roi import core

    rng = np.random.default_rng(SEED)
    rows = []
    for session, condition, group, folder, prefixes, limit in SESSIONS:
        files = [p for p in core.list_flim_files(folder, "*highmag*")
                 if p.name.startswith(prefixes) and not p.name.startswith("for_align")]
        names = sorted({p.name[:-9] for p in files})
        if limit is not None and len(names) > limit + 8:  # spare fields for unusable ones
            names = sorted(rng.permutation(names)[:limit + 8])
        files = [p for p in files if p.name[:-9] in set(names)]
        with ThreadPoolExecutor(12) as pool:
            infos = list(pool.map(core.read_header, files))
        found = []
        by_name: dict[str, list] = {}
        for info in infos:
            by_name.setdefault(info.group, []).append(info)
        for one in core.build_sets(infos, pre_length=3):
            if one.set_label != 0 or one.unc.n_slices < 1:
                continue
            t0 = one.unc.acq_time

            def minute(info) -> float:
                return (info.acq_time - t0).total_seconds() / 60.0

            key = one.pre[-1].acquisition_key
            pre = [f for f in sorted(by_name[one.group], key=lambda f: f.number)
                   if f.number < one.unc.number and f.z_stack and f.acquisition_key == key
                   and minute(f) >= -PRE_SPAN_MIN]
            post = [f for f in one.post if minute(f) <= 75]
            if len(pre) < 3 or not any(WINDOW_MIN[0] <= minute(f) <= WINDOW_MIN[1] for f in post):
                continue
            found.append(dict(session=session, condition=condition, buffer=group,
                              folder=str(folder), field=one.group, unc_file=one.unc.path,
                              ux=one.unc.uncaging_pos[0] * one.unc.pixels[1],
                              uy=one.unc.uncaging_pos[1] * one.unc.pixels[0],
                              n_pre=len(pre), n_post=len(post),
                              files=json.dumps([f.path for f in pre + post]),
                              minutes=json.dumps([round(minute(f), 3) for f in pre + post])))
        if limit is not None and len(found) > limit:
            keep = sorted(rng.permutation(len(found))[:limit])
            found = [found[k] for k in keep]
        print(session, condition, "fields", len(found), flush=True)
        rows += found
    table = pd.DataFrame(rows)
    table = table.iloc[rng.permutation(len(table))].reset_index(drop=True)
    table.insert(0, "field_id", [f"F{k + 1:03d}" for k in range(len(table))])
    return table


def align_field(row: dict) -> str:
    """Align all tdTomato stacks of one field onto its last pre stack and save them."""
    from flimage_lab.ai_spine_roi import core

    out = OUT_DIR / "stacks" / f"{row['field_id']}.npz"
    if out.exists():
        return f"{row['field_id']} cached"
    files, minutes = json.loads(row["files"]), np.array(json.loads(row["minutes"]))
    raw = [core.read_intensity(p)[:, 1] for p in files]
    last = int(np.nonzero(minutes < 0)[0][-1])
    ref = raw[last]
    stacks, shifts, kept = [], [], []
    for k, one in enumerate(raw):
        if one.shape != ref.shape:
            continue
        shift = core.register_shift(ref, one)
        stacks.append(core.apply_shift(one, shift, (0, 1, 2)))
        shifts.append(shift)
        kept.append(k)
    unc = core.read_intensity(row["unc_file"])[:, 1].mean(axis=0)
    plane, _ = core.best_plane(ref, unc)
    move = core.register_shift(ref[plane], unc)
    np.savez_compressed(out, stacks=np.stack(stacks).astype(np.float32), minutes=minutes[kept],
                        shifts=np.array(shifts), plane=plane,
                        ux=row["ux"] + move[1], uy=row["uy"] + move[0])
    return f"{row['field_id']} {len(kept)}/{len(raw)} frames"


def prepare() -> None:
    """Choose the fields and align their stacks."""
    (OUT_DIR / "stacks").mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "fields.csv"
    if not path.exists():
        choose_fields().to_csv(path, index=False)
    table = pd.read_csv(path)
    with ProcessPoolExecutor(10) as pool:
        for message in pool.map(align_field, table.to_dict("records")):
            print(message, flush=True)


def load_field(field_id: str) -> dict:
    """Aligned stacks and geometry of one field."""
    with np.load(OUT_DIR / "stacks" / f"{field_id}.npz") as data:
        return {key: data[key] for key in data.files}


def find_candidates(field: dict) -> list[dict]:
    """Roundish blobs that could be spine heads, for the agents to accept or reject.

    This only proposes; it is meant to be generous. Blobs are found in 3D on the mean of the last
    3 pre stacks, so a spine is judged at its own depth and not in a crowded projection, and one
    bright frame does not decide.

    Returns:
        Dicts with ``x``, ``y``, ``z``, ``radius_px`` (half-maximum size plus 1.5 px, 3.5-6 px) and
        ``open``: the share of the rim that is darker than half of the head. Best first.
    """
    from scipy import ndimage as ndi

    pre = np.nonzero(field["minutes"] < 0)[0][-3:]
    stack = ndi.uniform_filter1d(field["stacks"][pre].mean(axis=0), 3, axis=0)
    blob = np.stack([-ndi.gaussian_laplace(one, 2.0) for one in stack])
    peaks = (blob == ndi.maximum_filter(blob, (5, 7, 7))) & (blob > np.percentile(blob, 97))
    yy, xx = np.mgrid[0:stack.shape[1], 0:stack.shape[2]]
    out = []
    for z, y, x in zip(*np.nonzero(peaks)):
        if not 1 <= z <= len(stack) - 2 or min(x, y, 127 - x, 127 - y) < 10:
            continue
        smooth = ndi.gaussian_filter(stack[z], 0.7)
        near = smooth * (np.hypot(xx - x, yy - y) <= 4)
        floor = np.percentile(stack[z], 30)
        head = (near > floor + 0.5 * (near.max() - floor))
        labels, _ = ndi.label(head)
        head = labels == labels[int(y), int(x)] if labels[int(y), int(x)] else head
        cy, cx = ndi.center_of_mass(near * head)
        if np.hypot(cx - float(field["ux"]), cy - float(field["uy"])) < MIN_SEPARATION_PX + 1:
            continue
        radius = float(np.clip(np.sqrt(head.sum() / np.pi) + 1.5, 3.5, 6.0))
        angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        rim = ndi.map_coordinates(smooth, [cy + radius * np.sin(angle), cx + radius * np.cos(angle)],
                                  order=1)
        is_open = float((rim < floor + 0.5 * (near.max() - floor)).mean())
        # A thin process leaving on both sides marks an axonal bouton; a spine has one neck at most.
        local = np.percentile(rim, 20)
        touched = rim > local + 0.2 * (near.max() - local)
        bouton = bool((touched & (np.roll(touched, 24) | np.roll(touched, 20)
                                  | np.roll(touched, -20))).any())
        if is_open >= 0.8 and near.max() > 4 * floor + 5 and not bouton:
            out.append(dict(x=round(cx, 1), y=round(cy, 1), z=int(z), radius_px=round(radius, 1),
                            open=round(is_open, 2), contrast=float(near.max() / (floor + 1))))
    out.sort(key=lambda c: (-c["open"], -c["contrast"]))
    kept: list[dict] = []
    for one in out:
        if all(np.hypot(one["x"] - k["x"], one["y"] - k["y"]) > 2 * one["radius_px"] for k in kept):
            kept.append(one)
    return kept[:MAX_CANDIDATES]


def sheets() -> None:
    """Contact sheets of enlarged candidates in random order, without field or session names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = OUT_DIR / "pick_sheets"
    folder.mkdir(exist_ok=True)
    rows, crops = [], {}
    for field_id in pd.read_csv(OUT_DIR / "fields.csv")["field_id"]:
        field = load_field(field_id)
        pre = np.nonzero(field["minutes"] < 0)[0][-3:]
        mean = field["stacks"][pre].mean(axis=0)
        for one in find_candidates(field):
            key = (field_id, one["x"], one["y"])
            crops[key] = (mean[one["z"] - 1:one["z"] + 2].mean(axis=0), mean.max(axis=0))
            rows.append(dict(field_id=field_id, **one))
    table = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    table.insert(0, "candidate", np.arange(1, len(table) + 1))
    table["sheet"] = (table["candidate"] - 1) // PER_SHEET + 1
    table.to_csv(OUT_DIR / "candidates.csv", index=False)
    print(len(table), "candidates on", table["sheet"].max(), "sheets;",
          table["field_id"].nunique(), "fields")
    for sheet, one in table.groupby("sheet"):
        fig, axes = plt.subplots(3, 8, figsize=(20, 8.1))
        for ax in axes.ravel():
            ax.axis("off")
        for k, c in enumerate(one.itertuples()):
            focus, deep = crops[(c.field_id, c.x, c.y)]
            row, col = divmod(k, 4)
            for step, (image, circle) in enumerate(((focus, True), (deep, False))):
                ax = axes[row, 2 * col + step]
                near = image[max(0, int(c.y) - 12):int(c.y) + 13, max(0, int(c.x) - 12):int(c.x) + 13]
                ax.imshow(image, cmap="gray", vmin=np.percentile(image, 5),
                          vmax=np.percentile(near, 98), interpolation="nearest")
                ax.set_xlim(c.x - 22, c.x + 22)
                ax.set_ylim(c.y + 22, c.y - 22)
                if circle:
                    ax.add_patch(plt.Circle((c.x, c.y), c.radius_px, fill=False, ec="c", lw=1.4))
                    ax.set_title(f"No. {c.candidate}  (in focus)", fontsize=12, fontweight="bold")
                else:
                    ax.plot([c.x - 9, c.x - 6.5], [c.y, c.y], c="c", lw=1)
                    ax.plot([c.x + 6.5, c.x + 9], [c.y, c.y], c="c", lw=1)
                    ax.set_title("all depths", fontsize=10)
        fig.tight_layout()
        fig.savefig(folder / f"sheet_{sheet:02d}.png", dpi=72)
        plt.close(fig)


def load_picks() -> pd.DataFrame:
    """Candidates with the two agents' votes; ``kept`` only when both were certain.

    Votes are read from ``votes/A*.json`` and ``votes/B*.json`` ({"accept": [...], "reject": [...]}).
    ``pick_check.csv`` (candidate, reason) lists picks removed afterwards on the image alone.
    """
    table = pd.read_csv(OUT_DIR / "candidates.csv")
    for rater in "AB":
        votes: dict[int, bool] = {}
        for path in sorted((OUT_DIR / "votes").glob(f"{rater}*.json")):
            one = json.loads(path.read_text(encoding="utf-8"))
            votes.update({int(n): False for n in one["reject"]})
            votes.update({int(n): True for n in one["accept"]})
        missing = set(table["candidate"]) - set(votes)
        if missing:
            raise ValueError(f"rater {rater} left out candidates {sorted(missing)[:20]}")
        table[f"rater_{rater}"] = table["candidate"].map(votes)
    table["kept"] = table["rater_A"] & table["rater_B"]
    table["why"] = ""
    check = OUT_DIR / "pick_check.csv"
    if check.exists():
        for row in pd.read_csv(check).itertuples():
            table.loc[table["candidate"] == row.candidate, ["kept", "why"]] = [False, row.reason]
    table["spine"] = table.groupby("field_id").cumcount() + 1
    where = {f: load_field(f) for f in table.loc[table["kept"], "field_id"].unique()}
    table["distance_um"] = [
        np.hypot(r.x - where[r.field_id]["ux"], r.y - where[r.field_id]["uy"]) * PX_UM
        if r.field_id in where else np.nan for r in table.itertuples()]
    return table


def focused_mean(profile: np.ndarray, peak: int, reach: int = FOCUS_RANGE) -> float:
    """Mean of ``FOCUS_SLICES`` neighbouring slices where one spine is brightest in one frame.

    Args:
        profile: Mean ROI intensity per z slice; NaN where the aligned stack has no data.
        peak: Slice where the spine is brightest over the pre frames.
        reach: How far the centre of the window may move from ``peak``, so that it cannot jump to
            a structure above or below the spine.

    Returns:
        The largest windowed mean within that range, NaN if no window is complete.
    """
    half = FOCUS_SLICES // 2
    values = [profile[c - half:c + half + 1].mean()
              for c in range(max(half, peak - reach), min(len(profile) - half, peak + reach + 1))]
    values = [v for v in values if np.isfinite(v)]
    return float(max(values)) if values else float("nan")


def focused_image(stack: np.ndarray, x: float, y: float, radius: float, peak: int) -> np.ndarray:
    """Mean of the slices that ``focused_mean`` reads for one spine in one frame."""
    half = FOCUS_SLICES // 2
    yy, xx = np.mgrid[0:stack.shape[1], 0:stack.shape[2]]
    profile = stack[:, (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2].mean(axis=1)
    centres = range(max(half, peak - FOCUS_RANGE), min(len(stack) - half, peak + FOCUS_RANGE + 1))
    means = [np.nan_to_num(profile[c - half:c + half + 1].mean(), nan=-1.0) for c in centres]
    best = centres[int(np.argmax(means))]
    return stack[best - half:best + half + 1].mean(axis=0)


def head_offset(image: np.ndarray, x: float, y: float, radius: float) -> float:
    """Distance of the brightest point in a ROI from the ROI centre, as a share of the radius."""
    from scipy import ndimage as ndi

    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    inside = np.hypot(xx - x, yy - y) <= radius
    smooth = np.where(inside, ndi.gaussian_filter(np.nan_to_num(image), 0.7), -np.inf)
    row, col = np.unravel_index(int(smooth.argmax()), smooth.shape)
    return float(np.hypot(col - x, row - y) / radius)


def blank_vacated(stacks: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Set the pixels that alignment left empty to NaN."""
    out = stacks.astype(np.float32).copy()
    for k, shift in enumerate(shifts):
        for axis, s in enumerate(shift):
            s = int(s)
            if s == 0:
                continue
            where = [slice(None)] * 3
            where[axis] = slice(0, s) if s > 0 else slice(s, None)
            out[k][tuple(where)] = np.nan
    return out


def measure_field(field: dict, picks: pd.DataFrame) -> list[dict]:
    """Intensity of every picked spine of one field in every frame.

    Returns:
        One dict per spine and frame: ``focus`` (3 slices at the spine's own focus), ``fixed``
        (maximum over 3 slices around the uncaging plane, as in the earlier survey), the tracking
        correlation and shift, the brightness of the whole field, and how far the brightest point
        of the ROI is from its centre over the pre frames (``head_offset``) and in that frame
        (``frame_offset``, for a sensitivity check only: a shrinking spine raises it too).
    """
    import warnings

    warnings.filterwarnings("ignore", message="All-NaN slice|Mean of empty slice")
    stacks = blank_vacated(field["stacks"], field["shifts"])
    minutes, plane = field["minutes"], int(field["plane"])
    pre = np.nonzero(minutes < 0)[0][-3:]
    full = np.nanmax(stacks, axis=1)
    base = np.nanmean(full[pre], axis=0)
    structure = base >= np.nanpercentile(base, 95)
    brightness = np.array([np.nanmean(f[structure]) for f in full])
    brightness = brightness / brightness[pre].mean()
    fixed_stack = np.nanmax(stacks[:, max(0, plane - 1):plane + 2], axis=1)
    yy, xx = np.mgrid[0:stacks.shape[2], 0:stacks.shape[3]]
    half, steps = 10, range(-TRACK_RANGE_PX, TRACK_RANGE_PX + 1)
    pad = half + TRACK_RANGE_PX + 2

    def patch(image: np.ndarray, x: float, y: float) -> np.ndarray:
        cx, cy = int(round(x)) + pad, int(round(y)) + pad
        return image[cy - half:cy + half + 1, cx - half:cx + half + 1].ravel()

    rows = []
    for pick in picks.itertuples():
        circle = (xx - pick.x) ** 2 + (yy - pick.y) ** 2 <= pick.radius_px ** 2
        profile = np.nanmean(stacks[pre][:, :, circle], axis=(0, 2))
        around = slice(max(0, pick.z - 1), pick.z + 2)  # the depth the agents judged it at
        peak = around.start + int(np.nanargmax(profile[around]))
        lo, hi = max(0, peak - FOCUS_RANGE), peak + FOCUS_RANGE + 1
        near = np.pad(np.nan_to_num(np.nanmax(stacks[:, lo:hi], axis=1)),
                      ((0, 0), (pad, pad), (pad, pad)))
        target = patch(near[pre].mean(axis=0), pick.x, pick.y)
        offset = head_offset(focused_image(field["stacks"][pre].mean(axis=0), pick.x, pick.y,
                                           pick.radius_px, peak), pick.x, pick.y, pick.radius_px)
        for k, minute in enumerate(minutes):
            r, _, dx, dy = max((np.corrcoef(target, patch(near[k], pick.x + dx, pick.y + dy))[0, 1],
                                -np.hypot(dx, dy), dx, dy) for dx in steps for dy in steps)
            here = ((xx - pick.x - dx) ** 2 + (yy - pick.y - dy) ** 2 <= pick.radius_px ** 2)
            rows.append(dict(field_id=pick.field_id, spine=pick.spine, minute=float(minute),
                             focus=focused_mean(stacks[k][:, here].mean(axis=1), peak),
                             fixed=float(fixed_stack[k][here].mean()), track_r=float(r),
                             photons=float(np.nan_to_num(
                                 stacks[k][max(0, peak - 1):peak + 2][:, here]).sum()),
                             head_offset=offset, frame_offset=head_offset(
                                 focused_image(stacks[k], pick.x + dx, pick.y + dy, pick.radius_px,
                                               peak), pick.x + dx, pick.y + dy, pick.radius_px),
                             dx=dx, dy=dy, brightness=float(brightness[k]), peak_slice=peak,
                             n_slices=stacks.shape[1], plane=plane))
    return rows


def summarise(traces: pd.DataFrame) -> pd.DataFrame:
    """One row per spine with every version of the 25-35 min change.

    ``single``: one frame nearest 30 min over the last pre frame (same two frames in both buffers).
    ``window``: mean of all frames at 25-35 min over the mean of 3 pre frames. ``fixed`` and
    ``normalised``: as ``window``, with the slices of the earlier survey, and after dividing by the
    brightness of the whole field.
    """
    rows = []
    lo, hi = WINDOW_MIN
    for (field_id, spine), t in traces.groupby(["field_id", "spine"]):
        good = t[t["ok"]].sort_values("minute")
        pre, win = good[good["minute"] < 0].tail(3), good[good["minute"].between(lo, hi)]
        if len(pre) < 3 or win.empty:
            rows.append(dict(field_id=field_id, spine=spine, usable=False))
            continue
        one = win.iloc[(win["minute"] - 30).abs().argmin()]
        last = pre.iloc[-1]
        norm = good["focus"] / good["brightness"]
        rows.append(dict(
            field_id=field_id, spine=spine, usable=True,
            single=one["focus"] / last["focus"] - 1, lag_min=one["minute"] - last["minute"],
            window=win["focus"].mean() / pre["focus"].mean() - 1,
            fixed=win["fixed"].mean() / pre["fixed"].mean() - 1,
            normalised=norm[win.index].mean() / norm[pre.index].mean() - 1,
            pre_cv=pre["focus"].std() / pre["focus"].mean(), n_window=len(win),
            photons=last["photons"]))
    return pd.DataFrame(rows)


def quantify() -> None:
    """Measure all accepted picks and write ``traces.csv`` and ``spines.csv``."""
    fields = pd.read_csv(OUT_DIR / "fields.csv")
    picks = load_picks()
    picks.to_csv(OUT_DIR / "picks_all.csv", index=False)
    rows = []
    for field_id, one in picks[picks["kept"]].groupby("field_id"):
        rows += measure_field(load_field(field_id), one)
    traces = pd.DataFrame(rows)
    inside = traces["peak_slice"].between(1, traces["n_slices"] - 2)
    traces["ok"] = (inside & (traces["track_r"] >= MIN_TRACK_R) & traces["focus"].notna()
                    & (traces["brightness"] >= MIN_FIELD_BRIGHTNESS)
                    & (traces["head_offset"] <= MAX_HEAD_OFFSET))
    for row in traces[traces["head_offset"] > MAX_HEAD_OFFSET].drop_duplicates(
            ["field_id", "spine"]).itertuples():
        print(f"left out, no head at the centre of the ROI: {row.field_id} spine {row.spine}")
    meta = fields[["field_id", "session", "condition", "buffer", "field"]]
    traces.merge(meta, on="field_id").to_csv(OUT_DIR / "traces.csv", index=False)
    spines = (picks[picks["kept"]].merge(summarise(traces), on=["field_id", "spine"])
              .merge(meta, on="field_id"))
    spines.to_csv(OUT_DIR / "spines.csv", index=False)
    print("picked", int(picks["kept"].sum()), "of", len(picks), "| agreement",
          round(float((picks["rater_A"] == picks["rater_B"]).mean()), 3))
    print("frames kept", round(float(traces["ok"].mean()), 3))
    use = spines[spines["usable"]]
    print(use.groupby(["buffer", "session"])[["single", "window", "fixed", "normalised"]]
          .agg(["size", "mean", "std"]).round(3).to_string())
    table = compare(use)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    print(table.round(4).to_string())


def compare(spines: pd.DataFrame, n_perm: int = 10000) -> pd.DataFrame:
    """Spread of each read-out in the two buffers.

    The test shuffles the buffer labels between whole fields, because spines of one field share
    everything. ``sd_ratio`` is 0 Mg over Mg.
    """
    from scipy import stats

    rng = np.random.default_rng(SEED)
    rows = []
    for name in ("single", "window", "fixed", "normalised"):
        d = spines.dropna(subset=[name])
        values = d[name].to_numpy(float)
        codes, fields = pd.factorize(d["field_id"])
        zero_field = d.groupby("field_id")["buffer"].first().reindex(fields).eq("0 Mg").to_numpy()

        def log_ratio(is_zero: np.ndarray) -> float:
            z = is_zero[codes]
            return float(np.log(values[z].std(ddof=1) / values[~z].std(ddof=1)))

        seen = log_ratio(zero_field)
        null = np.array([log_ratio(rng.permutation(zero_field)) for _ in range(n_perm)])
        z = zero_field[codes]
        rows.append(dict(
            readout=name, n_mg=int((~z).sum()), n_zero=int(z.sum()),
            fields_mg=int((~zero_field).sum()), fields_zero=int(zero_field.sum()),
            mean_mg=values[~z].mean(), mean_zero=values[z].mean(),
            sd_mg=values[~z].std(ddof=1), sd_zero=values[z].std(ddof=1),
            sd_ratio=np.exp(seen), p_perm=(1 + (np.abs(null) >= abs(seen)).sum()) / (n_perm + 1),
            p_brown_forsythe=stats.levene(values[z], values[~z], center="median").pvalue,
            over25_mg=(np.abs(values[~z]) > 0.25).mean(),
            over25_zero=(np.abs(values[z]) > 0.25).mean()))
    return pd.DataFrame(rows)


def first_frame(traces: pd.DataFrame) -> pd.DataFrame:
    """Change of every spine in its first frame after the neighbour was uncaged.

    Returns:
        One row per spine: ``first_min`` and ``first`` (over the mean of the last 3 pre frames,
        minus 1). Spines without a usable frame on either side are left out.
    """
    rows = []
    for (field_id, spine), t in traces[traces["ok"]].groupby(["field_id", "spine"]):
        t = t.sort_values("minute")
        pre, post = t[t["minute"] < 0].tail(3), t[t["minute"] > 0]
        if len(pre) < 3 or post.empty:
            continue
        rows.append(dict(field_id=field_id, spine=spine, session=t["session"].iloc[0],
                         buffer=t["buffer"].iloc[0], first_min=post["minute"].iloc[0],
                         first=post["focus"].iloc[0] / pre["focus"].mean() - 1))
    return pd.DataFrame(rows)


#: Conditions of Result 1, in the order they are shown.
CONDITIONS = ("0 Mg", "0.1 mM Mg", "0.1 mM Mg + FSK", "2 mM Mg")
#: Gap between two frames for the short-term read-out: the 0 Mg sessions have a frame every 7 min.
SHORT_LAG = (5.0, 10.0)
#: A frame counts as a swelling when it exceeds the spine's own median by this factor.
SWELL = 1.5


def short_term(traces: pd.DataFrame) -> pd.DataFrame:
    """Typical change of each spine between two frames 5-10 min apart.

    Every pair of frames with that gap is used, so the value does not depend on how often a field
    was imaged. It also catches swellings that are over long before the 30 min frame.

    Returns:
        One row per spine: ``short`` is the RMS change, as a fraction.
    """
    rows = []
    for (field_id, spine), t in traces[traces["ok"]].groupby(["field_id", "spine"]):
        t = t.sort_values("minute")
        m, v = t["minute"].to_numpy(), np.log(t["focus"].to_numpy())
        a, b = np.triu_indices(len(m), 1)
        inside = (m[b] - m[a] >= SHORT_LAG[0]) & (m[b] - m[a] < SHORT_LAG[1])
        if inside.any():
            rows.append(dict(field_id=field_id, spine=spine, n_pairs=int(inside.sum()),
                             short=float(np.exp(np.sqrt(((v[b] - v[a])[inside] ** 2).mean())) - 1)))
    return pd.DataFrame(rows)


def thinned(traces: pd.DataFrame) -> pd.DataFrame:
    """Swellings per spine after giving every spine the imaging times of the 0 Mg fields.

    Densely imaged spines have more chances to show a swelling. Each spine is therefore read only at
    the frames nearest to the times of one 0 Mg field; this is repeated for all 0 Mg fields.

    Returns:
        One row per spine: ``swells``, the share of the schedules in which at least one frame exceeds
        ``SWELL`` times the median, and ``cv``, the mean coefficient of variation.
    """
    used = traces[traces["ok"] & traces["minute"].between(-25, 40)]
    schedules = [np.unique(t["minute"]) for _, t in used[used["condition"] == "0 Mg"].groupby("field_id")]
    rows = []
    for (field_id, spine), t in used.groupby(["field_id", "spine"]):
        m, v = t["minute"].to_numpy(), t["focus"].to_numpy()
        own = [np.unique(m)] if t["condition"].iloc[0] == "0 Mg" else schedules
        picks = [v[np.unique([int(np.abs(m - one).argmin()) for one in times])] for times in own]
        rows.append(dict(field_id=field_id, spine=spine,
                         swells=float(np.mean([(p > SWELL * np.median(p)).any() for p in picks])),
                         cv=float(np.mean([p.std(ddof=1) / p.mean() for p in picks]))))
    return pd.DataFrame(rows)


def against_zero(spines: pd.DataFrame, name: str, spread: bool, n_perm: int = 10000) -> pd.DataFrame:
    """Each Mg condition against 0 Mg; condition labels are shuffled between whole fields.

    Args:
        spines: One row per spine with ``condition`` and ``field_id``.
        name: Column to compare.
        spread: Compare the SD (as a log ratio) instead of the mean.

    Returns:
        One row per condition: n, fields, value with a 95 % interval (fields resampled) and p.
    """
    rng = np.random.default_rng(SEED)

    def value(v: np.ndarray) -> float:
        return float(v.std(ddof=1) if spread else v.mean())

    def gap(a: np.ndarray, b: np.ndarray) -> float:
        return abs(np.log(value(a) / value(b))) if spread else abs(value(a) - value(b))

    d = spines.dropna(subset=[name])
    zero = d[d["condition"] == "0 Mg"]
    rows = []
    for condition in CONDITIONS:
        here = d[d["condition"] == condition]
        groups = [g.to_numpy(float) for _, g in here.groupby("field_id")[name]]
        draws = [value(np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]))
                 for _ in range(n_perm)]
        row = dict(condition=condition, n=len(here), fields=len(groups), value=value(here[name].to_numpy()),
                   low=np.percentile(draws, 2.5), high=np.percentile(draws, 97.5), p=np.nan)
        if condition != "0 Mg":
            both = pd.concat([zero, here])
            values = both[name].to_numpy(float)
            codes, fields = pd.factorize(both["field_id"])
            label = (both.groupby("field_id")["condition"].first().reindex(fields) == "0 Mg").to_numpy()
            seen = gap(values[label[codes]], values[~label[codes]])
            null = []
            for _ in range(n_perm):
                z = rng.permutation(label)[codes]
                if min(z.sum(), (~z).sum()) > 2:
                    null.append(gap(values[z], values[~z]))
            row["p"] = (1 + (np.array(null) >= seen - 1e-12).sum()) / (len(null) + 1)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    {"prepare": prepare, "sheets": sheets, "quantify": quantify}[sys.argv[1]]()
