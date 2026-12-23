"""Review tiles for the manual Spine ROI edit categories of classify_manual_roi_edits.py.

For each selected set one PNG row shows the first pre, the last pre, and the post frames
the annotator moved most, cropped around the spine on the GUI TIFF:
red = auto (RESPAN-tracked) ROI, lime = manual ROI, cyan = DendriticShaft ROI,
yellow dot = RESPAN spine the tracker followed, white dots = other RESPAN spines,
magenta x = uncaging point (pre frames). The title gives the frame category and move.

Outputs go next to the classification results:
    <out>/examples/<category>/<session>__<group>_<set>.png

Usage:
    python render_roi_edit_examples.py
    python render_roi_edit_examples.py --categories large_other wrong_site --per-category 40
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

from classify_manual_roi_edits import (  # noqa: E402
    DEFAULT_OUT,
    _gui_dets,
    _read_stack,
    centroid,
    iter_session_sets,
    rebuild_set,
)

HALF = 22  # crop half size in px


def _crop(a: np.ndarray, cy: float, cx: float) -> tuple[np.ndarray, int, int]:
    h, w = a.shape[-2:]
    y0 = int(np.clip(round(cy) - HALF, 0, max(0, h - 2 * HALF)))
    x0 = int(np.clip(round(cx) - HALF, 0, max(0, w - 2 * HALF)))
    return a[..., y0:y0 + 2 * HALF, x0:x0 + 2 * HALF], y0, x0


def pick_frames(pf_set: pd.DataFrame, n_post: int = 4) -> list[int]:
    """First pre, last pre, and the post frames with the largest manual move."""
    pre = pf_set[pf_set.phase == "pre"].frame.tolist()
    post = pf_set[pf_set.phase == "post"].sort_values("move_um", ascending=False).frame.tolist()
    chosen = ([pre[0]] if pre else []) + ([pre[-1]] if len(pre) > 1 else []) + sorted(post[:n_post])
    return list(dict.fromkeys(chosen))


def render_set(set_row: pd.Series, pf_set: pd.DataFrame, out_png: Path) -> None:
    session = Path(set_row.session)
    target = None
    for grp, sl, sdf, tiff, records in iter_session_sets(session):
        if grp == set_row.group and sl == int(set_row.set_label) and tiff is not None:
            target = (sdf, tiff, records)
            break
    if target is None:
        return
    sdf, tiff, records = target
    source = getattr(set_row, "prefill_source", None)
    rb = rebuild_set(sdf, records, session, tiff, source=None if pd.isna(source) else source)
    if "error" in rb:
        return
    img = tifffile.imread(str(tiff)).astype(np.float32)
    manual = _read_stack(tiff.with_name(f"{tiff.stem}_Spine_roi_mask.tif"))
    auto, shaft, fi = rb["stack"], rb["shaft"], rb["frame_info"]
    frames = pick_frames(pf_set)
    if not frames:
        return
    by_frame = pf_set.set_index("frame")
    fig, axes = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 3.0), squeeze=False)
    cy, cx = centroid(manual[frames[0]])
    for ax, t in zip(axes[0], frames):
        fr = fi.iloc[t]
        im, y0, x0 = _crop(img[t], cy, cx)
        lo, hi = np.percentile(im, [1, 99.7])
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        for mask, color in ((auto[t], "red"), (manual[t], "lime")):
            ax.contour(_crop(mask.astype(float), cy, cx)[0], levels=[0.5], colors=color, linewidths=1.0)
        if shaft is not None and t < len(shaft):
            ax.contour(_crop(shaft[t].astype(float), cy, cx)[0], levels=[0.5], colors="cyan", linewidths=0.7)
        pick = rb["picks"].get(str(fr.filename).lower())
        dets, tgt = _gui_dets(pick, rb["rows"], fr)
        for i, (dy, dx) in enumerate(dets):
            ax.plot(dx - x0, dy - y0, "o", ms=3.5 if i == tgt else 2.5,
                    color="yellow" if i == tgt else "white", mec="black", mew=0.4)
        if str(fr.phase).lower() == "pre":
            uy = float(rb["info"]["uncaging_y_pix"]) + int(fr.shift_y)
            ux = float(rb["info"]["uncaging_x_pix"]) + int(fr.shift_x)
            ax.plot(ux - x0, uy - y0, "x", color="magenta", ms=6, mew=1.5)
        row = by_frame.loc[t] if t in by_frame.index else None
        cat = row.category if row is not None else ""
        mv = f"{row.move_um:.2f}um" if row is not None else ""
        st = row.status if row is not None else ""
        ax.set_title(f"#{t} {fr.phase} {st}\n{cat} {mv}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{session.parent.name}/{session.name}  {set_row.group} set {set_row.set_label}  "
                 f"[{set_row.category}] redrawn={set_row.shape_redrawn} "
                 f"area x{set_row.area_ratio_manual_auto:.2f} reject={set_row.reject}", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--categories", nargs="*", default=None, help="default: every category")
    ap.add_argument("--per-category", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-contains", default=None,
                    help="only sets whose prefill_source contains this text (e.g. d0 = current version)")
    ap.add_argument("--subdir", default="examples")
    args = ap.parse_args()
    out = Path(args.out)
    ps = pd.read_csv(out / "per_set.csv")
    pf = pd.read_csv(out / "per_frame.csv")
    ps = ps[ps.category != "rebuild_failed"]
    if args.source_contains:
        ps = ps[ps.prefill_source.astype(str).str.contains(args.source_contains, regex=False)]
    cats = args.categories or sorted(ps.category.unique())
    for cat in cats:
        sub = ps[ps.category == cat]
        if len(sub) > args.per_category:
            sub = sub.sample(args.per_category, random_state=args.seed)
        print(f"{cat}: {len(sub)} sets", flush=True)
        for r in sub.itertuples():
            key = (pf.session == r.session) & (pf.group == r.group) & (pf.set_label == r.set_label)
            sess = Path(r.session)
            name = f"{sess.parent.name}_{sess.name}__{r.group}_{r.set_label}.png"
            try:
                render_set(pd.Series(r._asdict()), pf[key], out / args.subdir / cat / name)
            except Exception as exc:  # noqa: BLE001
                print(f"  {name}: {exc!r}")
    print(f"saved to {out / args.subdir}")


if __name__ == "__main__":
    main()
