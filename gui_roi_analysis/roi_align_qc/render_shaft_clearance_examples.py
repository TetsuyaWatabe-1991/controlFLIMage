"""Review tiles for the shaft-clearance rule (evaluate_shaft_clearance.py results).

Groups (one PNG per set, frames where the rule disagrees with the annotator):
* ``accepted_moved_m0``  - unedited (accepted) sets that the rule without margin moves > limit.
* ``accepted_moved_m1``  - unedited sets moved > limit only with the 1 px margin.
* ``shaft_away_short``   - edited shaft_away sets where the no-margin rule stays short of the manual ROI.

Colours: red = auto ROI, orange = rule (no margin), magenta = rule (1 px margin),
lime = manual ROI (drawn only when it differs from the auto ROI), blue = RESPAN dendrite,
cyan = DendriticShaft ROI. Title: frame, phase, manual / rule moves in um.

Usage:
    python render_shaft_clearance_examples.py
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
from scipy.ndimage import binary_dilation  # noqa: E402

from classify_manual_roi_edits import (  # noqa: E402
    DEFAULT_OUT,
    SMALL_MOVE_UM,
    _read_stack,
    centroid,
    gui_dendrite,
    iter_session_sets,
    rebuild_set,
)
from shaft_clearance import int_shift  # noqa: E402

HALF = 20


def _crop(a: np.ndarray, cy: float, cx: float) -> tuple[np.ndarray, int, int]:
    h, w = a.shape[-2:]
    y0 = int(np.clip(round(cy) - HALF, 0, max(0, h - 2 * HALF)))
    x0 = int(np.clip(round(cx) - HALF, 0, max(0, w - 2 * HALF)))
    return a[..., y0:y0 + 2 * HALF, x0:x0 + 2 * HALF], y0, x0


def render(set_key: tuple[str, str, int], rows: pd.DataFrame, out_png: Path, title: str) -> None:
    session = Path(set_key[0])
    for grp, sl, sdf, tiff, records in iter_session_sets(session):
        if grp == set_key[1] and sl == set_key[2] and tiff is not None:
            break
    else:
        return
    import json

    meta = json.loads(tiff.with_name(f"{tiff.stem}_Spine_roi_mask_source.json").read_text(encoding="utf-8"))
    rb = rebuild_set(sdf, records, session, tiff, source=meta.get("source"))
    if "error" in rb:
        return
    img = tifffile.imread(str(tiff)).astype(np.float32)
    manual = _read_stack(tiff.with_name(f"{tiff.stem}_Spine_roi_mask.tif"))
    auto, shaft, fi = rb["stack"], rb["shaft"], rb["frame_info"]
    frames = rows.sort_values("frame").frame.tolist()[:6]
    fig, axes = plt.subplots(1, len(frames), figsize=(2.7 * len(frames), 3.1), squeeze=False)
    for ax, t in zip(axes[0], frames):
        r = rows[rows.frame == t].iloc[0]
        fr = fi.iloc[t]
        cy, cx = centroid(auto[t])
        im, y0, x0 = _crop(img[t], cy, cx)
        lo, hi = np.percentile(im, [1, 99.7])
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        pick = rb["picks"].get(str(fr.filename).lower())
        dend = gui_dendrite(rb["dend"], pick, fr, auto[t].shape)
        layers = []
        if dend is not None:
            layers.append((dend, "dodgerblue", 0.8))
        if shaft is not None and t < len(shaft):
            layers.append((shaft[t] > 0, "cyan", 0.6))
        layers.append((auto[t], "red", 1.2))
        layers.append((int_shift(auto[t], int(r.dendrite_dy), int(r.dendrite_dx)), "orange", 1.0))
        layers.append((int_shift(auto[t], int(r.dendrite_m1_dy), int(r.dendrite_m1_dx)), "magenta", 1.0))
        if not np.array_equal(auto[t], manual[t] > 0):
            layers.append((manual[t] > 0, "lime", 1.2))
        for mask, color, lw in layers:
            c = _crop(mask.astype(float), cy, cx)[0]
            if c.any():
                ax.contour(c, levels=[0.5], colors=color, linewidths=lw)
        ax.set_title(f"#{t} {r.phase}\nman {r.man_move_um:.2f} m0 {r.dendrite_move_um:.2f} "
                     f"m1 {r.dendrite_m1_move_um:.2f}um", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT, "shaft_clearance"))
    ap.add_argument("--max-sets", type=int, default=40)
    args = ap.parse_args()
    out = Path(args.out)
    pf = pd.read_csv(out / "per_frame.csv")
    pf = pf[~pf.reject]
    acc = pf[~pf.edited]
    groups = {
        "accepted_moved_m0": acc[acc.dendrite_err_um > SMALL_MOVE_UM],
        "accepted_moved_m1": acc[(acc.dendrite_m1_err_um > SMALL_MOVE_UM) & (acc.dendrite_err_um <= SMALL_MOVE_UM)],
        "shaft_away_short": pf[(pf.category == "shaft_away") & (pf.dendrite_err_um > SMALL_MOVE_UM)
                               & (pf.dendrite_move_um < pf.man_move_um)],
    }
    for name, sub in groups.items():
        keys = list(sub.groupby(["session", "group", "set_label"]).groups.keys())[: args.max_sets]
        print(f"{name}: {len(keys)} sets", flush=True)
        for key in keys:
            rows = sub[(sub.session == key[0]) & (sub.group == key[1]) & (sub.set_label == key[2])]
            sess = Path(key[0])
            png = out / "examples" / name / f"{sess.parent.name}_{sess.name}__{key[1]}_{key[2]}.png"
            title = f"{sess.parent.name}/{sess.name} {key[1]} set {key[2]} [{name}]"
            try:
                render((key[0], key[1], int(key[2])), rows, png, title)
            except Exception as exc:  # noqa: BLE001
                print(f"  {png.name}: {exc!r}")
    print(f"saved to {out / 'examples'}")


if __name__ == "__main__":
    main()
