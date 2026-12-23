"""OneNote-ready HTML note: example sets of the AI (Sonnet) ROI redraw vs RESPAN and manual ROIs.

Usage:
    python make_case_note.py <out_dir>

Sections (all sets come from the three Sonnet runs of the 20261117 auto1 session):
    A. 10 sets Sonnet did not exclude (random, seed 20261210).
    B. 10 sets Sonnet excluded (random, seed 20261210).
    C. 10 sets where RESPAN failed and the experimenter drew the ROI by hand, but Sonnet could draw
       one (human-edited sets Sonnet kept; the 10 with the largest RESPAN-to-human distance).
    D1/D2. Among the human-edited sets Sonnet kept: the 5 whose Sonnet quantification is closest to
       the manual one and the 5 that deviate most, with images and F/F0 time courses.

Quantification here is the mean aligned-TIFF intensity inside the Spine ROI (post mean / pre mean),
computed the same way for the RESPAN ROI (first backup of the sandbox mask), the manual ROI
(``manual_reference``) and the final Sonnet ROI. Nothing is written into the original session.
"""
from __future__ import annotations

import base64
import glob
import html
import io
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from set_review_api import roi_geometry_2d  # noqa: E402

RUN_ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy")
SELECTION = RUN_ROOT / "ai_roi_confident_all" / "set_selection.csv"
SEED = 20261210
COLORS = {"RESPAN": "#ff8c00", "Manual": "#00a000", "Sonnet": "#e00000"}


def load_table() -> pd.DataFrame:
    """One row per set: run/batch location, kind, exclusions, reason, confidence."""
    sel = pd.read_csv(SELECTION)
    sel["set"] = sel["group"].str.rstrip("_") + " s" + sel["set_label"].astype(str)
    parts = []
    for run in ["sonnet_rest", "sonnet100", "sonnet40"]:
        name = "summary.csv" if run == "sonnet_rest" else f"{run}_summary.csv"
        frame = pd.read_csv(RUN_ROOT / run / name)
        frame["run"] = run
        parts.append(frame[["run", "set", "kind", "human_reject", "sonnet_reject", "reject_reason", "dist_auto_px"]])
    summ = pd.concat(parts).drop_duplicates("set", keep="first")
    return sel.merge(summ, on=["set", "run"], how="inner")


def load_set(row) -> dict:
    """Image stack, masks (RESPAN, manual, Sonnet), phases and times of one set."""
    folder = RUN_ROOT / row.run / row.batch / "tif"
    stem = f"{row.group}_{float(row.set_label):.1f}_after_align_full"
    sp_ai = tifffile.imread(str(folder / f"{stem}_Spine_roi_mask.tif")) > 0
    baks = sorted(glob.glob(str(folder / f"{stem}_Spine_roi_mask.bak_api_*.tif")))
    sp_auto = tifffile.imread(baks[0]) > 0 if baks else sp_ai
    sh_baks = sorted(glob.glob(str(folder / f"{stem}_DendriticShaft_roi_mask.bak_api_*.tif")))
    sh_auto = tifffile.imread(sh_baks[0]) > 0 if sh_baks else tifffile.imread(str(folder / f"{stem}_DendriticShaft_roi_mask.tif")) > 0
    manual_path = RUN_ROOT / row.run / "manual_reference" / f"{stem}_Spine_roi_mask_manual_reference.tif"
    sp_h = tifffile.imread(str(manual_path)) > 0 if manual_path.exists() else None
    info = pd.read_csv(folder / f"{stem}_frame_info.csv")
    return {
        "img": tifffile.imread(str(folder / f"{stem}.tif")).astype(float),
        "masks": {"RESPAN": sp_auto, "Manual": sp_h, "Sonnet": sp_ai},
        "shaft": sh_auto,
        "phases": [str(p).lower() for p in info["phase"]],
        "minutes": (info["elapsed_time_sec"].to_numpy(float) / 60.0),
    }


def trace(data: dict, key: str) -> tuple[np.ndarray, float]:
    """Per-frame ROI mean intensity divided by the pre mean, and post/pre."""
    mask = data["masks"][key]
    img = data["img"]
    vals = np.array([img[t][mask[t]].mean() if mask[t].any() else np.nan for t in range(len(img))])
    pre = [i for i, p in enumerate(data["phases"]) if p == "pre"]
    post = [i for i, p in enumerate(data["phases"]) if p == "post"]
    f0 = np.nanmean(vals[pre])
    return vals / f0, float(np.nanmean(vals[post]) / f0)


def to_b64(fig, dpi: int = 80) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def case_figure(data: dict, keys: list[str], with_graph: bool) -> tuple[str, dict]:
    """Crops (one row per ROI source, pre / early post / late post) and optional F/F0 graph."""
    phases = data["phases"]
    pre = [i for i, p in enumerate(phases) if p == "pre"]
    post = [i for i, p in enumerate(phases) if p == "post"]
    frames = [pre[-1], post[0], post[-1]]
    ref = data["masks"]["Manual"] if data["masks"]["Manual"] is not None else data["masks"]["RESPAN"]
    geo = roi_geometry_2d(ref[pre[0]])
    if geo["centroid_y"] is None:
        geo = roi_geometry_2d(data["masks"]["Sonnet"][pre[0]])
    half = 15
    img = data["img"]
    y0 = int(np.clip(round(geo["centroid_y"]) - half, 0, img.shape[1] - 2 * half))
    x0 = int(np.clip(round(geo["centroid_x"]) - half, 0, img.shape[2] - 2 * half))
    ys, xs = slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half)
    values = {}
    traces = {}
    for key in keys:
        traces[key], values[key] = trace(data, key)
    ratios = [1, 1, 1] + ([0.55, 1.1, 1.1, 1.1] if with_graph else [])
    fig = plt.figure(figsize=(1.45 * 3 + (4.3 if with_graph else 0), 1.45 * len(keys) + 0.3))
    grid = fig.add_gridspec(len(keys), len(ratios), width_ratios=ratios, wspace=0.05, hspace=0.05)
    for r, key in enumerate(keys):
        for c, t in enumerate(frames):
            ax = fig.add_subplot(grid[r, c])
            crop = img[t][ys, xs]
            ax.imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.7), interpolation="nearest")
            for mask, color in ((data["shaft"], "cyan"), (data["masks"][key], COLORS[key])):
                if mask[t][ys, xs].any():
                    ax.contour(mask[t][ys, xs].astype(float), levels=[0.5], colors=color, linewidths=1.1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(["last pre", "first post", "last post"][c], fontsize=7)
            if c == 0:
                ax.set_ylabel(key, fontsize=8, color=COLORS[key])
    if with_graph:
        ax = fig.add_subplot(grid[:, 4:])
        minutes = data["minutes"]
        for key in keys:
            keep = [i for i, p in enumerate(phases) if p in ("pre", "post")]  # drop uncaging frames
            ax.plot(minutes[keep], traces[key][keep], "-o", ms=2.5, lw=1.1, color=COLORS[key],
                    label=f"{key} (post/pre {values[key]:.2f})")
        edge = (minutes[pre[-1]] + minutes[post[0]]) / 2
        ax.axvline(edge, color="0.6", ls="--", lw=0.8)
        ax.axhline(1, color="0.85", lw=0.7)
        ax.set_xlabel("Elapsed time (min)", fontsize=8)
        ax.set_ylabel("Spine intensity / pre mean", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    return to_b64(fig), values


def card(title: str, body_html: str, image: str) -> str:
    return (f'<div style="margin:0 0 14px 0"><p style="margin:0"><b>{html.escape(title)}</b></p>'
            f'<img src="data:image/png;base64,{image}"><br>{body_html}</div>')


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = load_table()
    kept = table[~table["ai_rejected"]]
    edited = kept[(kept["kind"] == "edited") & ~kept["human_reject"]].copy()
    vals = {}
    for row in edited.itertuples():
        data = load_set(row)
        vals[row.set] = {k: trace(data, k)[1] for k in ("RESPAN", "Manual", "Sonnet")}
    edited["manual"] = edited["set"].map(lambda s: vals[s]["Manual"])
    edited["sonnet"] = edited["set"].map(lambda s: vals[s]["Sonnet"])
    edited["respan"] = edited["set"].map(lambda s: vals[s]["RESPAN"])
    edited["absdiff"] = (edited["sonnet"] - edited["manual"]).abs()
    d_close = edited.nsmallest(5, "absdiff")
    d_far = edited.nlargest(5, "absdiff")
    c_sets = edited.nlargest(10, "dist_auto_px")
    rng = np.random.default_rng(SEED)
    used = set(c_sets["set"]) | set(d_close["set"]) | set(d_far["set"])
    pool_a = kept[~kept["set"].isin(used)]
    a_sets = pool_a.iloc[rng.choice(len(pool_a), 10, replace=False)]
    pool_b = table[table["ai_rejected"]]
    b_sets = pool_b.iloc[rng.choice(len(pool_b), 10, replace=False)]

    sections = []
    summary_rows = []

    def numbers(row) -> str:
        return (f"RESPAN {row.respan:.2f} / Manual {row.manual:.2f} / Sonnet {row.sonnet:.2f} "
                f"(|Sonnet - Manual| = {row.absdiff:.2f}); RESPAN-to-manual centre distance {row.dist_auto_px:.1f} px; "
                f"Sonnet confidence: {row.confidence}")

    def full_cards(frame: pd.DataFrame, graph: bool) -> str:
        cards = []
        for row in frame.itertuples():
            data = load_set(row)
            image, _ = case_figure(data, ["RESPAN", "Manual", "Sonnet"], graph)
            cards.append(card(row.set, f"<p style='margin:0;font-size:9pt'>{numbers(row)}</p>", image))
            summary_rows.append(dict(section="D" if graph else "C", set=row.set, respan=row.respan,
                                     manual=row.manual, sonnet=row.sonnet, absdiff=row.absdiff,
                                     dist_auto_px=row.dist_auto_px, confidence=row.confidence))
        return "".join(cards)

    cards_a = []
    for row in a_sets.itertuples():
        data = load_set(row)
        image, vv = case_figure(data, ["Sonnet"], False)
        extra = ""
        if data["masks"]["Manual"] is not None and not row.human_reject:
            extra = f" Manual post/pre {trace(data, 'Manual')[1]:.2f}."
        cards_a.append(card(row.set, f"<p style='margin:0;font-size:9pt'>Sonnet post/pre {vv['Sonnet']:.2f}.{extra} "
                                     f"Confidence: {row.confidence}. Kind: {row.kind}.</p>", image))
        summary_rows.append(dict(section="A", set=row.set, sonnet=vv["Sonnet"], confidence=row.confidence))
    cards_b = []
    for row in b_sets.itertuples():
        data = load_set(row)
        data["masks"]["Sonnet"] = data["masks"]["RESPAN"]
        image, _ = case_figure(data, ["RESPAN"], False)
        human = "excluded by the experimenter" if row.human_reject else "kept by the experimenter"
        cards_b.append(card(row.set, f"<p style='margin:0;font-size:9pt'>Sonnet excluded; {human}. "
                                     f"Reason (Sonnet): {html.escape(str(row.reject_reason))}</p>", image))
        summary_rows.append(dict(section="B", set=row.set, reason=row.reject_reason, human_reject=row.human_reject))

    css = "body{font-family:Arial;font-size:10pt}img{max-width:760px}"
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Sonnet ROI examples 20261117</title>
<style>{css}</style></head><body>
<h2>20261117 NMDAR-antagonist session: Sonnet-drawn Spine ROIs, example sets</h2>
<p><b>Written for the experimenter (OneNote). Interpretations are labelled "AI interpretation (Claude)".</b></p>
<ul>
<li>ROI colours: orange = RESPAN (automatic), green = manual (experimenter), red = Sonnet (AI); cyan = DendriticShaft ROI.
Crops are 30 x 30 px around the spine: last pre frame, first post frame, last post frame.</li>
<li>Values = mean Spine intensity in the ROI, post mean / pre mean, from the aligned TIFF (same computation for all three ROI sources).</li>
<li>Sets: {len(table)} sets drawn or excluded by Sonnet; {int(table['ai_rejected'].sum())} excluded by Sonnet, {len(kept)} kept.
Of the kept sets, {len(edited)} were redrawn by hand by the experimenter (RESPAN was wrong) and not excluded by the experimenter.</li>
<li>Selection: A and B are random (seed {SEED}); C = the 10 manually redrawn sets with the largest RESPAN-to-manual centre distance;
D = among the {len(edited)} manually redrawn sets Sonnet kept, the 5 with the smallest and the 5 with the largest |Sonnet - Manual|.</li></ul>
<h3>A. Sets Sonnet did not exclude (10, random)</h3>{''.join(cards_a)}
<h3>B. Sets Sonnet excluded (10, random)</h3><p>Image shows the RESPAN (starting) ROI that Sonnet declined to use.</p>{''.join(cards_b)}
<h3>C. RESPAN failed, drawn by hand, but Sonnet could draw an ROI (10)</h3>{full_cards(c_sets, False)}
<h3>D1. Sonnet quantification very close to manual (5)</h3>{full_cards(d_close, True)}
<h3>D2. Sonnet quantification deviates from manual (5)</h3>{full_cards(d_far, True)}
<h3>Files</h3><p><code>{html.escape(str(out))}</code></p>
</body></html>"""
    (out / "note_roi_cases.html").write_text(doc, encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(out / "note_roi_cases_values.csv", index=False)
    print(out / "note_roi_cases.html", f"{(out / 'note_roi_cases.html').stat().st_size / 1e6:.2f} MB")
    print(edited[["set", "respan", "manual", "sonnet", "absdiff", "dist_auto_px"]].sort_values("absdiff").round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
