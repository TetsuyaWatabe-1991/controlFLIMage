"""Blind review sheet for the proposed Spine ROI pipeline on held-out (unreviewed) sessions.

Pipeline under test (nothing is written next to the data's production files):
* proposed ROI   = current RESPAN tracking (respan_tracked_spine_roi) + shaft clearance with the
  set-level stable dendrite mask (shaft_clearance),
* alternative    = multi_spine_tracking (joint tracking, target from the .ini head, config A)
  + the same shaft clearance,
* QC flags       = alternative disagrees with the proposed ROI on a pre/post frame, ambiguous
  or missing target near the .ini head, no clear position off the shaft, many lost frames.

All flagged sets plus a random sample of unflagged sets are shuffled into one HTML sheet
without their flag status (blind). The experimenter marks each set; the sheet keeps the answers
in the browser (localStorage) and exports them as CSV. ``answer_key.csv`` (flags per set) is
written separately for scoring.

Outputs (data side):
    G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/heldout_review/
        all_sets.csv, answer_key.csv, review_sheet.html, tiles/*.png

Usage:
    python build_review_sheet.py
    python build_review_sheet.py --n-random 50 --seed 0
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

from classify_manual_roi_edits import (  # noqa: E402
    DEFAULT_OUT,
    HELD_OUT_SESSIONS,
    SMALL_MOVE_UM,
    best_shift,
    centroid,
    gui_dendrite,
    iter_session_sets,
    rebuild_set,
)
from evaluate_multi_spine_tracking import TRACKER_CONFIGS, apply_clearance, new_tracker_stack  # noqa: E402
from shaft_clearance import clearance_shift, stable_dendrite_mask  # noqa: E402

LOST_FRAMES_FLAG = 3  # old tracker lost the spine on at least this many pre/post frames
HALF = 22


# --------------------------------------------------------------------------- pure logic
def flag_reasons(qc: dict, n_disagree: int, n_no_solution: int, n_lost_old: int) -> list[str]:
    """QC reasons that send a set to human review (empty list = trust the proposed ROI)."""
    reasons = []
    if n_disagree > 0:
        reasons.append("tracker_disagree")
    if qc.get("ambiguous"):
        reasons.append("ambiguous_target")
    if qc.get("status") not in (None, "ok"):
        reasons.append(f"target_{qc.get('status')}")
    if n_no_solution > 0:
        reasons.append("no_clear_position")
    if n_lost_old >= LOST_FRAMES_FLAG:
        reasons.append("many_lost_frames")
    return reasons


def select_for_review(df: pd.DataFrame, n_random: int, seed: int) -> pd.DataFrame:
    """All flagged sets plus up to n_random unflagged ones, shuffled; adds review_id."""
    flagged = df[df.flagged]
    unflagged = df[~df.flagged]
    rnd = unflagged.sample(min(n_random, len(unflagged)), random_state=seed) if len(unflagged) else unflagged
    sel = pd.concat([flagged, rnd]).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    sel["review_id"] = [f"R{i + 1:03d}" for i in range(len(sel))]
    return sel


# --------------------------------------------------------------------------- per set
def analyse(session: Path, grp: str, sl: int, sdf: pd.DataFrame, tiff: Path, records: list) -> dict | None:
    """Proposed / alternative ROI stacks and QC for one set (None when not loadable)."""
    side = tiff.with_name(f"{tiff.stem}_Spine_roi_mask_source.json")
    meta = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
    rb = rebuild_set(sdf, records, session, tiff, source=meta.get("source"))
    if "error" in rb:
        return dict(error=rb["error"])
    import respan_tracked_spine_roi as rts

    src = rts.load_track_source(rb["rec"].flim_path, [session / "respan_track_queue", session / "respan_online_queue"])
    rb["src_dir_of"] = src["dir_of"]
    fi = rb["frame_info"]
    phases = [str(p).lower() for p in fi.phase]
    img = tifffile.imread(str(tiff)).astype(np.float32)
    img = img[None] if img.ndim == 2 else img
    n = min(len(rb["stack"]), len(fi), len(img))
    dend = [gui_dendrite(rb["dend"], rb["picks"].get(str(fi.filename.iloc[i]).lower()), fi.iloc[i], rb["stack"][i].shape)
            for i in range(n) if not phases[i].startswith("unc")]
    stable = stable_dendrite_mask(dend)
    proposed = apply_clearance(rb["stack"], stable, img, phases)
    alt, qc = new_tracker_stack(rb, TRACKER_CONFIGS["A"])
    alt = apply_clearance(alt, stable, img, phases) if alt is not None and len(alt) == len(proposed) else None
    disagree, no_sol, lost = [], 0, 0
    for i in range(n):
        if phases[i].startswith("unc"):
            continue
        _, _, st = clearance_shift(rb["stack"][i], stable, img[i])
        no_sol += st == "no_solution"
        pick = rb["picks"].get(str(fi.filename.iloc[i]).lower())
        lost += pick is None or pick.get("status") != "tracked"
        if alt is not None and not np.array_equal(alt[i], proposed[i]):
            dy, dx, _ = best_shift(proposed[i], alt[i])
            if np.hypot(dy, dx) * rb["xy_um"] > SMALL_MOVE_UM:
                disagree.append(i)
    reasons = flag_reasons(qc, len(disagree), no_sol, lost)
    last_pre = max((i for i in range(n) if phases[i] == "pre"), default=0)
    fr = fi.iloc[last_pre]
    unc = (float(rb["info"]["uncaging_y_pix"]) + int(fr.shift_y), float(rb["info"]["uncaging_x_pix"]) + int(fr.shift_x))
    return dict(rb=rb, img=img, phases=phases, n=n, proposed=proposed, alt=alt, stable=stable, disagree=disagree,
                reasons=reasons, qc=qc, n_no_solution=no_sol, n_lost_old=lost, unc_gui=unc)


def render_tile(a: dict, out_png: Path, title: str) -> None:
    """First pre, last pre, and up to 4 post frames (disagreeing ones first)."""
    phases, n = a["phases"], a["n"]
    pre = [i for i in range(n) if phases[i] == "pre"]
    post = [i for i in range(n) if phases[i] == "post"]
    dis_post = [i for i in a["disagree"] if phases[i] == "post"]
    rest = [i for i in np.linspace(0, len(post) - 1, num=min(4, len(post))).round().astype(int)] if post else []
    post_sel = list(dict.fromkeys(dis_post[:4] + [post[k] for k in rest]))[:4]
    frames = list(dict.fromkeys(([pre[0]] if pre else []) + ([pre[-1]] if len(pre) > 1 else []) + sorted(post_sel)))
    fig, axes = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 2.9), squeeze=False)
    cy, cx = centroid(a["proposed"][frames[0]])
    if not np.isfinite(cy):  # empty ROI on that frame: centre on the uncaging point
        cy, cx = a["unc_gui"]
    shaft = a["rb"]["shaft"]
    for ax, t in zip(axes[0], frames):
        h, w = a["img"][t].shape
        y0 = int(np.clip(round(cy) - HALF, 0, max(0, h - 2 * HALF)))
        x0 = int(np.clip(round(cx) - HALF, 0, max(0, w - 2 * HALF)))
        sl = (slice(y0, y0 + 2 * HALF), slice(x0, x0 + 2 * HALF))
        im = a["img"][t][sl]
        lo, hi = np.percentile(im, [1, 99.7])
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        layers = []
        if a["stable"] is not None:
            layers.append((a["stable"], "dodgerblue", 0.7))
        if shaft is not None and t < len(shaft):
            layers.append((shaft[t] > 0, "cyan", 0.6))
        layers.append((a["proposed"][t], "red", 1.3))
        if a["alt"] is not None and t in a["disagree"]:
            layers.append((a["alt"][t], "magenta", 1.1))
        for mask, color, lw in layers:
            c = np.asarray(mask, float)[sl]
            if c.any():
                ax.contour(c, levels=[0.5], colors=color, linewidths=lw)
        if phases[t] == "pre":
            ax.plot(a["unc_gui"][1] - x0, a["unc_gui"][0] - y0, "x", color="yellow", ms=7, mew=1.6)
        ax.set_title(f"#{t} {phases[t]}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


# --------------------------------------------------------------------------- sheet
SHEET_JS = r"""
const KEY = 'roi_review_heldout_v1';
let ans = {};
try { ans = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { ans = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} count(); }
function count() {
  const n = Object.values(ans).filter(a => a.verdict).length;
  document.getElementById('progress').textContent = n + ' / ' + document.querySelectorAll('.set').length + ' answered';
}
function pick(id, v) {
  ans[id] = ans[id] || {}; ans[id].verdict = v; save();
  document.querySelectorAll('#' + id + ' button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
}
function note(id, el) { ans[id] = ans[id] || {}; ans[id].note = el.value; save(); }
function exportCsv() {
  const rows = [['review_id', 'verdict', 'note']];
  document.querySelectorAll('.set').forEach(s => {
    const a = ans[s.id] || {};
    rows.push([s.id, a.verdict || '', (a.note || '').replace(/"/g, '""')]);
  });
  const csv = rows.map(r => r.map(x => '"' + x + '"').join(',')).join('\n');
  const blob = new Blob([csv], {type: 'text/csv'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob); link.download = 'review_answers.csv'; link.click();
}
window.addEventListener('load', () => {
  document.querySelectorAll('.set').forEach(s => {
    const a = ans[s.id] || {};
    if (a.verdict) pick(s.id, a.verdict);
    if (a.note) s.querySelector('textarea').value = a.note;
  });
  count();
});
"""

VERDICTS = [
    ("ok", "OK - red is fine"),
    ("alt_better", "Magenta is better"),
    ("other_spine", "Wrong spine"),
    ("fix_position", "Right spine, fix position / shaft"),
    ("exclude", "Exclude set"),
    ("unsure", "Unsure"),
]


def write_sheet(sel: pd.DataFrame, tiles: Path, out_html: Path) -> None:
    items = []
    for r in sel.itertuples():
        png = tiles / f"{r.review_id}.png"
        if not png.exists():
            continue
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        buttons = "".join(f'<button data-v="{v}" onclick="pick(\'{r.review_id}\', \'{v}\')">{html.escape(t)}</button>'
                          for v, t in VERDICTS)
        items.append(f"""<div class="set" id="{r.review_id}">
<h3>{r.review_id}</h3><img src="data:image/png;base64,{b64}" alt="{r.review_id}">
<div class="btns">{buttons}</div>
<textarea placeholder="Note (optional)" oninput="note('{r.review_id}', this)"></textarea></div>""")
    css = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1400px;margin:20px auto;padding:0 16px;background:#fff;color:#222}
.set{border:1px solid #ddd;border-radius:6px;padding:10px;margin:14px 0;background:#fafafa}
.set img{max-width:100%;height:auto;border:1px solid #ccc}
.btns button{margin:4px 6px 4px 0;padding:6px 10px;border:1px solid #999;border-radius:4px;background:#fff;cursor:pointer}
.btns button.on{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
textarea{width:100%;height:36px;margin-top:4px}
.top{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}
.legend{background:#eef4ff;padding:8px 10px;border-radius:4px;font-size:14px}"""
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ROI review (held-out)</title>
<style>{css}</style></head><body>
<div class="top"><b>Held-out ROI review</b> &middot; <span id="progress"></span>
&middot; <button onclick="exportCsv()">Export CSV</button></div>
<p>Prepared by Claude (AI). Sets are shuffled; flagged and randomly sampled unflagged sets are mixed (blind).
Answers are kept in this browser until exported; export the CSV when done.</p>
<div class="legend"><b>Colours:</b> <span style="color:#d00">red</span> = proposed Spine ROI (current tracking + shaft clearance),
<span style="color:#c0c">magenta</span> = alternative ROI from the multi-spine tracker (drawn only on frames where it differs),
<span style="color:#09b">cyan</span> = DendriticShaft ROI, <span style="color:#27f">blue</span> = set-level RESPAN dendrite,
<span style="color:#b90">yellow &times;</span> = uncaging point (pre frames).</div>
{''.join(items)}
<script>{SHEET_JS}</script></body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sessions", nargs="*", default=HELD_OUT_SESSIONS)
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT, "heldout_review"))
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    tiles = out / "tiles"
    out.mkdir(parents=True, exist_ok=True)
    rows = []  # no per-set cache: image stacks of all sets do not fit in memory
    for s in args.sessions:
        session, t0, k = Path(s), time.time(), 0
        for grp, sl, sdf, tiff, records in iter_session_sets(session):
            if tiff is None:
                continue
            key = (str(session), grp, sl)
            try:
                a = analyse(session, grp, sl, sdf, tiff, records)
            except Exception as exc:  # noqa: BLE001
                a = dict(error=repr(exc))
            if a is None or "error" in a:
                rows.append(dict(session=str(session), group=grp, set_label=sl, error=(a or {}).get("error", ""),
                                 flagged=True, reasons="load_error"))
                continue
            rows.append(dict(session=str(session), group=grp, set_label=sl, error="", flagged=bool(a["reasons"]),
                             reasons=";".join(a["reasons"]), n_disagree=len(a["disagree"]),
                             n_no_solution=a["n_no_solution"], n_lost_old=a["n_lost_old"],
                             **{f"qc_{kk}": vv for kk, vv in a["qc"].items()}))
            del a
            k += 1
        print(f"{s}: {k} sets, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_sets.csv", index=False)
    ok = df[df.error == ""]
    print(f"sets {len(df)}, loadable {len(ok)}, flagged {int(ok.flagged.sum())}")
    print(ok.reasons.str.split(";").explode().value_counts().to_string())
    sel = select_for_review(ok, args.n_random, args.seed)
    want = {(r.session, r.group, int(r.set_label)): r.review_id for r in sel.itertuples()}
    for s in sorted({r.session for r in sel.itertuples()}):  # second pass: only the selected sets
        for grp, sl, sdf, tiff, records in iter_session_sets(Path(s)):
            rid = want.get((str(Path(s)), grp, sl))
            if rid is None or tiff is None:
                continue
            try:
                a = analyse(Path(s), grp, sl, sdf, tiff, records)
                render_tile(a, tiles / f"{rid}.png", rid)
            except Exception as exc:  # noqa: BLE001
                print(f"  {rid}: tile failed: {exc!r}", flush=True)
        print(f"tiles done for {s}", flush=True)
    sel.to_csv(out / "answer_key.csv", index=False)
    write_sheet(sel, tiles, out / "review_sheet.html")
    print(f"review sets {len(sel)} (flagged {int(sel.flagged.sum())}, random unflagged {int((~sel.flagged).sum())})")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
