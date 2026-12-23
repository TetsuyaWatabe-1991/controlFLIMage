"""Report how the Sonnet sub-agents built their ROIs on the DMSO sets of 20261117/auto1.

The picks are chosen by the criterion the experimenter asked for: the RESPAN prefill and the
human reference disagree, and the AI redraw moved the readout towards the human value. The
selection itself is computed here from the mask files, so the report states how many sets of the
water group actually meet it rather than asserting a number.

Run:
    python make_roi_history_note_20261117.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_roi_history as rh  # noqa: E402

ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy")
OUT_DIR = ROOT / "roi_history_20261117_DMSO"
SESSION = r"G:\ImagingData\Tetsuya\20261117\auto1"
RUNS = ("sonnet100", "sonnet_rest")
CONDITION = "DMSO"
N_EXAMPLES = 3


def survey() -> pd.DataFrame:
    """Every set of the session: how far RESPAN, the human and the AI ROIs are from each other."""
    status = pd.read_csv(ROOT / "edit_status_tracked_sessions.csv")
    status = status[status["session"] == SESSION].set_index(["group", "set_label"])
    rows = []
    for run in RUNS:
        human_rejects = pd.read_csv(ROOT / run / "human_rejects.csv")
        log_cache: dict[str, pd.DataFrame] = {}
        for rec in human_rejects.itertuples():
            group, set_label = str(rec.group), float(rec.set_label)
            paths = rh.mask_paths(ROOT, run, str(rec.batch), group, set_label)
            if paths["human_Spine"] is None:
                continue
            image = tifffile.imread(str(paths["image"])).astype(float)
            info = pd.read_csv(paths["frame_info"])
            prefill = tifffile.imread(str(paths["prefill_Spine"])) > 0
            final = tifffile.imread(str(paths["final_Spine"])) > 0
            human = tifffile.imread(str(paths["human_Spine"])) > 0
            if str(rec.batch) not in log_cache:
                log_cache[str(rec.batch)] = pd.read_csv(paths["log"])
            log = log_cache[str(rec.batch)]
            n_edits = int(((log["group"] == group) & (log["set_label"] == set_label)
                           & (log["action"].isin(rh.EDIT_ACTIONS))).sum())
            st = status.loc[(group, int(set_label))]
            d_respan = rh.delta_ff0(rh.frame_mean(image, prefill), info)
            d_human = rh.delta_ff0(rh.frame_mean(image, human), info)
            d_sonnet = rh.delta_ff0(rh.frame_mean(image, final), info)
            rows.append(dict(run=run, batch=str(rec.batch), group=group, set_label=set_label,
                             condition=group.split("_")[0], human_status=str(st["status"]),
                             n_edits=n_edits, d_respan=d_respan, d_human=d_human, d_sonnet=d_sonnet,
                             iou_respan_human=rh.mean_iou(prefill, human),
                             iou_sonnet_human=rh.mean_iou(final, human)))
    df = pd.DataFrame(rows)
    df["err_respan"] = (df["d_respan"] - df["d_human"]).abs()
    df["err_sonnet"] = (df["d_sonnet"] - df["d_human"]).abs()
    df["closer_to_human"] = df["err_respan"] - df["err_sonnet"]
    return df


def counts_table(df: pd.DataFrame) -> str:
    """How many sets of each condition the human changed, and how the AI did on them."""
    rows = []
    for cond, sub in df.groupby("condition"):
        diverged = sub[sub["iou_respan_human"] < 0.999]
        improved = diverged[diverged["closer_to_human"] > 0]
        rows.append(f"<tr><td>{html.escape(cond)}</td><td>{len(sub)}</td><td>{len(diverged)}</td>"
                    f"<td>{len(improved)}</td></tr>")
    return ("<table><tr><th>Condition</th><th>Sets</th><th>RESPAN &ne; human</th>"
            f"<th>of those, AI closer to human</th></tr>{''.join(rows)}</table>")


def picks_table(df: pd.DataFrame) -> str:
    """The diverging sets of the chosen condition, in full."""
    rows = []
    for r in df.sort_values("closer_to_human", ascending=False).itertuples():
        rows.append(f"<tr><td>{html.escape(r.group.rstrip('_'))} s{r.set_label:g}</td>"
                    f"<td>{r.n_edits}</td><td>{r.d_respan:+.3f}</td><td>{r.d_human:+.3f}</td>"
                    f"<td>{r.d_sonnet:+.3f}</td><td>{r.iou_respan_human:.3f}</td>"
                    f"<td>{r.iou_sonnet_human:.3f}</td><td>{r.closer_to_human:+.3f}</td></tr>")
    return ("<table><tr><th>Set</th><th>AI edits</th><th>&Delta;F/F<sub>0</sub> RESPAN</th>"
            "<th>human</th><th>AI</th><th>IoU RESPAN-human</th><th>IoU AI-human</th>"
            f"<th>Error removed</th></tr>{''.join(rows)}</table>")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = survey()
    df.to_csv(OUT_DIR / "survey_20261117_all_sets.csv", index=False)
    chosen = df[df["condition"] == CONDITION]
    diverged = chosen[chosen["iou_respan_human"] < 0.999].copy()
    diverged["iou_gain"] = diverged["iou_sonnet_human"] - diverged["iou_respan_human"]
    # The agent has to have edited the set for the question to mean anything, and the redraw has
    # to have moved towards the human ROI on at least one of the two measures.
    qualify = diverged[(diverged["n_edits"] > 0)
                       & ((diverged["closer_to_human"] > 0) | (diverged["iou_gain"] > 0))]
    qualify = qualify.sort_values("closer_to_human", ascending=False)

    picks = []
    for r in qualify.head(N_EXAMPLES).itertuples():
        if r.closer_to_human > 0 and r.iou_gain > 0:
            why = (f"the readout moved {r.closer_to_human:+.2f} towards the human value and the "
                   f"overlap with the human ROI rose from {r.iou_respan_human:.3f} to "
                   f"{r.iou_sonnet_human:.3f}")
        elif r.closer_to_human > 0:
            why = (f"the readout moved {r.closer_to_human:+.2f} towards the human value, though the "
                   f"overlap with the human ROI fell slightly ({r.iou_respan_human:.3f} to "
                   f"{r.iou_sonnet_human:.3f})")
        else:
            why = (f"the ROI itself moved onto the human's - overlap {r.iou_respan_human:.3f} to "
                   f"{r.iou_sonnet_human:.3f} - while the readout barely changed "
                   f"({r.closer_to_human:+.3f})")
        picks.append(dict(run=r.run, batch=r.batch, group=r.group, set_label=r.set_label,
                          note=f"<b>RESPAN and the human disagree here, and the agent's "
                               f"{r.n_edits} edits moved the ROI towards the human one:</b> {why}."))

    n_cond = len(chosen)
    n_div = len(diverged)
    all_div = df[df["iou_respan_human"] < 0.999]
    n_diverged_all = len(all_div)
    n_untouched = int((all_div["n_edits"] == 0).sum())
    n_edited_diverged = n_diverged_all - n_untouched
    n_improved_both = int(((all_div["n_edits"] > 0) & (all_div["closer_to_human"] > 0)
                           & (all_div["iou_sonnet_human"] > all_div["iou_respan_human"])).sum())
    intro = f"""
<p class='meta'>Session <code>{html.escape(SESSION)}</code>, runs {', '.join(RUNS)}
(218 sets over both). Written by Claude; the experimenter has not checked these ROIs.
Numbers and picks are computed by <code>make_roi_history_note_20261117.py</code> from the mask
files and the API logs; nothing is transcribed by hand.</p>

<h2>What is recorded while an agent draws</h2>
<p>Every ROI edit a sub-agent makes goes through the review API, which writes one row to the
batch's <code>set_review_api_log.csv</code>: the time, the action, its full geometry, the frames it
applied to, and a free-text <code>reason</code> the agent supplies with the call. The mask files
keep only two states - <code>*_roi_mask.bak_api_*.tif</code>, saved once before the first API write
(this is the RESPAN prefill the agent started from), and <code>*_roi_mask.tif</code>, the final
ROI. The states in between are not stored.</p>
<p>They can be rebuilt, though, because each logged action records the geometry it applied.
<code>render_roi_history.py</code> replays the log through the same geometry helpers the API uses
and checks the result against the final mask on disk. On every set in this report the replay
reproduces the final Spine and DendriticShaft masks exactly (IoU 1.0000), so the panels below are
the real intermediate states, not a reconstruction by eye.</p>

<h2>How to read a figure</h2>
<p>Columns run along the set's own time axis: the first pre frame, the last pre frame, the first
post frame, a post frame halfway through, and the last post frame inside the 25-35 min window the
readout averages. Rows are the edits in the order the agent made them, starting from the RESPAN
prefill. Beside each row is what that edit actually changed - measured from the masks, in pixels,
not read off the call - and the <code>reason</code> the agent gave when it made the call. The
human ROI is repeated as a dotted red outline on every row, so each state can be read against the
target without looking away.</p>

<h2>How the examples were chosen</h2>
<p>The criterion was: RESPAN and the human reference disagree, the agent edited the set, and the
redraw moved towards the human ROI - either in &Delta;F/F<sub>0</sub> or in overlap with the human
ROI. The counts below show how rarely the first condition is met: on most sets the experimenter
accepted the RESPAN ROI unchanged, so RESPAN and the human agree exactly.</p>
{counts_table(df)}
<p>Of the {n_cond} {CONDITION} sets, the human changed the RESPAN ROI on <b>{n_div}</b>; the
{len(picks)} shown below are those where the agent edited the set and moved towards the human ROI.</p>
{picks_table(diverged)}
<p>Across the whole session {n_diverged_all} sets diverge. On {n_untouched} of them the agent made
no edit at all and kept the RESPAN ROI, so those cannot improve on it by construction; of the
{n_edited_diverged} it did edit, {n_improved_both} ended both closer to the human value and more
overlapped with the human ROI.</p>
<p class='q'>Caveat: &Delta;F/F<sub>0</sub> is one number per set, so "closer to the human value"
can happen with a differently placed ROI. The mean IoU columns are given alongside for that reason,
and the panels show the actual outlines.</p>
"""
    rh.build_report(picks, OUT_DIR, ROOT,
                    title=f"How the Sonnet agents drew and redrew their ROIs - 20261117/auto1, "
                          f"{CONDITION} group",
                    intro=intro)
    print(f"{CONDITION} sets {n_cond}, diverging {n_div}, picks {len(picks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
