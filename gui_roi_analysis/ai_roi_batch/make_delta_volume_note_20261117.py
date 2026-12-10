"""OneNote-ready HTML note: delta spine volume with auto, human and Sonnet Spine ROIs (20261117/auto1).

Usage:
    python make_delta_volume_note_20261117.py [--dir DIR]

Reads the outputs of ``compare_delta_volume_20261117.py`` in DIR (delta_volume_per_set.csv,
delta_volume_stats.csv and the two PNGs) and writes DIR/note_delta_volume_human_auto_sonnet_20261117.html
with the figures embedded, so the page can be pasted into OneNote as one piece.
"""
from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path(r"G:\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy\delta_volume_human_auto_sonnet_20261117")
SCRIPT_DIR = r"C:\Users\yasudalab\Documents\Tetsuya_GIT\controlFLIMage\gui_roi_analysis\ai_roi_batch"

CSS = """body{font-family:Calibri,Segoe UI,Arial,sans-serif;max-width:1000px;margin:20px auto;padding:0 14px;
color:#222;line-height:1.45;font-size:14px}
h1{font-size:20px} h2{font-size:16.5px;margin-top:22px;border-bottom:1px solid #ddd} h3{font-size:14.5px;margin:14px 0 4px}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0} td,th{border:1px solid #bbb;padding:3px 7px;text-align:left}
th{background:#eee} img{max-width:100%;border:1px solid #ddd}
.ai{background:#f1ecff;border-left:4px solid #7a5cff;padding:6px 9px;margin:6px 0}
.note{color:#555;font-size:12.5px}"""


def img_tag(p: Path) -> str:
    return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, escape=True, float_format=lambda v: f"{v:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    D = Path(ap.parse_args().dir)
    per = pd.read_csv(D / "delta_volume_per_set.csv")
    st = pd.read_csv(D / "delta_volume_stats.csv").set_index("panel")
    kept = per[~per["human_reject"]]
    n_all, n_hrej, n_srej = len(per), int(per["human_reject"].sum()), int(per["sonnet_reject"].sum())
    n_edit = int((kept["human_status"] == "edited").sum())
    n_both_rej = int((per["human_reject"] & per["sonnet_reject"]).sum())
    n_kept_srej = int(kept["sonnet_reject"].sum())
    edit_srej = kept[(kept["human_status"] == "edited") & kept["sonnet_reject"]]["set"].tolist()

    def row(key: str) -> pd.Series:
        return st.loc[[k for k in st.index if k.startswith(key)][0]]

    a_all = row("Human vs Auto: all")
    a_red = row("Human vs Auto: only")
    s_all = row("Human vs Sonnet")
    a_176 = row("Auto vs human on the Sonnet-kept")
    a_20 = row("Auto vs human, human-redrawn")
    s_20 = row("Sonnet vs human, human-redrawn")
    s_acc = row("Sonnet vs human, human kept")

    def stat_table(items: list[tuple[str, pd.Series]]) -> str:
        return table(pd.DataFrame([dict(Comparison=n, n=int(r["n"]), **{"Pearson r": r["pearson_r"], "Slope": r["slope"],
                                       "Mean |diff|": r["mean_abs_diff"], "Median |diff|": r["median_abs_diff"]})
                                   for n, r in items]))

    cs = pd.read_csv(D / "delta_volume_by_condition_summary.csv")
    cs["cell"] = [f"{m:.2f} \u00b1 {sd:.2f} (n = {n})" for m, sd, n in zip(cs["mean"], cs["sd"], cs["n"])]
    methods = ["Auto only", "Auto + human", "Sonnet only", "Sonnet, confident"]
    conds = list(dict.fromkeys(cs["condition"]))
    cond_table = cs.pivot(index="condition", columns="method", values="cell").reindex(conds)[methods].reset_index()
    cond_table = cond_table.rename(columns={"condition": "Condition"})
    cond_table.columns.name = None
    mean = cs.pivot(index="condition", columns="method", values="mean")
    pairs = [("Water", "AP5"), ("Water", "CPP"), ("DMSO", "MK801"), ("DMSO", "Gavestinel")]
    diff_table = pd.DataFrame([{"Vehicle - drug": f"{v} - {d}", **{m: round(mean.loc[v, m] - mean.loc[d, m], 3)
                                                                    for m in methods}} for v, d in pairs])
    red = pd.read_csv(D / "delta_volume_human_redrawn_sets.csv")
    red = red.assign(**{"|Auto - human|": (red.d_auto - red.d_human).abs(),
                        "|Sonnet - human|": (red.d_sonnet - red.d_human).abs()}).sort_values("|Auto - human|", ascending=False)
    red = red.rename(columns={"set": "Set", "condition": "Condition", "d_auto": "Auto", "d_human": "Human",
                              "d_sonnet": "Sonnet"})

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>20261117 delta spine volume: auto vs human vs Sonnet ROI</title><style>{CSS}</style></head><body>
<h1>20261117/auto1: delta spine volume with auto, human and Sonnet Spine ROIs</h1>
<p class="ai">Analysis and text prepared by Claude (AI, Anthropic) at the experimenter's request (2026-12-10).
Measured values are unlabelled; interpretations are labelled "AI interpretation (Claude)" and have not been
confirmed by the experimenter.</p>

<h2>Background</h2>
<p>Spine ROIs of the uncaging sessions are first placed automatically (RESPAN-tracked prefill, "auto") and then
checked by the experimenter, who either keeps the auto ROI, redraws it, or excludes the set. Claude Sonnet sub-agents
redrew the Spine and DendriticShaft ROIs of every set of this session from the auto prefill, without seeing the
experimenter's edits or exclusions (runs <code>sonnet100</code> and <code>sonnet_rest</code>, 218 sets; the 40 sets of the
earlier <code>sonnet40</code> run were redrawn in <code>sonnet100</code>, whose result is used). An earlier note compared the drug groups
with these AI ROIs (<code>note_20261117_NMDARi_AIroi.html</code>); this note asks how close the per-set values are.</p>

<h2>Aim</h2>
<p>Compare the per-set delta spine volume obtained with the human ROI against the auto ROI and against the Sonnet ROI.
Ideally the correlation with the human value is 1.</p>

<h2>Method</h2>
<h3>Sample</h3>
<ul>
<li>Session: <code>G:\\ImagingData\\Tetsuya\\20261117\\auto1</code> (high-magnification positions, files named
<code>&lt;drug&gt;_&lt;well&gt;_pos1__highmag_&lt;n&gt;</code>).</li>
<li>Slices (Daily report 20261117): B6 wild-type slice culture prepared 2026-10-13 ("APV culture");
AAV tdTomato + GCaMP6s ("AAV tdT GC6s") on 2026-10-21; imaged 2026-11-17 (35 days in culture, 27 days after AAV).</li>
<li>Imaging buffer (notebook text): "E4 buffer MNI with 2CA 5mM".</li>
<li>Drug wells (notebook) and file prefixes (number in the file name = slice number):
<table><tr><th>Well</th><th>Treatment</th><th>File prefix</th><th>Slice numbers</th></tr>
<tr><td>A1</td><td>water</td><td>water_</td><td>3, 4, 7, 8, 9</td></tr>
<tr><td>A2</td><td>AP5 80 uM</td><td>AP5_</td><td>10, 12, 13, 14</td></tr>
<tr><td>A3</td><td>CPP (Cayman) 10 uM</td><td>CPP_</td><td>16, 17, 18, 21</td></tr>
<tr><td>B1</td><td>DMSO 0.1%</td><td>DMSO_</td><td>22, 23, 24, 25</td></tr>
<tr><td>B2</td><td>MK801 40 uM</td><td>MK801_</td><td>29, 31, 32, 33, 34, 35</td></tr>
<tr><td>B3</td><td>Gavestinel 10 uM</td><td>Gave_</td><td>36, 37, 38, 40</td></tr></table>
Water is the vehicle of AP5 and CPP; DMSO of MK801 and Gavestinel (as in the earlier 20261117 note).
Incubation time before imaging: not in the notebook text.</li>
<li>Stimulation (FLIM header of all 218 uncaging files, identical): 30 pulses, train interval 512 ms (1.95 Hz),
pulse width 6 ms, 4 mW (confirmed by the experimenter; header power setting 66).</li>
</ul>
<h3>ROIs</h3>
<ul>
<li><b>Auto</b>: RESPAN-tracked Spine ROI prefill (the ROI the experimenter started from).</li>
<li><b>Human</b>: the experimenter's final Spine ROI. Per <code>edit_status_tracked_sessions.csv</code>, {n_edit} of the
{len(kept)} kept sets were redrawn ("edited"); in the others the human ROI is identical to the auto ROI (checked mask by
mask: no mismatch).</li>
<li><b>Sonnet</b>: Spine circle ROI (one radius on all frames) drawn by Sonnet sub-agents through the set-review API.</li>
</ul>
<h3>Value</h3>
<p>Delta spine volume = (mean Ch2 intensity in the Spine ROI over post frames 25-35 min after uncaging) / (mean over
pre frames) - 1, as in <code>ltp_group_analysis.py</code> (time zero = first uncaging frame; all post frames after 25 min
if none fall in the window). All three values were computed the same way from the same aligned TIFF, so they differ
only by the ROI. Check: the human-ROI values reproduce the session's FLIM quantification exactly (r = 1.000, largest
difference 1e-7, n = 211).</p>
<h3>Sets</h3>
<p>{n_all} sets. The experimenter excluded {n_hrej}; these are left out of every comparison. Sonnet excluded {n_srej}
({n_both_rej} of them also excluded by the experimenter, {n_kept_srej} kept by the experimenter); Sonnet-excluded sets
are left out of the Sonnet comparisons. Statistics: Pearson r, least-squares slope (human on x-ROI), mean and median
absolute difference.</p>

<h2>Results</h2>
<h3>1. Human vs auto, all sets and redrawn sets only; human vs Sonnet</h3>
{img_tag(D / "delta_volume_human_vs_auto_sonnet.png")}
{stat_table([("Human vs auto, all kept sets (includes sets where the human kept the auto ROI)", a_all),
             ("Human vs auto, only sets the human redrew", a_red),
             ("Human vs Sonnet, kept sets, Sonnet-excluded sets left out", s_all)])}
<p><b>Same sets for both methods:</b></p>
{stat_table([("Human vs auto on the {0} Sonnet-kept sets".format(int(a_176['n'])), a_176),
             ("Human vs Sonnet on the same sets", s_all),
             ("Human vs Sonnet, sets where the human kept the auto ROI", s_acc)])}
<p><b>Result.</b> Including the sets the human accepted unchanged, human vs auto gives r = {a_all['pearson_r']:.3f}
(slope {a_all['slope']:.2f}) with a median absolute difference of 0, because {len(kept) - n_edit} of {len(kept)} points lie
exactly on the identity line. Restricted to the {n_edit} redrawn sets, r falls to {a_red['pearson_r']:.3f}
(slope {a_red['slope']:.2f}, mean |diff| {a_red['mean_abs_diff']:.3f}). Human vs Sonnet gives
r = {s_all['pearson_r']:.3f} (slope {s_all['slope']:.2f}) on {int(s_all['n'])} sets; on the same sets auto gives
r = {a_176['pearson_r']:.3f}. On the {int(s_acc['n'])} sets where the human kept the auto ROI, Sonnet moved the value by
{s_acc['mean_abs_diff']:.3f} on average (r = {s_acc['pearson_r']:.3f}).</p>
<p class="ai"><b>AI interpretation (Claude):</b> the auto ROI is either exactly right (accepted) or, in a small number of
sets, badly wrong; a few large auto errors (auto values 4.33, 2.71, 1.99 against human 1.16, 0.47, 0.00) pull its
correlation down. Sonnet removes most of those large errors, which is why its r is higher, but it also adds small
scatter (about 0.12) to sets the human judged fine. Its mean absolute difference over all sets is therefore larger
than auto's, even though its correlation is better.</p>

<h3>2. Only the sets where the human ROI differs from the auto ROI</h3>
{img_tag(D / "delta_volume_human_redrawn_sets_sonnet.png")}
{stat_table([("Human vs auto", a_20), ("Human vs Sonnet", s_20)])}
<p>{len(edit_srej)} of the {n_edit} redrawn sets were excluded by Sonnet and are not shown: {html.escape(", ".join(edit_srej))}.</p>
{table(red)}
<p><b>Result.</b> On the {int(s_20['n'])} redrawn sets that Sonnet kept, r rises from {a_20['pearson_r']:.3f} (auto) to
{s_20['pearson_r']:.3f} (Sonnet), and the mean absolute difference falls from {a_20['mean_abs_diff']:.3f} to
{s_20['mean_abs_diff']:.3f}. Large auto errors corrected by Sonnet: AP5_12 hm5 s1 (auto -0.24, Sonnet 1.15, human 1.11),
DMSO_22 hm2 s1 (-0.15, 0.75, 0.91), AP5_10 hm1 s0 (1.99, 0.19, 0.00). Remaining large differences: AP5_13 hm2 s0
(auto 4.33, Sonnet 0.55, human 1.16) and water_7 hm6 s1 (Sonnet 0.08, same as auto, human 0.58).</p>
<p class="ai"><b>AI interpretation (Claude):</b> on the sets the experimenter had to fix, Sonnet reproduces the
experimenter's value much better than the auto ROI does. It does not fix every case (water_7 unchanged, AP5_13
over-corrected), and it avoided part of the hardest sets by excluding them (7 of 27, including MK801_33, where the auto
ROI was on a neighbouring spine). The r = {s_20['pearson_r']:.2f} therefore applies to the sets Sonnet chose to keep.</p>

<h3>3. Each condition quantified four ways</h3>
<p>Complete pipelines, each with its own set exclusion: <b>Auto only</b> = auto ROI on every set (no
exclusion); <b>Auto + human</b> = the experimenter's reviewed ROIs and exclusions (the standard analysis);
<b>Sonnet only</b> = Sonnet ROIs and Sonnet exclusions, without human review; <b>Sonnet, confident</b> = Sonnet only,
additionally dropping the sets Sonnet rated low confidence itself (ratings containing "low": low, low-medium,
medium-low; same selection as the earlier 20261117 note, <code>ai_roi_confident_all\\set_selection.csv</code>).
Bars: mean \u00b1 SD.</p>
{img_tag(D / "delta_volume_by_condition_swarm.png")}
<p><b>Mean \u00b1 SD (n)</b></p>
{table(cond_table)}
<p><b>Difference of means, vehicle - drug</b></p>
{table(diff_table)}
<p><b>Result.</b> The vehicle groups hardly change between the pipelines (water 0.59-0.71, DMSO 0.64-0.67).
In the antagonist groups, Auto only has the largest SD (AP5 0.81, caused by single sets at 4.33 and 1.99) and the two
Sonnet pipelines the smallest (AP5 0.31-0.32, CPP 0.33-0.34, MK801 0.14, Gavestinel 0.15). Sonnet means in the
antagonist groups are lower than Auto + human by 0.04-0.10 (e.g. CPP 0.07-0.09 vs 0.17). Removing the low-confidence
sets changes the Sonnet means and SDs little (largest change: water 0.63 to 0.71) but halves n in MK801 (26 to 13) and
Gavestinel (20 to 12); the vehicle - drug differences become the largest of the four pipelines for three of the four pairs (0.56, 0.62, 0.77;
DMSO - Gavestinel 0.72 vs 0.73 for Sonnet only).</p>
<p class="ai"><b>AI interpretation (Claude):</b> the drug effects (vehicle - drug about 0.3-0.8) are much larger than
the changes caused by the choice of pipeline, so the conclusion "every antagonist blocks the volume increase" holds with
all four. Human review mainly removes the few large auto errors, which shrinks the SD (AP5 0.81 to 0.38) and makes the
AP5 and CPP differences larger. Sonnet tightens the SD further and gives larger vehicle - drug differences. Part of
that may come from its exclusions: it drops dim, hard-to-identify spines that are concentrated in MK801 and
Gavestinel, so its antagonist groups are smaller and may not be the same population as in the human analysis. The
confidence filter adds little accuracy (means and SDs almost unchanged) at the cost of half of the MK801 and
Gavestinel sets, so for these groups it mainly reduces statistical power.</p>

<h2>Assessment</h2>
<p class="ai"><b>AI interpretation (Claude):</b> neither method reaches r = 1 against the human ROI. Auto is exact when
it is right and unpredictable when it is wrong; Sonnet is close on almost every set it keeps (r = {s_all['pearson_r']:.2f},
slope {s_all['slope']:.2f}) but rarely exact. Part of Sonnet's residual scatter may be within the human's own
variability: the lab's repeatability test (20261012 B6_0908) found about 1.3 px between repeated manual ROIs, and
Sonnet's ROIs were mostly within a few pixels of the human ROIs. A repeat human drawing of these sets would show how
much of the 0.12 is "error" and how much is human-human variation; this was not measured here. Published studies of
manual versus automated spine quantification were not compared in this note (to be checked by the experimenter).
Practical reading: Sonnet is most useful as a second check that flags and corrects the minority of sets where the auto
ROI fails; using it on every set trades a few large errors for many small ones.</p>
<p class="note">Limitations: one session, one Sonnet run per set (run-to-run variability not measured); the human ROI is
treated as ground truth; Sonnet exclusions (35 sets the experimenter kept) are not evaluated here.</p>

<h2>Plan</h2>
<ul>
<li>The experimenter reviews the {n_kept_srej} sets Sonnet excluded but the experimenter kept, starting with the
{len(edit_srej)} redrawn ones, to see whether the exclusions are justified.</li>
<li>Test a hybrid rule: keep the auto ROI unless Sonnet moves it by more than a threshold (e.g. 2-3 px), to keep
Sonnet's corrections without its small scatter on good sets.</li>
<li>Repeat human drawing on a subset to measure the human-human variability of the delta spine volume.</li>
<li>Repeat Sonnet on the redrawn sets to measure run-to-run variability, and check the cases water_7 hm6 s1 and
AP5_13 hm2 s0.</li>
</ul>

<h2>Files</h2>
<ul>
<li>Per-set values: <code>{html.escape(str(D / "delta_volume_per_set.csv"))}</code></li>
<li>Statistics: <code>{html.escape(str(D / "delta_volume_stats.csv"))}</code></li>
<li>Per condition: <code>{html.escape(str(D / "delta_volume_by_condition_summary.csv"))}</code>,
<code>{html.escape(str(D / "delta_volume_by_condition_long.csv"))}</code></li>
<li>Redrawn sets: <code>{html.escape(str(D / "delta_volume_human_redrawn_sets.csv"))}</code></li>
<li>Code: <code>{SCRIPT_DIR}\\compare_delta_volume_20261117.py</code>,
<code>{SCRIPT_DIR}\\make_delta_volume_note_20261117.py</code></li>
</ul>
</body></html>"""
    out = D / "note_delta_volume_human_auto_sonnet_20261117.html"
    out.write_text(doc, encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
