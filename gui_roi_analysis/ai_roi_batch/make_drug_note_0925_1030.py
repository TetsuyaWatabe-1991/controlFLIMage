"""OneNote-ready HTML note for 20260925/auto1 and 20261030/auto2 (AI-drawn ROIs).

20261030/auto1 (cnt_gRNA, no drug) is left out of the note at the experimenter's request; its
quantification stays in ``ai_roi_quant_0925_1030/20261030_auto1_*``.

Usage:
    python make_drug_note_0925_1030.py

Reads the group-analysis outputs of ``20261210_0925_1030_AIroi_quant_summary.py`` and the well
map of the Cayman Kinase Screening Library (item 10505, Plate 1). Writes ``note_0925_1030.html`` (images embedded) and
``stats_0925_1030.csv`` plus the uncaging-distance tables into the same data-side folder. Nothing is written next to the code.
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from make_drug_note import LIBRARY_TEXT, holm, img, read_wells, stars, table_html

ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/ai_roi_quant_0925_1030")
RUN_ROOT = ROOT.parent
VALUE = "delta_FF0_intensity_ch2"
S25, S30A, S30B = "20260925_auto1", "20261030_auto1", "20261030_auto2"
RUN_OF = {S25: "sonnet_20260925", S30A: "sonnet_20261030a1", S30B: "sonnet_20261030a2"}
WELL_OF = {"Erlotinib (A4)": "A4", "Phthalazinone pyrazole (A6)": "A6", "Doramapimod (A3)": "A3", "Torin 1 (A8)": "A8"}
CONTROL_LABELS = {"DMSO": "DMSO (vehicle)", "U6 control": "U6 control (no drug)", "cnt_gRNA": "cnt_gRNA (no drug)"}


def load(session: str, variant: str) -> pd.DataFrame:
    """Per-set table at 4 mW with a plain condition label."""
    df = pd.read_csv(ROOT / f"{session}_{variant}" / "summary" / "summary_df.csv")
    df = df[df["uncaging_power_coherent_mW"].round(1) == 4.0].copy()
    df["label"] = df["condition"].str.split(",").str[0]
    return df


def stats_table(session: str, variant: str, wells: pd.DataFrame) -> pd.DataFrame:
    """Mean/SEM per condition; Mann-Whitney vs DMSO (Holm within the session) when DMSO exists."""
    df = load(session, variant)
    ref = df.loc[df["label"] == "DMSO", VALUE].dropna()
    rows = []
    for label, block in df.groupby("label"):
        v = block[VALUE].dropna()
        info = wells[wells["well"] == WELL_OF.get(label, "")]
        rows.append(dict(session=session, variant=variant, condition=label,
                         drug=info["drug"].iloc[0] if len(info) else CONTROL_LABELS.get(label, label),
                         target=info["target"].iloc[0] if len(info) else "-",
                         n=len(v), mean=v.mean(), sem=v.std(ddof=1) / np.sqrt(len(v)), median=v.median(),
                         p_vs_DMSO=(np.nan if label == "DMSO" or len(ref) == 0
                                    else stats.mannwhitneyu(v, ref, alternative="two-sided").pvalue)))
    out = pd.DataFrame(rows)
    mask = out["p_vs_DMSO"].notna()
    if mask.any():
        out.loc[mask, "p_holm"] = holm(list(out.loc[mask, "p_vs_DMSO"]))
        out.loc[mask, "sig"] = out.loc[mask, "p_holm"].map(stars)
    order = ["DMSO", "U6 control", "cnt_gRNA"]
    return out.sort_values("condition", key=lambda s: s.map(lambda x: (x not in order, order.index(x) if x in order else 0, x)))


def set_counts(session: str, variant: str) -> pd.Series:
    sel = pd.read_csv(ROOT / f"{session}_{variant}" / "set_selection.csv")
    return sel["reason"].value_counts()


def uncaging_distance(session: str) -> pd.DataFrame:
    """Distance (px) from the uncaging point to the Spine ROI centroid for each used set.

    The uncaging point is the median ``uncaging_display_x/y`` of the set's uncaging frames; the
    ROI centroid is the median over frames of the AI-drawn Spine mask in the sandbox.
    """
    import tifffile

    sel = pd.read_csv(ROOT / f"{session}_all" / "set_selection.csv")
    rows = []
    for batch, group, label in sel.loc[sel["used"], ["batch", "group", "set_label"]].itertuples(index=False):
        bdir = RUN_ROOT / RUN_OF[session] / batch
        pkl = pd.read_pickle(bdir / "combined_df_respan.pkl")
        unc = pkl[(pkl["group"] == group) & (pkl["nth_set_label"] == label) & (pkl["phase"] == "unc")]
        mask_path = bdir / "tif" / f"{group}_{float(label)}_after_align_full_Spine_roi_mask.tif"
        if unc["uncaging_display_x"].isna().all() or not mask_path.exists():
            continue
        frames = tifffile.imread(mask_path)
        frames = frames.reshape(-1, *frames.shape[-2:]) > 0
        cents = np.array([np.argwhere(f).mean(axis=0) for f in frames if f.any()])
        if not len(cents):
            continue
        cy, cx = np.median(cents, axis=0)
        rows.append(dict(group=group, set_label=float(label),
                         dist_px=float(np.hypot(cy - unc["uncaging_display_y"].median(),
                                                cx - unc["uncaging_display_x"].median()))))
    return pd.DataFrame(rows)


def distance_table(sessions: list[str]) -> pd.DataFrame:
    """Per session and condition: median distance, fraction > 5 px, and dF/F0 of sets within 6 px."""
    rows, per_set = [], []
    for session in sessions:
        dist = uncaging_distance(session)
        df = load(session, "all").merge(dist, on=["group", "set_label"]).dropna(subset=[VALUE])
        per_set.append(df[["group", "set_label", "label", "dist_px", VALUE]].assign(session=session))
        for label, block in [("all conditions", df)] + list(df.groupby("label")):
            near = block.loc[block["dist_px"] <= 6, VALUE]
            rows.append(dict(session=session, condition=label, n=len(block),
                             median_dist_px=block["dist_px"].median(),
                             frac_over_5px=(block["dist_px"] > 5).mean(),
                             n_within_6px=len(near), mean_dFF0_within_6px=near.mean()))
    pd.concat(per_set, ignore_index=True).to_csv(ROOT / "uncaging_distance_per_set_0925_1030.csv", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    wells = read_wells()
    sessions = [S25, S30B]  # S30A (cnt_gRNA) excluded from the note
    all_stats = pd.concat([stats_table(s, v, wells) for s in sessions for v in ("all", "confident")],
                          ignore_index=True)
    all_stats.to_csv(ROOT / "stats_0925_1030.csv", index=False)
    print(all_stats.to_string())
    for s in sessions:
        for v in ("all", "confident"):
            print(s, v, set_counts(s, v).to_dict())
    dist = distance_table(sessions)
    dist.to_csv(ROOT / "uncaging_distance_0925_1030.csv", index=False)
    print(dist.to_string())

    def row(session: str, cond: str, variant: str = "all") -> pd.Series:
        sub = all_stats[(all_stats["session"] == session) & (all_stats["variant"] == variant)
                        & (all_stats["condition"] == cond)]
        return sub.iloc[0]

    def fmt(session: str, cond: str, variant: str = "all") -> str:
        r = row(session, cond, variant)
        text = f"{r['mean']:.2f} &plusmn; {r['sem']:.2f} (n = {r['n']}"
        if not np.isnan(r["p_vs_DMSO"]):
            text += f"; Holm p = {r['p_holm']:.3f}, {r['sig']}"
        return text + ")"

    def n_sets(session: str, variant: str, reason: str) -> int:
        counts = set_counts(session, variant)
        return int(counts.get(reason, 0))

    def figures(session: str) -> str:
        folder = ROOT / f"{session}_all" / "summary"
        return (img(folder / "panel_intensity_lineplot_mean_sem_overlay_4mW.png",
                    f"{session}: mean +/- SEM time course (spine dF/F0, Ch2 intensity), 4 mW. "
                    "Legend n counts every set with a time course; points after 30 min rest on few sets.")
                + img(folder / "panel_intensity_swarmplot.png", f"{session}: dF/F0 per uncaged spine"))

    def stats_block(session: str, variant: str = "all") -> str:
        block = all_stats[(all_stats["session"] == session) & (all_stats["variant"] == variant)]
        return table_html(block, ["condition", "drug", "target", "n", "mean", "sem", "median", "p_vs_DMSO", "p_holm", "sig"],
                          ["Condition", "Drug", "Target", "n", "Mean dF/F0", "SEM", "Median", "p vs DMSO", "p (Holm)", "Sig."])

    def dist_row(session: str, cond: str = "all conditions") -> pd.Series:
        return dist[(dist["session"] == session) & (dist["condition"] == cond)].iloc[0]

    used_wells = wells[wells["well"].isin(["A4", "A6", "A3", "A8"])].copy()
    used_wells["session"] = used_wells["well"].map({"A4": "20260925/auto1", "A6": "20260925/auto1",
                                                    "A3": "20261030/auto2", "A8": "20261030/auto2"})
    d25, d30 = dist_row(S25), dist_row(S30B)
    dist_show = dist.copy()
    dist_show["frac_over_5px"] = (100 * dist_show["frac_over_5px"]).round(0).astype(int).astype(str) + " %"
    dist_html = table_html(dist_show, ["session", "condition", "n", "median_dist_px", "frac_over_5px",
                                       "n_within_6px", "mean_dFF0_within_6px"],
                           ["Session", "Condition", "n", "Median distance (px)", "Sets > 5 px",
                            "n within 6 px", "Mean dF/F0 within 6 px"])

    parts = [
        "<h1>Kinase-inhibitor screening on spine structural LTP, 2026-09-25 and 2026-10-30 (Plate 1)</h1>",
        "<p class='meta'>Inverted 2P-FLIM, glutamate uncaging (4 mW, 6 ms pulses, 30 pulses at about 2 Hz; 1.95 Hz in the "
        "file headers). Slice and drug details are taken from the Daily report pages 20260925 and 20261030 of the notebook. "
        "Spine ROIs drawn by Claude Sonnet sub-agents (AI); not checked by the experimenter. "
        "Companion note: <i>Kinase-inhibitor screening on spine structural LTP, 2026-10-31 to 11-03</i>.</p>",

        "<h2>Background</h2>",
        "<p>Structural LTP (sLTP) of single spines by two-photon glutamate uncaging depends on several kinase pathways. "
        "Plate 1 of the Cayman Kinase Screening Library (item 10505) is screened on the inverted system. An earlier run "
        "(notebook: <i>Drug 20250913, A3, A4</i>) tested Doramapimod (A3) and Erlotinib (A4) and found no difference from DMSO; "
        "the experimenter noted that the uncaging stimulus might be too strong. Session 20260925/auto1 was acquired with "
        "ASI TTL z-stacks, which displaced the z-stack images by about 1 um against the uncaging plane (about 6-8 px in the "
        "earlier offset analysis), so the uncaging point was often off the target spine. TTL z-stacks were stopped on 2026-10-01; "
        "the 20261030 sessions were acquired without them.</p>",

        "<h2>Aim</h2>",
        "<ul><li>Test whether Erlotinib (EGFR) and Phthalazinone pyrazole (Aurora A) change uncaging-induced spine enlargement "
        "compared with DMSO (20260925/auto1).</li>"
        "<li>Test whether Doramapimod (p38 MAPK) and Torin 1 (mTOR) change it compared with DMSO (20261030/auto2).</li></ul>",

        "<h2>Method</h2>",
        "<h3>Drugs (Cayman Kinase Screening Library, Plate 1)</h3>",
        f"<p>{LIBRARY_TEXT}</p>",
        table_html(used_wells.sort_values("well"), ["well", "drug", "item", "cas", "target", "description", "mw", "session"],
                   ["Well", "Drug", "Cayman item", "CAS", "Target", "Description", "Formula weight", "Session"]),
        "<h3>Slices, buffer and wells (from the Daily report)</h3>",
        "<p><b>20260925/auto1</b></p><ul>"
        "<li>Slices: prepared 2026-08-24 from WT animals; cultured with Tocris D-AP5 50 uM, Gavestinel 20 uM, or without "
        "(control). The page does not say which culture condition each imaged slice came from. 32 days in culture on the "
        "imaging day.</li>"
        "<li>Virus: applied 2026-08-31, FLEX-tdTomato and FLEX-GCaMP6s.</li>"
        "<li>Imaging buffer: E4 buffer prepared on 9/17, + 4 Ca + 1 TTX, no Mg (as written in the notebook).</li>"
        "<li>Wells (470 ul each): B1 DMSO 0.1 %; B2 A3 Doramapimod; B3 A4 Erlotinib; B4 A6 Phthalazinone pyrazole. "
        "Drugs added 1:1000 (0.47 ul per well), 10 uM final. Time 0 of the time axis is when the slice was put into the buffer.</li>"
        "<li>Slice health: neurons in the A3 and A4 wells died just after the slices were put into the buffer; the slices were "
        "replaced, and in the A3 well the neurons died again. Therefore there are no Doramapimod data in this session, and the "
        "Erlotinib data come from a replacement slice.</li></ul>"
        "<p><b>20261030/auto2</b></p><ul>"
        "<li>Wells B1-B3: slices infected on 2026-09-28 with AAV GCaMP6s and tdTomato (slice preparation date not on the page). "
        "B1 DMSO 0.1 %; B2 library well A3 (Doramapimod, Cayman 10460) 0.1 %; B3 library well A8 "
        "(Torin 1, Cayman 10997) 0.1 %. The page calls them a Tocris inhibitor set, but the item numbers are those of "
        "the Cayman library. A 1:1000 dilution gave 10 uM on 9/25; the final concentration is not stated for this day.</li>"
        "<li>Not analysed: well A4 (file prefix <code>U6cnt_</code>), a Cas9 slice prepared 2026-09-11 and infected on 09-15 "
        "with AAV FX-tdTomato-U6-cont, FX-GCaMP6s and CaMKII-Cre (control gRNA, no drug). Control-gRNA slices are left out of "
        "this note, as is 20261030/auto1 (the same control-gRNA condition).</li>"
        "<li>Buffer and addition time are not on the 20261030 page.</li></ul>",
        "<h3>Imaging and analysis</h3>",
        "<ul><li>Data: <code>G:\\ImagingData\\Tetsuya\\20260925\\auto1</code>, "
        "<code>G:\\ImagingData\\Tetsuya\\20261030\\auto2</code> (only read; all AI edits were made in working copies under "
        "<code>G:\\ImagingData\\Tetsuya\\_analysis\\roi_failure_taxonomy\\sonnet_20260925</code>, "
        "<code>...\\sonnet_20261030a2</code>).</li>"
        "<li>ROIs: Spine circle (one radius on all frames) and DendriticShaft rectangle redrawn by Sonnet sub-agents. "
        "20261030 started from the RESPAN tracking prefill. 20260925 has no RESPAN tracking queue, so its agents started from "
        "the automatic Spine masks of the session (<code>ai_roi_batch.py prepare --prefill-from-session</code>). "
        "The agents could exclude sets with no identifiable stimulated spine and reported a confidence per set.</li>"
        "<li>Quantity: spine dF/F0 of Ch2 intensity (mean post / mean pre minus 1), 4 mW sets only.</li>"
        "<li>Exclusions: AI-excluded sets (including automatic rejections the agent kept); pre-stimulus instability "
        "(max/min ratio above 1.5) by the pipeline. Variant <i>confident</i> also drops sets with low self-reported confidence.</li>"
        "<li>Uncaging distance: distance from the uncaging point (uncaging frames) to the centroid of the AI Spine ROI.</li>"
        "<li>Statistics: Mann-Whitney U against DMSO within each session, Holm-adjusted within the session.</li>"
        "<li>Scripts: <code>ForUse/temporal_use_1/20261210_0925_1030_AIroi_quant_summary.py</code>, "
        "<code>gui_roi_analysis/ai_roi_batch/make_drug_note_0925_1030.py</code>.</li></ul>",

        "<h2>Result</h2>",

        "<h3>Result 1. 20260925/auto1: Erlotinib (EGFR) and Phthalazinone pyrazole (Aurora A)</h3>",
        f"<p>Sets used {n_sets(S25, 'all', 'used')}, AI-excluded {n_sets(S25, 'all', 'ai_excluded')} of 196. "
        "Most exclusions were sets where the uncaging point lay on background, 8-20 px from any spine. "
        "Doramapimod (well B2) has no data because its neurons died (see Method).</p>",
        stats_block(S25), figures(S25),
        "<ul>"
        f"<li>DMSO: {fmt(S25, 'DMSO')}.</li>"
        f"<li>Erlotinib (A4): {fmt(S25, 'Erlotinib (A4)')}; smaller enlargement than DMSO.</li>"
        f"<li>Phthalazinone pyrazole (A6): {fmt(S25, 'Phthalazinone pyrazole (A6)')}; smaller enlargement than DMSO.</li>"
        "<li>Both drug groups are already lower at the first post time point (transient phase) and stay lower to 25-30 min.</li></ul>",
        "<h4>Assessment</h4>",
        "<p>AI interpretation (Claude): both inhibitors reduce sLTP in this session, but the session is the weakest of the "
        "screen: more than half of the sets had to be excluded, the remaining uncaging points are further from the spine "
        "than in 20261030 (Result 3), and with the confidence filter neither difference is significant (Result 4). "
        "The Erlotinib result also disagrees with the 2025-09 run (no effect), and the Erlotinib slice was a replacement in a "
        "well where the first slice died; poorer slice health is an alternative explanation for its smaller enlargement. "
        "Both are candidates to repeat, not hits.</p>",

        "<h3>Result 2. 20261030/auto2: Doramapimod (p38 MAPK) and Torin 1 (mTOR)</h3>",
        f"<p>Sets used {n_sets(S30B, 'all', 'used')}, AI-excluded {n_sets(S30B, 'all', 'ai_excluded')}.</p>",
        stats_block(S30B), figures(S30B),
        "<ul>"
        f"<li>DMSO: {fmt(S30B, 'DMSO')}.</li>"
        f"<li>Doramapimod (A3): {fmt(S30B, 'Doramapimod (A3)')}; numerically larger, not significant.</li>"
        f"<li>Torin 1 (A8): {fmt(S30B, 'Torin 1 (A8)')}; no difference.</li></ul>",
        "<h4>Assessment</h4>",
        "<p>AI interpretation (Claude): neither drug changes sLTP within about 30 min. Doramapimod again gives no "
        "reduction, in agreement with the 2025-09 run (on 9/25 it could not be tested because the slices died).</p>",

        "<h3>Result 3. Distance between uncaging point and AI Spine ROI</h3>",
        dist_html,
        "<h4>Assessment</h4>",
        f"<p>AI interpretation (Claude): in 20260925 the uncaging point is further from the chosen spine (median "
        f"{d25['median_dist_px']:.1f} px vs {d30['median_dist_px']:.1f} px in 20261030/auto2; "
        f"{100 * d25['frac_over_5px']:.0f} % vs {100 * d30['frac_over_5px']:.0f} % of sets beyond 5 px), as expected from the "
        "TTL offset. Some of these spines may have been stimulated only partly, or a neighbour may have been the stimulated "
        "spine. The distance does not explain the drug effect, however: the median distance of the drug groups is not larger "
        f"than that of DMSO ({dist_row(S25, 'DMSO')['median_dist_px']:.1f}, "
        f"{dist_row(S25, 'Erlotinib (A4)')['median_dist_px']:.1f} and "
        f"{dist_row(S25, 'Phthalazinone pyrazole (A6)')['median_dist_px']:.1f} px), and among sets within 6 px the order "
        "DMSO &gt; Erlotinib &gt; Phthalazinone pyrazole is kept (small n). There is only a weak, non-significant tendency for "
        "farther sets to enlarge less.</p>",

        "<h3>Result 4. Effect of the AI confidence filter</h3>",
        f"<p>Dropping sets with low self-reported confidence removes {n_sets(S25, 'confident', 'low_confidence')} sets in "
        f"20260925 and {n_sets(S30B, 'confident', 'low_confidence')} in 20261030/auto2.</p>",
        stats_block(S25, "confident"), stats_block(S30B, "confident"),
        "<h4>Assessment</h4>",
        f"<p>AI interpretation (Claude): in 20260925 the effects shrink and lose significance "
        f"(Erlotinib {fmt(S25, 'Erlotinib (A4)', 'confident')}; Phthalazinone pyrazole "
        f"{fmt(S25, 'Phthalazinone pyrazole (A6)', 'confident')}). The Phthalazinone pyrazole group keeps the lowest mean, "
        "so its reduction is the more robust of the two, but n is small (about 10). 20261030/auto2 conclusions do not change.</p>",

        "<h2>Assessment (overall)</h2>",
        "<p>AI interpretation (Claude). The references below are recalled by the AI and should be checked before use.</p>",
        "<ul>"
        "<li><b>mTOR (Torin 1, no effect).</b> mTOR inhibition by rapamycin blocks the protein-synthesis-dependent late phase "
        "of LTP but not early LTP (Tang et al., PNAS 2002). Spine enlargement in the first tens of minutes after uncaging is "
        "largely protein-synthesis independent, and its long-term maintenance needed protein synthesis only in specific "
        "protocols (Tanaka et al., Science 2008). No effect within 30 min is therefore expected; a test of mTOR would need "
        "imaging over 1-2 h or more.</li>"
        "<li><b>p38 MAPK (Doramapimod, no effect).</b> p38 MAPK is mainly linked to mGluR- and NMDAR-dependent LTD rather than "
        "LTP (Bolshakov et al., Nat Neurosci 2000). The absence of a reduction in two runs (2025-09 and 20261030) is in line "
        "with this.</li>"
        "<li><b>Aurora A (Phthalazinone pyrazole, reduced in 20260925).</b> NMDA-receptor activation has been reported to "
        "activate Aurora kinase, which phosphorylates CPEB and drives alpha-CaMKII mRNA polyadenylation at synapses "
        "(Huang et al., EMBO J 2002). That pathway acts through local translation, which would predict a late rather than an "
        "early effect; a reduction already at the first post time point, as seen here, would need another mechanism or an "
        "off-target effect.</li>"
        "<li><b>EGFR (Erlotinib, reduced in 20260925 only).</b> EGF has been reported to enhance LTP in hippocampal slices "
        "(Abe et al., 1991), but the AI is not aware of a direct test of EGFR kinase in single-spine sLTP. The earlier "
        "negative run and the loss of significance with the confidence filter make this result weak.</li>"
        "<li><b>Session quality.</b> The two candidate hits come from the session with the off-target uncaging and the highest "
        "AI exclusion rate, and on that day neurons died in two drug wells soon after the slices were put into the buffer "
        "(A3 Doramapimod twice, A4 Erlotinib once). Whether this was due to the drugs or to the slices is not known; it should "
        "be watched when these drugs are repeated. The DMSO level differs between sessions "
        f"({row(S25, 'DMSO')['mean']:.2f} in 20260925, {row(S30B, 'DMSO')['mean']:.2f} in 20261030/auto2), so effects "
        "should only be compared within a session.</li>"
        "<li><b>Stimulus strength and design limits.</b> 4 mW may give near-maximal enlargement and hide partial inhibition. "
        "Each drug was imaged in one well of one session, wells were imaged in sequence (drug and time of imaging are "
        "confounded), and the ROIs were not checked by a human.</li></ul>",

        "<h2>Plan</h2>",
        "<ul>"
        "<li>Repeat Phthalazinone pyrazole (A6) and Erlotinib (A4) against DMSO in a non-TTL session, with interleaved well order.</li>"
        "<li>If the Aurora A reduction repeats, test a structurally different Aurora A inhibitor (e.g. Alisertib) to rule out an "
        "off-target effect.</li>"
        "<li>For Torin 1, extend post-uncaging imaging to 1-2 h if the late phase of sLTP is of interest.</li>"
        "<li>Check the AI ROIs of 20260925 by hand, starting with sets whose uncaging point is more than 6 px from the ROI "
        "(listed in <code>uncaging_distance_per_set_0925_1030.csv</code> next to this note).</li>"
        "<li>Record in the notebook which culture condition (D-AP5, Gavestinel, control) each 9/25 slice came from, and the "
        "final drug concentration, buffer and addition time for 20261030.</li>"
        "<li>Consider a lower uncaging power (2-3 mW) for screening.</li></ul>",

        "<h2>Data handling note</h2>",
        "<p>All AI ROI edits of these sessions were made in the working copies under "
        "<code>G:\\ImagingData\\Tetsuya\\_analysis\\roi_failure_taxonomy</code>; the original session folders were only read "
        "(no <code>*.bak_api_*</code> files and no new mask dates there). While analysing these runs, the set-selection step was "
        "found to count sets as used when the agent kept an automatic rejection without a new reject call. This was fixed; "
        "the 1031/1102 analysis was re-run with the fix (one set in 20261102/auto1 changed to excluded; it had already been "
        "removed by the instability filter, so the 1031/1102 statistics are unchanged).</p>",
    ]
    css = ("body{font-family:Arial,sans-serif;max-width:1100px;margin:auto}table{border-collapse:collapse;margin:8px 0}"
           "td,th{border:1px solid #888;padding:3px 7px;font-size:13px}th{background:#eee}figure{margin:10px 0}"
           "img{max-width:100%}figcaption{font-size:12px;color:#444}.meta{color:#555}h4{margin-bottom:2px}")
    out = ROOT / "note_0925_1030.html"
    out.write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(parts)}</body></html>",
                   encoding="utf-8")
    print(out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
