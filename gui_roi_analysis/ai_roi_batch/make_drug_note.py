"""OneNote-ready HTML note for the 1031/1102 kinase-inhibitor screening sessions (AI-drawn ROIs).

Usage:
    python make_drug_note.py

Reads the group-analysis outputs of ``20261210_1031_1102_AIroi_quant_summary.py`` and the well
map of the Cayman Kinase Screening Library (item 10505, Plate 1). Writes ``note_drug_screening_1031_1102.html`` (images embedded)
and ``drug_screening_stats.csv`` into the same data-side folder. Nothing is written next to the code.
"""
from __future__ import annotations

import base64
import html
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/ai_roi_quant_1031_1102")
# Cayman Chemical Kinase Screening Library (96-Well), item 10505: plate map of batch 0668513, downloaded
# 2026-12-10 from https://www.caymanchem.com/product/10505 and kept on the data side.
CAYMAN_XLSX = r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/Cayman_10505_plate_map_batch0668513.xlsx"
PLATE = "1"
LIBRARY_TEXT = (
    "Drugs are from the Cayman Chemical Kinase Screening Library (96-well), item 10505 (about 155 kinase inhibitors on "
    "two plates, 10 mM in DMSO). Wells, Cayman item numbers, CAS numbers and targets are taken from Cayman's plate map "
    "for batch 0668513 (downloaded 2026-12-10 from the product page; the batch number of the lab's kit was not checked, "
    "but the well contents agree with the notebook)."
)
SESSIONS = {
    "20261031_auto2": ["A10", "B3", "B5"],
    "20261102_auto1": ["B5", "B6", "B7", "B8", "B10"],
}
VARIANTS = {"all": "All sets Sonnet did not exclude", "confident": "Excluding sets with low self-reported confidence"}
VALUE = "delta_FF0_intensity_ch2"


def read_wells(path: str = CAYMAN_XLSX, plate: str = PLATE) -> pd.DataFrame:
    """Read one plate of the Cayman 10505 plate map (sheet 2: one row per well) with the standard library.

    Returns columns well, drug, item, cas, target, description, mw; unused wells are dropped.
    """
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    zf = zipfile.ZipFile(path)
    shared = [
        "".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t"))
        for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", ns)
    ]
    sheet = ET.fromstring(zf.read("xl/worksheets/sheet2.xml"))
    clean = lambda s: (s or "").replace("_x000D_\n", " / ").replace("\n", " / ").strip()
    rows = []
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        cells = {}
        for cell in row.findall("m:c", ns):
            value = cell.find("m:v", ns)
            if value is None:
                continue
            col = re.match(r"[A-Z]+", cell.get("r")).group()
            cells[col] = shared[int(value.text)] if cell.get("t") == "s" else value.text
        # Columns: B plate, C well, D item number, E product name, F description, H CAS, I formula weight, K target.
        if cells.get("B") == plate and cells.get("D") not in (None, "Unused"):
            mw = pd.to_numeric(cells.get("I"), errors="coerce")
            rows.append(dict(well=cells.get("C"), drug=clean(cells.get("E")), item=clean(cells.get("D")),
                             cas=clean(cells.get("H")), target=clean(cells.get("K")),
                             description=clean(cells.get("F")), mw="" if np.isnan(mw) else f"{mw:.1f}"))
    return pd.DataFrame(rows)


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p values."""
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return list(adj)


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def stats_table(session: str, variant: str, wells: pd.DataFrame) -> pd.DataFrame:
    """Mean/SEM per condition and Mann-Whitney vs DMSO (Holm within the session)."""
    df = pd.read_csv(ROOT / f"{session}_{variant}" / "summary" / "summary_df.csv")
    df = df[df["uncaging_power_coherent_mW"].round(1) == 4.0]
    df["label"] = df["condition"].str.split(",").str[0]
    dmso = df.loc[df["label"] == "DMSO", VALUE].dropna()
    rows, pvals = [], []
    for label, block in df.groupby("label"):
        v = block[VALUE].dropna()
        well = label.replace("well ", "")
        info = wells[wells["well"] == well]
        rows.append(dict(session=session, variant=variant, condition=label,
                         drug=info["drug"].iloc[0] if len(info) else "DMSO (vehicle)",
                         target=info["target"].iloc[0] if len(info) else "-",
                         n=len(v), mean=v.mean(), sem=v.std(ddof=1) / np.sqrt(len(v)), median=v.median()))
        pvals.append(1.0 if label == "DMSO" else stats.mannwhitneyu(v, dmso, alternative="two-sided").pvalue)
    out = pd.DataFrame(rows)
    out["p_vs_DMSO"] = pvals
    mask = out["condition"] != "DMSO"
    out.loc[mask, "p_holm"] = holm(list(out.loc[mask, "p_vs_DMSO"]))
    out.loc[mask, "sig"] = out.loc[mask, "p_holm"].map(stars)
    return out.sort_values("condition", key=lambda s: s.map(lambda x: (x != "DMSO", x)))


def img(path: Path, caption: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def table_html(df: pd.DataFrame, cols: list[str], heads: list[str]) -> str:
    head = "".join(f"<th>{h}</th>" for h in heads)
    body = ""
    for r in df.itertuples(index=False):
        d = r._asdict()
        cells = ""
        for c in cols:
            v = d[c]
            if isinstance(v, float):
                v = "" if np.isnan(v) else (f"{v:.4f}" if c.startswith("p") else f"{v:.3f}")
            cells += f"<td>{html.escape(str(v))}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def main() -> None:
    wells = read_wells()
    all_stats = pd.concat([stats_table(s, v, wells) for s in SESSIONS for v in VARIANTS], ignore_index=True)
    all_stats.to_csv(ROOT / "drug_screening_stats.csv", index=False)

    def row(session: str, cond: str, variant: str = "all") -> pd.Series:
        sub = all_stats[(all_stats["session"] == session) & (all_stats["variant"] == variant)
                        & (all_stats["condition"] == cond)]
        return sub.iloc[0]

    def fmt(session: str, cond: str, variant: str = "all") -> str:
        r = row(session, cond, variant)
        text = f"{r['mean']:.2f} &plusmn; {r['sem']:.2f} (n = {r['n']}"
        if cond != "DMSO":
            text += f"; Holm p = {r['p_holm']:.3f}, {r['sig']}"
        return text + ")"

    def figures(session: str) -> str:
        folder = ROOT / f"{session}_all" / "summary"
        return (img(folder / "panel_intensity_lineplot_mean_sem_overlay_4mW.png",
                    f"{session}: mean +/- SEM time course (spine dF/F0, Ch2 intensity), 4 mW")
                + img(folder / "panel_intensity_swarmplot.png", f"{session}: dF/F0 per uncaged spine"))

    def stats_block(session: str, variant: str = "all") -> str:
        block = all_stats[(all_stats["session"] == session) & (all_stats["variant"] == variant)]
        return table_html(block, ["condition", "drug", "target", "n", "mean", "sem", "median", "p_vs_DMSO", "p_holm", "sig"],
                          ["Condition", "Drug", "Target", "n", "Mean dF/F0", "SEM", "Median", "p vs DMSO", "p (Holm)", "Sig."])

    def n_sets(session: str, variant: str, reason: str) -> int:
        sel = pd.read_csv(ROOT / f"{session}_{variant}" / "set_selection.csv")
        return int((sel["reason"] == reason).sum())

    used = wells[wells["well"].isin({w for ws in SESSIONS.values() for w in ws})].copy()
    used["sessions"] = used["well"].map(lambda w: ", ".join(s for s, ws in SESSIONS.items() if w in ws))
    s1, s2 = "20261031_auto2", "20261102_auto1"
    parts = [
        "<h1>Kinase-inhibitor screening on spine structural LTP, 2026-10-31 to 11-03 (Plate 1)</h1>",
        "<p class='meta'>Inverted 2P-FLIM, glutamate uncaging (4 mW, 30 pulses at 1.95 Hz). "
        "Spine ROIs drawn by Claude Sonnet sub-agents (AI); not checked by the experimenter. Slice details are taken "
        "from the Daily report pages 20261031 and 20261102 of the notebook.</p>",

        "<h2>Background</h2>",
        "<p>Structural LTP (sLTP) of single dendritic spines, induced by two-photon glutamate uncaging, depends on "
        "several kinase pathways downstream of NMDA receptors. A kinase-inhibitor library (Cayman Kinase Screening Library, item 10505) is "
        "screened on the inverted system to find kinases whose inhibition changes sLTP. "
        "Session 20261102/auto1 was the first run with DMSO and five drugs imaged in parallel. An earlier run of this screen "
        "(notebook: <i>Drug 20250913, A3, A4</i>; Doramapimod and Erlotinib) showed no difference from DMSO, and the "
        "experimenter noted there that the uncaging stimulus might be too strong.</p>",

        "<h2>Aim</h2>",
        "<p>Test whether the Plate 1 inhibitors listed below change uncaging-induced spine enlargement compared with DMSO, "
        "imaged in two automated sessions (20261031/auto2, 20261102/auto1).</p>",

        "<h2>Method</h2>",
        "<h3>Drugs (Cayman Kinase Screening Library, Plate 1)</h3>",
        f"<p>{LIBRARY_TEXT}</p>",
        table_html(used.sort_values("well", key=lambda s: s.map(lambda w: (w[0], int(w[1:])))), ["well", "drug", "item", "cas", "target", "description", "mw", "sessions"],
                   ["Well", "Drug", "Cayman item", "CAS", "Target", "Description", "Formula weight", "Session(s)"]),
        "<p>Control: DMSO (vehicle).</p>",
        "<h3>Slices (from the Daily report)</h3>",
        "<ul><li>Both sessions: slices cut on 2026-10-05; AAV tdTomato and GCaMP6s applied on 2026-10-09 "
        "(26 and 28 days after cutting on the imaging days).</li>"
        "<li>20261102/auto1: DMSO and five drugs imaged in parallel; 234 spines in 26 h of imaging. The gain was changed "
        "for well B5 because only a few neurons could be imaged there. Only a few B7 (Ruxolitinib) samples; the "
        "experimenter noted that B7 should be repeated.</li>"
        "<li>Not on the pages, to be filled in by the experimenter: final drug concentration (the 20260925 page gives "
        "1:1000, 10 uM, for this library), imaging buffer, time of drug addition.</li></ul>",
        "<h3>Imaging and analysis</h3>",
        "<ul><li>Data: <code>G:\\ImagingData\\Tetsuya\\20261031\\auto2</code>, <code>G:\\ImagingData\\Tetsuya\\20261102\\auto1</code>.</li>"
        "<li>ROIs: Spine circle (one radius on all frames) and DendriticShaft rectangle redrawn by Sonnet sub-agents on the "
        "RESPAN prefill; the agents could exclude sets with no identifiable stimulated spine and reported a confidence per set.</li>"
        "<li>Quantity: spine dF/F0 of Ch2 intensity (mean post / mean pre minus 1).</li>"
        "<li>Exclusions: AI-excluded sets; pre-stimulus instability (max/min ratio above 1.5) by the pipeline.</li>"
        "<li>Statistics: Mann-Whitney U against DMSO within each session, Holm-adjusted within the session.</li>"
        "<li>Scripts: <code>ForUse/temporal_use_1/20261210_1031_1102_AIroi_quant_summary.py</code>, "
        "<code>gui_roi_analysis/ai_roi_batch/make_drug_note.py</code>.</li></ul>",

        "<h2>Result</h2>",

        "<h3>Result 1. 20261031/auto2: SMI-4a (PIM), R406 (Syk), Dasatinib (Abl/Src)</h3>",
        f"<p>Sets used {int(n_sets(s1, 'all', 'used'))}, AI-excluded {n_sets(s1, 'all', 'ai_excluded')}.</p>",
        stats_block(s1), figures(s1),
        "<ul>"
        f"<li>DMSO: {fmt(s1, 'DMSO')}.</li>"
        f"<li>SMI-4a (A10): {fmt(s1, 'well A10')}; smaller enlargement than DMSO.</li>"
        f"<li>R406 (B3): {fmt(s1, 'well B3')}; larger enlargement than DMSO.</li>"
        f"<li>Dasatinib (B5): {fmt(s1, 'well B5')}; no difference.</li></ul>",
        "<h4>Assessment</h4>",
        "<p>AI interpretation (Claude): the SMI-4a reduction is the clearest hit of this run and survives the confidence "
        "filter (Result 4). The experimenter's plot with the automatic ROIs on the 20261031 Daily report page points the "
        "same way (DMSO 0.46, SMI-4a 0.31, R406 0.84, Dasatinib 0.67, mean dF/F0). The R406 increase is weaker (it loses significance with the filter) and an increase by a kinase "
        "inhibitor is unexpected; R406 is known to inhibit kinases other than Syk, so an off-target effect or a time-of-imaging "
        "effect is as likely as a Syk effect.</p>",

        "<h3>Result 2. 20261102/auto1: Dasatinib, GSK1059615 (PI3K), Necrostatin-1 (RIPK1), Bosutinib (Abl/Src)</h3>",
        f"<p>Sets used {int(n_sets(s2, 'all', 'used'))}, AI-excluded {n_sets(s2, 'all', 'ai_excluded')}. "
        "Ruxolitinib (B7) had only one uncaged set, which the AI excluded, so B7 has no data.</p>",
        stats_block(s2), figures(s2),
        "<ul>"
        f"<li>DMSO: {fmt(s2, 'DMSO')}.</li>"
        f"<li>Dasatinib (B5): {fmt(s2, 'well B5')}.</li>"
        f"<li>GSK1059615 (B6): {fmt(s2, 'well B6')}.</li>"
        f"<li>Necrostatin-1 (B8): {fmt(s2, 'well B8')}.</li>"
        f"<li>Bosutinib (B10): {fmt(s2, 'well B10')}.</li></ul>",
        "<h4>Assessment</h4>",
        "<p>AI interpretation (Claude): no drug differs from DMSO. The experimenter's first impression in the notebook "
        "(by eye and with the automatic ROIs) was that GSK1059615 (B6) augments sLTP; with the AI ROIs B6 is the highest "
        "group but not different from DMSO. The DMSO group of this session is more variable "
        "(larger SEM) and higher than in 20261031, which lowers the power to detect a reduction; Necrostatin-1 and the "
        "two Abl/Src inhibitors are numerically lower but not significant.</p>",

        "<h3>Result 3. Dasatinib (B5) in both sessions</h3>",
        f"<p>20261031: {fmt(s1, 'well B5')} vs DMSO {fmt(s1, 'DMSO')}. "
        f"20261102: {fmt(s2, 'well B5')} vs DMSO {fmt(s2, 'DMSO')}.</p>",
        "<h4>Assessment</h4>",
        "<p>AI interpretation (Claude): the only drug tested twice gives no effect in both sessions, so Abl/Src inhibition "
        "by Dasatinib (and Bosutinib in Result 2) does not detectably change sLTP under these conditions. The DMSO level "
        "differs between sessions, so values should be compared only within a session.</p>",

        "<h3>Result 4. Effect of the AI confidence filter</h3>",
        f"<p>Dropping sets with low self-reported confidence removes {n_sets(s1, 'confident', 'low_confidence')} sets in 20261031 "
        f"and {n_sets(s2, 'confident', 'low_confidence')} in 20261102.</p>",
        stats_block(s1, "confident"), stats_block(s2, "confident"),
        "<h4>Assessment</h4>",
        f"<p>AI interpretation (Claude): SMI-4a stays lower than DMSO ({fmt(s1, 'well A10', 'confident')}); "
        f"R406 is no longer significant ({fmt(s1, 'well B3', 'confident')}). All 20261102 comparisons stay non-significant. "
        "The conclusions most sensitive to ROI quality are therefore the R406 increase, not the SMI-4a decrease.</p>",

        "<h2>Assessment (overall)</h2>",
        "<p>AI interpretation (Claude). The references below are recalled by the AI and should be checked before use.</p>",
        "<ul>"
        "<li><b>PIM (SMI-4a, reduced).</b> Pim-1 expression is induced by LTP stimulation and Pim-1 is required for the "
        "maintenance of late-phase LTP (Konietzko et al., EMBO J 1999). A reduction of sLTP by a PIM inhibitor is in line with "
        "that report, although here the effect is on spine enlargement within about 30 min, earlier than the late-phase "
        "requirement described there.</li>"
        "<li><b>Src family (Dasatinib, Bosutinib, no effect).</b> Src activation is reported to be necessary for LTP induction in "
        "CA1, through up-regulation of NMDA-receptor function (Lu et al., Science 1998). The absence of an effect here may "
        "mean that sLTP by glutamate uncaging bypasses this step, or that the drug concentration or incubation was not "
        "sufficient; this cannot be decided without the concentrations.</li>"
        "<li><b>PI3K (GSK1059615, no effect).</b> PI3K activity has been linked to LTP expression and AMPA-receptor insertion "
        "in earlier studies; no effect on spine enlargement was seen here.</li>"
        "<li><b>Syk (R406, increased) and RIPK1 (Necrostatin-1, no effect).</b> The AI is not aware of an established role "
        "of either kinase in spine sLTP; the R406 result is weak and should be repeated before interpretation.</li>"
        "<li><b>Stimulus strength.</b> As noted for the 2025-09 run, a strong uncaging stimulus (here 4 mW) may produce a "
        "near-maximal enlargement and hide partial inhibition, which favours false negatives in this screen.</li>"
        "<li><b>Design limits.</b> Each drug was imaged in one well of one session, wells were imaged in sequence (drug and "
        "time of imaging are confounded), and n per well is 16-63 spines from few neurons. The ROIs were not checked by "
        "a human.</li></ul>",

        "<h2>Plan</h2>",
        "<ul>"
        "<li>Repeat SMI-4a (A10) against DMSO in the same session, with the imaging order of wells interleaved or randomised.</li>"
        "<li>Test a second, structurally different PIM inhibitor (e.g. AZD1208) to rule out an off-target effect of SMI-4a.</li>"
        "<li>Repeat R406 (B3) once before following it up.</li>"
        "<li>Lower the uncaging power (e.g. 2-3 mW) for screening, so that partial inhibition is detectable.</li>"
        "<li>Repeat Ruxolitinib (B7), which had too few samples (also noted by the experimenter).</li>"
        "<li>Record final drug concentration, buffer and addition time per well in the notebook (missing for this run).</li>"
        "<li>Check the AI ROIs of the hit wells (A10, B3) and of B6 by hand in the ROI review GUI.</li></ul>",

        "<h2>Data handling note</h2>",
        "<p>While redrawing ROIs, a path-replacement bug in the batch preparation made the AI edits write to the "
        "<code>tif</code> folders of the original sessions (20261031/auto2 and 20261102/auto1) instead of the working copies. "
        "Original Spine/DendriticShaft masks were backed up once per file as <code>*.bak_api_*</code> in the same folders. "
        "The re-quantification also rewrote <code>*_roi_mask_raw.tif</code> and <code>*_roi_shift_debug.csv</code> there, without backup. "
        "The original <code>combined_df_respan*.csv/pkl</code> files were not modified. "
        "The experimenter decided not to restore the originals, because manual ROI checking had not been done for these sessions.</p>",
    ]
    css = ("body{font-family:Arial,sans-serif;max-width:1100px;margin:auto}table{border-collapse:collapse;margin:8px 0}"
           "td,th{border:1px solid #888;padding:3px 7px;font-size:13px}th{background:#eee}figure{margin:10px 0}"
           "img{max-width:100%}figcaption{font-size:12px;color:#444}.meta{color:#555}h4{margin-bottom:2px}")
    out = ROOT / "note_drug_screening_1031_1102.html"
    out.write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(parts)}</body></html>",
                   encoding="utf-8")
    print(out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
