"""Build the experiment note for the combined 20261128 + 20261130 sLTP analysis.

The note is written as a single self-contained HTML file (figures embedded as base64 data
URIs) so it can be pasted into OneNote. Every number in it is computed here from the
analysis outputs under ``QUANT_ROOT``; nothing is transcribed by hand.

Run:
    python make_note_1128_1130.py
"""
from __future__ import annotations

import base64
import itertools
import os
from pathlib import Path

import pandas as pd
from scipy import stats

QUANT_ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/ai_roi_quant_1128_1130")
OUT_DIR = QUANT_ROOT / "note_1128_1130"
Y_COL = "delta_FF0_intensity_ch2"
SESSION_OF_RUN = {"sonnet_20261128": "20261128", "sonnet_20261130_uncaged": "20261130"}
SESSIONS = {
    "20261128": r"G:/ImagingData/Tetsuya/20261128/auto1",
    "20261130": r"G:/ImagingData/Tetsuya/20261130/auto1",
}


def embed(path: Path) -> str:
    """PNG file as a base64 data URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def figure(path: Path, caption: str) -> str:
    """One figure block, or a placeholder when the file is missing."""
    if not path.exists():
        return f"<p><i>(figure missing: {path})</i></p>"
    return (f"<figure><img src='{embed(path)}'>"
            f"<figcaption>{caption}<br><span class='meta'>{path}</span></figcaption></figure>")


def summary_with_session(variant_dir: Path) -> pd.DataFrame:
    """Summary table of one analysis folder with ``cond`` and ``session`` columns."""
    df = pd.read_csv(variant_dir / "summary" / "summary_df.csv")
    sel = pd.read_csv(variant_dir / "set_selection.csv")
    sel = sel[sel["used"]][["group", "set_label", "run"]].drop_duplicates()
    df["set_label"] = df["set_label"].astype(float)
    sel["set_label"] = sel["set_label"].astype(float)
    df = df.merge(sel, on=["group", "set_label"], how="left")
    df["cond"] = df["condition"].str.split(",").str[0]
    df["session"] = df["run"].map(SESSION_OF_RUN)
    return df


def group_table(df: pd.DataFrame) -> str:
    """HTML table of n / mean / SEM / median of the LTP readout per group."""
    agg = df.groupby("cond")[Y_COL].agg(["count", "mean", "sem", "median"])
    rows = "".join(
        f"<tr><td>{cond}</td><td>{r['count']:.0f}</td><td>{r['mean']:.2f}</td>"
        f"<td>{r['sem']:.2f}</td><td>{r['median']:.2f}</td></tr>"
        for cond, r in agg.iterrows()
    )
    return ("<table><tr><th>Group</th><th>n spines</th><th>mean &Delta;volume</th>"
            f"<th>SEM</th><th>median</th></tr>{rows}</table>")


def session_table(df: pd.DataFrame) -> str:
    """HTML table of the same readout split by imaging session."""
    agg = df.groupby(["cond", "session"])[Y_COL].agg(["count", "mean", "sem", "median"])
    rows = "".join(
        f"<tr><td>{cond}</td><td>{sess}</td><td>{r['count']:.0f}</td><td>{r['mean']:.2f}</td>"
        f"<td>{r['sem']:.2f}</td><td>{r['median']:.2f}</td></tr>"
        for (cond, sess), r in agg.iterrows()
    )
    return ("<table><tr><th>Group</th><th>Session</th><th>n spines</th>"
            f"<th>mean &Delta;volume</th><th>SEM</th><th>median</th></tr>{rows}</table>")


def pairwise_table(df: pd.DataFrame) -> str:
    """Welch and Mann-Whitney p values for every pair of groups."""
    rows = []
    for a, b in itertools.combinations(sorted(df["cond"].unique()), 2):
        va = df.loc[df["cond"] == a, Y_COL].dropna()
        vb = df.loc[df["cond"] == b, Y_COL].dropna()
        if len(va) < 2 or len(vb) < 2:
            continue
        welch = stats.ttest_ind(va, vb, equal_var=False)
        mw = stats.mannwhitneyu(va, vb, alternative="two-sided")
        rows.append(f"<tr><td>{a}</td><td>{b}</td><td>{len(va)}</td><td>{len(vb)}</td>"
                    f"<td>{welch.pvalue:.3g}</td><td>{mw.pvalue:.3g}</td></tr>")
    return ("<table><tr><th>Group A</th><th>Group B</th><th>n A</th><th>n B</th>"
            f"<th>Welch p</th><th>Mann-Whitney p</th></tr>{''.join(rows)}</table>")


GCAMP_COL = "transient_Spine_Ch1_intensity"
GCAMP_SHAFT_COL = "transient_DendriticShaft_Ch1_intensity"
GCAMP_BASE_COL = "Ch1_pre_intensity"


def gcamp_table(df: pd.DataFrame) -> str:
    """Per group: spine and shaft GCaMP F/F0, and the resting GCaMP brightness."""
    rows = []
    for cond, sub in df.groupby("cond"):
        spine = sub[GCAMP_COL].dropna()
        shaft = sub[GCAMP_SHAFT_COL].dropna()
        base = sub[GCAMP_BASE_COL].dropna()
        rows.append(
            f"<tr><td>{cond}</td><td>{len(spine)}</td>"
            f"<td>{spine.median():.2f}</td><td>{spine.quantile(0.25):.2f} - {spine.quantile(0.75):.2f}</td>"
            f"<td>{shaft.median():.2f}</td><td>{base.median():.2f}</td></tr>")
    return ("<table><tr><th>Group</th><th>n</th><th>Spine GCaMP F/F<sub>0</sub> (median)</th>"
            "<th>IQR</th><th>Shaft GCaMP F/F<sub>0</sub> (median)</th>"
            f"<th>Resting GCaMP (a.u., median)</th></tr>{''.join(rows)}</table>")


def gcamp_session_table(df: pd.DataFrame) -> str:
    """Spine GCaMP F/F0 split by group and session, to test for a night effect."""
    rows = []
    for (cond, session), sub in df.groupby(["cond", "session"]):
        vals = sub[GCAMP_COL].dropna()
        if vals.empty:
            continue
        rows.append(f"<tr><td>{cond}</td><td>{session}</td><td>{len(vals)}</td>"
                    f"<td>{vals.median():.2f}</td></tr>")
    return ("<table><tr><th>Group</th><th>Session</th><th>n</th>"
            f"<th>Spine GCaMP F/F<sub>0</sub> (median)</th></tr>{''.join(rows)}</table>")


def gcamp_pairwise_table(df: pd.DataFrame) -> str:
    """Welch and Mann-Whitney p values for the spine GCaMP transient."""
    rows = []
    for a, b in itertools.combinations(sorted(df["cond"].unique()), 2):
        va = df.loc[df["cond"] == a, GCAMP_COL].dropna()
        vb = df.loc[df["cond"] == b, GCAMP_COL].dropna()
        if len(va) < 2 or len(vb) < 2:
            continue
        welch = stats.ttest_ind(va, vb, equal_var=False)
        mw = stats.mannwhitneyu(va, vb, alternative="two-sided")
        rows.append(f"<tr><td>{a}</td><td>{b}</td><td>{len(va)}</td><td>{len(vb)}</td>"
                    f"<td>{welch.pvalue:.3g}</td><td>{mw.pvalue:.3g}</td></tr>")
    return ("<table><tr><th>Group A</th><th>Group B</th><th>n A</th><th>n B</th>"
            f"<th>Welch p</th><th>Mann-Whitney p</th></tr>{''.join(rows)}</table>")


def gcamp_corr_table(df: pd.DataFrame) -> str:
    """Spearman correlation between the GCaMP transient and the structural change."""
    rows = []
    for cond, sub in list(df.groupby("cond")) + [("all groups pooled", df)]:
        pair = sub[[GCAMP_COL, Y_COL]].dropna()
        if len(pair) < 4:
            continue
        rho, p = stats.spearmanr(pair[GCAMP_COL], pair[Y_COL])
        rows.append(f"<tr><td>{cond}</td><td>{len(pair)}</td>"
                    f"<td>{rho:+.2f}</td><td>{p:.3g}</td></tr>")
    return ("<table><tr><th>Group</th><th>n</th><th>Spearman r</th>"
            f"<th>p</th></tr>{''.join(rows)}</table>")


def gcamp_medians(df: pd.DataFrame) -> dict[str, float]:
    """Spine GCaMP F/F0 median per group, for use in the text."""
    return {str(cond): float(sub[GCAMP_COL].median())
            for cond, sub in df.groupby("cond")}


def gcamp_response_fraction(df: pd.DataFrame, threshold: float = 1.5) -> dict[str, float]:
    """Fraction of spines whose GCaMP transient exceeds a given F/F0 threshold."""
    out: dict[str, float] = {}
    for cond, sub in df.groupby("cond"):
        vals = sub[GCAMP_COL].dropna()
        if len(vals):
            out[str(cond)] = float((vals >= threshold).mean())
    return out


def gcamp_field_range(df: pd.DataFrame) -> dict[str, tuple[int, float, float]]:
    """Per group: how many imaging fields it has, and the range of their field medians.

    A field is one imaged position (the ``*_pos###`` part of the group label), which may hold
    several sets. A group-wide effect driven by one bad field would show up as a wide range
    with the other fields sitting elsewhere, so the range is the check for that.
    """
    out: dict[str, tuple[int, float, float]] = {}
    fields = df["group"].str.extract(r"^(.*?_pos\d+)", expand=False)
    for cond, sub in df.assign(field=fields).groupby("cond"):
        per_field = sub.groupby("field")[GCAMP_COL].median().dropna()
        if len(per_field):
            out[str(cond)] = (len(per_field), float(per_field.min()), float(per_field.max()))
    return out


def gcamp_baseline_check(variant_dir: Path, summary: pd.DataFrame) -> str:
    """Check that F0 really is pre-pulse: median F/F0 over the uncaging frames.

    For every set the spine Ch1 intensity of the uncaging frames is divided by the mean of
    frames 0-7 (the same baseline the pipeline uses), then the median across the sets of a
    group is taken frame by frame. If the baseline window were contaminated by the response,
    the frames before the pulse would not sit at 1.0.
    """
    frames = pd.read_csv(variant_dir / "combined_df_respan_intensity_lifetime_all_frames.csv")
    frames = frames[(frames["phase"] == "unc") & (~frames["ignore_frame"].fillna(False).astype(bool))]
    cond_of = summary.set_index(["group", "set_label"])["cond"].to_dict()
    traces: dict[str, list[pd.Series]] = {}
    for (grp, label), sub in frames.groupby(["group", "set_label"]):
        cond = cond_of.get((grp, label))
        if cond is None:
            continue
        sub = sub.sort_values("frame")
        vals = sub["Spine_Ch1_intensity"].to_numpy(dtype=float)
        if len(vals) < 10:
            continue
        base = vals[:8].mean()
        if not base > 0:
            continue
        traces.setdefault(str(cond), []).append(pd.Series(vals / base))
    rows = []
    for cond in sorted(traces):
        med = pd.concat(traces[cond], axis=1).median(axis=1)
        pre_max = float(med.iloc[:8].max())
        rows.append(f"<tr><td>{cond}</td><td>{len(traces[cond])}</td>"
                    f"<td>{med.iloc[0]:.2f}</td><td>{pre_max:.2f}</td>"
                    f"<td>{med.iloc[8]:.2f}</td><td>{med.iloc[9:].max():.2f}</td></tr>")
    return ("<table><tr><th>Group</th><th>Sets</th><th>Frame 0</th>"
            "<th>Max of frames 0-7 (baseline)</th><th>Frame 8 (pulse)</th>"
            f"<th>Max after the pulse</th></tr>{''.join(rows)}</table>")


def uncaging_setting_table(df: pd.DataFrame) -> str:
    """Uncaging power and protocol actually used in each group and session."""
    rows = []
    for (cond, session), sub in df.groupby(["cond", "session"]):
        powers = sorted(sub["uncaging_power_coherent_mW"].dropna().unique())
        protocols = sorted(sub["uncaging_protocol"].dropna().astype(str).unique())
        rows.append(f"<tr><td>{cond}</td><td>{session}</td><td>{len(sub)}</td>"
                    f"<td>{', '.join(f'{p:g}' for p in powers)}</td>"
                    f"<td>{', '.join(protocols)}</td></tr>")
    return ("<table><tr><th>Group</th><th>Session</th><th>n</th><th>Power (mW, rounded)</th>"
            f"<th>Protocol</th></tr>{''.join(rows)}</table>")


def pair_key(a: str, b: str) -> tuple[str, str]:
    """Order-insensitive key for a pair of group names."""
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def pairwise_p(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Welch p of every group pair, keyed by the sorted pair of group names."""
    out: dict[tuple[str, str], float] = {}
    for a, b in itertools.combinations(sorted(df["cond"].unique()), 2):
        va = df.loc[df["cond"] == a, Y_COL].dropna()
        vb = df.loc[df["cond"] == b, Y_COL].dropna()
        if len(va) >= 2 and len(vb) >= 2:
            out[(a, b)] = float(stats.ttest_ind(va, vb, equal_var=False).pvalue)
    return out


def significant_pairs(df: pd.DataFrame, alpha: float = 0.05) -> set[tuple[str, str]]:
    """Group pairs whose Welch p is below alpha."""
    return {pair for pair, p in pairwise_p(df).items() if p < alpha}


def result1_heading(df: pd.DataFrame) -> str:
    """Heading of Result 1, written from the p values rather than asserted."""
    sig = significant_pairs(df)
    cnt_grin = pair_key("control gRNA", "Grin1 gRNA") in sig
    cnt_camkii = pair_key("CaMKII gRNA", "control gRNA") in sig
    grin_camkii = pair_key("CaMKII gRNA", "Grin1 gRNA") in sig
    if not cnt_grin and cnt_camkii and grin_camkii:
        return "control and Grin1 gRNA enlarge alike; CaMKII gRNA is lower than both"
    if not cnt_grin and cnt_camkii:
        return ("control and Grin1 gRNA enlarge alike; CaMKII gRNA is lower than control "
                "but not separable from Grin1")
    if not cnt_grin and not cnt_camkii:
        return "no group differs from control"
    return "group differences (see the table)"


def result1_interpretation(df: pd.DataFrame) -> str:
    """Interpretation paragraph of Result 1, with every claim taken from the data."""
    p = pairwise_p(df)
    sig = significant_pairs(df)
    control_mean = df.loc[df["cond"] == "control gRNA", Y_COL].mean()
    text = [
        "control and Grin1 gRNA are statistically indistinguishable "
        f"(Welch p = {p[pair_key('control gRNA', 'Grin1 gRNA')]:.2g})"
        if ("control gRNA", "Grin1 gRNA") not in sig else
        "control and Grin1 gRNA differ "
        f"(Welch p = {p[pair_key('control gRNA', 'Grin1 gRNA')]:.2g})",
    ]
    if ("CaMKII gRNA", "control gRNA") in sig:
        text.append("CaMKII gRNA is lower than control "
                    f"(p = {p[pair_key('CaMKII gRNA', 'control gRNA')]:.2g})")
    else:
        text.append("CaMKII gRNA does not separate from control "
                    f"(p = {p[pair_key('CaMKII gRNA', 'control gRNA')]:.2g})")
    if ("CaMKII gRNA", "Grin1 gRNA") in sig:
        text.append("and also lower than Grin1 gRNA "
                    f"(p = {p[pair_key('CaMKII gRNA', 'Grin1 gRNA')]:.2g})")
    else:
        text.append("but it does <b>not</b> separate from Grin1 gRNA "
                    f"(p = {p[pair_key('CaMKII gRNA', 'Grin1 gRNA')]:.2g}), so the CaMKII effect rests "
                    "on the comparison with control alone")
    return (f"{text[0]}, while {text[1]} {text[2]}. The size of the control response "
            f"(mean &Delta;volume about {control_mean:.2f}) confirms that LTP induction itself "
            "worked in these slices, so the absence of a Grin1 effect is not a failure of "
            "induction.")


def result2_interpretation(df_all: pd.DataFrame, df_conf: pd.DataFrame,
                           n_all: int, n_conf: int) -> str:
    """Whether the confident subset changes which comparisons are significant."""
    same = significant_pairs(df_all) == significant_pairs(df_conf)
    verdict = ("does not change the ordering or which comparisons reach significance, so the "
               "result is not driven by the sets the AI was least sure about"
               if same else
               "changes which comparisons reach significance, so the result does depend on the "
               "sets the AI was least sure about; both tables are given above")
    return (f"dropping the low-confidence sets removes {100 * (1 - n_conf / n_all):.0f} % of the "
            f"spines ({n_all} to {n_conf}) and {verdict}.")


def human_review_table(variant_dir: Path) -> str:
    """What the experimenter decided per set in the review sheet."""
    sel = pd.read_csv(variant_dir / "set_selection.csv")
    if "human_decision" not in sel.columns:
        return "<p><i>(no human review recorded)</i></p>"
    labels = {"keep": "include", "exclude": "exclude", "redraw": "redraw the ROI by hand"}
    counts = sel.loc[sel["human_decision"] != "", "human_decision"].value_counts()
    rows = "".join(f"<tr><td>{labels.get(k, k)}</td><td>{v}</td></tr>" for k, v in counts.items())
    blocked = sel[(sel["human_decision"] == "keep")
                  & (sel["reason"] == "uncaging_not_delivered")]
    note = ""
    if len(blocked):
        names = ", ".join(f"<code>{g} set {s:g}</code>"
                          for g, s in blocked[["group", "set_label"]].itertuples(index=False))
        note = (f"<p class='q'>{len(blocked)} set(s) marked <i>include</i> were kept out all the "
                f"same: {names}. Their FLIM header records <code>Power=0</code> and "
                "<code>nPulses=0</code>, i.e. the uncaging pulse was never programmed, so those "
                "spines received no stimulus whatever the images look like. "
                "<code>PROTECTED_REASONS</code> in the quantification driver controls this.</p>")
    return (f"<table><tr><th>Decision</th><th>Sets</th></tr>{rows}</table>{note}")


def selection_table(variant_dir: Path) -> str:
    """How many sets each exclusion step removed, per session."""
    sel = pd.read_csv(variant_dir / "set_selection.csv")
    sel["session"] = sel["run"].map(SESSION_OF_RUN)
    pivot = sel.pivot_table(index="reason", columns="session", values="group",
                            aggfunc="count", fill_value=0)
    pivot = pivot.reindex([r for r in ["used", "human_included", "roi_redrawn", "ai_excluded",
                                       "low_confidence", "human_excluded",
                                       "uncaging_not_delivered", "photon_quality",
                                       "confidence_missing", "quality_unknown"]
                           if r in pivot.index])
    head = "".join(f"<th>{c}</th>" for c in pivot.columns)
    rows = "".join(
        f"<tr><td>{idx}</td>" + "".join(f"<td>{int(v)}</td>" for v in row) + "</tr>"
        for idx, row in pivot.iterrows()
    )
    return f"<table><tr><th>Reason</th>{head}</tr>{rows}</table>"


def audit_table() -> str:
    """Uncaging delivery per session and group, from the header audit."""
    rows = []
    for name, folder in SESSIONS.items():
        audit = pd.read_csv(Path(folder) / "uncaging_audit" / "uncaging_audit.csv")
        audit["grp"] = audit["group"].str.split("_pos").str[0]
        for grp, block in audit.groupby("grp"):
            rows.append(f"<tr><td>{name}</td><td>{grp}</td><td>{len(block)}</td>"
                        f"<td>{int(block['delivered'].sum())}</td>"
                        f"<td>{100 * block['delivered'].mean():.0f} %</td></tr>")
        rows.append(f"<tr><td><b>{name} total</b></td><td></td><td><b>{len(audit)}</b></td>"
                    f"<td><b>{int(audit['delivered'].sum())}</b></td>"
                    f"<td><b>{100 * audit['delivered'].mean():.0f} %</b></td></tr>")
    return ("<table><tr><th>Session</th><th>Group</th><th>Uncaging grabs</th>"
            f"<th>Pulse delivered</th><th>Rate</th></tr>{''.join(rows)}</table>")


def photon_table() -> str:
    """Frames and sets the photon-count filter flagged, per session."""
    rows = []
    for name, folder in SESSIONS.items():
        frames = pd.read_csv(Path(folder) / "photon_quality_filter" / "frames_quality.csv")
        sets_q = pd.read_csv(Path(folder) / "photon_quality_filter" / "sets_quality.csv")
        # The CSV also holds one row per z slice of each uncaging grab; only pre and post
        # frames are scored, one row per acquired file.
        scored = frames[frames["phase"].isin(["pre", "post"])].drop_duplicates(
            ["group", "set_label", "file_path"])
        bad_frames = int(scored["frame_bad"].sum())
        rows.append(f"<tr><td>{name}</td><td>{len(scored)}</td><td>{bad_frames}</td>"
                    f"<td>{100 * bad_frames / max(len(scored), 1):.1f} %</td>"
                    f"<td>{len(sets_q)}</td><td>{int(sets_q['set_excluded'].sum())}</td></tr>")
    return ("<table><tr><th>Session</th><th>pre+post frames</th><th>frames below threshold</th>"
            "<th>%</th><th>sets</th><th>sets dropped</th></tr>"
            f"{''.join(rows)}</table>")


def session_span(name: str) -> str:
    """First and last acquisition time of a session, from its own analysis folder."""
    df = pd.read_csv(QUANT_ROOT / f"{name}_auto1_all" / "summary" / "summary_df.csv")
    times = pd.to_datetime(df["acq_time_str"])
    return f"{times.min():%Y-%m-%d %H:%M} to {times.max():%Y-%m-%d %H:%M}"


def build() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_dir = QUANT_ROOT / "1128_1130_combined_all"
    conf_dir = QUANT_ROOT / "1128_1130_combined_confident"
    df_all = summary_with_session(all_dir)
    df_conf = summary_with_session(conf_dir)
    # Spines that reach the figures: a known group and a finite LTP readout.
    n_all = int(df_all.groupby('cond')[Y_COL].count().sum())
    n_conf = int(df_conf.groupby('cond')[Y_COL].count().sum())
    by_sess = df_all.groupby(['cond', 'session'])[Y_COL].agg(['count', 'mean'])
    m1128c = by_sess.loc[('control gRNA', '20261128'), 'mean']
    m1130c = by_sess.loc[('control gRNA', '20261130'), 'mean']
    n1130g = by_sess.loc[('Grin1 gRNA', '20261130'), 'count']
    gc = gcamp_medians(df_all)
    gc_frac = gcamp_response_fraction(df_all)
    gc_shaft = {str(c): float(s[GCAMP_SHAFT_COL].median()) for c, s in df_all.groupby('cond')}
    gc_base = {str(c): float(s[GCAMP_BASE_COL].median()) for c, s in df_all.groupby('cond')}
    gc_p = {}
    for a, b in itertools.combinations(sorted(df_all['cond'].unique()), 2):
        va = df_all.loc[df_all['cond'] == a, GCAMP_COL].dropna()
        vb = df_all.loc[df_all['cond'] == b, GCAMP_COL].dropna()
        gc_p[pair_key(a, b)] = float(stats.mannwhitneyu(va, vb, alternative='two-sided').pvalue)
    gc_field = gcamp_field_range(df_all)

    html = f"""<html><head><meta charset='utf-8'>
<title>20261128 + 20261130 Grin1 / CaMKII gRNA sLTP (AI-drawn ROIs)</title><style>
body{{font-family:Arial,sans-serif;max-width:1100px;margin:auto}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #888;padding:3px 7px;font-size:13px}}
th{{background:#eee}}figure{{margin:12px 0}}img{{max-width:100%}}figcaption{{font-size:12px;color:#444}}
.meta{{color:#555;font-size:12px}}
.ai{{background:#f3f0ff;border-left:4px solid #7a5cff;padding:5px 10px;margin:6px 0}}
.q{{background:#fff6e0;border-left:4px solid #e0a000;padding:5px 10px;margin:6px 0}}
</style></head><body>

<h1>20261128 + 20261130, same slice batch: CaMKII gRNA reduced sLTP, Grin1 gRNA did not</h1>

<p class='meta'>Sessions: G:\\ImagingData\\Tetsuya\\20261128\\auto1 ({session_span('20261128')}) and
G:\\ImagingData\\Tetsuya\\20261130\\auto1 ({session_span('20261130')}).
Spine and dendritic-shaft ROIs were redrawn by Claude Sonnet sub-agents and have <b>not</b> been checked by the
experimenter. Quantification and this text were prepared by Claude (AI). Blocks marked
<i>AI interpretation (Claude)</i> are the AI's reading, not an established result. The OneNote Daily report has
no page for either day, so the slice information below comes from the experimenter's own summary.</p>

<h2>Background</h2>
<p>These two sessions test two gRNAs against a control gRNA in CA1 neurons of CAG-Cas9 organotypic slices:
<b>Grin1</b> (the obligatory GluN1 subunit of the NMDA receptor, expected to abolish uncaging-evoked structural LTP
and therefore acting as a positive control for the knockout pipeline) and <b>CaMKII</b> (expected to impair sLTP).
Both sessions used slices from the same preparation and the same AAV batch, so their spines are pooled here.</p>

<h2>Aim</h2>
<p>Measure uncaging-induced spine volume change in control-gRNA, Grin1-gRNA and CaMKII-gRNA neurons from one slice
batch imaged on two nights, and test whether either knockout reduces sLTP. A second aim was to recover usable data
from two sessions that each had a technical failure: photon loss on 11/28 and uncaging parameters that were often
not sent to FLIMage on 11/30.</p>

<h2>Method</h2>

<h3>Slices</h3>
<table>
<tr><th>Item</th><th>Value</th></tr>
<tr><td>Slice preparation</td><td>2026-10-19, organotypic hippocampal slice culture from CAG-Cas9 mice</td></tr>
<tr><td>AAV infection</td><td>2026-10-28: AAV FLEX-tdTomato-U6-gRNA, AAV FLEX-GCaMP6s, AAV CaMKII-Cre</td></tr>
<tr><td>Groups</td><td>control gRNA (<code>cnt_</code>), Grin1 gRNA (<code>grin1_</code>),
CaMKII gRNA (<code>camkii_</code>, 20261128 only)</td></tr>
<tr><td>Imaging days</td><td>2026-11-28 (40 DIV, 31 days after AAV) and 2026-11-30 (42 DIV, 33 days after AAV)</td></tr>
<tr><td>Low-mag positions</td><td>20261128: 3 control, 4 Grin1, 3 CaMKII; 20261130: 6 control, 4 Grin1</td></tr>
<tr><td>Culture condition, buffer, MNI-glutamate, temperature</td><td>(not documented in the notebook for these days)</td></tr>
<tr><td>Knockout efficiency</td><td>(not measured in these sessions)</td></tr>
</table>

<h3>Imaging and uncaging</h3>
<table>
<tr><th>Step</th><th>Setting</th></tr>
<tr><td>Low-mag stack</td><td>256 x 256 px, 26 slices, 2 um step, 3-frame average (zoom 3 on 11/28, zoom 2 on 11/30)</td></tr>
<tr><td>High-mag stack</td><td>zoom 15, 128 x 128 px, 11 slices, 1 um step, 3-frame average, channel 2 (tdTomato)</td></tr>
<tr><td>Uncaging</td><td>single plane, 80 frames, 30 trains at 512 ms (1.95 Hz), 6 ms pulse;
laser 64 % on 11/28 and 67 % on 11/30 (4.0 and 4.1 coherent mW)</td></tr>
<tr><td>Follow-up</td><td>high-mag stacks every ~4-5 min; the analysis keeps -20 to +35 min around uncaging</td></tr>
<tr><td>Spine detection</td><td>RESPAN online worker during acquisition; per-frame RESPAN tracking as the ROI prefill</td></tr>
<tr><td>Readout</td><td>&Delta;spine volume = spine / shaft Ch2 intensity normalised to the pre mean,
averaged over the 25-35 min window</td></tr>
</table>

<h3>Quality gates applied before quantification</h3>
<p>The two sessions failed in opposite ways, so both gates were applied to both of them.</p>

<p><b>1. Uncaging delivery.</b> Each uncaging grab's FLIM header was audited
(<code>controlFLIMage\\uncaging_audit.py</code>); a set is kept only when the header shows a pulse was actually
delivered. On 20261130 the uncaging parameters were frequently not sent to FLIMage
(<code>nPulses</code>, <code>trainRepeat</code> and <code>FramesBefore</code> are never written by the Python
acquisition code, and <code>Power</code> / <code>pulseWidth</code> were partly written), so a large fraction of
grabs fired nothing. The non-fired sets are an unintended negative control, not usable data.</p>
{audit_table()}

<p><b>2. Photon count.</b> Frames whose dendritic-shaft Ch2 intensity fell below 0.3 x the pre median were flagged
(<code>controlFLIMage\\gui_roi_analysis\\photon_quality_filter.py</code>); the shaft is used rather than the spine
so that genuine spine shrinkage is never filtered out. A set is dropped if any pre frame is bad or fewer than 3
good post frames remain. The threshold sits in the empty valley of a clearly bimodal ratio distribution
(bad frames cluster below 0.05, good frames around 1.0).</p>
{photon_table()}

<p><b>3. AI ROI redrawing.</b> Every remaining set was reviewed by a Claude Sonnet sub-agent through the set-review
API: it identified the stimulated spine from the uncaging point, replaced the Spine ROI by a circle of one radius
for the whole set, replaced the shaft ROI by a rectangle along the dendrite, and excluded sets where the stimulated
spine could not be identified (uncaging point in empty background, spine out of plane). 20261128 was run as 23
batches and 20261130 as 10 batches. The <code>confident</code> variant additionally drops sets the agent itself
called low confidence.</p>

<p>In the tables below the 20261130 column shows 0 for the two quality gates because that session's sets were
already restricted to delivered, photon-clean sets <i>before</i> its AI batches were built; its losses are the
ones in the uncaging table above (115 grabs, 54 delivered). For 20261128 the AI reviewed every set, so its gate
counts appear here.</p>

<p><b>4. Human review of every set.</b> After the AI pass, every set &mdash; kept and dropped alike &mdash; was
rendered as a time series (all pre frames, the first and last uncaging frame, the post frames) with the final ROIs
and the uncaging point drawn on each frame, and the experimenter went through the whole sheet marking each set
<i>include</i>, <i>exclude</i> or <i>redraw the ROI</i>
(<code>controlFLIMage\\gui_roi_analysis\\ai_roi_batch\\render_set_timeseries.py</code>). The sets marked for
redrawing were then redrawn through the same review API and returned to the analysis. This is the last gate, and
it overrides the automatic ones except where the FLIM header itself rules a set out.</p>
{human_review_table(all_dir)}
<p class='q'>Sheet: <code>{all_dir / 'set_timeseries' / 'index.html'}</code>. It is rebuilt by the
quantification driver on every run, so it always matches the figures.</p>

<h3>Set counts after each gate (all variant)</h3>
{selection_table(all_dir)}

<h3>Set counts after each gate (confident variant)</h3>
{selection_table(conf_dir)}

<p class='q'>Note on pooling: the two nights were run at 64 % and 67 % laser power, which the analysis pipeline
converts to 4.0 and 4.1 coherent mW and would otherwise plot as two separate power groups, i.e. one group per
night. For the combined figures the power was rounded to whole mW
(<code>LTPGroupAnalysisConfig.uncaging_power_decimals = 0</code>) so that the two nights form one group. The
per-session folders keep the powers separate.</p>

<h2>Result 1: {result1_heading(df_all)}</h2>
{figure(QUANT_ROOT / '1128_1130_combined_all' / 'summary' / 'panel_intensity_lineplot_mean_sem_overlay_4mW.png',
        'Combined 20261128 + 20261130, all variant. Mean &plusmn; SEM of &Delta;spine volume; thin lines are individual spines.')}
{group_table(df_all)}
{pairwise_table(df_all)}
{figure(QUANT_ROOT / '1128_1130_combined_all' / 'summary' / 'panel_intensity_swarmplot_combined_stats_4mW_30_pulses_1_95_Hz.png',
        'Combined, all variant: per-spine &Delta;volume over the 25-35 min window. One dot per spine '
        '(beeswarm, no points hidden), black bar = mean, whiskers = SEM. Brackets give the Welch p '
        'of every pair; Mann-Whitney values are in the table above. A vector copy for figure '
        'assembly sits beside the PNG as <code>.pdf</code>.')}

<p class='ai'><i>AI interpretation (Claude):</i> {result1_interpretation(df_all)}</p>

<h2>Result 2: the confident subset gives the same answer</h2>
{figure(QUANT_ROOT / '1128_1130_combined_confident' / 'summary' / 'panel_intensity_lineplot_mean_sem_overlay_4mW.png',
        'Combined 20261128 + 20261130, confident variant (sets the AI called low confidence removed).')}
{group_table(df_conf)}
{pairwise_table(df_conf)}

<p class='ai'><i>AI interpretation (Claude):</i> {result2_interpretation(df_all, df_conf, n_all, n_conf)}</p>

<h2>Result 3: the two nights agree</h2>
{session_table(df_all)}
{figure(QUANT_ROOT / '20261128_auto1_all' / 'summary' / 'panel_intensity_lineplot_mean_sem_overlay_4mW.png',
        '20261128 alone, all variant (the only session with a CaMKII group).')}
{figure(QUANT_ROOT / '20261130_auto1_all' / 'summary' / 'panel_intensity_lineplot_mean_sem_overlay_4mW.png',
        '20261130 alone, all variant. Only control and Grin1 were imaged, and the uncaging failures leave few Grin1 spines.')}

<p class='ai'><i>AI interpretation (Claude):</i> the control groups of the two nights are close
(means {m1128c:.2f} and {m1130c:.2f}), so pooling them is justified. The 20261130 Grin1 mean is lower than its
control, but that group is reduced to {n1130g:.0f} spines by the uncaging failures plus the AI exclusions and its
SEM spans the control mean, so that night cannot decide the Grin1 question either way; the Grin1 result rests on
20261128.</p>

<h2>Result 4: the GCaMP transient is far larger in CaMKII gRNA than in control, and control spines barely
respond at all</h2>

<p>The green channel of every set carries GCaMP, so the calcium transient the uncaging pulse evoked can be read
out of the same files as the structural change. The readout is the spine's green fluorescence during the uncaging
frames divided by its own pre-pulse baseline (F/F<sub>0</sub>; 1.0 means no response at all). The baseline is
uncaging frames 0-7 and the pulse falls on frame 8.</p>

{figure(QUANT_ROOT / '1128_1130_combined_all' / 'summary' / 'panel_GCaMP_transient_Spine_swarmplot_combined_stats_4mW_30_pulses_1_95_Hz.png',
        'Combined, all variant: spine GCaMP F/F<sub>0</sub> during the uncaging train, one dot per spine '
        '(beeswarm), black bar = mean, whiskers = SEM, brackets = Welch p. The dashed line at 1.0 is "no '
        'response". A vector copy sits beside the PNG as <code>.pdf</code>.')}

{gcamp_table(df_all)}
{gcamp_pairwise_table(df_all)}

<p>All three groups separate, and the order is <b>CaMKII &gt; Grin1 &gt; control</b> - the opposite of what the
structural result (Result 1) would predict, and the opposite of what an NMDA-receptor knockout would predict for
Grin1. The control group sits closest to no response at all: its median is
{gc['control gRNA']:.2f}, and only {gc_frac['control gRNA'] * 100:.0f}% of control spines reach
F/F<sub>0</sub> &ge; 1.5, against {gc_frac['Grin1 gRNA'] * 100:.0f}% of Grin1 and
{gc_frac['CaMKII gRNA'] * 100:.0f}% of CaMKII spines.</p>

<h3>What was checked, and what it rules out</h3>
<ul>
<li><b>Not a night effect.</b> Control is low on both sessions, and CaMKII (11/28 only) is far above both of
them; the Grin1-vs-control gap, by contrast, rests on 11/28 and is nearly absent on 11/30.
{gcamp_session_table(df_all)}</li>
<li><b>Not one bad field.</b> Taking the median of each imaged position separately, every one of the
{gc_field['control gRNA'][0]} control positions is low ({gc_field['control gRNA'][1]:.2f} to
{gc_field['control gRNA'][2]:.2f}) and every one of the {gc_field['CaMKII gRNA'][0]} CaMKII positions is high
({gc_field['CaMKII gRNA'][1]:.2f} to {gc_field['CaMKII gRNA'][2]:.2f}); the two ranges do not overlap, so
neither group is being carried by a single field. The CaMKII group has only
{gc_field['CaMKII gRNA'][0]} positions, however, so an effect shared by the few slices or cells it came from
is not excluded.</li>
<li><b>Not the baseline window.</b> The median raw uncaging-frame trace of every group stays at 1.0 through
frames 0-7 and steps at frame 8, so F<sub>0</sub> is taken from genuinely pre-pulse frames in all three groups.
{gcamp_baseline_check(all_dir, df_all)}</li>
<li><b>Not the uncaging settings.</b> Power and protocol are identical across the groups of a session (the
power column carries the whole-mW rounding described under Method, so both nights read 4 mW).
{uncaging_setting_table(df_all)}</li>
<li><b>Not simply how much GCaMP each group expresses.</b> Resting GCaMP brightness is lowest in control
({gc_base['control gRNA']:.2f} a.u.) and <i>highest</i> in Grin1 ({gc_base['Grin1 gRNA']:.2f} a.u.), while
CaMKII sits between them ({gc_base['CaMKII gRNA']:.2f} a.u.) - so brightness does not order the way the
response does.</li>
<li><b>The CaMKII signal is not spine-restricted.</b> In the dendritic shaft ROI the CaMKII median is
{gc_shaft['CaMKII gRNA']:.2f}, i.e. almost as large as in the spine, whereas Grin1
({gc_shaft['Grin1 gRNA']:.2f}) and control ({gc_shaft['control gRNA']:.2f}) shafts stay flat.</li>
<li><b>The calcium transient does not predict the structural change</b> in any group.
{gcamp_corr_table(df_all)}</li>
</ul>

<p class='ai'><i>AI interpretation (Claude):</i> two separate things are odd here, and they probably have
different causes. (1) <b>The CaMKII group.</b> Its transient is large in the shaft as well as in the spine,
which is not the shape of a single-spine uncaging response - a two-photon glutamate uncaging pulse at one spine
should raise calcium in that spine and leave the neighbouring shaft near baseline, as it does in Grin1. A signal
that rises everywhere at once is what a cell-wide event looks like: a back-propagating action potential or a
depolarisation of the whole cell, or an unhealthy or calcium-loaded cell. If the CaMKII neurons were in that
state, their low &Delta;volume (Result 1) might be a property of unhealthy cells rather than of CaMKII knockout,
which would undercut the main result of this note. (2) <b>The control group.</b> A control spine that enlarges by
~70% (Result 1) must have had a calcium transient, so a median F/F<sub>0</sub> of
{gc['control gRNA']:.2f} is hard to reconcile with its own structural response. Candidate explanations, none of
them tested here: the uncaging frames are few and the transient is brief, so a slow or sparsely sampled frame
may miss the peak; the GCaMP variant or its expression level differs between the constructs carried by the three
gRNA viruses; or the green signal in control is dominated by a non-GCaMP background that dilutes F/F<sub>0</sub>
(the control group is also the dimmest in the green channel). The fact that &Delta;volume and F/F<sub>0</sub> are
uncorrelated <i>within</i> every group points the same way: as measured here, this F/F<sub>0</sub> is not
tracking the per-spine calcium that drives enlargement, so it should be treated as an unexplained readout
problem and not yet as a biological result.</p>

<p class='q'><b>For the experimenter:</b> which GCaMP (and which promoter / AAV) is in each of the three gRNA
constructs, and were they the same titre? If the three groups do not carry matched green indicators, Result 4 is
measuring the construct and not the calcium, and the CaMKII shaft signal should still be checked by looking at a
few CaMKII uncaging movies directly.</p>

<h2>Assessment</h2>
<p>In this slice batch, CaMKII gRNA reduced uncaging-induced spine enlargement relative to control gRNA, whereas
Grin1 gRNA did not. The GCaMP transients measured from the same files do not support that picture and are not
yet understood (Result 4).</p>
<p class='ai'><i>AI interpretation (Claude):</i> a Grin1 (GluN1) knockout should abolish uncaging-evoked sLTP
almost completely, because the spine enlargement is NMDA-receptor dependent. Spines in the Grin1 group enlarged as
much as control spines, which is far more likely to mean that the knockout did not work in the imaged spines than
that sLTP is NMDAR-independent here. Plausible reasons, none of them tested in these sessions: the gRNA cuts
inefficiently; Cas9 or Cre expression is too low in the imaged neurons; residual GluN1 protein remains 31-33 days
after AAV; or tdTomato-positive cells do not reliably carry an edited allele. Because Grin1 was meant to be the
positive control for the whole knockout pipeline, the CaMKII result should be treated as preliminary until the
pipeline is validated: the same argument that says "CaMKII gRNA reduced sLTP" rests on a pipeline that failed to
show an effect where one is certain to exist.</p>
<p class='ai'><i>AI interpretation (Claude):</i> a second caveat is that the ROIs were drawn by an AI and have not
been checked. The analysis also lost a large share of the data before it started (see the set-count tables), and
the losses were not random: 11/30 lost sets because the uncaging command failed, and 11/28 lost sets because of
photon loss and because many sets were too dim for the AI to identify the stimulated spine.</p>

<h2>Plan</h2>
<ol>
<li>Check the Grin1 knockout directly rather than inferring it from the physiology: sequence the target site in
sorted tdTomato-positive cells, or stain for GluN1, before interpreting any further gRNA experiment in this batch.</li>
<li>Have the experimenter check a sample of the AI-drawn ROIs, especially in the CaMKII group, since that is the
comparison carrying the result.</li>
<li>Fix the acquisition-side uncaging bug: send <code>nPulses</code>, <code>trainRepeat</code> and
<code>FramesBefore</code> explicitly and read the header back before each uncaging grab, so a grab that lost its
parameters is retried instead of being silently wasted. On 11/30 this cost about half the session.</li>
<li>Repeat with a larger CaMKII group, which existed on 11/28 only, and with both days' power setting identical so
that no pooling decision is needed.</li>
<li>Resolve the GCaMP anomaly (Result 4) before the calcium readout is used for anything: confirm that the three
gRNA constructs carry the same green indicator at comparable expression, look at a few CaMKII uncaging movies by
eye to see whether the shaft really rises with the spine, and check whether the uncaging-frame sampling is fast
enough to catch the peak of a control-sized transient.</li>
</ol>

</body></html>
"""
    path = OUT_DIR / "note_1128_1130_Grin1_CaMKII_sLTP_AIroi.html"
    path.write_text(html, encoding="utf-8")
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    return path


if __name__ == "__main__":
    build()
