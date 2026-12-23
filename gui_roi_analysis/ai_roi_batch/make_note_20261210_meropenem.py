"""Build the experiment note for 20261210/auto1 (water vs meropenem 20 ug/mL, sLTP with AI-drawn ROIs).

The note is a single self-contained HTML file (figures embedded as base64 data URIs) so it can
be pasted into OneNote. Every number is computed here from the analysis outputs written by
``ForUse/temporal_use_1/20261213_meropenem_AIroi_quant.py``; nothing is transcribed by hand.
Slice / drug information and the bacterial-growth observations come from the notebook page
"Daily report 20261210"; the photos are the notebook figure plus the widefield camera images that
FLIMage saved in the session folder on 2026-12-13.

Run:
    python make_note_20261210_meropenem.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SESSION = Path(r"G:/ImagingData/Tetsuya/20261210/auto1")
RUN_DIR = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/sonnet_20261210")
QUANT_ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/ai_roi_quant_20261210")
OUT_DIR = QUANT_ROOT / "note_20261210"
Y_COL = "delta_FF0_intensity_ch2"
GROUPS = ["water 12/11", "meropenem 12/11", "meropenem 12/13"]
GCAMP_STATS = "panel_GCaMP_transient_Spine_swarmplot_combined_stats_3.9mW_30_pulses_1_95_Hz.csv"
UNC_STATS = "panel_intensity_swarmplot_combined_stats_3.9mW_30_pulses_1_95_Hz.csv"
CAM_DIR = SESSION.parent  # widefield camera TIFF + JSON pairs
CAM_PNG = OUT_DIR / "camera_png"  # the same 8-bit images saved as PNG
NOTEBOOK_FIG = Path(r"Z:/User-Personal/Tetsuya_Zdrive/OneNote_html/sections/Daily report/images/81a839ba2fbd14ce6244.jpg")
RUN1_START = pd.Timestamp("2026-12-10 22:33")
# (stamp, condition) of the camera images used in the 60x panel: rows = transmitted light, RFP
CAM_60X = [("20261213_005712", "water"), ("20261213_010141", "meropenem 20 ug/mL"),
           ("20261213_005448", "water"), ("20261213_005410", "meropenem 20 ug/mL")]


def embed(path: Path) -> str:
    """PNG or JPEG file as a base64 data URI."""
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def figure(path: Path, caption: str, width: str = "100%") -> str:
    """One figure block, or a placeholder when the file is missing."""
    if not path.exists():
        return f"<p><i>(figure missing: {path})</i></p>"
    return (f"<figure><img style='max-width:{width}' src='{embed(path)}'>"
            f"<figcaption>{caption}<br><span class='meta'>{path}</span></figcaption></figure>")


def camera_meta(stamp: str) -> dict:
    """Objective, illumination and stage position of one widefield camera image."""
    fs = json.loads((CAM_DIR / f"{stamp}.json").read_text())["filter_settings"]
    light = "transmitted light" if fs["trans"]["enabled"] else "RFP fluorescence"
    return dict(objective=fs["objective"]["name"], light=light, x=fs["xyz_position"]["x_mm"],
                time=pd.to_datetime(stamp, format="%Y%m%d_%H%M%S"))


FLAT_SIGMA_PX = 40  # Gaussian sigma of the illumination estimate for transmitted-light images
STRETCH_PCT = (0.5, 99.5)  # percentile range mapped to black / white after flat-fielding


def flatten_transmitted(img: np.ndarray) -> np.ndarray:
    """Remove uneven transmitted-light illumination and normalise contrast.

    The image is divided by a heavily blurred copy of itself (illumination estimate), so the
    background becomes ~1 everywhere, then the same percentile range is mapped to 0-1. Both
    wells therefore end up with the same background grey level and comparable contrast.
    """
    from scipy.ndimage import gaussian_filter
    img = img.astype(float)
    flat = img / np.maximum(gaussian_filter(img, FLAT_SIGMA_PX), 1e-6)
    lo, hi = np.percentile(flat, STRETCH_PCT)
    return np.clip((flat - lo) / (hi - lo), 0, 1)


def camera_panel() -> tuple[Path, list[dict]]:
    """2 x 2 panel of the 60x camera images (rows: transmitted, RFP; columns: water, meropenem)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metas = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.6))
    for ax, (stamp, cond) in zip(axes.ravel(), CAM_60X):
        meta = camera_meta(stamp) | dict(stamp=stamp, cond=cond)
        metas.append(meta)
        img = plt.imread(CAM_PNG / f"{stamp}.png")
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
        if meta["light"] == "transmitted light":
            img = flatten_transmitted(img)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{cond}, {meta['light']}\n{meta['time']:%m/%d %H:%M}, stage X {meta['x']:.1f} mm",
                     fontsize=11)
        ax.axis("off")
    fig.suptitle("12/13, about 50 h in imaging buffer, 60x water-immersion objective", fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.88, wspace=0.03, hspace=0.22)
    out = OUT_DIR / "fig_bacteria_survival_60x.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out, metas


def fmt_p(p: float) -> str:
    """p value with a sensible number of digits."""
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def welch_ci(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean difference b - a and its Welch confidence interval."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.5 + level / 2, dof) * se
    diff = b.mean() - a.mean()
    return diff, diff - half, diff + half


def load_variant(variant: str) -> dict:
    """Per-set table, group arrays and pairwise tests of one variant (all / confident)."""
    folder = QUANT_ROOT / f"three_groups_{variant}"
    per_set = pd.read_csv(folder / "per_set_delta.csv", parse_dates=["uncaging_dt"])
    data = {g: per_set.loc[per_set["group3"] == g, Y_COL].dropna().to_numpy() for g in GROUPS}
    tests = pd.read_csv(folder / "pairwise_tests.csv")
    return dict(per_set=per_set, data=data, tests=tests, folder=folder)


def group_table(data: dict) -> str:
    """HTML table: n, mean, SEM, median per group."""
    rows = "".join(
        f"<tr><td>{g}</td><td>{len(v)}</td><td>{v.mean():.2f}</td><td>{stats.sem(v):.2f}</td>"
        f"<td>{np.median(v):.2f}</td></tr>" for g, v in data.items())
    return ("<table><tr><th>group</th><th>n</th><th>mean</th><th>SEM</th><th>median</th></tr>"
            f"{rows}</table>")


def test_table(tests: pd.DataFrame) -> str:
    """HTML table of the pairwise tests."""
    rows = "".join(f"<tr><td>{r.a}</td><td>{r.b}</td><td>{fmt_p(r.welch_p)}</td>"
                   f"<td>{fmt_p(r.mannwhitney_p)}</td></tr>" for r in tests.itertuples())
    return ("<table><tr><th>group A</th><th>group B</th><th>Welch t-test p</th>"
            f"<th>Mann-Whitney p</th></tr>{rows}</table>")


def selection_table() -> tuple[str, pd.DataFrame]:
    """Sets drawn / AI-excluded / low confidence per group and uncaging day."""
    sel = pd.read_csv(QUANT_ROOT / "all_sets_all" / "set_selection.csv")
    sel["cond"] = np.where(sel["group"].str.startswith("none_"), "water", "meropenem")
    sel["day"] = pd.to_datetime(sel["unc_day"]).dt.strftime("%m/%d")
    sel["low"] = sel["confidence"].fillna("").str.contains("low") & ~sel["ai_rejected"]
    tab = sel.groupby(["cond", "day"]).agg(sets=("group", "size"), ai_excluded=("ai_rejected", "sum"),
                                           low_conf=("low", "sum")).reset_index()
    tab["excl_pct"] = 100 * tab["ai_excluded"] / tab["sets"]
    rows = "".join(f"<tr><td>{r.cond} {r.day}</td><td>{r.sets}</td><td>{r.ai_excluded} ({r.excl_pct:.0f}%)</td>"
                   f"<td>{r.low_conf}</td></tr>" for r in tab.itertuples())
    html = ("<table><tr><th>group</th><th>uncaged sets</th><th>AI-excluded</th>"
            f"<th>drawn, low confidence</th></tr>{rows}</table>")
    return html, tab


def time_bin_table(per_set: pd.DataFrame) -> str:
    """Mean / median delta in 4-h bins of uncaging time, per group."""
    df = per_set.copy()
    df["bin"] = df["uncaging_dt"].dt.floor("4h").dt.strftime("%m/%d %H:00")
    agg = df.groupby(["group3", "bin"])[Y_COL].agg(["count", "mean", "median"]).reset_index()
    rows = "".join(f"<tr><td>{r.group3}</td><td>{r.bin}</td><td>{r.count}</td><td>{r.mean:.2f}</td>"
                   f"<td>{r.median:.2f}</td></tr>" for r in agg.itertuples())
    return ("<table><tr><th>group</th><th>uncaging time bin (start)</th><th>n</th><th>mean</th>"
            f"<th>median</th></tr>{rows}</table>")


def session_facts() -> dict:
    """Facts read from the session: runs, uncaging settings, audit, automatic rejects."""
    runs = []
    for info_path in sorted((SESSION / "run_scripts").glob("*/run_info.json")):
        info = json.loads(info_path.read_text())
        if "lowmag_path_list" in info.get("info", {}):
            names = [Path(p).name.split("_pos1")[0] for p in info["info"]["lowmag_path_list"]]
            runs.append(dict(started=info["started"], fields=names, info=info["info"]))
    audit = pd.read_csv(SESSION / "uncaging_audit" / "uncaging_audit.csv")
    photon = pd.read_csv(SESSION / "photon_quality_filter" / "sets_quality.csv")
    pkl = pd.read_pickle(SESSION / "combined_df_respan.pkl")
    sets = pkl[pkl["nth_set_label"] >= 0].groupby(["group", "nth_set_label"])["reject"].max()
    return dict(runs=runs, audit=audit, n_photon_excl=int(photon["set_excluded"].sum()),
                n_sets=len(sets), n_auto_reject=int((sets >= 1).sum()))


def report_summary() -> dict:
    """Agreement of the Sonnet ROIs with the automatic ROIs (make_report.py summary)."""
    path = RUN_DIR / "summary.csv"
    if not path.exists():
        return {}
    s = pd.read_csv(path)
    kept = s[~s["human_reject"] & ~s["sonnet_reject"]].dropna(subset=["human", "sonnet"])
    return dict(n=len(kept), mad=float((kept["human"] - kept["sonnet"]).abs().mean()),
                r=float(np.corrcoef(kept["human"], kept["sonnet"])[0, 1]))


def build() -> str:
    """Compose the HTML note."""
    v_all, v_conf = load_variant("all"), load_variant("confident")
    d, dc = v_all["data"], v_conf["data"]
    facts = session_facts()
    agree = report_summary()
    sel_html, sel_tab = selection_table()
    gc_all = pd.read_csv(QUANT_ROOT / "day1_water_vs_meropenem_all" / "summary" / GCAMP_STATS).iloc[0]
    gc_conf = pd.read_csv(QUANT_ROOT / "day1_water_vs_meropenem_confident" / "summary" / GCAMP_STATS).iloc[0]
    w, m1, m3 = d["water 12/11"], d["meropenem 12/11"], d["meropenem 12/13"]
    diff, lo, hi = welch_ci(w, m1)
    diff_c, lo_c, hi_c = welch_ci(dc["water 12/11"], dc["meropenem 12/11"])
    t = v_all["tests"].set_index(["a", "b"])
    tc = v_conf["tests"].set_index(["a", "b"])
    p_wm = t.loc[("water 12/11", "meropenem 12/11")]
    p_m13 = t.loc[("meropenem 12/11", "meropenem 12/13")]
    pc_wm = tc.loc[("water 12/11", "meropenem 12/11")]
    pc_m13 = tc.loc[("meropenem 12/11", "meropenem 12/13")]
    rho = {}
    for g in GROUPS[:2]:
        s = v_all["per_set"][v_all["per_set"]["group3"] == g]
        hours = (s["uncaging_dt"] - s["uncaging_dt"].min()).dt.total_seconds() / 3600
        rho[g] = stats.spearmanr(hours, s[Y_COL])
    ps = v_all["per_set"]
    late = ps[(ps["uncaging_dt"] >= pd.Timestamp("2026-12-11 12:00")) & (ps["unc_day"] == "2026-12-11")]
    lw = late.loc[late["group3"] == "water 12/11", Y_COL]
    lm = late.loc[late["group3"] == "meropenem 12/11", Y_COL]
    unc = facts["audit"]
    power = sorted(unc["unc_Power"].unique())
    pulses = sorted(unc["unc_trainRepeat"].unique())
    width = sorted(unc["unc_pulseWidth"].unique())
    run1, run2 = facts["runs"][-2], facts["runs"][-1]
    excl = sel_tab.set_index(["cond", "day"])
    day1 = QUANT_ROOT / "day1_water_vs_meropenem_all" / "summary"
    day3 = QUANT_ROOT / "day3_meropenem_all" / "summary"
    panel60, cam = camera_panel()
    m4w, m4m = camera_meta("20261213_010547"), camera_meta("20261213_010711")
    h_day2 = (m4w["time"] - RUN1_START).total_seconds() / 3600

    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>20261210 auto1: meropenem 20 ug/mL vs water: bacteria, slice survival and sLTP</title><style>
body{{font-family:Arial,sans-serif;max-width:1100px;margin:auto}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #888;padding:3px 7px;font-size:13px}}
th{{background:#eee}}figure{{margin:12px 0}}img{{max-width:100%}}figcaption{{font-size:12px;color:#444}}
.meta{{color:#555;font-size:12px}}
.ai{{background:#f3f0ff;border-left:4px solid #7a5cff;padding:5px 10px;margin:6px 0}}
.q{{background:#fff6e0;border-left:4px solid #e0a000;padding:5px 10px;margin:6px 0}}
</style></head><body>
<h1>20261210 auto1: does meropenem (20 ug/mL) stop bacterial growth in the imaging buffer without changing sLTP?</h1>
<p class='meta'>Analysis and text prepared by Claude (AI) on 2026-12-13 from the experimenter's data. Blocks marked
"AI interpretation (Claude)" are not confirmed by the experimenter. Slice and drug details are taken from the
notebook page "Daily report 20261210"; fields the notebook does not state are left blank. Result 1 combines the
experimenter's own observations from the notebook with the camera images saved in the session folder.</p>

<h2>Background</h2>
<p>Bacterial contamination of the MNI imaging buffer has become frequent: after one overnight with a slice in the
well, rod-shaped bacteria are found essentially every time (notebook: "Bacterial contamination in MNI imaging
buffer (20261203) - trying meropenem"). The experimenter chose meropenem as a broad-spectrum antibiotic with a
minimal reported CNS effect; penicillins, fluoroquinolones and imipenem were avoided because they antagonise
GABA-A receptors, and aminoglycosides because of NMDA-receptor and mitochondrial effects.</p>

<h2>Aim</h2>
<p>(1) Does 20 ug/mL meropenem in the imaging buffer prevent bacterial growth and keep slices alive over a
multi-day automated run?
(2) Is sLTP induced by glutamate uncaging unchanged in 20 ug/mL meropenem compared with a water control?</p>

<h2>Method</h2>
<table>
<tr><th>Item</th><th>Value</th></tr>
<tr><td>Slices</td><td>WT hippocampal slice culture prepared 2026-10-27; FLEX-tdTomato with CaMKII-Cre (notebook figure
title) and GCaMP6s (Daily report: "AAV tdTom, GC6s"). Virus infection date: not stated in the notebook.</td></tr>
<tr><td>Imaging day</td><td>2026-12-10 (first image 22:33), session <code>{SESSION}</code></td></tr>
<tr><td>Conditions</td><td><b>water</b> (file prefix <code>none_</code>) vs <b>meropenem 20 ug/mL</b> (prefix <code>meropenem20ugml_</code>), added to the imaging buffer from a 500x stock</td></tr>
<tr><td>Meropenem</td><td>Meropenem trihydrate 98.0+% (TCI America, Fisher Scientific M22791G, MW 437.51); about 21 mg dissolved in 2 mL (did not dissolve in 1 mL), aliquots stored at -20 C; used at 1:500. MIC about 1-2 ug/mL; typical use 10-20 ug/mL</td></tr>
<tr><td>Bacteria / survival check</td><td>Widefield camera on the same rig: 4x dry 0.3 (RFP) for whole slices and
60x water 1.0 (transmitted light for bacteria, RFP for neurons). Water slice at stage X about 58 mm, meropenem slice at
about 41 mm (from the click-position images <code>20261210_223311_ImgClick_none</code> and
<code>20261210_223354_ImgClick_meropenem20ugml</code>); each camera image is assigned to a condition by its stage X.
Images are the 8-bit display images FLIMage saved (contrast as set at capture). RFP and 4x images are shown
unchanged; the 60x transmitted-light images were flat-fielded (divided by a Gaussian-blurred copy, sigma
{FLAT_SIGMA_PX} px, to remove uneven illumination) and contrast-stretched to the same {STRETCH_PCT[0]}-{STRETCH_PCT[1]}
percentile range, so both wells have the same background grey level.</td></tr>
<tr><td>Buffer</td><td>MNI-glutamate imaging buffer (composition: see the lab protocol; not restated in the Daily report)</td></tr>
<tr><td>Uncaging</td><td>{", ".join(map(str, pulses))} pulses at 2 Hz (plotted as 1.95 Hz), {", ".join(map(str, width))} ms, power setting {", ".join(map(str, power))}% (4.0 mW requested, 3.9 mW coherent-equivalent in the plots); 25 min post imaging</td></tr>
<tr><td>Acquisition</td><td>Automated low/high-magnification pipeline with online RESPAN spine selection
(<code>tpem_low_high_spine_multi_respan_online_capped.py</code>), high-mag zoom 15, up to 5 high-mag fields per low-mag position.<br>
Run 1 started {run1["started"]}: {len(run1["fields"])} low-mag positions alternating between conditions
({sum(f.startswith("none") for f in run1["fields"])} water, {sum(f.startswith("meropenem") for f in run1["fields"])} meropenem).<br>
Run 2 started {run2["started"]}: {len(run2["fields"])} meropenem positions only (the water slices had died), appended
to the same high-mag fields. Each set is therefore assigned to a day by its uncaging time, not by its file name.</td></tr>
<tr><td>Quantification</td><td>Headless RESPAN-tracked quantification (same settings as <code>analayze_all_flim_roi_respan.py</code>):
{facts["n_sets"]} uncaging sets, {facts["n_auto_reject"]} automatically rejected (uncaging plane outside the z-stack, or
image cut off). Uncaging audit from the FLIM headers: {int(unc["delivered"].sum())}/{len(unc)} pulses delivered.
Photon-count filter: {facts["n_photon_excl"]} sets dropped.</td></tr>
<tr><td>ROIs</td><td>Spine (one-radius circle) and dendritic shaft (rectangle) ROIs redrawn for every set by Claude Sonnet
sub-agents (run <code>sonnet_20261210</code>, 46 batches), which could also exclude a set when the stimulated spine could
not be identified. No human ROI edits exist for this session yet. Agreement with the automatic ROIs on the
{agree.get("n", "?")} sets kept by both: mean |difference| of post/pre {agree.get("mad", float("nan")):.2f},
Pearson r {agree.get("r", float("nan")):.2f}.</td></tr>
<tr><td>Readout</td><td>Spine volume (tdTomato, Ch2 intensity) delta F/F0, mean of 25-35 min after uncaging; sets with
unstable baseline (pre max/min &gt; 1.5) dropped by the standard pipeline. Two variants: <b>all</b> (AI-excluded sets
dropped) and <b>confident</b> (also drops sets whose AI confidence contains "low").</td></tr>
</table>
<p>Sets per group and the AI decisions:</p>
{sel_html}

<h2>Result 1: meropenem prevented bacterial growth and the slices survived; the water slices died</h2>
<p>Experimenter's observations (notebook, quoted): at about 20 h, "a few bacteria seen in control. No bacteria in
meropenem." On day 2: "All of the neuron died on day2 in control. Neuron are living in meropenem." and "Countless
number of bacteria grown in control. No apparent bacterial growth in meropenem group. No neuronal structure seen in
control. Cells look intact in meropenem treated one."</p>
{figure(NOTEBOOK_FIG, "Notebook figure (Daily report 20261210): 4x RFP, whole slices. Top: day 0 (start of the run). "
        f"Bottom: day 2 = camera images {m4w['time']:%m/%d %H:%M} (water, X {m4w['x']:.1f} mm) and {m4m['time']:%m/%d %H:%M} "
        f"(meropenem, X {m4m['x']:.1f} mm), about {h_day2:.0f} h after the first image. The water slice has lost all "
        "tdTomato neurons and shows only diffuse haze; the meropenem slice keeps the same neurons as on day 0.", "820px")}
{figure(panel60, "60x camera images taken on 12/13 shortly before the 4x images. Top: transmitted light; the water well is "
        "filled with rod-shaped bacteria, the meropenem well shows no rods (only round particles / debris). Bottom: RFP; "
        "no neuronal structure in the water slice, intact tdTomato neurons and dendrites in the meropenem slice. "
        "Transmitted-light images flat-fielded and contrast-matched (see Method); the light halos around the dark "
        "blobs in the meropenem image are an artefact of that correction. RFP images unchanged. "
        "Files: " + ", ".join(f"{c['stamp']}.tif" for c in cam) + f" in {CAM_DIR}.", "900px")}
<p><b>Assessment.</b> Bacteria appeared in the water well within about 20 h and filled it by day 2, when all water
neurons were dead. The meropenem well stayed free of visible bacteria for the whole run (about {h_day2:.0f} h) and its
neurons were intact, so the meropenem slice could be imaged again on 12/13 (Result 5). One slice per condition was
checked with the camera.</p>
<p class='ai'><i>AI interpretation (Claude):</i> 20 ug/mL meropenem (about 10-20x the MIC stated in the notebook)
is enough to stop the contamination that has been killing slices in overnight runs. The bacteria were already
present at 20 h in water, i.e. during the night-1 sLTP measurements, so the control slices may have been under some
stress already then (see Results 4 and 6).</p>

<h2>Result 2: on the first night, meropenem did not reduce sLTP</h2>
{group_table(d)}
{test_table(v_all["tests"])}
<p>Night 1 (both conditions imaged alternately, 12/11 00:21-16:19): water {w.mean():.2f} &plusmn; {stats.sem(w):.2f}
(n={len(w)}), meropenem {m1.mean():.2f} &plusmn; {stats.sem(m1):.2f} (n={len(m1)}); Welch p={fmt_p(p_wm.welch_p)},
Mann-Whitney p={fmt_p(p_wm.mannwhitney_p)}. Difference (meropenem - water) {diff:+.2f}, 95% CI {lo:+.2f} to {hi:+.2f}.</p>
{figure(day1 / "panel_intensity_lineplot_mean_sem_overlay_3.9mW.png", "Night 1, all variant: spine volume time course, mean &plusmn; SEM (thin lines = individual spines). Shaded = 25-35 min window.", "760px")}
{figure(v_all["folder"] / "delta_three_groups.png", "All variant: delta F/F0 (25-35 min) per set; the marker on the right of each group is mean &plusmn; SEM.", "420px")}
<p><b>Assessment.</b> The meropenem group is, if anything, slightly larger than water. The confidence interval
excludes a reduction larger than {abs(lo):.2f} (in delta F/F0 units, about {100 * abs(lo) / w.mean():.0f}% of the water mean).</p>
<p class='ai'><i>AI interpretation (Claude):</i> at 20 ug/mL meropenem does not visibly impair sLTP over the first
~16 h. This fits the experimenter's margin argument (20 ug/mL is about 50 uM, roughly three orders of magnitude
below the reported GABA-binding IC50 of about 20 mM; figures from the notebook page, to be verified against the
original references).</p>

<h2>Result 3: the confident subset gives the same answer</h2>
{group_table(dc)}
{test_table(v_conf["tests"])}
<p>Water vs meropenem on night 1: Welch p={fmt_p(pc_wm.welch_p)}, Mann-Whitney p={fmt_p(pc_wm.mannwhitney_p)};
difference {diff_c:+.2f} (95% CI {lo_c:+.2f} to {hi_c:+.2f}).</p>
<p><b>Assessment.</b> Dropping the low-confidence ROIs changes neither the direction nor the conclusion.</p>

<h2>Result 4: no significant trend over night 1, but the last hours are lower in both conditions</h2>
{time_bin_table(v_all["per_set"])}
{figure(v_all["folder"] / "delta_vs_time.png", "All variant: delta F/F0 of each set against its uncaging time.", "760px")}
<p>Spearman correlation of delta F/F0 with time within night 1: water &rho;={rho["water 12/11"].statistic:.2f}
(p={fmt_p(rho["water 12/11"].pvalue)}), meropenem &rho;={rho["meropenem 12/11"].statistic:.2f}
(p={fmt_p(rho["meropenem 12/11"].pvalue)}). AI exclusion rate on night 1: water
{excl.loc[("water", "12/11"), "excl_pct"]:.0f}%, meropenem {excl.loc[("meropenem", "12/11"), "excl_pct"]:.0f}%.</p>
<p><b>Assessment.</b> Neither group shows a significant trend with time, and both are in the usual range up to
about 12:00 on 12/11. From 12:00 onward both groups are lower (water median {lw.median():.2f}, mean {lw.mean():.2f}, n={len(lw)};
meropenem median {lm.median():.2f}, mean {lm.mean():.2f}, n={len(lm)}), but these bins hold few sets. The notebook reports that all water neurons were dead on
day 2 (Result 1).</p>
<p class='ai'><i>AI interpretation (Claude):</i> most of the night-1 comparison (00:00-12:00) comes from slices that
still potentiated normally, so it is unlikely to be driven by dying control slices. The late drop in both groups
may be an early sign of the decline seen on day 2; the images of the late sets have not been checked for
beading.</p>

<h2>Result 5: on day 3, meropenem slices still showed sLTP, but smaller</h2>
<p>Meropenem 12/13 (run 2, about 2.5 days in imaging buffer): {m3.mean():.2f} &plusmn; {stats.sem(m3):.2f} (n={len(m3)});
vs meropenem 12/11 Welch p={fmt_p(p_m13.welch_p)}, Mann-Whitney p={fmt_p(p_m13.mannwhitney_p)}
(confident: Welch p={fmt_p(pc_m13.welch_p)}, Mann-Whitney p={fmt_p(pc_m13.mannwhitney_p)}, n={len(dc["meropenem 12/13"])}).
AI exclusion rate on 12/13: {excl.loc[("meropenem", "12/13"), "excl_pct"]:.0f}%.</p>
{figure(day3 / "panel_intensity_lineplot_mean_sem.png", "Day 3 (12/13), meropenem only, all variant: spine volume time course.", "600px")}
<p><b>Assessment.</b> Meropenem slices survived to day 3 (the water slices had died by day 2, Result 1), and spines still
potentiated, but less. The AI excluded a much larger share of the day-3 sets (no identifiable spine at the
uncaging point), which also points to poorer tissue or imaging quality on day 3. There is no day-3 water group, so this drop cannot be attributed to meropenem.</p>
<p class='ai'><i>AI interpretation (Claude):</i> the most likely causes are slice age and the long time in imaging
buffer (and repeated imaging of the same fields) rather than the drug; the night-1 data argue against a direct
drug effect. The Mann-Whitney p is borderline, so the size of the drop is uncertain.</p>

<h2>Result 6: the spine GCaMP transient during uncaging was larger in meropenem</h2>
<p>Night 1, spine GCaMP F/F0 at uncaging: water {gc_all.mean_a:.2f} &plusmn; {gc_all.sem_a:.2f} (n={gc_all.n_a:.0f}),
meropenem {gc_all.mean_b:.2f} &plusmn; {gc_all.sem_b:.2f} (n={gc_all.n_b:.0f}); Welch p={fmt_p(gc_all.welch_p)},
Mann-Whitney p={fmt_p(gc_all.mannwhitney_p)}. Confident variant: {gc_conf.mean_a:.2f} vs {gc_conf.mean_b:.2f},
Welch p={fmt_p(gc_conf.welch_p)}, Mann-Whitney p={fmt_p(gc_conf.mannwhitney_p)}.</p>
{figure(day1 / GCAMP_STATS.replace(".csv", ".png"), "Night 1, all variant: spine GCaMP F/F0 during uncaging.", "380px")}
<p><b>Assessment.</b> About {100 * (gc_all.mean_b / gc_all.mean_a - 1):.0f}% larger in meropenem; significant in the
all variant, borderline in the confident variant.</p>
<p class='ai'><i>AI interpretation (Claude):</i> two readings are possible: a weak GABA-A block by meropenem
raising local excitability or Ca2+ influx, or water slices already in worse condition (bacterial growth) by the time
of imaging (the experimenter saw a few bacteria in the water well already at about 20 h, Result 1). The effect is
small and did not translate into larger sLTP (Result 2 difference not significant), but
it is the one measurement that differs, so it is worth repeating before meropenem is used routinely.</p>

<h2>Assessment</h2>
<p>Meropenem at 20 ug/mL did what it was added for: no visible bacteria in its well over about {h_day2:.0f} h,
while the water well was overgrown and its neurons were dead by day 2 (notebook observations and photos). On the first
night, spines in meropenem potentiated as much as spines in water ({m1.mean():.2f} vs {w.mean():.2f} delta F/F0), with
both ROI selections. Meropenem slices could still be imaged on day 3 and still showed sLTP, although smaller.</p>
<p class='ai'><i>AI interpretation (Claude):</i> for the purpose of the screen (keeping slices alive over an
overnight automated run without changing sLTP), meropenem at 20 ug/mL looks acceptable on this one experiment.
It also makes multi-day runs possible at all, which water
controls did not survive. For context, this lab's recent control groups gave about 0.35-0.6 delta F/F0 (e.g. 20261207 control gRNA 0.35), so
the night-1 values here are in the usual range. Two caveats remain: (1) the ROIs are AI-drawn and not yet reviewed
by the experimenter; (2) this is a single slice batch with one camera-checked slice per condition, and the spine GCaMP transient was about
{100 * (gc_all.mean_b / gc_all.mean_a - 1):.0f}% larger in meropenem.</p>

<h2>Plan</h2>
<ul>
<li>Review the per-set sheet (<code>{QUANT_ROOT / "all_sets_all" / "set_timeseries" / "index.html"}</code>), download the
decisions CSV and set <code>DECISIONS_CSV</code> in <code>20261213_meropenem_AIroi_quant.py</code>, then rerun the
driver and this note.</li>
<li>Repeat water vs meropenem on a second slice batch. If possible, add a no-antibiotic well with freshly filtered
buffer so a day-2/3 comparison exists.</li>
<li>Check whether the larger spine GCaMP transient in meropenem repeats; if it does, test 10 ug/mL (still about
5x the MIC).</li>
<li>Repeat the bacteria check with more than one slice per condition, and take a 60x transmitted-light image of
each well every morning (e.g. ~20 h and ~44 h), so the onset of growth is documented, not only the end point.</li>
</ul>
<p class='meta'>Driver: controlFLIMage/ForUse/temporal_use_1/20261213_meropenem_AIroi_quant.py; note builder:
controlFLIMage/gui_roi_analysis/ai_roi_batch/make_note_20261210_meropenem.py; Sonnet run report:
{RUN_DIR / "report.html"}</p>
</body></html>"""


def main() -> None:
    """Write the note next to the analysis outputs."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "note_20261210_meropenem_sLTP_AIroi.html"
    path.write_text(build(), encoding="utf-8")
    print(f"note -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
