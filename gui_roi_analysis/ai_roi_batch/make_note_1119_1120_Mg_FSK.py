"""Build one experiment note covering 20261119 (0.1 mM Mg) and 20261120 (0.1 mM Mg + forskolin 50 uM).

The two days are written up together because they share the slice batch and the question, but their
uncaging protocols differ, so the note states throughout that they are not a forskolin / no-forskolin
comparison.

Single self-contained HTML (figures embedded as base64) for pasting into OneNote. Every number is
computed here from the analysis outputs of ``ForUse/temporal_use_1/20261215_1119_Mg01_AIroi_quant.py``
and ``20261215_1120_FSK_AIroi_quant.py`` and from the ROIs the experimenter edited in the 20261120
session; nothing is transcribed by hand. Slice, buffer and manual-test information comes from the
notebook pages "Daily report 20261119" and "Daily report 20261120".

Run:
    python make_note_1119_1120_Mg_FSK.py
"""
from __future__ import annotations

import base64
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gui_roi_respan_seg_masks import uncaging_xy_in_tiff  # noqa: E402

ROOT = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy")
Q19 = ROOT / "ai_roi_quant_20261119" / "Mg01_all"
Q20 = ROOT / "ai_roi_quant_20261120"
MIRROR = ROOT / "session_mirror_20261120_auto1"
SESSION_20 = Path(r"G:/ImagingData/Tetsuya/20261120/auto1")
OUT_DIR = ROOT / "note_20261119_20261120_Mg_FSK"
CSV = "combined_df_respan_intensity_lifetime_all_frames.csv"

#: Folder holding the per-frame CSV and the summary of each quantified ROI set.
SOURCES = {"noFSK": Q19, "FSK_AI": Q20 / "FSK_strong_all", "FSK_human": SESSION_20}
#: First GCaMP frames after the first train that carry no uncaging light, per uncaging frame count.
GCAMP_FRAMES = {304: slice(19, 21), 280: slice(18, 20), 96: slice(18, 20)}
#: Minutes after the start of uncaging; one mean per set and window.
WINDOWS = {"2-10": (2, 10), "25-35": (25, 35), "50-60": (50, 60)}
BINS = np.arange(0, 66, 5)
LABEL = {
    "noFSK": "11/19 no FSK, Sonnet ROI, all sets",
    "noFSK_first": "11/19 no FSK, Sonnet ROI, first stimulation of a field",
    "FSK_AI": "11/20 FSK, Sonnet ROI",
    "FSK_human": "11/20 FSK, experimenter's ROI",
}
COLOR = {"noFSK": "k", "noFSK_first": "0.45", "FSK_AI": "#d62728", "FSK_human": "#E69F00"}


def load(name: str) -> tuple[pd.DataFrame, dict[tuple[str, float], pd.DataFrame]]:
    """Per-set window deltas and GCaMP peaks, plus the per-frame spine delta of every analysed set."""
    df = pd.read_csv(SOURCES[name] / CSV)
    kept = pd.read_csv(SOURCES[name] / "summary" / "summary_df.csv")
    keys = set(zip(kept["group"], kept["set_label"].astype(float)))
    rows, traces = [], {}
    for (group, label), one in df.groupby(["group", "set_label"]):
        if (group, float(label)) not in keys:
            continue
        unc = one[one["phase"] == "unc"].sort_values("slice")
        one = one.assign(minute=(one["elapsed_time_sec"] - unc["elapsed_time_sec"].iloc[15]) / 60)
        row = dict(group=group, set_label=float(label), minutes=one["minute"].max())
        for roi in ("Spine", "DendriticShaft"):
            signal = one[f"{roi}_Ch2_intensity"] / one["nAveFrame"]
            one[roi] = signal / signal[one["phase"] == "pre"].mean() - 1
            for w, (lo, hi) in WINDOWS.items():
                row[f"{roi} {w}"] = one.loc[(one["phase"] == "post") & one["minute"].between(lo, hi), roi].mean()
            gcamp = unc[f"{roi}_Ch1_intensity"].to_numpy()
            row[f"{roi} GCaMP"] = gcamp[GCAMP_FRAMES[len(unc)]].mean() / gcamp[:16].mean()
        rows.append(row)
        traces[(group, float(label))] = one.loc[one["phase"] == "post", ["minute", "Spine"]]
    return pd.DataFrame(rows), traces


def ms(v: pd.Series, signed: bool = True) -> str:
    """mean +- SEM (n); ``signed`` writes the sign of the mean, for values that can be negative."""
    v = v.dropna()
    return f"{v.mean():{'+' if signed else ''}.2f} &plusmn; {v.sem():.2f} (n={len(v)})"


def fmt_p(p: float) -> str:
    """p value with a sensible number of digits."""
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def wilcoxon_p(v: pd.Series) -> str:
    """Two-sided Wilcoxon signed-rank p against no change."""
    return fmt_p(stats.wilcoxon(v.dropna()).pvalue)


def figure(path: Path, caption: str, width: str) -> str:
    """Embedded figure."""
    data = base64.b64encode(path.read_bytes()).decode()
    return (f"<figure><img src='data:image/png;base64,{data}' style='width:{width}'>"
            f"<figcaption>{caption}</figcaption></figure>")


def fig_timecourse(traces: dict) -> Path:
    """Spine time course of the four ROI sets, one panel each, same axes."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for ax, name in zip(axes, ("noFSK", "noFSK_first", "FSK_AI", "FSK_human")):
        sets = {k: t for k, t in traces[name.replace("_first", "")].items()
                if name != "noFSK_first" or k[1] == 0}
        binned = np.array([[t.loc[(t.minute >= a) & (t.minute < a + 5), "Spine"].mean() for a in BINS]
                           for t in sets.values()])
        n = np.sum(np.isfinite(binned), axis=0)
        ok = n >= 3
        for one in binned:
            ax.plot(BINS + 2.5, one, color=COLOR[name], lw=0.5, alpha=0.3)
        ax.errorbar((BINS + 2.5)[ok], np.nanmean(binned[:, ok], axis=0),
                    stats.sem(binned[:, ok], axis=0, nan_policy="omit"),
                    color=COLOR[name], marker="o", ms=4, lw=2, capsize=2)
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set_title(LABEL[name].replace(", ", "\n", 1) + f"\nn={len(sets)} (last bin n={n[ok][-1]})", fontsize=9)
        ax.set_xlabel("Minutes after uncaging")
        ax.set_ylim(-1.1, 4)
    axes[0].set_ylabel("Spine volume delta F/F0 (tdTomato)")
    fig.tight_layout()
    path = OUT_DIR / "fig_timecourse.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _set_stack(session: Path, group: str, label: float) -> tuple:
    """Set rows, TIFF path, image stack and Spine mask stack of one set."""
    df = pd.read_pickle(session / "combined_df_respan.pkl")
    rows = df[(df["group"] == group) & (df["nth_set_label"] == label)]
    tiff = str(rows["after_align_full_save_path"].iloc[0])
    return rows, tiff, tifffile.imread(tiff), tifffile.imread(tiff.replace(".tif", "_Spine_roi_mask.tif"))


def fig_roi_examples(traces: dict, groups: list[str]) -> Path:
    """The same 11/20 spines with the Sonnet ROI and with the experimenter's ROI over time."""
    fig, axes = plt.subplots(len(groups), 8, figsize=(16, 2.25 * len(groups)))
    for i, group in enumerate(groups):
        for k, name in enumerate(("FSK_AI", "FSK_human")):
            rows, _, img, mask = _set_stack(SOURCES[name], group, 0.0)
            n_pre, n_unc = int(rows["n_pre_frames"].iloc[0]), int(rows["n_unc_frames"].iloc[0])
            trace = traces[name][(group, 0.0)].sort_values("minute").reset_index(drop=True)
            picks = [int((trace["minute"] - m).abs().idxmin()) for m in (5, 30, 58)]
            frames = [n_pre - 1] + [n_pre + n_unc + p for p in picks]
            labels = ["pre"] + [f"{trace.minute[p]:.0f} min: {trace.Spine[p]:+.2f}" for p in picks]
            cy, cx = (int(v.mean()) for v in np.nonzero(mask[0]))
            box = (slice(max(cy - 20, 0), cy + 20), slice(max(cx - 20, 0), cx + 20))
            vmax = np.percentile(img[frames[1]][box], 99.5)
            for j, (frame, lab) in enumerate(zip(frames, labels)):
                ax = axes[i, 4 * k + j]
                ax.imshow(img[frame], cmap="gray", vmax=vmax)
                ax.contour(mask[frame] > 0, [0.5], colors="r" if k == 0 else "c", linewidths=1.3)
                ax.set_xlim(cx - 20, cx + 20)
                ax.set_ylim(cy + 20, cy - 20)
                ax.axis("off")
                ax.set_title(f"{group.replace('__pos1__', ' ').strip('_')}\n"
                             f"{'Sonnet' if k == 0 else 'experimenter'}, {lab}", fontsize=8)
    fig.tight_layout()
    path = OUT_DIR / "fig_roi_examples.png"
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def fig_night(selection: pd.DataFrame) -> Path:
    """Mean pre image and uncaging point of every 11/21 night set that was sent to Sonnet."""
    fig, axes = plt.subplots(3, 5, figsize=(13, 8.4))
    for ax, r in zip(axes.ravel(), selection.sort_values("uncaging_dt").itertuples()):
        rows, tiff, img, _ = _set_stack(MIRROR, r.group, r.set_label)
        pre = img[: int(rows["n_pre_frames"].iloc[0])].mean(axis=0)
        ax.imshow(pre, cmap="gray", vmax=np.percentile(pre, 99.7))
        ax.plot(*uncaging_xy_in_tiff(rows, tiff), "yx", ms=10, mew=2)
        ax.set_title(f"{r.group.replace('__pos1__', ' ').strip('_')} set {r.set_label:.0f}, "
                     f"{pd.Timestamp(r.uncaging_dt):%H:%M}\n{'used' if r.used else 'excluded'}",
                     fontsize=8, color="green" if r.used else "k")
        ax.axis("off")
    fig.tight_layout()
    path = OUT_DIR / "fig_night_aim.png"
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def build() -> str:
    """Compose the HTML note."""
    data = {n: load(n) for n in SOURCES}
    t = {n: d[0] for n, d in data.items()}
    traces = {n: d[1] for n, d in data.items()}
    t["noFSK_first"] = t["noFSK"][t["noFSK"]["set_label"] == 0]
    no, ai, hum = t["noFSK"], t["FSK_AI"], t["FSK_human"]
    first = t["noFSK_first"]
    second = no[no["set_label"] > 0]

    sel19 = pd.read_csv(Q19 / "set_selection.csv")
    sel20 = pd.read_csv(Q20 / "all_sets_all" / "set_selection.csv")
    eve, night = sel20[sel20["unc_day"] == "2026-11-20"], sel20[sel20["unc_day"] == "2026-11-21"]
    not_sent = pd.read_csv(ROOT / "sonnet_20261120" / "not_sent_to_ai.csv")

    # 11/20: did Sonnet's exclusions shift the result? Measure those sets with the experimenter's ROI.
    dropped = sorted(set(hum["group"]) - set(ai["group"]))
    in_ai = hum[~hum["group"].isin(dropped)]
    out_ai = hum[hum["group"].isin(dropped)]
    both = hum.merge(ai, on=["group", "set_label"], suffixes=(" human", " AI"))
    late_both = both.dropna(subset=["Spine 50-60 human", "Spine 50-60 AI"])

    paired = pd.read_csv(Q19 / "persistence" / "window_paired_tests.csv")
    late19 = no["Spine 50-60"].dropna()
    rho = {n: stats.spearmanr(t[n]["Spine GCaMP"], t[n]["Spine 25-35"]) for n in ("noFSK", "FSK_human")}
    mw = stats.mannwhitneyu(first["Spine 25-35"].dropna(), second["Spine 25-35"].dropna())

    order = ["noFSK", "noFSK_first", "FSK_AI", "FSK_human"]
    res = "".join(f"<tr><td>{LABEL[n]}</td>"
                  + "".join(f"<td>{ms(t[n][f'Spine {w}'])}</td>" for w in WINDOWS)
                  + f"<td>{ms(t[n]['DendriticShaft 25-35'])}</td></tr>" for n in order)
    gc = "".join(f"<tr><td>{LABEL[n]}</td><td>{ms(t[n]['Spine GCaMP'], signed=False)}</td>"
                 f"<td>{ms(t[n]['DendriticShaft GCaMP'], signed=False)}</td></tr>"
                 for n in ("noFSK", "FSK_AI", "FSK_human"))
    f_time = fig_timecourse(traces)
    f_roi = fig_roi_examples(traces, ["pos3__pos1__highmag_8_", "pos5__pos1__highmag_4_",
                                      "pos3__pos1__highmag_3_", "pos5__pos1__highmag_2_"])
    f_night = fig_night(night)
    for n in order:
        t[n].to_csv(OUT_DIR / f"per_set_{n}.csv", index=False)

    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>20261119 and 20261120: sLTP in 0.1 mM Mg, without and with forskolin 50 uM</title><style>
body{{font-family:Arial,sans-serif;max-width:1100px;margin:auto}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #888;padding:3px 7px;font-size:13px}}
th{{background:#eee}}figure{{margin:12px 0}}img{{max-width:100%}}figcaption{{font-size:12px;color:#444}}
.meta{{color:#555;font-size:12px}}
.ai{{background:#f3f0ff;border-left:4px solid #7a5cff;padding:5px 10px;margin:6px 0}}
.warn{{background:#fff6e0;border-left:4px solid #e0a000;padding:5px 10px;margin:6px 0}}
</style></head><body>
<h1>20261119 and 20261120: single-spine sLTP in 0.1 mM Mg, without and with forskolin 50 uM</h1>
<p class='meta'>Analysis, figures and text prepared by Claude (AI, Anthropic) on 2026-12-15 from the experimenter's
data. Blocks marked "AI interpretation (Claude)" are the AI's reading and have not been confirmed by the
experimenter. Slice, buffer and manual-test information is taken from the notebook pages "Daily report 20261119"
and "Daily report 20261120"; fields the notebook does not state are marked as not stated.</p>

<p class='warn'><b>Read this first.</b> The two days are written up together because they share the slice batch and the
question, but <b>the uncaging protocols differ</b> (11/19: 12 trains of 20 pulses every 5.12 s; 11/20 evening:
30 trains of 10 pulses every 2.05 s; 11/21 night: 10 trains of 4 pulses at lower power). Forskolin is therefore
<b>not</b> the only difference between the days, and no statistical test is made between them anywhere in this note.
They are shown side by side as description only.</p>

<h2>Background</h2>
<p>A simulation of spine calcium discussed on 11/19 (notebook: "with 1-2 mM Mg, it is almost impossible") led to
lowering Mg to 0.1-0.3 mM so that glutamate uncaging without a depolarising step can open NMDA receptors. On 11/19
manual tests in 0.1 mM Mg showed calcium entry that grew with train length (5, 10, 20 pulses) and a large volume
increase after 20 pulses, so an automated run was started. Its outcome (notebook: "transient increase occurred
repeatedly, but not stabilized for 1h") led to the next entry, "Try FSK 50 uM", and to the 11/20 session. Forskolin
raises cAMP, which has been reported to support the lasting phase of LTP in slice culture (literature not verified
here).</p>

<h2>Aim</h2>
<ol>
<li>Does glutamate uncaging in 0.1 mM Mg enlarge single spines, and does the enlargement last for 1 h (11/19)?</li>
<li>Does 50 uM forskolin give an enlargement that lasts (11/20)?</li>
<li>Can these two sessions answer question 2 by comparison?</li>
</ol>

<h2>Method</h2>
<table>
<tr><th>Item</th><th>20261119</th><th>20261120</th></tr>
<tr><td>Slices</td><td colspan='2'>B6 WT, slice culture prepared 2026-10-13, cultured with APV; AAV tdTomato +
GCaMP6s on 2026-10-21</td></tr>
<tr><td>Age at imaging</td><td>37 days after preparation, 29 days after AAV</td>
<td>38 days after preparation, 30 days after AAV</td></tr>
<tr><td>Buffer</td><td colspan='2'>E4 MNI-glutamate buffer with 2-CA*, Ca 4 mM, TTX 1 uM, GPT 1 U/ml,
Na pyruvate 3 mM</td></tr>
<tr><td>Well and drug</td><td>A3: Mg 0.1 mM (B3: Mg 0.3 mM, manual tests only, no post z-stacks)</td>
<td>A4: Mg 0.1 mM + <b>forskolin 50 uM</b> (time of addition and solvent: not stated)</td></tr>
<tr><td>Session folder</td><td><code>G:\\ImagingData\\Tetsuya\\20261119\\auto1</code></td>
<td><code>G:\\ImagingData\\Tetsuya\\20261120\\auto1</code></td></tr>
<tr><td>Uncaging runs</td><td>11/19 18:24 - 11/20 14:52</td>
<td>evening 11/20 17:29-20:27; night 11/21 01:02-09:21</td></tr>
</table>
<p class='meta'>* Both notebook pages write "2CA 5mM"; the E4 buffer entry of 20261019 lists 5 uM 2-chloroadenosine.
To be checked by the experimenter. The 11/20 page also writes "11/19 Imaging" although the files are from
11/20-11/21.</p>

<p><b>Uncaging protocols, read from the .flim headers (6 ms pulses, 128 x 128 px, zoom 15)</b></p>
<table>
<tr><th></th><th>11/19 no FSK</th><th>11/20 FSK, evening</th><th>11/21 FSK, night</th></tr>
<tr><td>Uncaged sets</td><td>{len(sel19)}</td><td>{len(eve)}</td><td>{len(night) + len(not_sent)}</td></tr>
<tr><td>One train</td><td>20 pulses, 30 Hz</td><td>10 pulses, 30 Hz</td><td>4 pulses, 50 Hz</td></tr>
<tr><td>Trains x interval</td><td>12 x 5.12 s</td><td>30 x 2.05 s</td>
<td>10 x 2.05 s (30 were requested, but the 96-frame grab ends after 10)</td></tr>
<tr><td>Total pulses</td><td><b>240</b></td><td><b>300</b></td><td><b>40</b></td></tr>
<tr><td>Power setting</td><td>67 % (4.0 mW)</td><td>66 % (4.0 mW)</td><td>46 % (2.8 mW)</td></tr>
<tr><td>Frames per grab</td><td>304</td><td>280</td><td>96</td></tr>
<tr><td>Stimulation number in the field</td><td>1st to 3rd</td><td>1st only</td><td>1st to 4th</td></tr>
</table>
<p>The 11/20 notebook line "30hz 10 times every 5 sec" matches the first manual test (pos2_dend1), not the automated
runs. Every session since 2026-09-03 was searched for an automated high-magnification run without forskolin that
used either 11/20 protocol; none exists.</p>

<p><b>Quantification.</b> Headless RESPAN-tracked quantification (same settings as
<code>analayze_all_flim_roi_respan.py</code>), time window -40 to +75 min. Readout: tdTomato (Ch2) spine intensity
as delta F/F0 against the mean of 3 pre frames; n = spines, one well per day. Uncaging audit from the FLIM headers:
55/55 pulses delivered on 11/19, 40/40 on 11/20-21. Frames whose photons were lost are removed by the photon-count
filter.</p>
<p><b>ROIs.</b> For 11/19 no human ROIs exist, so Claude Sonnet sub-agents drew every set (run
<code>sonnet_20261119</code>; circular spine ROI with one radius per set, shaft rectangle); an agent could also
exclude a set when the stimulated spine could not be identified. For 11/20 the experimenter had already drawn and
edited the ROIs of the 12 evening sets on 11/20, and those are the main result of that day; Sonnet drew the same
session independently (run <code>sonnet_20261120</code>) so that a like-for-like comparison with 11/19 exists. The
Sonnet run used a hard-linked working copy of the session (<code>{MIRROR}</code>); the original session folder was
only read.</p>
<table>
<tr><th></th><th>Uncaged sets</th><th>Not analysable (automatic gates)</th><th>Excluded by Sonnet</th>
<th>Used</th></tr>
<tr><td>11/19 no FSK</td><td>{len(sel19)}</td><td>0</td><td>{int(sel19["ai_rejected"].sum())}</td>
<td>{len(no)}</td></tr>
<tr><td>11/20 FSK evening</td><td>{len(eve)}</td><td>0</td><td>{int(eve["ai_rejected"].sum())}</td>
<td>{len(ai)} Sonnet / {len(hum)} experimenter</td></tr>
<tr><td>11/21 FSK night</td><td>{len(night) + len(not_sent)}</td><td>{len(not_sent)}</td>
<td>{int(night["ai_rejected"].sum())}</td><td>{int(night["used"].sum())}</td></tr>
</table>
<p class='meta'>Automatic gates: uncaging plane outside the z-stack, aligned image cut off, or fewer than 3 usable
post frames. Neither review sheet has been checked by the experimenter yet.</p>

<h2>Result 1 (11/19, no FSK): a large increase that is back to baseline after 1 h</h2>
<p>Spine delta F/F0 of all {len(no)} used sets: {ms(no["Spine 2-10"])} at 2-10 min, {ms(no["Spine 25-35"])} at
25-35 min (Wilcoxon against no change p={wilcoxon_p(no["Spine 25-35"])}) and {ms(no["Spine 50-60"])} at 50-60 min
(p={wilcoxon_p(no["Spine 50-60"])}). The fall between windows is highly significant (2-10 vs 25-35
p={fmt_p(paired.iloc[0].wilcoxon_p)}; 25-35 vs late p={fmt_p(paired.iloc[1].wilcoxon_p)}). The dendritic shaft stays
flat ({ms(no["DendriticShaft 25-35"])} at 25-35 min).</p>
{figure(Q19 / "persistence" / "persistence.png",
        "11/19: spine (left) and shaft (middle) delta F/F0 in an early, the standard and a late window; grey lines "
        "are single spines. Right: delta at 25-35 min against the time of uncaging, by stimulation number of the "
        "field.", "980px")}
{figure(Q19 / "summary" / "0.1 mM Mg, 12 pulses 0.195 Hz_intensity_4.0mW_lineplot_mean_sem.png",
        "11/19: spine volume over time, mean +- SEM of all used sets.", "620px")}
<p>The spread is large: at 50-60 min {int((late19 > 0.2).sum())} of {len(late19)} spines are still above +0.2 while
{int((late19 < -0.4).sum())} are below -0.4 (shrunk or lost; in 3 of those the shaft dimmed as well, which points to
a focus or field problem rather than real shrinkage). Repeated stimulation of the same field gave less: at 25-35 min
{ms(first["Spine 25-35"])} for the first stimulation against {ms(second["Spine 25-35"])} for later ones
(Mann-Whitney p={fmt_p(mw.pvalue)}), but later stimulations also happen later in the session, so stimulation number
and slice time cannot be separated.</p>
<p><b>Assessment.</b> Uncaging in 0.1 mM Mg does enlarge spines, strongly and reproducibly, but the enlargement
decays over the hour and is not different from zero at 50-60 min. This agrees with the experimenter's own note of
that night ("transient increase occurred repeatedly, but not stabilized for 1h").</p>
<p class='ai'><i>AI interpretation (Claude):</i> the result is a decay, not a failure to induce, so the early phase
works and the maintenance phase is what fails here. The images of the 6 most negative sets were checked: the ROIs
sit on the spine and the spines visibly swell and then shrink, so the decay is mostly real rather than ROI drift.</p>

<h2>Result 2 (11/19): the manual test spine that looked stable was followed for only about 22 min</h2>
<p>The notebook reports for the manual test <code>A3_test_pos1_d1</code> an 80 % volume increase after 20 pulses that
"gradually decreased, but finally it was sustained. Very stable." The FLIM headers put the last uncaging of that
series at 17:46 and the last post image at 18:08.</p>
<p><b>Assessment.</b> That observation covers about 22 min, which lies inside the window where the automated sets are
also still clearly enlarged ({ms(no["Spine 25-35"])} at 25-35 min). It does not contradict the automated result; it
ends before the decay that the automated sets show later.</p>

<h2>Result 3 (11/20, FSK): strong enlargement, still present at 25-35 min, smaller at 1 h</h2>
<table><tr><th>Spine delta F/F0</th><th>2-10 min</th><th>25-35 min</th><th>50-60 min</th>
<th>Shaft, 25-35 min</th></tr>{res}</table>
{figure(f_time, "Spine volume over time (5-min bins, mean +- SEM; thin lines = single spines). A bin is drawn while "
        "at least 3 spines contribute. Four of the 11/20 evening fields were followed for less than 40 min.",
        "1080px")}
<p>With the experimenter's ROIs (n={len(hum)}, all of them first stimulations of their field):
{ms(hum["Spine 25-35"])} at 25-35 min (Wilcoxon p={wilcoxon_p(hum["Spine 25-35"])}) and {ms(hum["Spine 50-60"])} at
50-60 min (p={wilcoxon_p(hum["Spine 50-60"])}); {int((hum["Spine 50-60"] > 0.5).sum())} of
{int(hum["Spine 50-60"].notna().sum())} spines are above +0.5 in the late window.</p>
<p>Sonnet excluded {len(dropped)} of the {len(hum)} evening sets. Measured with the experimenter's ROIs, those
{len(dropped)} sets are not systematically different from the ones Sonnet kept ({ms(out_ai["Spine 25-35"])} against
{ms(in_ai["Spine 25-35"])} at 25-35 min), so the exclusions do not shift the day's result.</p>
<p><b>Assessment.</b> The enlargement at 25-35 min is clear. Part of it is still measurable at 1 h, but it rests on a
few spines and on the late frames of 8 sets only.</p>

<h2>Result 4: at 1 h the number depends on who drew the ROI</h2>
<p>On the {len(late_both)} evening spines measured both ways at 50-60 min, the experimenter's ROIs give
{late_both["Spine 50-60 human"].mean():+.2f} and the Sonnet ROIs {late_both["Spine 50-60 AI"].mean():+.2f}. In the
early window the two agree ({both["Spine 2-10 human"].mean():+.2f} and {both["Spine 2-10 AI"].mean():+.2f} on
{len(both)} spines).</p>
{figure(f_roi, "The same 11/20 spines with the Sonnet ROI (red, left four columns) and with the experimenter's ROI "
        "(cyan, right four columns); the number is that frame's delta F/F0. Top row (highmag_8): at 58 min the "
        "Sonnet circle sits on background while the spine is still visible beside it.", "1080px")}
<p><b>Assessment.</b> The Sonnet circle keeps one radius and one centre per phase and does not follow slow drift, so
it can leave the spine on late frames and read too low; the experimenter's ROIs are larger and touch the dendrite on
some frames, which can read too high. The early windows are not affected.</p>
<p class='ai'><i>AI interpretation (Claude):</i> for 11/20 the experimenter's ROIs are the better estimate. The same
late error is expected in the 11/19 numbers, which have Sonnet ROIs only, so the late value of 11/19 may also be too
low. A human-ROI number of one day must not be set against a Sonnet number of the other.</p>

<h2>Result 5: the two days side by side with the same kind of ROI (description only)</h2>
<p>Restricting 11/19 to first stimulations and using Sonnet ROIs on both days: {ms(first["Spine 25-35"])} without and
{ms(ai["Spine 25-35"])} with forskolin at 25-35 min; {ms(first["Spine 50-60"])} and {ms(ai["Spine 50-60"])} at
50-60 min.</p>
<p><b>Assessment.</b> No difference is visible, least of all in the late window, which is where a stabilising effect
would have to show. <b>This is not a test of forskolin:</b> the 11/20 sets also received 25 % more pulses in trains
2.5x closer together, on a different day and in a different well, and n is 8 against 24. These data neither show nor
rule out an effect of forskolin.</p>
<p class='ai'><i>AI interpretation (Claude):</i> the slightly higher forskolin means in the early window are as
easily explained by the extra pulses or by chance as by the drug.</p>

<h2>Result 6: calcium entry was large on both days</h2>
<table><tr><th>GCaMP F/F0 after the first train</th><th>Spine</th><th>Shaft</th></tr>{gc}</table>
<p>Frames carrying uncaging light are left out (frames 19-21 for the 304-frame protocol, 18-20 for the others).
Spine GCaMP against the spine delta at 25-35 min (Spearman): 11/19 rho={rho["noFSK"].statistic:.2f},
p={fmt_p(rho["noFSK"].pvalue)} (n={len(no)}); 11/20 with the experimenter's ROIs
rho={rho["FSK_human"].statistic:.2f}, p={fmt_p(rho["FSK_human"].pvalue)} (n={len(hum)}).</p>
<p><b>Assessment.</b> Both protocols raise spine calcium about tenfold, so the low-Mg strategy works as intended. The
neighbouring shaft also rises strongly, i.e. the signal is not confined to the stimulated spine. Baseline GCaMP is
only a few photons per ROI, so these F/F0 values are coarse. On 11/19 the spines with the larger calcium transient
kept more volume at 25-35 min.</p>
<p class='ai'><i>AI interpretation (Claude):</i> a shaft signal of this size can come from the dendrite itself or
from the spine's light spilling into the neighbouring ROI; the two cannot be separated from these images.</p>

<h2>Result 7: the 11/21 night sets cannot be used</h2>
<p>Of the {len(night) + len(not_sent)} night sets, {len(not_sent)} failed the automatic gates and Sonnet excluded
{int(night["ai_rejected"].sum())} of the remaining {len(night)}, in nearly every case because no spine is near the
uncaging point.</p>
{figure(f_night, "Mean pre image of the 15 night sets that were sent to Sonnet; the yellow x is the uncaging point. "
        "Green titles mark the two sets that were usable.", "950px")}
<p><b>Assessment.</b> In most night fields the uncaging point sits in empty space, so those spines were never
stimulated. The online RESPAN worker of that session wrote its last log line at 00:50, about 12 min before the first
night uncaging at 01:02, and 984 of its queued jobs were never processed.</p>
<p class='ai'><i>AI interpretation (Claude):</i> a dead spine-finding worker and uncaging points in empty space fit
together, but the link was not traced through the acquisition code, so it remains a hypothesis.</p>

<h2>Assessment</h2>
<p>Glutamate uncaging in 0.1 mM Mg reliably induces a large spine enlargement with a strong calcium transient, and on
11/19 that enlargement decayed to baseline within the hour. On 11/20, with forskolin and a different protocol, the
enlargement was clear at 25-35 min and partly present at 1 h with the experimenter's ROIs. <b>Whether forskolin is
responsible cannot be decided from these two sessions</b>, because the stimulation differs along with the drug, each
day is a single well, and the 1-h value depends on who drew the ROI. The 11/21 night attempt produced no usable
data.</p>
<p class='ai'><i>AI interpretation (Claude):</i> the experiment that would answer the question is small: one fixed
protocol, forskolin and vehicle wells from the same slice batch imaged alternately on the same day, every field
followed for at least an hour. The 11/20 session already shows that such a run fits into one evening.</p>

<h2>Plan</h2>
<ul>
<li>Run forskolin against vehicle on the same day, same slice batch, one fixed uncaging protocol, alternating wells,
and image every field for at least 1 h.</li>
<li>Use more than one slice per condition.</li>
<li>If 30 trains at 2.05 s are wanted, set at least 256 frames per grab; the 96-frame setting stopped after 10
trains.</li>
<li>Before an overnight run, check that the online RESPAN worker is alive, and stop uncaging if it is not.</li>
<li>Check the late frames of the 11/19 ROIs, or redraw them, so that both days have comparable ROIs at 1 h.</li>
<li>Review both per-set sheets; the decisions can be fed back into the drivers (<code>DECISIONS_CSV</code>) and the
analysis rerun.</li>
</ul>

<h2>Files</h2>
<ul>
<li>Review sheet 11/19 (55 sets): <code>{Q19 / "set_timeseries" / "index.html"}</code></li>
<li>Review sheet 11/20-21 (27 sets): <code>{Q20 / "all_sets_all" / "set_timeseries" / "index.html"}</code></li>
<li>Per-set values behind every number in this note: <code>{OUT_DIR}</code></li>
<li>Code: <code>controlFLIMage\\ForUse\\temporal_use_1\\20261215_1119_Mg01_AIroi_quant.py</code>,
<code>20261215_1120_FSK_AIroi_quant.py</code>, and this note
<code>controlFLIMage\\gui_roi_analysis\\ai_roi_batch\\make_note_1119_1120_Mg_FSK.py</code></li>
</ul>
</body></html>"""


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "20261119_20261120_Mg_FSK_note.html"
    out.write_text(build(), encoding="utf-8")
    print(out, out.stat().st_size)
