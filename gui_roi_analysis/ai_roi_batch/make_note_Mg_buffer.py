"""Build one experiment note on the low-Mg imaging buffer, 20261117-20261120.

It merges three pieces of work:

* the stability of unstimulated spines: one field before and after adding Mg (20250623, measured
  again by ``mg_washin.py``). The separate-field comparison of the 2026 sessions
  (``unstim_stability.py``) was removed on 2026-12-18 at the experimenter's request,
* the calcium part of "20261118: which uncaging protocol raises spine calcium in 2 mM Mg?",
* the sLTP note on 20261119 (0.1 mM Mg) and 20261120 (0.1 mM Mg + forskolin 50 uM).

Results (measurements) and Discussion (what they mean) are kept apart: each result carries only
its own short assessment, and every claim that spans results sits in the Discussion.

Numbers are computed here from the analysis outputs.

Run:
    python make_note_Mg_buffer.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import fig_unstim_stability as unstim_fig  # noqa: E402
import mg_washin as washin  # noqa: E402
import unstim_stability as unstim  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "note_1119_1120", HERE / "make_note_1119_1120_Mg_FSK.py")
ltp = importlib.util.module_from_spec(_spec)
sys.modules["note_1119_1120"] = ltp
_spec.loader.exec_module(ltp)

ROOT = ltp.ROOT
Q19, Q20 = ltp.Q19, ltp.Q20
OUT_DIR = ROOT / "note_Mg_buffer_20261117_20261120"
GCAMP_18 = Path(r"\\RY-LAB-WS04\ImagingData\Tetsuya\20261118\gcamp_protocol_summary")
SCATTER = ROOT / "gcamp_vs_ltp_1119_1120"

#: t = 0 of each session: the time stamp of the annotated overview image in the session's parent
#: folder (20261119\\20261119_172406_annotated.png, 20261120\\20261120_161941_annotated.png).
#: Sets are grouped by how long after that their uncaging started.
SESSION_T0 = {"noFSK": pd.Timestamp("2026-11-19 17:24:06"),
              "FSK_AI": pd.Timestamp("2026-11-20 16:19:41")}
SELECTION = {"noFSK": "ai_roi_quant_20261119/Mg01_all",
             "FSK_AI": "ai_roi_quant_20261120/FSK_strong_all"}
#: Hours after t = 0. The 11/20 sets all fall in the first bin, so that bin is the matched window.
HOUR_BINS = [(0, 6), (6, 12), (12, 24)]
MATCHED_BIN = HOUR_BINS[0]


def with_hours(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Add ``hours``: when the set's uncaging started, counted from the session's t = 0."""
    sel = pd.read_csv(ROOT / SELECTION[name] / "set_selection.csv")
    sel["set_label"] = sel["set_label"].astype(float)
    out = table.merge(sel[["group", "set_label", "uncaging_dt"]], on=["group", "set_label"],
                      how="left")
    out["hours"] = (pd.to_datetime(out["uncaging_dt"]) - SESSION_T0[name]).dt.total_seconds() / 3600
    return out


def fig_hours(tables: dict[str, pd.DataFrame]) -> Path:
    """Spine delta against the hour of the session, one panel per window."""
    windows = list(ltp.WINDOWS)
    fig, axes = plt.subplots(1, len(windows), figsize=(4.2 * len(windows), 3.8), sharey=True)
    for ax, w in zip(axes, windows):
        for name, color, marker in (("noFSK", "tab:blue", "o"), ("FSK_AI", "tab:red", "s")):
            d = tables[name].dropna(subset=[f"Spine {w}", "hours"])
            ax.scatter(d["hours"], d[f"Spine {w}"], s=26, color=color, marker=marker,
                       alpha=0.8, edgecolors="none",
                       label="11/19 no FSK" if name == "noFSK" else "11/20 FSK")
        d = tables["noFSK"].dropna(subset=[f"Spine {w}", "hours"])
        for lo, hi in HOUR_BINS:
            b = d[(d["hours"] >= lo) & (d["hours"] < hi)]
            if len(b):
                ax.errorbar((lo + hi) / 2, b[f"Spine {w}"].mean(), b[f"Spine {w}"].sem(),
                            color="k", marker="_", ms=22, lw=2, capsize=4, zorder=5)
        for edge in (b for _, b in HOUR_BINS[:-1]):
            ax.axvline(edge, color="0.8", lw=0.8, ls="--")
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set_xlabel("Hours after the session start")
        ax.set_title(f"Spine volume, {w} min", fontsize=10)
    axes[0].set_ylabel("Spine volume delta F/F0")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    path = OUT_DIR / "fig_by_session_hour.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_timecourse_hours(tables: dict[str, pd.DataFrame], traces: dict) -> Path:
    """Spine time course, 11/19 split by the hour of the session, 11/20 beside it."""
    panels = [("noFSK", MATCHED_BIN, "tab:blue"),
              ("noFSK", (MATCHED_BIN[1], 24), "tab:cyan"),
              ("FSK_AI", (0, 24), "tab:red")]
    fig, axes = plt.subplots(1, len(panels), figsize=(11.5, 3.9), sharey=True)
    for ax, (name, (lo, hi), color) in zip(axes, panels):
        table = tables[name]
        keys = set(zip(table.loc[table["hours"].between(lo, hi, inclusive="left"), "group"],
                       table.loc[table["hours"].between(lo, hi, inclusive="left"), "set_label"]))
        sets = {k: v for k, v in traces[name].items() if k in keys}
        binned = np.array([[t.loc[(t.minute >= a) & (t.minute < a + 5), "Spine"].mean()
                            for a in ltp.BINS] for t in sets.values()])
        n = np.sum(np.isfinite(binned), axis=0)
        ok = n >= 3
        for one in binned:
            ax.plot(ltp.BINS + 2.5, one, color=color, lw=0.5, alpha=0.35)
        ax.errorbar((ltp.BINS + 2.5)[ok], np.nanmean(binned[:, ok], axis=0),
                    stats.sem(binned[:, ok], axis=0, nan_policy="omit"),
                    color=color, marker="o", ms=4, lw=2, capsize=2)
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        day = "11/19 no FSK" if name == "noFSK" else "11/20 FSK"
        ax.set_title(f"{day}, Sonnet ROI\nuncaged {lo}-{hi} h into the session\n"
                     f"n={len(sets)} (last bin n={n[ok][-1] if ok.any() else 0})", fontsize=9)
        ax.set_xlabel("Minutes after uncaging")
        ax.set_ylim(-1.1, 4)
    axes[0].set_ylabel("Spine volume delta F/F0 (tdTomato)")
    fig.tight_layout()
    path = OUT_DIR / "fig_timecourse_hours.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


#: Uncaging protocols of the two sLTP days, as read from the .flim headers (Method 2).
PROTOCOLS = [
    dict(day="11/19", label="0.1 mM Mg, no forskolin", color="tab:blue", pulses=20, hz=30.0,
         trains=12, every_s=5.12, mw=4.0),
    dict(day="11/20 (evening)", label="0.1 mM Mg + forskolin 50 µM", color="tab:red", pulses=10,
         hz=30.0, trains=30, every_s=2.05, mw=4.0),
]
PULSE_MS = 6.0


def fig_protocols() -> Path:
    """Uncaging protocol of 11/19 and 11/20: the whole protocol and one train, same scales."""
    fig, axes = plt.subplots(len(PROTOCOLS), 2, figsize=(13, 4.4),
                             gridspec_kw=dict(width_ratios=[2.1, 1], hspace=0.9, wspace=0.12))
    zoom_ms = 700.0
    for row, p in zip(axes, PROTOCOLS):
        train_s = (p["pulses"] - 1) / p["hz"] + PULSE_MS / 1000
        total_s = (p["trains"] - 1) * p["every_s"] + train_s
        ax = row[0]
        for k in range(p["trains"]):
            ax.add_patch(plt.Rectangle((k * p["every_s"], 0), train_s, 1, color=p["color"], lw=0))
        ax.add_patch(plt.Rectangle((-0.4, -0.15), train_s + 0.8, 1.3, fill=False, ec="0.3", lw=1,
                                   ls="--"))
        ax.annotate("", (p["every_s"], 1.25), (0, 1.25),
                    arrowprops=dict(arrowstyle="<->", color="0.25", lw=1))
        ax.text(p["every_s"] / 2, 1.35, f"{p['every_s']:.2f} s", ha="center", va="bottom",
                fontsize=9)
        ax.set(xlim=(-1, 62), ylim=(-0.3, 1.9), yticks=[])
        ax.set_xlabel("seconds from the first pulse")
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"{p['day']}: {p['label']}\nwhole protocol: {p['trains']} trains every "
                     f"{p['every_s']:.2f} s = {p['trains'] * p['pulses']} pulses in "
                     f"{total_s:.0f} s, {p['mw']:.1f} mW", loc="left", fontsize=10,
                     fontweight="bold", color=p["color"])
        ax = row[1]
        for k in range(p["pulses"]):
            ax.add_patch(plt.Rectangle((k * 1000 / p["hz"], 0), PULSE_MS, 1, color=p["color"],
                                       lw=0))
        ax.annotate("", (1000 / p["hz"], 1.25), (0, 1.25),
                    arrowprops=dict(arrowstyle="<->", color="0.25", lw=1))
        ax.text(500 / p["hz"], 1.35, f"{1000 / p['hz']:.0f} ms", ha="center", va="bottom",
                fontsize=9)
        ax.set(xlim=(-20, zoom_ms), ylim=(-0.3, 1.9), yticks=[])
        ax.set_xlabel("milliseconds from the first pulse of a train")
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"one train (dashed box), enlarged:\n{p['pulses']} pulses of "
                     f"{PULSE_MS:.0f} ms at {p['hz']:.0f} Hz = {train_s * 1000:.0f} ms",
                     loc="left", fontsize=10, color=p["color"])
    fig.subplots_adjust(left=0.03, right=0.99, top=0.84, bottom=0.14)
    path = OUT_DIR / "fig_uncaging_protocols.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def gcamp_rows() -> tuple[list[tuple], dict[str, float]]:
    """Spine GCaMP F/F0 of the three buffers, each from its own quantification."""
    grabs = pd.read_csv(GCAMP_18 / "per_grab.csv")
    grabs = grabs[(grabs["delivered"] > 0) & grabs["excluded"].isna()]
    mg2 = grabs[grabs["power_mW"].between(3.5, 4.5) & (grabs["n_pulses"] == 10)]
    mg2_long = grabs[grabs["power_mW"].between(3.5, 4.5) & (grabs["n_pulses"] >= 100)]
    ref = pd.read_csv(GCAMP_18 / "reference_session_spines.csv")
    scatter = pd.read_csv(SCATTER / "gcamp_vs_ltp.csv")
    mg01 = scatter[scatter["dataset"].str.startswith("20261119")]["spine_first_train"] + 1.0
    fsk = scatter[scatter["dataset"].str.startswith("20261120")]["spine_first_train"] + 1.0

    def q(v: pd.Series) -> str:
        v = v.dropna()
        return f"{v.median():.1f} ({v.quantile(.25):.1f}-{v.quantile(.75):.1f})"

    rows = [
        ("20261118", "2 mM Mg, 2 mM Ca", "10 pulses, 50-100 Hz, every 1.02 s, x30",
         len(mg2), q(mg2["spine_first"]), q(mg2["spine_peak"])),
        ("20261118", "2 mM Mg, 2 mM Ca", "100 pulses per train (the strongest tried)",
         len(mg2_long), q(mg2_long["spine_first"]), q(mg2_long["spine_peak"])),
        ("20261119", "<b>0.1 mM Mg</b>, 4 mM Ca", "20 pulses, 30 Hz, every 5.12 s, x12",
         len(mg01), q(mg01), "not measured*"),
        ("20261120", "<b>0.1 mM Mg</b> + FSK, 4 mM Ca", "10 pulses, 30 Hz, every 2.05 s, x30",
         len(fsk), q(fsk), "not measured*"),
        ("20261117", "<b>0 Mg</b>, 4 mM Ca (the usual condition)",
         "1 pulse every 0.51 s, x30", len(ref), q(ref["spine_first"]), q(ref["spine_peak"])),
    ]
    stats_out = dict(mg2=mg2["spine_first"].median(), mg2_long=mg2_long["spine_first"].median(),
                     mg01=mg01.median(), ref_first=ref["spine_first"].median(),
                     ref_peak=ref["spine_peak"].median(), n_mg2=len(mg2), n_ref=len(ref),
                     n_mg01=len(mg01))
    return rows, stats_out


def fig_calcium(rows: list[tuple]) -> Path:
    """Spine GCaMP after the first train, one box per buffer."""
    grabs = pd.read_csv(GCAMP_18 / "per_grab.csv")
    grabs = grabs[(grabs["delivered"] > 0) & grabs["excluded"].isna()
                  & grabs["power_mW"].between(3.5, 4.5)]
    ref = pd.read_csv(GCAMP_18 / "reference_session_spines.csv")
    scatter = pd.read_csv(SCATTER / "gcamp_vs_ltp.csv")
    series = [
        ("2 mM Mg, 2 mM Ca\n10 pulses x30\n(20261118)",
         grabs.loc[grabs["n_pulses"] == 10, "spine_first"], "tab:gray"),
        ("2 mM Mg, 2 mM Ca\n>=100 pulses\n(20261118)",
         grabs.loc[grabs["n_pulses"] >= 100, "spine_first"], "tab:gray"),
        ("0.1 mM Mg, 4 mM Ca\n20 pulses x12\n(20261119)",
         scatter.loc[scatter["dataset"].str.startswith("20261119"), "spine_first_train"] + 1,
         "tab:blue"),
        ("0.1 mM Mg + FSK\n10 pulses x30\n(20261120)",
         scatter.loc[scatter["dataset"].str.startswith("20261120"), "spine_first_train"] + 1,
         "tab:red"),
        ("0 Mg, 4 mM Ca\n1 pulse x30\n(20261117)", ref["spine_first"], "tab:green"),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, (label, values, color) in enumerate(series):
        v = pd.Series(values).dropna().to_numpy(float)
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).normal(0, 0.06, len(v)),
                   v, s=16, color=color, alpha=0.6, edgecolors="none")
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="k", lw=2.2)
        ax.annotate(f"n={len(v)}\nmedian {np.median(v):.1f}", (i, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(0, -14),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color="0.25")
    ax.axhline(1.0, color="gray", lw=0.7, ls=":")
    ax.set_xticks(range(len(series)), [s[0] for s in series], fontsize=8)
    ax.set_ylabel("Spine GCaMP F/F0 after the first train\n(1 = no change)")
    ax.set_title("Calcium entry with one uncaging train, by buffer (all at 4.0 mW)", fontsize=11)
    fig.tight_layout()
    path = OUT_DIR / "fig_calcium_by_buffer.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def washin_numbers() -> dict:
    """Numbers of the field measured before and after adding Mg (20250623)."""
    every = pd.read_csv(washin.OUT_DIR / "spines.csv")
    traces = pd.read_csv(washin.OUT_DIR / "traces.csv")
    used, traces = every[every["used"]], traces[traces["used"]]

    def cv(lo: int, hi: int) -> float:
        g = traces[traces["frame"].between(lo, hi)].groupby("candidate")["focus"]
        return float((g.std() / g.mean()).mean())

    whole = washin.summarise(traces.assign(steady=True))
    out = dict(
        n=len(used), n_candidates=len(pd.read_csv(washin.OUT_DIR / "picks_all.csv")),
        n_both=len(every), zero=used["cv_zero"].mean(), mg=used["cv_mg"].mean(),
        p=stats.wilcoxon(used["cv_zero"], used["cv_mg"]).pvalue,
        all_zero=every["cv_zero"].mean(), all_mg=every["cv_mg"].mean(),
        all_p=stats.wilcoxon(every["cv_zero"], every["cv_mg"]).pvalue,
        with_zero=int((used["swollen_zero"] > 0).sum()), with_mg=int((used["swollen_mg"] > 0).sum()),
        frames_zero=used["swollen_zero"].sum() / used["n_zero"].sum(),
        frames_mg=used["swollen_mg"].sum() / used["n_mg"].sum(),
        early=cv(1, 10), late=cv(11, 20), whole=whole["cv_mg"].mean(),
        whole_with=int((whole["swollen_mg"] > 0).sum()),
        whole_p=stats.wilcoxon(whole["cv_zero"], whole["cv_mg"]).pvalue)
    print("wash-in", {k: v if isinstance(v, (int, dict)) else round(float(v), 4) for k, v in out.items()})
    return out


def build() -> str:
    """Compose the HTML note."""
    ltp.OUT_DIR = OUT_DIR
    data = {n: ltp.load(n) for n in ltp.SOURCES}
    t = {n: d[0] for n, d in data.items()}
    traces = {n: d[1] for n, d in data.items()}
    for name in ("noFSK", "FSK_AI"):
        t[name] = with_hours(t[name], name)
    no, ai = t["noFSK"], t["FSK_AI"]
    lo0, hi0 = MATCHED_BIN
    no_m = no[(no["hours"] >= lo0) & (no["hours"] < hi0)]
    ms, wp, fmt_p, fig_of = ltp.ms, ltp.wilcoxon_p, ltp.fmt_p, ltp.figure

    sel19 = pd.read_csv(Q19 / "set_selection.csv")
    sel20 = pd.read_csv(Q20 / "all_sets_all" / "set_selection.csv")
    eve, night = sel20[sel20["unc_day"] == "2026-11-20"], sel20[sel20["unc_day"] == "2026-11-21"]
    not_sent = pd.read_csv(ROOT / "sonnet_20261120" / "not_sent_to_ai.csv")
    paired = pd.read_csv(Q19 / "persistence" / "window_paired_tests.csv")
    corr = pd.read_csv(SCATTER / "gcamp_vs_ltp_spearman.csv")

    def rho_of(dataset: str, gcamp: str, roi: str, window: str) -> tuple[float, float]:
        row = corr[(corr["dataset"].str.startswith(dataset)) & (corr["gcamp"] == gcamp)
                   & (corr["ltp_roi"] == roi) & (corr["window"] == window)].iloc[0]
        return float(row["spearman_rho"]), float(row["p_value"])

    r_spine_25, p_spine_25 = rho_of("20261119", "spine_whole_train", "spine", "25-35 min")
    r_spine_50, p_spine_50 = rho_of("20261119", "spine_whole_train", "spine", "50-60 min")
    r_first_25, p_first_25 = rho_of("20261119", "spine_first_train", "spine", "25-35 min")
    r_shaft_25, p_shaft_25 = rho_of("20261119", "spine_whole_train", "shaft", "25-35 min")

    ca_rows, ca = gcamp_rows()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f_ca = fig_calcium(ca_rows)
    w = washin_numbers()
    f_washin = unstim_fig.fig_washin()
    f_time = fig_timecourse_hours(t, traces)
    for n in ("noFSK", "FSK_AI"):
        t[n].to_csv(OUT_DIR / f"per_set_{n}.csv", index=False)

    cal = "".join(f"<tr><td>{s}</td><td>{b}</td><td>{p}</td><td>{n}</td><td><b>{f}</b></td>"
                  f"<td>{pk}</td></tr>" for s, b, p, n, f, pk in ca_rows)
    order = ["noFSK", "FSK_AI"]
    res = "".join(f"<tr><td>{ltp.LABEL[n]}</td><td>{t[n]['hours'].min():.1f} - "
                  f"{t[n]['hours'].max():.1f} h</td>"
                  + "".join(f"<td>{ms(t[n][f'Spine {w}'])}</td>" for w in ltp.WINDOWS)
                  + f"<td>{ms(t[n]['DendriticShaft 25-35'])}</td></tr>" for n in order)
    hours_rows = ""
    for lo, hi in HOUR_BINS:
        b = no[(no["hours"] >= lo) & (no["hours"] < hi)]
        if not len(b):
            continue
        mark = " (matched window)" if (lo, hi) == MATCHED_BIN else ""
        hours_rows += (f"<tr><td>{lo}-{hi} h{mark}</td><td>{len(b)}</td>"
                       + "".join(f"<td>{ms(b[f'Spine {w}'])}</td>" for w in ltp.WINDOWS)
                       + "</tr>")
    b_fsk = ai[(ai["hours"] >= lo0) & (ai["hours"] < hi0)]
    hours_rows += (f"<tr><td><b>11/20 FSK, Sonnet ROI, {lo0}-{hi0} h</b></td><td>{len(b_fsk)}</td>"
                   + "".join(f"<td>{ms(b_fsk[f'Spine {w}'])}</td>" for w in ltp.WINDOWS) + "</tr>")
    matched = {w: stats.mannwhitneyu(no_m[f"Spine {w}"].dropna(), ai[f"Spine {w}"].dropna()).pvalue
               for w in ltp.WINDOWS}
    decay = {w: stats.spearmanr(*no.dropna(subset=[f"Spine {w}", "hours"])[
        ["hours", f"Spine {w}"]].to_numpy().T) for w in ltp.WINDOWS}
    f_hours = fig_hours(t)
    f_protocols = fig_protocols()

    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>Low-Mg imaging buffer: spine stability, calcium and sLTP (20261117-20261120)</title><style>
body{{font-family:Arial,sans-serif;max-width:1100px;margin:auto;line-height:1.45}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #888;padding:3px 7px;font-size:13px}}
th{{background:#eee}}figure{{margin:12px 0}}img{{max-width:100%}}figcaption{{font-size:12px;color:#444}}
.meta{{color:#555;font-size:12px}}
.ai{{background:#f3f0ff;border-left:4px solid #7a5cff;padding:5px 10px;margin:6px 0}}
.warn{{background:#fff6e0;border-left:4px solid #e0a000;padding:5px 10px;margin:6px 0}}
.src{{background:#eef6ff;border-left:4px solid #3b82f6;padding:5px 10px;margin:6px 0;font-size:13px}}
h2{{border-bottom:2px solid #333;padding-bottom:3px;margin-top:30px}}
h3{{margin-bottom:4px}}
</style></head><body>
<h1>Lowering Mg in the imaging buffer: spine stability, calcium entry and sLTP</h1>
<p class='meta'>Sessions 20261117, 20261118, 20261119, 20261120-21 (and 20250623 for spine stability). Analysis, figures
and text prepared by Claude (AI, Anthropic); last rebuilt 2026-12-18 from the
experimenter's data. Blocks marked "AI interpretation (Claude)" are the AI's reading and have not been confirmed by
the experimenter. Slice and buffer information comes from the notebook "Daily report" pages for each date; fields the
notebook does not state are marked as not stated. This note replaces three earlier separate write-ups
(unstimulated-spine stability, the 20261118 calcium protocol survey, and the 20261119/20261120 sLTP note).</p>
<p class='warn'><b>Correction, 2026-12-18.</b> Result 1 now rests only on the field of 20250623, imaged before and
after adding Mg. The comparison of unstimulated spines between separate fields of the 2026 sessions (0 Mg, 0.1 mM Mg,
0.1 mM Mg + forskolin, 2 mM Mg) was removed: the experimenter judged that differences between slices and sessions are too
large for such a comparison to be meaningful. Statements drawn from it are withdrawn, including "unstimulated spines drift
about twice as much in 0 Mg" (earlier versions of this note, and the notebook page "20261215 Stability of unstimulated spines:
Mg vs 0 Mg (6 sessions)") and "no difference between 0 Mg and Mg" (version of 2026-12-17). The other results are
unchanged.</p>

<p class='warn'><b>Read this first.</b> Three limits apply throughout.
(1) <b>The uncaging protocols differ between the days</b> (Method 2). Forskolin is therefore not the only difference
between 11/19 and 11/20.
(2) <b>20261118 also differs in calcium</b> (2 mM Ca against 4 mM Ca on the other days), so the 2 mM Mg rows differ
from the rest in two ions, not one. The clean low-Mg pair is 20261117 (0 Mg) against 20261119 (0.1 mM Mg), which
share 4 mM Ca and the slice batch. (3) Each day is a single well.</p>

<h2>Background</h2>
<p>The routine uncaging buffer contains no Mg, which lets glutamate uncaging open NMDA receptors without a
depolarising step. Mg-free buffer is, however, suspected of making spines restless on its own, which would add
variance to every drug screen run in it. On 2025-06-23 the experimenter added 0.1 mM Mg to one restless field and saw the
spines become steady (notebook page "Mg2+ ion (MgCl2) stabilize spine volume fluctuation", 2026-01-22). A single-spine calcium simulation discussed on 11/19 predicted that with
1-2 mM Mg "it is almost impossible" to open NMDA receptors by uncaging alone, and suggested an intermediate
concentration. That led to the 0.1-0.3 mM Mg sessions of 11/19 and 11/20. The question is whether an intermediate Mg
concentration can buy the stability of Mg-containing buffer without losing the calcium entry and the sLTP that the
0 Mg condition gives. Forskolin, which raises cAMP, was added on 11/20 because the 11/19 increase looked transient;
cAMP has been reported to support the lasting phase of LTP in slice culture (literature not verified here).</p>

<h2>Aim</h2>
<ol>
<li>Are spines that were never stimulated more stable when Mg is present?</li>
<li>Does uncaging still raise spine calcium at 0.1 mM Mg, and how does that compare with 2 mM Mg and with the usual
0 Mg condition?</li>
<li>Does uncaging in 0.1 mM Mg induce sLTP, and does it last for 1 h?</li>
<li>Does 50 uM forskolin make the late phase larger?</li>
</ol>

<h2>Method</h2>
<h3>1. Slices and buffers</h3>
<table>
<tr><th>Item</th><th>20261117</th><th>20261118</th><th>20261119</th><th>20261120-21</th></tr>
<tr><td>Slices</td><td colspan='4'>B6 WT, slice culture prepared 2026-10-13, cultured with APV;
AAV tdTomato + GCaMP6s on 2026-10-21 (the same batch on all four days)</td></tr>
<tr><td>Age at imaging</td><td>35 d / 27 d after AAV</td><td>36 d / 28 d</td><td>37 d / 29 d</td>
<td>38 d / 30 d</td></tr>
<tr><td>Buffer</td><td colspan='4'>E4 buffer with MNI-glutamate and 5 uM 2-CA (both notebook pages write
"2CA 5mM"; the experimenter confirmed on 2026-12-16 that this is a typo for 5 uM)</td></tr>
<tr><td>Mg / Ca</td><td><b>0 mM Mg</b>, 4 mM Ca</td><td><b>2 mM Mg</b>, 2 mM Ca</td>
<td><b>0.1 mM Mg</b> (well A3), 4 mM Ca</td><td><b>0.1 mM Mg</b> (well A4), 4 mM Ca</td></tr>
<tr><td>Additions</td><td>one per well: water, DMSO 0.1 %, or an NMDA-receptor antagonist (file prefixes AP5, CPP, MK801, Gave); calcium is taken from the water and DMSO wells</td><td>not stated</td>
<td>TTX 1 uM, GPT 1 U/ml, Na pyruvate 3 mM<br>(well B3: 0.3 mM Mg, manual tests only)</td>
<td>same, plus <b>forskolin 50 uM</b> (time of addition and solvent: not stated)</td></tr>
<tr><td>Role here</td><td>reference for calcium</td><td>calcium</td>
<td>calcium and sLTP</td><td>calcium and sLTP</td></tr>
</table>
<p><b>20250623</b> (stability only, nothing uncaged in this series): WT slices prepared 2025-05-23, AAV with control gRNA and
FLEX-tdTomato + AAV FLEX-GCaMP6s 2025-06-15 (31 d after cutting, 8 d after AAV). Freshly made E4 buffer whose stock already
contained calcium, no Mg; 5 ul of 10 mM MgCl2 was then added for 0.1 mM Mg. Calcium, MNI-glutamate and TTX concentrations
are not stated on that page, and 2-CA is not mentioned.</p>

<h3>2. Uncaging protocols</h3>
<p>Read from the .flim headers; 6 ms pulses, 128 x 128 px, zoom 15.</p>
<table>
<tr><th></th><th>11/17 reference</th><th>11/18 (the condition shown here)</th><th>11/19 no FSK</th>
<th>11/20 FSK, evening</th><th>11/21 FSK, night</th></tr>
<tr><td>One train</td><td>1 pulse</td><td>10 pulses, 50-100 Hz</td><td>20 pulses, 30 Hz</td>
<td>10 pulses, 30 Hz</td><td>4 pulses, 50 Hz</td></tr>
<tr><td>Trains x interval</td><td>30 x 0.51 s</td><td>30 x 1.02 s</td><td>12 x 5.12 s</td>
<td>30 x 2.05 s</td><td>10 x 2.05 s (30 requested; the 96-frame grab ends after 10)</td></tr>
<tr><td>Total pulses</td><td>30</td><td>300</td><td><b>240</b></td><td><b>300</b></td><td>40</td></tr>
<tr><td>Power</td><td>66 % (4.0 mW)</td><td>66 % (4.0 mW)</td><td>67 % (4.0 mW)</td><td>66 % (4.0 mW)</td>
<td>46 % (2.8 mW)</td></tr>
<tr><td>Uncaged sets used here</td><td>{ca['n_ref']} spines</td><td>{ca['n_mg2']} grabs</td>
<td>{len(sel19)} sets</td><td>{len(eve)} sets</td><td>{len(night) + len(not_sent)} sets</td></tr>
</table>
<p class='meta'>A survey of every session since 2026-09-03 found no forskolin-free automated run using either 11/20
protocol, so there is no matched no-FSK control for that day.</p>

<h3>3. Read-outs</h3>
<table>
<tr><th></th><th>Spine volume</th><th>Calcium</th></tr>
<tr><td>Signal</td><td>tdTomato (Ch2), mean intensity in the spine ROI</td>
<td>GCaMP6s (Ch1), mean intensity in the spine ROI</td></tr>
<tr><td>Baseline F0</td><td>mean of the 3 pre frames</td><td>frames before the first train</td></tr>
<tr><td>Value</td><td>delta F/F0 (0 = no change), averaged over 2-10, 25-35 or 50-60 min after uncaging</td>
<td>F/F0 (1 = no change), in the first light-free frame after train 1 ("after the first train") and at its largest
during the protocol ("peak")</td></tr>
<tr><td>Frames left out</td><td>frames that lost their photons (photon-count filter)</td>
<td>every frame that carries uncaging light, because 720 nm light leaks into Ch1</td></tr>
</table>

<h3>4. Stimulated spines: ROIs and selection (Results 2-6)</h3>
<p>One circle per set, one radius for all frames. <b>11/19 and 11/20:</b> drawn by Claude Sonnet sub-agents and
reviewed by the experimenter in the per-set review sheet on 2026-12-16. <b>11/17 and 11/18</b> (calcium only): placed by Claude, <b>not</b> reviewed.</p>
<table>
<tr><th></th><th>Uncaged sets</th><th>Not analysable</th><th>Excluded by Sonnet</th>
<th>Excluded / marked for redrawing by the experimenter</th><th>Used</th></tr>
<tr><td>11/19 no FSK</td><td>{len(sel19)}</td><td>0</td>
<td>{int((sel19['reason'] == 'ai_excluded').sum())}</td>
<td>{int((sel19['reason'] == 'human_excluded').sum())} / {int((sel19['reason'] == 'needs_human_roi').sum())}</td>
<td><b>{len(no)}</b></td></tr>
<tr><td>11/20 FSK evening</td><td>{len(eve)}</td><td>0</td>
<td>{int((eve['reason'] == 'ai_excluded').sum())}</td>
<td>{int((eve['reason'] == 'human_excluded').sum())} / 0</td>
<td><b>{len(ai)}</b></td></tr>
<tr><td>11/21 FSK night</td><td>{len(night) + len(not_sent)}</td><td>{len(not_sent)}</td>
<td>{int((night['reason'] == 'ai_excluded').sum())}</td>
<td>{int((night['reason'] == 'human_excluded').sum())} / 0</td><td>{int(night['used'].sum())}</td></tr>
</table>

<h3>5. Unstimulated spines: ROIs and read-out (Result 1, 20250623)</h3>
<table>
<tr><td>Imaging</td><td>one field, one stack per minute, nothing uncaged: frames 1-20 in 0 Mg, frames 21-50 in 0.1 mM Mg. As in
the notebook, frames {washin.FIRST_MG}-50 count as the Mg period, which leaves out the first minutes after the addition</td></tr>
<tr><td>Spines</td><td>{w['n_candidates']} candidates on the mean image of both periods, judged by two Claude Sonnet agents
without knowing the experiment; both accepted the same {w['n_both']}. One was removed on the image: it is by far the dimmest,
and its circle slides onto the dendrite. <b>{w['n']} are used</b></td></tr>
<tr><td>ROI</td><td>one circle per spine, one radius for all frames, moved by up to {unstim.TRACK_RANGE_PX} px in each frame
to follow the spine. Not reviewed by the experimenter; all ROIs are shown in the Result 1 figure</td></tr>
<tr><td>Depth</td><td>in each frame, mean of the {unstim.FOCUS_SLICES} slices where the spine is brightest, within
{unstim.FOCUS_RANGE} slices of its brightest slice in the mean of all frames</td></tr>
<tr><td>Value</td><td>CV (SD / mean) of each spine over the frames of one period, the measure used in the notebook;
Wilcoxon signed-rank test over spines. <b>Swelling:</b> a frame above {unstim.SWELL} times the spine's own median</td></tr>
</table>

<h2>Result 1: adding 0.1 mM Mg quieted a restless field (20250623)</h2>
<p>In 0 Mg, {w['with_zero']} of {w['n']} spines swelled to more than {unstim.SWELL} times their median at least once, for a few
minutes each. With 0.1 mM Mg, {w['with_mg']} of {w['n']} did. The mean CV fell from {w['zero']:.2f} to {w['mg']:.2f}
(p = {w['p']:.3f}), which confirms the notebook (about 0.36 to 0.15, read from its figure, 16 ROIs). The spines were not already
settling before Mg: the CV was {w['early']:.2f} in the first and {w['late']:.2f} in the second 10 min in 0 Mg.</p>
{fig_of(f_washin, "20250623, tdTomato. Top: the same field, all depths projected, with the ROI of every measured "
        "spine. Bottom left: every spine over time. Bottom right: CV in 0 Mg and in 0.1 mM Mg.", "1080px")}
<p><b>Assessment.</b> In this field, 0.1 mM Mg stopped most of the spontaneous swellings and lowered the fluctuation of
spine volume to about a third.</p>
<div class='warn'><b>Limits.</b>
<ul>
<li><b>This is one field.</b> The p value describes its spines, not other fields. Mg always came second, there was no field
without Mg as a control, and this neuron was imaged because its spines looked unstable.</li>
<li><b>The first {washin.FIRST_MG - washin.N_BEFORE - 1} frames after the addition are left out</b>, as in the notebook. Some
spines were still swollen then: with these frames, {w['whole_with']} of {w['n']} spines have a swelling in Mg and the CV is
{w['whole']:.2f} instead of {w['mg']:.2f} (p = {w['whole_p']:.3f} against 0 Mg).</li>
<li><b>One spine was removed</b> (Method 5), and it was the only one whose CV rose after Mg. With it, the CV falls from
{w['all_zero']:.2f} to {w['all_mg']:.2f} (p = {w['all_p']:.3f}).</li>
<li><b>ROIs are not reviewed by the experimenter.</b></li>
</ul></div>

<h2>Result 2: at 0.1 mM Mg, one uncaging train raises spine calcium as much as in 0 Mg; at 2 mM Mg it does not</h2>
<table>
<tr><th>Session</th><th>Buffer</th><th>Protocol</th><th>n</th><th>F/F0 after the first train</th>
<th>F/F0 at the peak</th></tr>{cal}</table>
<p class='meta'>Median (interquartile range), spine ROI, all at 4.0 mW. * For 11/19 and 11/20 the response of the
first train is the measure used throughout this note; a protocol-wide peak was not computed the same way, so it is
left out rather than compared across differently built numbers.</p>
{fig_of(f_ca, "Spine GCaMP after one train, one dot per spine or grab; the black bar is the median. The 2 mM Mg "
        "columns stay near 1 (no change) even with 100 pulses in a train, while 0.1 mM Mg reaches the same range as "
        "the 0 Mg reference.", "900px")}
<p>At 2 mM Mg, 10 pulses per train gave a median F/F0 of {ca['mg2']:.1f} after the first train
(n={ca['n_mg2']}), and even trains of 100 or more pulses only reached {ca['mg2_long']:.1f}. At 0.1 mM Mg, 20 pulses
gave {ca['mg01']:.1f} (n={ca['n_mg01']}), and the usual 0 Mg condition gave {ca['ref_first']:.1f} after a
<b>single</b> pulse (n={ca['n_ref']}; median peak {ca['ref_peak']:.1f}).</p>
<p><b>Assessment.</b> Dropping Mg from 2 mM to 0.1 mM changes the calcium response by about an order of magnitude and
brings it back to the range of the routine 0 Mg buffer. The 2 mM Mg rows also carry 2 mM instead of 4 mM Ca, so part
of that gap is calcium rather than magnesium; the 0 Mg against 0.1 mM Mg comparison does not have that confound. The
11/18 and 11/17 ROIs were not reviewed by the experimenter, and 11/18 showed that the response falls steeply with the
distance from the uncaging point to the spine (Spearman rho = -0.77), so single-grab differences there should not be
read as protocol differences.</p>

<h2>Result 3: sLTP at 25-35 min is induced both without and with forskolin</h2>
<p>The two days were stimulated differently. 11/19 received fewer, longer trains with long pauses; 11/20 received more,
shorter trains in quicker succession, and 25 % more pulses in total. Both protocols last about 1 min at the same power.</p>
{fig_of(f_protocols, "Uncaging on the two sLTP days, read from the .flim headers. Left: the whole protocol, each block is "
        "one train. Right: the first train (dashed box on the left) enlarged, each bar is one 6 ms pulse. Both columns "
        "share their time axis between the days. The 11/21 night sets (4 pulses at 50 Hz, 10 trains, 2.8 mW) are not "
        "shown; they could not be used (Result 6).", "1080px")}
<table><tr><th>Spine delta F/F0</th><th>Uncaged at</th><th>2-10 min</th><th>25-35 min</th>
<th>50-60 min</th><th>Shaft, 25-35 min</th></tr>{res}</table>
<p class='meta'>"Uncaged at" is hours after that session's t = 0, which is the time stamp of the annotated overview
image in the session's parent folder: <code>20261119_172406_annotated.png</code> (11/19 17:24:06) and
<code>20261120_161941_annotated.png</code> (11/20 16:19:41). The two days cover very different stretches of their
session: 11/20 stops after about 4 h, 11/19 runs for 21 h.</p>
{fig_of(Q19 / "summary" / "0.1 mM Mg, 12 pulses 0.195 Hz_intensity_4.0mW_lineplot_mean_sem.png",
        "11/19 (0.1 mM Mg, no forskolin): spine volume over time, mean +- SEM of the 28 used spines; grey lines are "
        "single spines. Time bins are 2 min wide, matching the imaging interval.", "620px")}
{fig_of(f_time, "Spine volume over time (5-min bins, mean +- SEM; thin lines = single spines), with 11/19 split at "
        f"{MATCHED_BIN[1]} h into the session. A bin is drawn while at least 3 spines contribute. Four of the 11/20 "
        "evening fields were followed for less than 40 min.", "1080px")}
<p>At 25-35 min: {ms(no['Spine 25-35'])} without forskolin (Wilcoxon against no change
p={wp(no['Spine 25-35'])}) and {ms(ai['Spine 25-35'])} with forskolin (p={wp(ai['Spine 25-35'])}). The dendritic
shaft stays flat on both days ({ms(no['DendriticShaft 25-35'])} and {ms(ai['DendriticShaft 25-35'])} at 25-35 min).</p>
<p><b>Assessment.</b> Uncaging in 0.1 mM Mg induces a clear, spine-specific enlargement that is still present at
25-35 min, with and without forskolin. The two days are not a forskolin test: the protocols differ.</p>

<h3>The response falls over the hours of the session</h3>
<p>Sets uncaged later in the session gave less. 11/19 alone, grouped by how long after t = 0 the uncaging started:</p>
<table><tr><th>11/19, uncaged</th><th>n</th><th>2-10 min</th><th>25-35 min</th><th>50-60 min</th></tr>
{hours_rows}</table>
{fig_of(f_hours, "Spine volume change of every used set against the hour of the session it was uncaged in. Black "
        "bars are the 11/19 bin means +- SEM; dashed lines mark the bin edges. Blue = 11/19, red = 11/20.",
        "1080px")}
<p>Across all 28 sets of 11/19 the fall with session time is significant in the early window
(Spearman rho={decay['2-10'].statistic:+.2f}, p={fmt_p(decay['2-10'].pvalue)}) and a trend later
(25-35 min rho={decay['25-35'].statistic:+.2f}, p={fmt_p(decay['25-35'].pvalue)}; 50-60 min
rho={decay['50-60'].statistic:+.2f}, p={fmt_p(decay['50-60'].pvalue)}).</p>
<p><b>Assessment.</b> The slice does not give the same sLTP all night. Anything compared across the two days must
therefore be taken from the same stretch of each session; otherwise session time is confounded with the comparison.
<b>All nine 11/20 sets fall in the first {MATCHED_BIN[1]} h</b>, so the matched window is
{MATCHED_BIN[0]}-{MATCHED_BIN[1]} h.</p>
<p class='ai'><i>AI interpretation (Claude):</i> session time and how often a field had been used before cannot be
separated here, because fields were revisited only later in the night. Slice health, buffer age and accumulated
MNI photolysis all change together with the clock.</p>

<h2>Result 4: at 50-60 min the enlargement is smaller but no longer zero, with or without forskolin</h2>
<p>Without forskolin: {ms(no['Spine 50-60'])} at 50-60 min (p={wp(no['Spine 50-60'])}), against
{ms(no['Spine 2-10'])} at 2-10 min. The decay between windows is significant (2-10 vs 25-35
p={fmt_p(paired.iloc[0].wilcoxon_p)}; 25-35 vs late p={fmt_p(paired.iloc[1].wilcoxon_p)}). With forskolin:
{ms(ai['Spine 50-60'])} (p={wp(ai['Spine 50-60'])}).</p>
<p><b>Matched window</b> ({MATCHED_BIN[0]}-{MATCHED_BIN[1]} h into each session): 11/19 without forskolin gives
{ms(no_m['Spine 25-35'])} against {ms(ai['Spine 25-35'])} with forskolin at 25-35 min
(Mann-Whitney p={fmt_p(matched['25-35'])}), and {ms(no_m['Spine 50-60'])} against {ms(ai['Spine 50-60'])} at
50-60 min (p={fmt_p(matched['50-60'])}). In the early window: {ms(no_m['Spine 2-10'])} against
{ms(ai['Spine 2-10'])} (p={fmt_p(matched['2-10'])}). Forskolin is numerically <b>lower</b> in all three
windows.</p>
<p class='warn'><b>Change against the earlier version of this note.</b> Before the experimenter reviewed the ROIs,
11/19 read +0.04 &plusmn; 0.09 at 50-60 min (p = 0.55), and the note concluded that the enlargement was "back to
baseline after 1 h". After the review it is {ms(no['Spine 50-60'])} (p={wp(no['Spine 50-60'])}). Five sets that the
experimenter excluded were pulling the late window down. The conclusion for 11/19 therefore changes from "gone at
1 h" to "clearly smaller at 1 h, but still above baseline".</p>
<p><b>Assessment.</b> The late value is above zero on both days. With ROIs and session time both matched, forskolin
gives no larger late phase &mdash; it is slightly lower throughout, though with n = 9 against 9 none of the
differences is significant.</p>

<h2>Result 5: the spines that took up more calcium kept more volume</h2>
{fig_of(SCATTER / "gcamp_vs_ltp.png",
        "Spine and shaft GCaMP during uncaging against the spine volume change at 25-35 min (top) and 50-60 min "
        "(bottom). Each dot is one spine; the dashed line is drawn only where Spearman p < 0.05. Blue = 11/19 "
        "(0.1 mM Mg), red = 11/20 (+FSK), orange = 11/21.", "1080px")}
<p>On 11/19 (n={len(no)}), the mean GCaMP response over the whole uncaging protocol correlates with the spine volume
change at 25-35 min (Spearman rho={r_spine_25:+.2f}, p={fmt_p(p_spine_25)}) and at 50-60 min
(rho={r_spine_50:+.2f}, p={fmt_p(p_spine_50)}). The response of the <i>first train alone</i> is a weaker predictor
(rho={r_first_25:+.2f}, p={fmt_p(p_first_25)} at 25-35 min). The same spine calcium does <b>not</b> predict the
<i>shaft</i> volume change (rho={r_shaft_25:+.2f}, p={fmt_p(p_shaft_25)}).</p>
<p><b>Assessment.</b> Calcium measured during the stimulus carries information about how much enlargement follows,
and the relationship is specific to the stimulated spine. That the whole-protocol mean beats the first train suggests
the accumulated calcium over the 12 trains matters more than the first response.</p>
<p class='ai'><i>AI interpretation (Claude):</i> part of this correlation may be technical rather than biological. A
spine the uncaging beam missed slightly receives both less calcium and less stimulus, and both read-outs come from
the same ROI. The shaft control argues against a pure ROI artefact, but it does not rule out an aiming effect.</p>

<h2>Result 6: the 11/21 night sets could not be used</h2>
<p>Of the {len(night) + len(not_sent)} night sets, {len(not_sent)} failed the automatic gates and Sonnet excluded
{int((night['reason'] == 'ai_excluded').sum())} of the rest, in nearly every case because no spine is near the
uncaging point. The online RESPAN spine-finding worker of that session wrote its last log line at 00:50, about 12 min
before the first night uncaging at 01:02, and 984 queued jobs were never processed.</p>
<p><b>Assessment.</b> The night fields were uncaged at positions that were not on a spine, so they carry no
information about forskolin or about Mg.</p>

<h2>Discussion</h2>
<h3>1. 0.1 mM Mg keeps the calcium entry and can quiet a restless field</h3>
<p>Uncaging at 0.1 mM Mg still drives calcium into the spine at the level of the routine 0 Mg buffer, which 2 mM Mg does not
(Result 2). In the restless field of 20250623 the same 0.1 mM Mg also stopped most spontaneous swellings (Result 1). That
evidence comes from one field without a control field, so how often 0.1 mM Mg makes a difference across slices is not
known.</p>

<h3>2. sLTP is induced at 0.1 mM Mg, with and without forskolin</h3>
<p>At 25-35 min both days show a clear, shaft-independent enlargement (Result 3). <b>The uncaging conditions differ
between the two days</b>, so this is evidence that sLTP can be induced in either buffer condition, not evidence about
forskolin.</p>

<h3>3. Forskolin did not deliver the late phase it was added for</h3>
<p>Forskolin was added because the 11/19 enlargement looked transient. The first comparison that suggested a benefit
compared all of 11/19 against 11/20, but 11/19 runs for 21 h while 11/20 stops after 4 h, and the response falls with
session time (Result 3). Once both days are read from the same {MATCHED_BIN[0]}-{MATCHED_BIN[1]} h window with the
same kind of ROI, forskolin is <b>numerically lower</b> in every window, not higher (Result 4). The late window rests
on 6-9 spines per day, so nothing is significant either way; what can be said is that no benefit is visible once
session time is controlled, and that the protocols still differ.</p>
<p class='ai'><i>AI interpretation (Claude):</i> the experiment that would settle this is small &mdash; forskolin and
vehicle wells from one slice batch, one fixed protocol, alternating wells on the same day, every field followed for
at least an hour. The 11/20 session shows such a run fits into one evening.</p>

<h3>4. It is not known how long sLTP lasts under the routine 0 Mg condition</h3>
<p>After the ROI review, 11/19 without forskolin holds {ms(no['Spine 50-60'])} at 50-60 min, so the low-Mg condition
does carry an enlargement into the second half hour. There is, however, <b>no measurement of how long sLTP lasts in
the usual 0 Mg buffer</b>: that condition has not been followed for an hour in this series. Without it, there is no
baseline against which to call the 0.1 mM Mg late phase good or poor, and no way to know whether forskolin would have
anything to improve.</p>

<h3>5. Calcium during the stimulus predicts the outcome</h3>
<p>Result 5 shows a graded relationship between the calcium a spine took up and the enlargement it kept, specific to
the stimulated spine. This makes the calcium trace a per-spine covariate rather than only a check that the stimulus
was delivered.</p>
<p class='ai'><i>AI interpretation (Claude):</i> recording it routinely would let a failed-stimulus spine be
separated from a spine that received calcium and still did not grow &mdash; two outcomes that currently sit in the
same group and widen the spread.</p>

<h2>Plan</h2>
<ol>
<li><b>Repeat 30-pulse uncaging on the same spine every 60 min, several times.</b> This replaces the graded-strength
series (1, 2, 4, 8, 16, 32 pulses) that was run on 20261214 for the question of how many states a spine can hold. One
run answers two questions at once: the step-to-step change gives the state/bit estimate without the increasing-dose
order that confounded the 20261214 series, and the interval between stimulations shows directly how long the previous
enlargement survives &mdash; including in the routine 0 Mg buffer, where that has never been measured.</li>
<li>Run that experiment in the usual 0 Mg buffer first, so the missing 1 h baseline of discussion point 4 is filled.
Then repeat it in 0.1 mM Mg to compare.</li>
<li>If forskolin is still of interest, run it against vehicle on the same day, same slice batch, one fixed protocol,
alternating wells, every field followed for at least 1 h.</li>
<li>If spine stability becomes a question again, repeat the 20250623 design (one field, one stack per minute, 0 Mg then
0.1 mM Mg) in more fields, with fields that receive water instead of Mg as controls.</li>
<li>Redraw the 2 sets marked "redraw" on 11/19 and rerun, so no field is dropped for an ROI reason.</li>
<li>Keep every comparison inside a matched stretch of the session, or alternate the conditions through the night, so
that session time cannot stand in for the drug.</li>
<li>Before an overnight run, check that the online RESPAN worker is alive and stop uncaging if it is not.</li>
<li>If 30 trains at 2.05 s are wanted, set at least 256 frames per grab; the 96-frame setting stopped after 10
trains.</li>
</ol>

<h2>Files</h2>
<ul>
<li>Review sheet 11/19 ({len(sel19)} sets, reviewed): <code>{Q19 / "set_timeseries" / "index.html"}</code></li>
<li>Review sheet 11/20-21 ({len(sel20)} sets, reviewed):
<code>{Q20 / "all_sets_all" / "set_timeseries" / "index.html"}</code></li>
<li>Calcium against sLTP, figures and per-spine table: <code>{SCATTER}</code></li>
<li>20261118 calcium survey (all 30 conditions): <code>{GCAMP_18}</code></li>
<li>Unstimulated spines of 20250623, tables (<code>spines.csv</code> = one row per spine, <code>traces.csv</code> = one
row per spine and frame): <code>{washin.OUT_DIR}</code>; figure: <code>{f_washin}</code></li>
<li>Raw data of 20250623 (<code>dend_test_001</code> to <code>050.flim</code>): <code>{washin.DATA}</code></li>
<li>Per-set values behind every sLTP number here: <code>{OUT_DIR}</code></li>
<li>Code: <code>controlFLIMage\\ForUse\\temporal_use_1\\20261215_1119_Mg01_AIroi_quant.py</code>,
<code>20261215_1120_FSK_AIroi_quant.py</code>, <code>20261216_gcamp_vs_ltp_scatter.py</code>,
<code>controlFLIMage\\gui_roi_analysis\\ai_roi_batch\\mg_washin.py</code> (uses <code>unstim_stability.py</code> for the read-out),
<code>fig_unstim_stability.py</code> (figure), and this note
<code>controlFLIMage\\gui_roi_analysis\\ai_roi_batch\\make_note_Mg_buffer.py</code></li>
</ul>
</body></html>"""


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "Mg_buffer_stability_calcium_LTP_note.html"
    out.write_text(build(), encoding="utf-8")
    print(out, out.stat().st_size)
