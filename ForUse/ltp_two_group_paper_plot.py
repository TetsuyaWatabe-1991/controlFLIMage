# -*- coding: utf-8 -*-
"""Publication-style two-group comparison of sLTP spine volume change.

Reads ``summary_df.csv`` written by ``ltp_group_analysis.run_ltp_group_analysis`` (one row
per spine/set) and draws one compact panel: individual spines as a swarm, mean +/- SEM,
and a Welch's t-test p value. No title; text is kept editable in PDF/SVG.

Outputs go next to the summary CSV (or ``--out-dir``): <stem>.png (600 dpi), .pdf, .svg,
and <stem>_stats.csv.

Example:
    python ltp_two_group_paper_plot.py ^
        --summary-csv G:/ImagingData/Tetsuya/20261203/auto1/summary/summary_df.csv ^
        --group-a "Control, 30 pulses 1.95 Hz" --group-b "Grin1-KO, 30 pulses 1.95 Hz" ^
        --label-a "Control\\ngRNA" --label-b "*Grin1*\\ngRNA"
    python ltp_two_group_paper_plot.py --self-test
"""
from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

# Control stays neutral gray; the manipulated group uses Okabe-Ito vermillion
# (checked for color-vision-deficiency separation against the gray).
COLOR_A = "#707070"
COLOR_B = "#D55E00"
DEFAULT_YLABEL = r"$\Delta$Spine volume ($\Delta F/F_0$)"


@dataclass
class WelchResult:
    """Welch's t-test summary for two samples."""

    n_a: int
    n_b: int
    mean_a: float
    sem_a: float
    mean_b: float
    sem_b: float
    t: float
    df: float
    p: float


def welch_test(a: np.ndarray, b: np.ndarray) -> WelchResult:
    """Two-sided Welch's t-test with Welch-Satterthwaite degrees of freedom."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    res = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return WelchResult(len(a), len(b), float(a.mean()), float(stats.sem(a)), float(b.mean()),
                       float(stats.sem(b)), float(res.statistic), float(df), float(res.pvalue))


def format_p(p: float) -> str:
    """'p = 0.012' (two significant digits), 'p = 4.9 x 10^-7' (mathtext), or 'p < 10^-15'."""
    if p < 1e-15:
        return r"$\it{p}$ < $10^{-15}$"
    if p >= 0.001:
        return rf"$\it{{p}}$ = {p:.2g}"
    mant, exp = f"{p:.1e}".split("e")
    return rf"$\it{{p}}$ = {mant} $\times$ $10^{{{int(exp)}}}$"


def split_p_text(p: float) -> tuple[str, str]:
    """('p = 4.9 x 10', '-7') for small p, else (format_p(p), '').

    The exponent is drawn as its own small text: mathtext superscripts sit too high and
    too far right with Arial, and Arial has no superscript minus glyph.
    """
    if p < 1e-15 or p >= 0.001:
        return format_p(p), ""
    mant, exp = f"{p:.1e}".split("e")
    return rf"$\it{{p}}$ = {mant} $\times$ 10", f"−{abs(int(exp))}"


def draw_p_text(ax, x: float, y: float, p: float, fontsize: float = 6.5) -> None:
    """Centered 'p = 4.9 x 10^-7' at data (x, y), bottom-aligned."""
    base, exp = split_p_text(p)
    # Shift the base left by about half the exponent width so the whole string is centered.
    shift_pt = -0.3 * fontsize * len(exp) if exp else 0.0
    t = ax.annotate(base, xy=(x, y), xytext=(shift_pt, 0), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize, annotation_clip=False)
    if exp:
        ax.annotate(exp, xy=(1.0, 0.55), xycoords=t, xytext=(0.5, 0), textcoords="offset points",
                    ha="left", va="bottom", fontsize=fontsize * 0.72, annotation_clip=False)


def label_segments(line: str) -> list[tuple[str, bool]]:
    """Split '*Grin1* KO' into [('Grin1', True), (' KO', False)]; '*' marks italic."""
    parts = line.split("*")
    return [(text, i % 2 == 1) for i, text in enumerate(parts) if text]


def draw_group_label(ax, x: float, label: str, n: int, fontsize: float = 7.0) -> None:
    """Group label under the axis (lines split by newline, *italic* parts), then 'n = N'.

    Each segment is its own text artist, so an italic gene name keeps its digits italic
    (mathtext would set 'Grin1' as italic 'Grin' plus an upright '1').
    """
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker

    rows = []
    for line in label.split("\n"):
        segs = [TextArea(t, textprops={"fontsize": fontsize,
                                       "fontstyle": "italic" if it else "normal"})
                for t, it in label_segments(line)]
        rows.append(HPacker(children=segs, align="baseline", pad=0, sep=0))
    rows.append(TextArea(f"n = {n}", textprops={"fontsize": fontsize - 1, "color": "0.35"}))
    box = VPacker(children=rows, align="center", pad=0, sep=1.5)
    ab = AnnotationBbox(box, (x, 0), xycoords=ax.get_xaxis_transform(),
                        box_alignment=(0.5, 1.0), xybox=(0, -3), boxcoords="offset points",
                        frameon=False, annotation_clip=False)
    ax.add_artist(ab)


def apply_paper_style() -> None:
    """Small sans-serif text, thin axes, editable text in vector output."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.linewidth": 0.6,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.default": "regular",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
    })


def plot_two_groups(a: np.ndarray, b: np.ndarray, label_a: str, label_b: str,
                    ylabel: str = DEFAULT_YLABEL, figsize: tuple[float, float] = (1.55, 2.1)):
    """Draw the panel and return (fig, ax, WelchResult)."""
    apply_paper_style()
    res = welch_test(a, b)
    df = pd.DataFrame({"g": ["a"] * len(a) + ["b"] * len(b),
                       "v": np.concatenate([np.asarray(a, float), np.asarray(b, float)])})
    df = df[np.isfinite(df["v"])]

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0.0, color="0.75", lw=0.5, ls=(0, (3, 2)), zorder=0)
    sns.swarmplot(data=df, x="g", y="v", hue="g", order=["a", "b"], hue_order=["a", "b"],
                  palette=[COLOR_A, COLOR_B], size=2.6, linewidth=0.25, edgecolor="white",
                  alpha=0.9, legend=False, ax=ax, zorder=2)

    for x, m, s in ((0, res.mean_a, res.sem_a), (1, res.mean_b, res.sem_b)):
        ax.hlines(m, x - 0.26, x + 0.26, color="black", lw=1.1, zorder=4)
        ax.errorbar(x, m, yerr=s, fmt="none", ecolor="black", elinewidth=0.8, capsize=2.5,
                    capthick=0.8, zorder=4)

    vmax, vmin = float(df["v"].max()), float(df["v"].min())
    span = vmax - vmin if vmax > vmin else 1.0
    y_br = vmax + 0.07 * span
    h = 0.025 * span
    ax.plot([0, 0, 1, 1], [y_br, y_br + h, y_br + h, y_br], color="black", lw=0.6,
            clip_on=False)
    draw_p_text(ax, 0.5, y_br + h + 0.015 * span, res.p)

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(vmin - 0.06 * span, y_br + 0.2 * span)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0)
    for x, label, n in ((0, label_a, res.n_a), (1, label_b, res.n_b)):
        draw_group_label(ax, x, label, n)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    return fig, ax, res


def save_outputs(fig, res: WelchResult, out_dir: str, stem: str, label_a: str,
                 label_b: str) -> list[str]:
    """Write PNG/PDF/SVG and a one-row stats CSV; return the paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p, bbox_inches="tight", facecolor="white", **kw)
        paths.append(p)
    p = os.path.join(out_dir, f"{stem}_stats.csv")
    pd.DataFrame([{"label_a": label_a, "label_b": label_b, **res.__dict__,
                   "test": "Welch's t-test, two-sided"}]).to_csv(p, index=False)
    paths.append(p)
    return paths


def self_test() -> None:
    """Synthetic data: statistics match scipy and every output file is written."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.6, 0.3, 49), rng.normal(0.15, 0.35, 33)
    res = welch_test(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert abs(res.p - ref.pvalue) < 1e-12 and res.n_a == 49 and res.n_b == 33
    assert 40 < res.df < 80
    assert format_p(4.93e-7) == r"$\it{p}$ = 4.9 $\times$ $10^{-7}$"
    assert format_p(0.0123) == r"$\it{p}$ = 0.012" and format_p(0.2) == r"$\it{p}$ = 0.2"
    assert split_p_text(4.93e-7) == (r"$\it{p}$ = 4.9 $\times$ 10", "−7")
    assert split_p_text(0.03) == (r"$\it{p}$ = 0.03", "")
    assert label_segments("*Grin1* KO") == [("Grin1", True), (" KO", False)]
    assert label_segments("Control") == [("Control", False)]
    with tempfile.TemporaryDirectory() as tmp:
        fig, ax, res2 = plot_two_groups(a, np.append(b, np.nan), "Control\ngRNA", "*Grin1* KO")
        assert ax.get_title() == "" and res2.n_b == 33
        paths = save_outputs(fig, res2, tmp, "t", "Control", "KO")
        assert all(os.path.getsize(p) > 0 for p in paths)
    print("SELF-TEST PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary-csv")
    ap.add_argument("--group-a", help="condition value of the control group")
    ap.add_argument("--group-b", help="condition value of the manipulated group")
    ap.add_argument("--label-a", default="Control")
    ap.add_argument("--label-b", default="KO", help=r"'\n' = new line, *text* = italic")
    ap.add_argument("--y-col", default="delta_FF0_intensity_ch2")
    ap.add_argument("--ylabel", default=DEFAULT_YLABEL)
    ap.add_argument("--out-dir", default=None, help="default: folder of --summary-csv")
    ap.add_argument("--stem", default="paper_spine_volume_two_group")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not (args.summary_csv and args.group_a and args.group_b):
        ap.error("--summary-csv, --group-a and --group-b are required")
    df = pd.read_csv(args.summary_csv)
    a = df.loc[df["condition"] == args.group_a, args.y_col].to_numpy(float)
    b = df.loc[df["condition"] == args.group_b, args.y_col].to_numpy(float)
    if not len(a) or not len(b):
        raise SystemExit(f"No rows for a group. Conditions: {sorted(df['condition'].unique())}")
    label_a = args.label_a.replace("\\n", "\n")
    label_b = args.label_b.replace("\\n", "\n")
    fig, _, res = plot_two_groups(a, b, label_a, label_b, args.ylabel)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.summary_csv))
    for p in save_outputs(fig, res, out_dir, args.stem, label_a, label_b):
        print(p)
    print(f"n = {res.n_a} vs {res.n_b}; mean +/- SEM {res.mean_a:.3f} +/- {res.sem_a:.3f} vs "
          f"{res.mean_b:.3f} +/- {res.sem_b:.3f}; Welch t({res.df:.1f}) = {res.t:.2f}, p = {res.p:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
