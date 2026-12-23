"""
Summarize the 20250606 uncaging-power titration: control gRNA vs Grin1 gRNA.

Source: plot/titration_result.csv in the 20250606 raw-data folder (_DATA_DIR),
written by AnalysisForFLIMage/uncaging_titration_gui_enhanced.py. One row per
dendrite x uncaging power, with hand-drawn shaft and spine ROIs.
F/F0 = sum(GCaMP in ROI, uncaging frame) / sum(GCaMP in ROI, pre frame).

Note on columns: pre_mean_intensity / pre_spine_intensity are ROI *sums*,
not per-pixel means, so they scale with ROI size.

Statistics are run on dendrites, not on single measurements: cont_dend1 was
titrated twice and Grin1 dend9 was imaged twice (dend9 and dend9_samedend),
so those repeats are averaged before testing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_DATA_DIR = Path(r"Z:\User-Personal\Tetsuya_Zdrive\Data\inverted_data\20250606")
_CSV_PATH = _DATA_DIR / "plot" / "titration_result.csv"
# Results stay next to the raw data, not in this repository.
_OUTPUT_DIR = _DATA_DIR / "cont_vs_grin1_titration"

CONTROL = "Control gRNA"
GRIN1 = "Grin1 gRNA"
BEESWARM_POWER_MW = 2.8  # single-power beeswarm
COLORS = {CONTROL: "#3C5488", GRIN1: "#E64B35"}
# Everything in METRICS is tested and written to the statistics tables.
METRICS = [
    ("spine_F_F0", r"Spine GCaMP6s $F/F_{0}$"),
    ("dend_F_F0", r"Shaft GCaMP6s $F/F_{0}$"),
    ("pre_spine", "Baseline spine ROI\nintensity (sum, a.u.)"),
]
# Only the GCaMP F/F0 read-outs are plotted. Baseline ROI intensity is a
# control quantity, so it stays in the tables and out of the figures.
PLOT_METRICS = METRICS[:2]


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _p_stars(p: float) -> str:
    """Compact significance marker, for panels where "p = 0.012" would collide."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def load_per_dendrite(csv_path: Path) -> pd.DataFrame:
    """Return one row per condition x dendrite x power, repeats averaged."""
    df = pd.read_csv(csv_path)
    df["cond"] = np.where(
        df["group"].str.lower().str.startswith("cont"), CONTROL, GRIN1
    )
    # dend9 and dend9_samedend are the same dendrite imaged twice.
    df["dend_id"] = df["group"].str.replace("_samedend", "", regex=False)
    return df.groupby(["cond", "dend_id", "pow_mw_round"], as_index=False).agg(
        spine_F_F0=("spine_F_F0", "mean"),
        dend_F_F0=("dend_F_F0", "mean"),
        pre_spine=("pre_spine_intensity", "mean"),
        pre_dend=("pre_mean_intensity", "mean"),
        n_runs=("spine_F_F0", "size"),
    )


def summarize_by_power(per: pd.DataFrame) -> pd.DataFrame:
    """Mann-Whitney test between conditions at each uncaging power."""
    rows = []
    for metric, _ in METRICS:
        for power in sorted(per["pow_mw_round"].unique()):
            sub = per[per["pow_mw_round"] == power]
            a = sub.loc[sub["cond"] == CONTROL, metric].to_numpy(dtype=float)
            b = sub.loc[sub["cond"] == GRIN1, metric].to_numpy(dtype=float)
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append(
                {
                    "metric": metric,
                    "power_mW": power,
                    "n_control": len(a),
                    "control_mean": a.mean(),
                    "control_sem": stats.sem(a),
                    "control_median": np.median(a),
                    "n_grin1": len(b),
                    "grin1_mean": b.mean(),
                    "grin1_sem": stats.sem(b),
                    "grin1_median": np.median(b),
                    "ratio_grin1_over_control": b.mean() / a.mean(),
                    "mannwhitney_u": float(u),
                    "p_value": float(p),
                }
            )
    return pd.DataFrame(rows)


def summarize_by_dendrite(per: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average the four powers within a dendrite, then test between conditions."""
    bydend = per.groupby(["cond", "dend_id"], as_index=False).agg(
        spine_F_F0=("spine_F_F0", "mean"),
        dend_F_F0=("dend_F_F0", "mean"),
        pre_spine=("pre_spine", "mean"),
    )
    rows = []
    for metric, _ in METRICS:
        a = bydend.loc[bydend["cond"] == CONTROL, metric].to_numpy(dtype=float)
        b = bydend.loc[bydend["cond"] == GRIN1, metric].to_numpy(dtype=float)
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "metric": metric,
                "n_control": len(a),
                "control_mean": a.mean(),
                "control_sem": stats.sem(a),
                "n_grin1": len(b),
                "grin1_mean": b.mean(),
                "grin1_sem": stats.sem(b),
                "ratio_grin1_over_control": b.mean() / a.mean(),
                "mannwhitney_u": float(u),
                "p_value": float(p),
            }
        )
    return bydend, pd.DataFrame(rows)


def plot_summary(
    per: pd.DataFrame, by_power: pd.DataFrame, save_dir: Path
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    powers = sorted(per["pow_mw_round"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.3), dpi=300)

    for ax, (metric, label) in zip(axes, PLOT_METRICS):
        for cond, color in COLORS.items():
            sub = per[per["cond"] == cond]
            for _, g in sub.groupby("dend_id"):
                g = g.sort_values("pow_mw_round")
                ax.plot(
                    g["pow_mw_round"], g[metric], color=color, alpha=0.18, lw=0.5
                )
            m = sub.groupby("pow_mw_round")[metric].agg(["mean", "sem", "size"])
            ax.errorbar(
                m.index,
                m["mean"],
                yerr=m["sem"],
                color=color,
                marker="o",
                ms=3,
                lw=1.3,
                elinewidth=0.9,
                capsize=2,
                capthick=0.9,
                label=f"{cond} (n={int(m['size'].iloc[0])})",
            )
        ax.set_xlabel("Uncaging power (mW)", fontsize=7, labelpad=2)
        ax.set_ylabel(label, fontsize=7, labelpad=2)
        ax.set_xticks(powers)
        ax.set_xlim(powers[0] - 0.35, powers[-1] + 0.35)
        ax.tick_params(labelsize=6.5, pad=1.5, length=2.5)
        ax.spines[["top", "right"]].set_visible(False)

        # Reserve a band at the top of the panel for the per-power p values.
        sub_p = by_power[by_power["metric"] == metric]
        ymax = per[metric].max()
        ax.set_ylim(bottom=0, top=ymax * 1.26)
        for _, r in sub_p.iterrows():
            ax.text(
                r["power_mW"],
                ymax * 1.10,
                _p_stars(r["p_value"]),
                ha="center",
                va="center",
                fontsize=8,
            )

    for ax, letter in zip(axes, "ab"):
        ax.text(
            -0.26,
            1.10,
            letter,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=6.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        handletextpad=0.5,
        columnspacing=1.6,
    )
    fig.text(
        0.5,
        -0.13,
        "Thick lines mean +- SEM over dendrites, thin lines individual "
        "dendrites.\nTwo-sided Mann-Whitney per power: * p<0.05, ** p<0.01, "
        "*** p<0.001",
        ha="center",
        va="top",
        fontsize=5.8,
        color="#444444",
    )
    fig.tight_layout(w_pad=1.8)
    for ext in ("png", "pdf", "svg"):
        out = save_dir / f"spine_gcamp_ff0_titration_cont_vs_grin1.{ext}"
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        print(f"Saved: {out}")
    plt.close(fig)


def plot_beeswarm(per: pd.DataFrame, power: float, save_dir: Path) -> pd.DataFrame:
    """Single-column figure: GCaMP F/F0 beeswarms at one uncaging power.

    Only the two F/F0 read-outs are plotted. Baseline ROI intensity is a
    control quantity, not a result, so it stays in the statistics table.
    """
    import seaborn as sns

    sub = per[np.isclose(per["pow_mw_round"], power)]
    if sub.empty:
        raise ValueError(f"No rows at {power} mW")

    order = [CONTROL, GRIN1]
    tick_labels = ["Control\ngRNA", "Grin1\ngRNA"]

    # Statistics are computed for every metric; only F/F0 panels are drawn.
    rows = []
    for metric, _ in METRICS:
        a = sub.loc[sub["cond"] == CONTROL, metric].to_numpy(dtype=float)
        b = sub.loc[sub["cond"] == GRIN1, metric].to_numpy(dtype=float)
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "metric": metric,
                "power_mW": power,
                "n_control": len(a),
                "control_mean": a.mean(),
                "control_sem": stats.sem(a),
                "control_median": np.median(a),
                "n_grin1": len(b),
                "grin1_mean": b.mean(),
                "grin1_sem": stats.sem(b),
                "grin1_median": np.median(b),
                "ratio_grin1_over_control": b.mean() / a.mean(),
                "mannwhitney_u": float(u),
                "p_value": float(p),
            }
        )
    stats_df = pd.DataFrame(rows)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    panels = [
        ("spine_F_F0", r"Spine GCaMP6s $F/F_{0}$"),
        ("dend_F_F0", r"Shaft GCaMP6s $F/F_{0}$"),
    ]
    # 85 mm single column, panels roughly square.
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.15), dpi=300)

    for ax, (metric, label) in zip(axes, panels):
        a = sub.loc[sub["cond"] == CONTROL, metric].to_numpy(dtype=float)
        b = sub.loc[sub["cond"] == GRIN1, metric].to_numpy(dtype=float)
        p = float(stats_df.loc[stats_df["metric"] == metric, "p_value"].iloc[0])

        sns.swarmplot(
            data=sub,
            x="cond",
            y=metric,
            order=order,
            hue="cond",
            hue_order=order,
            palette=COLORS,
            size=2.8,
            linewidth=0,
            alpha=0.9,
            legend=False,
            ax=ax,
        )
        # Mean +- SEM centred on the group, so the cloud, the bar and the tick
        # label all share one axis position.
        for i, vals in enumerate((a, b)):
            ax.hlines(
                vals.mean(),
                i - 0.30,
                i + 0.30,
                color="black",
                lw=1.0,
                zorder=5,
            )
            ax.errorbar(
                i,
                vals.mean(),
                yerr=stats.sem(vals),
                color="black",
                fmt="none",
                elinewidth=0.9,
                capsize=2.5,
                capthick=0.9,
                zorder=5,
            )

        ymax = max(a.max(), b.max())
        top = ymax * 1.30
        ax.set_ylim(0, top)
        bar_y = ymax * 1.10
        ax.plot(
            [0, 0, 1, 1],
            [bar_y, bar_y * 1.03, bar_y * 1.03, bar_y],
            lw=0.6,
            color="black",
            clip_on=False,
        )
        ax.text(
            0.5,
            bar_y * 1.05,
            _p_text(p),
            ha="center",
            va="bottom",
            fontsize=6,
        )
        ax.set_xlim(-0.55, 1.55)
        ax.set_xlabel("")
        ax.set_ylabel(label, fontsize=7, labelpad=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(tick_labels, fontsize=6.5)
        ax.tick_params(axis="y", labelsize=6.5, pad=1.5, length=2.5)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.spines[["top", "right"]].set_visible(False)

    # Panel letters.
    for ax, letter in zip(axes, "ab"):
        ax.text(
            -0.30,
            1.08,
            letter,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
        )

    fig.text(
        0.5,
        -0.04,
        f"n = {len(a)} and {len(b)} dendrites, uncaging at {power:g} mW, "
        "two-sided Mann-Whitney",
        ha="center",
        va="top",
        fontsize=5.8,
        color="#444444",
    )
    fig.tight_layout(w_pad=1.6)

    for ext in ("png", "pdf", "svg"):
        out = save_dir / f"beeswarm_{power:g}mW_cont_vs_grin1.{ext}"
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        print(f"Saved: {out}")
    plt.close(fig)
    return stats_df


def main() -> None:
    if not _CSV_PATH.is_file():
        raise FileNotFoundError(_CSV_PATH)
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    per = load_per_dendrite(_CSV_PATH)
    by_power = summarize_by_power(per)
    bydend, by_dendrite = summarize_by_dendrite(per)

    per.to_csv(_OUTPUT_DIR / "per_dendrite_by_power.csv", index=False)
    by_power.to_csv(_OUTPUT_DIR / "statistics_by_power.csv", index=False)
    bydend.to_csv(_OUTPUT_DIR / "per_dendrite_mean.csv", index=False)
    by_dendrite.to_csv(_OUTPUT_DIR / "statistics_by_dendrite.csv", index=False)

    print("\n=== Per uncaging power (dendrites as n) ===")
    print(by_power.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n=== Dendrite level, four powers averaged ===")
    print(by_dendrite.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_summary(per, by_power, _OUTPUT_DIR)

    beeswarm_stats = plot_beeswarm(per, BEESWARM_POWER_MW, _OUTPUT_DIR)
    beeswarm_stats.to_csv(
        _OUTPUT_DIR / f"statistics_{BEESWARM_POWER_MW:g}mW.csv", index=False
    )
    print(f"\n=== {BEESWARM_POWER_MW:g} mW only (beeswarm) ===")
    print(beeswarm_stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
