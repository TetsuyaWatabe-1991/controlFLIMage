"""Delta spine volume of 20261117/auto1 with three Spine ROIs: auto (RESPAN-tracked prefill), human, Sonnet.

Usage:
    python compare_delta_volume_20261117.py [--out DIR]

All three values are computed the same way from the aligned TIFF of each set, so they differ only by
the ROI:
    F(t)      = mean Ch2 intensity inside the Spine ROI of frame t
    delta F/F0 = mean F over post frames 25-35 min after uncaging / mean F over pre frames - 1
(the LTP window of ``ForUse/ltp_group_analysis.py``; time zero = first uncaging frame).

ROI sources (Sonnet runs ``sonnet100`` and ``sonnet_rest`` together hold all 218 sets):
    auto   - earliest ``*_Spine_roi_mask.bak_api_*.tif`` in the batch sandbox (the prefill before the AI
             edited it), or the sandbox mask itself when the AI never edited it
    human  - ``manual_reference/*_Spine_roi_mask_manual_reference.tif``
    Sonnet - the sandbox ``*_Spine_roi_mask.tif`` after the AI run
Human edit status (``edited`` / ``auto_unedited``) and human exclusion come from
``edit_status_tracked_sessions.csv``; Sonnet exclusion from each run's summary CSV.
Outputs (CSV + PNG) go to the data side, never next to this script.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

ROOT = Path(r"G:\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy")
SESSION = r"G:\ImagingData\Tetsuya\20261117\auto1"
RUNS = {"sonnet100": "sonnet100_summary.csv", "sonnet_rest": "summary.csv"}
LTP_WINDOW_MIN = (25.0, 35.0)
CONDITIONS = ["DMSO", "water", "AP5", "MK801", "CPP", "Gave"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # categorical slots 1-6


def roi_mean_trace(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean intensity inside the mask for each frame (NaN where the mask is empty)."""
    out = np.full(img.shape[0], np.nan)
    for t in range(img.shape[0]):
        if mask[t].any():
            out[t] = img[t][mask[t]].mean()
    return out


def delta_ff0(trace: np.ndarray, info: pd.DataFrame) -> float:
    """Post (LTP window) / pre - 1, with the fallback of ltp_group_analysis (all post frames after 25 min)."""
    phase = info["phase"].astype(str).str.lower().to_numpy()
    t = info["elapsed_time_sec"].to_numpy(float)
    unc = np.flatnonzero(np.isin(phase, ["uncaging", "unc"]))
    t0 = t[unc[0]] if len(unc) else t[np.flatnonzero(phase == "post")[0]]
    rel = t - t0
    pre = trace[phase == "pre"]
    post_sel = (phase == "post") & (rel > LTP_WINDOW_MIN[0] * 60) & (rel < LTP_WINDOW_MIN[1] * 60)
    if not post_sel.any():
        post_sel = (phase == "post") & (rel > LTP_WINDOW_MIN[0] * 60)
    post = trace[post_sel]
    if not np.isfinite(pre).any() or not np.isfinite(post).any():
        return float("nan")
    return float(np.nanmean(post) / np.nanmean(pre) - 1)


def collect() -> pd.DataFrame:
    status = pd.read_csv(ROOT / "edit_status_tracked_sessions.csv")
    status = status[status["session"] == SESSION].set_index(["group", "set_label"])
    rows = []
    for run, summ_name in RUNS.items():
        R = ROOT / run
        hrej = pd.read_csv(R / "human_rejects.csv")
        summ = pd.read_csv(R / summ_name)
        for h in hrej.itertuples():
            g, sl = h.group, float(h.set_label)
            stem = f"{g}_{sl:.1f}_after_align_full"
            tif = R / h.batch / "tif"
            label = f"{g.rstrip('_')} s{sl:g}"
            srow = summ[summ["set"] == label]
            st = status.loc[(g, int(sl))]
            img = tifffile.imread(str(tif / f"{stem}.tif")).astype(float)
            info = pd.read_csv(tif / f"{stem}_frame_info.csv")
            sp_ai = tifffile.imread(str(tif / f"{stem}_Spine_roi_mask.tif")) > 0
            bak = sorted(glob.glob(str(tif / f"{stem}_Spine_roi_mask.bak_api_*.tif")))
            sp_auto = tifffile.imread(bak[0]) > 0 if bak else sp_ai
            sp_h = tifffile.imread(str(R / "manual_reference" / f"{stem}_Spine_roi_mask_manual_reference.tif")) > 0
            sonnet_rej = bool(srow["sonnet_reject"].iloc[0]) if len(srow) else False
            rows.append(dict(
                run=run, batch=h.batch, set=label, group=g, set_label=sl, condition=g.split("_")[0],
                human_status=st["status"], human_reject=bool(st["reject"]), sonnet_reject=sonnet_rej,
                prefill_exact=h.prefill_exact, human_mask_equals_auto=bool(np.array_equal(sp_h, sp_auto)),
                d_auto=delta_ff0(roi_mean_trace(img, sp_auto), info),
                d_human=delta_ff0(roi_mean_trace(img, sp_h), info),
                d_sonnet=delta_ff0(roi_mean_trace(img, sp_ai), info) if not sonnet_rej else np.nan,
            ))
    return pd.DataFrame(rows)


def panel(ax, df: pd.DataFrame, xcol: str, xlabel: str, title: str) -> dict:
    d = df[np.isfinite(df[xcol]) & np.isfinite(df["d_human"])]
    x, y = d[xcol].to_numpy(), d["d_human"].to_numpy()
    lo = min(x.min(), y.min(), -0.5) - 0.1
    hi = max(x.max(), y.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], color="#9c9c9c", lw=1, ls="--", zorder=1)
    for cond, col in zip(CONDITIONS, COLORS):
        m = d["condition"] == cond
        ax.scatter(d.loc[m, xcol], d.loc[m, "d_human"], s=22, color=col, edgecolor="white", linewidth=0.6,
                   label=cond, zorder=2)
    r = float(np.corrcoef(x, y)[0, 1])
    slope, icpt = np.polyfit(x, y, 1)
    mad = float(np.mean(np.abs(x - y)))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Human ROI: \u0394spine volume (\u0394F/F0)")
    ax.set_title(title, fontsize=10)
    ax.text(0.03, 0.97, f"n = {len(d)}\nPearson r = {r:.3f}\nslope = {slope:.2f}\nmean |diff| = {mad:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.3"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return dict(panel=title.replace("\n", " "), n=len(d), pearson_r=round(r, 4), slope=round(slope, 3),
                intercept=round(icpt, 3), mean_abs_diff=round(mad, 4),
                median_abs_diff=round(float(np.median(np.abs(x - y))), 4))


SWARM_ORDER = [("water", "Water"), ("AP5", "AP5"), ("CPP", "CPP"),
               ("DMSO", "DMSO"), ("MK801", "MK801"), ("Gave", "Gavestinel")]
METHODS = [  # (label, value column, set filter), each pipeline with its own exclusions
    ("Auto only", "d_auto", lambda d: d.index == d.index),
    ("Auto + human", "d_human", lambda d: ~d["human_reject"]),
    ("Sonnet only", "d_sonnet", lambda d: ~d["sonnet_reject"]),
    ("Sonnet, confident", "d_sonnet", lambda d: ~d["sonnet_reject"] & d["sonnet_confident"]),
]
METHOD_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4
# Per-set Sonnet self-rated confidence, parsed from the agent reports by
# ForUse/temporal_use_1/20261210_DrugNMDARi_AIroi_confident.py ("used" = not AI-excluded and not "low").
CONFIDENCE_CSV = ROOT / "ai_roi_confident_all" / "set_selection.csv"


def condition_swarm(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Swarm plot per condition for the three quantifications, with mean +- SD; returns the summary table."""
    import seaborn as sns

    long = []
    for label, col, keep in METHODS:
        d = df[keep(df) & np.isfinite(df[col])]
        long.append(pd.DataFrame(dict(condition=d["condition"].map(dict(SWARM_ORDER)), method=label, value=d[col],
                                      set=d["set"])))
    long = pd.concat(long, ignore_index=True)
    order = [name for _, name in SWARM_ORDER]
    hue_order = [m[0] for m in METHODS]
    fig, ax = plt.subplots(figsize=(15, 5.8))
    sns.swarmplot(data=long, x="condition", y="value", hue="method", order=order, hue_order=hue_order,
                  palette=METHOD_COLORS, dodge=True, size=2.8, ax=ax, zorder=2)
    width = 0.8 / len(hue_order)
    summ = long.groupby(["condition", "method"])["value"].agg(n="size", mean="mean", sd="std", median="median")
    for i, cond in enumerate(order):
        for j, m in enumerate(hue_order):
            if (cond, m) not in summ.index:
                continue
            s = summ.loc[(cond, m)]
            x = i - 0.4 + width * (j + 0.5)
            ax.errorbar(x, s["mean"], yerr=s["sd"], fmt="none", ecolor="#222222", elinewidth=1.3, capsize=4, zorder=3)
            ax.plot([x - width * 0.35, x + width * 0.35], [s["mean"]] * 2, color="#222222", lw=2, zorder=3)
    ax.axhline(0, color="#9c9c9c", lw=0.8, zorder=1)
    ax.axvline(2.5, color="#cccccc", lw=0.8, ls=":", zorder=1)
    ax.text(1, 1.01, "water vehicle", transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5, color="#555555")
    ax.text(4, 1.01, "DMSO vehicle", transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5, color="#555555")
    ax.set_xlabel("")
    ax.set_ylabel("Δspine volume (ΔF/F0, 25-35 min)")
    ax.legend(title=None, frameon=False, fontsize=9, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("20261117/auto1 by condition: Auto ROI (no exclusion), Auto + human review, Sonnet only "
                 "(Sonnet exclusions), Sonnet without self-rated low confidence; bar = mean ± SD", fontsize=10, pad=16)
    fig.tight_layout()
    fig.savefig(out / "delta_volume_by_condition_swarm.png", dpi=150)
    plt.close(fig)
    summ = summ.reset_index()
    summ["condition"] = pd.Categorical(summ["condition"], order, ordered=True)
    summ["method"] = pd.Categorical(summ["method"], hue_order, ordered=True)
    summ = summ.sort_values(["condition", "method"]).round(3)
    summ.to_csv(out / "delta_volume_by_condition_summary.csv", index=False)
    long.to_csv(out / "delta_volume_by_condition_long.csv", index=False)
    return summ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "delta_volume_human_auto_sonnet_20261117"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect()
    conf = pd.read_csv(CONFIDENCE_CSV)
    conf["set_label"] = conf["set_label"].astype(float)
    df = df.merge(conf[["group", "set_label", "confidence", "used"]].rename(columns={"confidence": "sonnet_confidence",
                                                                                    "used": "sonnet_confident"}),
                  on=["group", "set_label"], how="left", validate="one_to_one")
    df["sonnet_confident"] = df["sonnet_confident"].fillna(False).astype(bool)
    df.to_csv(out / "delta_volume_per_set.csv", index=False)
    kept = df[~df["human_reject"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    stats = [
        panel(axes[0], kept, "d_auto", "Auto ROI: \u0394spine volume (\u0394F/F0)",
              "Human vs Auto: all human-kept sets\n(includes sets where the human kept the auto ROI)"),
        panel(axes[1], kept[kept["human_status"] == "edited"], "d_auto", "Auto ROI: \u0394spine volume (\u0394F/F0)",
              "Human vs Auto: only sets the human redrew"),
        panel(axes[2], kept[~kept["sonnet_reject"]], "d_sonnet", "Sonnet ROI: \u0394spine volume (\u0394F/F0)",
              "Human vs Sonnet: human-kept sets,\nSonnet-excluded sets left out"),
    ]
    axes[0].legend(fontsize=8, frameon=False, loc="lower right", title="Condition", title_fontsize=8)
    fig.suptitle("20261117/auto1: \u0394spine volume (25-35 min) with three Spine ROIs; dashed = identity", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "delta_volume_human_vs_auto_sonnet.png", dpi=150)
    # Second figure: only sets where the human ROI differs from the auto ROI (human redrew), Sonnet-kept.
    red = kept[(kept["human_status"] == "edited") & ~kept["sonnet_reject"]]
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 5.6))
    panel(ax2[0], red, "d_auto", "Auto ROI: Δspine volume (ΔF/F0)", "Human vs Auto\n(same sets, for reference)")
    panel(ax2[1], red, "d_sonnet", "Sonnet ROI: Δspine volume (ΔF/F0)", "Human vs Sonnet")
    lo = min(ax2[0].get_xlim()[0], ax2[1].get_xlim()[0])
    hi = max(ax2[0].get_xlim()[1], ax2[1].get_xlim()[1])
    for a, xcol in zip(ax2, ("d_auto", "d_sonnet")):
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        for r_ in red.itertuples():  # label the sets that are far from the identity line
            x = getattr(r_, xcol)
            if abs(x - r_.d_human) > 0.5:
                a.annotate(r_.set.replace("_pos1__highmag", " hm"), (x, r_.d_human), fontsize=6.5, color="#555555",
                           xytext=(4, 3), textcoords="offset points")
    ax2[1].legend(fontsize=8, frameon=False, loc="lower right", title="Condition", title_fontsize=8)
    n_ex = int(((kept["human_status"] == "edited") & kept["sonnet_reject"]).sum())
    fig2.suptitle(f"20261117/auto1: sets where the human redrew the auto Spine ROI (n = {len(red)}; "
                  f"{n_ex} more were excluded by Sonnet and are not shown)", fontsize=10.5)
    fig2.tight_layout()
    fig2.savefig(out / "delta_volume_human_redrawn_sets_sonnet.png", dpi=150)
    red[["set", "condition", "d_auto", "d_human", "d_sonnet"]].round(3).to_csv(
        out / "delta_volume_human_redrawn_sets.csv", index=False)
    print("Sonnet-excluded redrawn sets:",
          ", ".join(kept[(kept["human_status"] == "edited") & kept["sonnet_reject"]]["set"]))

    print(condition_swarm(df, out).to_string(index=False))

    # Extra comparisons on matched subsets (no panel): same sets for Auto and Sonnet.
    both = kept[~kept["sonnet_reject"]]
    for sub, xcol, name in [
        (both, "d_auto", "Auto vs human on the Sonnet-kept sets"),
        (both[both["human_status"] == "edited"], "d_auto", "Auto vs human, human-redrawn and Sonnet-kept"),
        (both[both["human_status"] == "edited"], "d_sonnet", "Sonnet vs human, human-redrawn and Sonnet-kept"),
        (both[both["human_status"] == "auto_unedited"], "d_sonnet", "Sonnet vs human, human kept the auto ROI"),
    ]:
        x, y = sub[xcol].to_numpy(), sub["d_human"].to_numpy()
        stats.append(dict(panel=name, n=len(sub), pearson_r=round(float(np.corrcoef(x, y)[0, 1]), 4),
                          slope=round(float(np.polyfit(x, y, 1)[0]), 3), intercept=np.nan,
                          mean_abs_diff=round(float(np.mean(np.abs(x - y))), 4),
                          median_abs_diff=round(float(np.median(np.abs(x - y))), 4)))
    st = pd.DataFrame(stats)
    st.to_csv(out / "delta_volume_stats.csv", index=False)
    print(st.to_string(index=False))
    print("sets:", len(df), "human excluded:", int(df["human_reject"].sum()), "Sonnet excluded:",
          int(df["sonnet_reject"].sum()), "human edited:", int((df["human_status"] == "edited").sum()))
    print("auto_unedited but human mask != auto mask:",
          int(((df["human_status"] == "auto_unedited") & ~df["human_mask_equals_auto"]).sum()),
          "| edited but equal:", int(((df["human_status"] == "edited") & df["human_mask_equals_auto"]).sum()))
    print(out)


if __name__ == "__main__":
    main()
