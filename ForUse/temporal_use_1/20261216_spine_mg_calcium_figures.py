"""Figures of the Mg/calcium model: what was assumed (drawing) and what comes out (results).

Needs the outputs of 20261216_spine_mg_calcium_ensemble.py.

Run:
    python 20261216_spine_mg_calcium_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

DIR = Path(r"G:/ImagingData/Tetsuya/20261118/gcamp_protocol_summary")
BLUE, ORANGE, GREEN, RED, PURPLE = "#257de0", "#f47230", "#1f9d55", "#d03b3b", "#7a5cff"
INK, INK2, RULE, CELL, EDGE = "#191919", "#666666", "#c2c2c2", "#f3efe6", "#8c8371"
MG_MM = [0, 0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0]
PULSES = [1, 5, 10, 20]


def unblock(v: np.ndarray, mg: float) -> np.ndarray:
    """Share of the NMDA conductance free of Mg (Jahr-Stevens)."""
    return 1 / (1 + mg / 3.57 * np.exp(-0.062 * v))


def clean(ax) -> None:
    """Recessive axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8.5)


def badge(ax, x: float, y: float, n: int) -> None:
    """Numbered step marker."""
    ax.add_patch(Circle((x, y), 0.21, fc=INK, ec="white", lw=1.2, zorder=20))
    ax.text(x, y - 0.01, str(n), color="white", ha="center", va="center", fontsize=10, weight="bold", zorder=21)


def channel(ax, x: float, y: float, color: str, plug: bool) -> None:
    """Receptor in the head membrane, seen from the side."""
    for dx in (-0.13, 0.13):
        ax.add_patch(FancyBboxPatch((x + dx - 0.055, y - 0.24), 0.11, 0.48, boxstyle="round,pad=0.02", fc=color, ec="white", lw=0.8, zorder=8))
    if plug:
        ax.add_patch(Circle((x, y + 0.1), 0.105, fc=PURPLE, ec="white", lw=0.8, zorder=9))


def assumptions() -> None:
    """Drawing of the spine with every assumption, and the chain of events in 0 and 2 mM Mg."""
    f = plt.figure(figsize=(14, 11.6))
    ax = f.add_axes([0.01, 0.40, 0.98, 0.575])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.67)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.15, 6.5, "What the model assumes: one spine, one laser spot, one pulse or one train", fontsize=15, weight="bold", color=INK, va="center")
    ax.text(0.15, 6.13, "Numbers given as a range were varied. Ranges come from papers, except those marked *, which are assumptions.", fontsize=10.5, color=INK2, va="center")

    # Cell: dendrite, neck, head
    cx, cy = 7.0, 3.65
    ax.add_patch(FancyBboxPatch((4.3, 0.3), 5.4, 0.95, boxstyle="round,pad=0.02,rounding_size=0.3", fc=CELL, ec=EDGE, lw=1.6, zorder=2))
    ax.add_patch(Ellipse((cx, cy), 3.0, 2.5, fc=CELL, ec=EDGE, lw=1.6, zorder=3))
    ax.add_patch(Rectangle((cx - 0.26, 1.2), 0.52, 1.36, fc=CELL, ec="none", zorder=4))
    for s in (-1, 1):
        ax.plot([cx + s * 0.26] * 2, [1.28, 2.46], color=EDGE, lw=1.6, zorder=5)
    zx = cx + np.array([0, 0, .13, -.13, .13, -.13, .13, 0, 0])
    ax.plot(zx, [2.35, 2.2, 2.12, 1.98, 1.84, 1.70, 1.56, 1.48, 1.33], color=INK, lw=1.6, zorder=6)
    # Laser and glutamate
    ax.add_patch(PathPatch(MPath([(cx - 0.75, 6.0), (cx - 0.1, 5.36), (cx + 0.1, 5.36), (cx + 0.75, 6.0)]), fc=RED, ec="none", alpha=0.25, zorder=1))
    ax.add_patch(Circle((cx, 5.36), 0.15, fc=RED, ec="white", zorder=7))
    rng = np.random.default_rng(3)
    for a, r in zip(rng.uniform(np.pi * 1.02, np.pi * 1.98, 26), rng.uniform(0.2, 0.62, 26)):
        ax.add_patch(Circle((cx + 1.6 * r * np.cos(a), 5.4 + 0.55 * r * np.sin(a)), 0.045, fc="#e0a000", ec="none", zorder=6))
    # Receptors
    channel(ax, cx - 0.62, 4.79, BLUE, False)
    channel(ax, cx + 0.62, 4.79, ORANGE, True)
    ax.text(cx - 0.98, 5.04, "AMPA", color=INK, fontsize=10, weight="bold", ha="right")
    ax.text(cx + 0.98, 5.04, "NMDA + Mg plug", color=INK, fontsize=10, weight="bold", ha="left")
    # Calcium, GCaMP, removal
    ax.add_patch(FancyArrowPatch((cx + 0.62, 4.5), (cx + 0.36, 3.92), arrowstyle="-|>", mutation_scale=15, color=RED, lw=2, zorder=9))
    for x, y in ((-0.25, 3.95), (0.2, 3.62), (-0.1, 3.3), (0.5, 3.3), (-0.6, 3.55)):
        ax.add_patch(Circle((cx + x, y), 0.075, fc=RED, ec="white", lw=0.6, zorder=9))
    ax.text(cx + 0.62, 3.68, "Ca", color=INK, fontsize=10, weight="bold", zorder=9)
    for x, y in ((-0.95, 3.9), (-0.9, 3.12), (0.15, 2.92), (1.0, 3.12)):
        ax.add_patch(FancyBboxPatch((cx + x - 0.13, y - 0.07), 0.26, 0.14, boxstyle="round,pad=0.03,rounding_size=0.08", fc=GREEN, ec="white", lw=0.8, zorder=9))
    ax.text(cx - 0.75, 2.86, "GCaMP6s", color=INK, fontsize=10, weight="bold", ha="center", zorder=9)
    ax.add_patch(FancyArrowPatch((cx + 1.15, 3.55), (cx + 1.95, 3.55), arrowstyle="-|>", mutation_scale=15, color=RED, lw=2, zorder=9))
    ax.text(cx, 0.77, "dendrite", color=INK, fontsize=10, weight="bold", ha="center", va="center", zorder=9)

    def note(n: int, x: float, y: float, title: str, lines: list[str], target: tuple[float, float], side: str) -> None:
        badge(ax, x, y, n)
        ax.text(x + 0.33, y, title, fontsize=11.5, weight="bold", color=INK, va="center")
        for i, t in enumerate(lines):
            ax.text(x + 0.33, y - 0.29 - 0.235 * i, t, fontsize=9.6, color=INK, va="center")
        ax.plot([x + (4.05 if side == "left" else -0.25), target[0]], [y - (0.29 if side == "left" else 0), target[1]], color=RULE, lw=1, zorder=1.5)

    note(1, 0.3, 5.55, "Each pulse adds glutamate", ["10-60 %* of the free receptors bind per pulse.", "Receptors run out: later pulses add less.", "The dose is the same in every Mg concentration."], (cx - 0.3, 5.36), "left")
    note(2, 0.3, 4.0, "AMPA current depolarizes the head", ["Rest -70 mV. One pulse opens 0.2-2.5 nS for 5 ms,", "then AMPA is desensitized (recovery 150 ms*)."], (cx - 0.85, 4.75), "left")
    note(3, 0.3, 2.65, "The voltage leaks through the neck", ["Neck 23-1000 MOhm, dendrite 100-500 MOhm*.", "The dendrite is passive: it only drains current."], (cx - 0.3, 1.9), "left")
    note(4, 9.75, 5.55, "Mg plugs the NMDA receptor", ["Depolarization pushes the plug out (curve below).", "5-30 NMDA receptors, active for 50-150 ms."], (cx + 2.4, 5.12), "right")
    note(5, 9.75, 4.2, "Ca enters and is removed", ["Outside 4 or 2 mM (as used), inside 50-100 nM.", "Head 0.03-0.24 um\u00b3, buffer 16-80, gone in 20-40 ms."], (cx + 1.95, 3.55), "right")
    note(6, 9.75, 2.85, "GCaMP6s reports Ca late and not linearly", ["Half bright at 144 nM (Hill 2.9), full = 63 x empty.", "Switches on at 5-50 /s* at most, off at 1-2 /s.", "GCaMP (5-130 uM) also soaks up Ca."], (cx + 1.15, 3.12), "right")
    ax.add_patch(FancyBboxPatch((0.2, 0.22), 3.75, 1.02, boxstyle="round,pad=0.03,rounding_size=0.1", fc="#fff6e0", ec="#e0a000", lw=1))
    ax.text(0.33, 1.06, "Not in the model", fontsize=10.5, weight="bold", color=INK, va="center")
    for i, t in enumerate(("action potentials, voltage-gated Ca channels,", "Ca stores, neighbouring spines, repeated trains,", "membrane damage, bleaching")):
        ax.text(0.33, 0.83 - 0.22 * i, t, fontsize=9.4, color=INK, va="center")
    ax.add_patch(FancyBboxPatch((10.0, 0.22), 3.8, 1.02, boxstyle="round,pad=0.03,rounding_size=0.1", fc="#eef4fd", ec=BLUE, lw=1))
    ax.text(10.13, 1.06, "Fitted to measured F/F0", fontsize=10.5, weight="bold", color=INK, va="center")
    for i, t in enumerate(("ONLY 0 mM Mg (1 value) and 2 mM Mg (7 values).", "60,000 random sets, weighted by the fit.", "0.1 and 0.3 mM Mg: compared, never fitted.")):
        ax.text(10.13, 0.83 - 0.22 * i, t, fontsize=9.4, color=INK, va="center")

    # Chain of events
    tr = np.load(DIR / "simulation_traces.npz")
    lim = pd.read_csv(DIR / "simulation_mg_peaks.csv")
    lim = lim[(lim.mg_mM == 2) & (lim.pulses == 1) & (lim.ca_out_mM == 4)].iloc[0]
    f.text(0.018, 0.388, "What happens after ONE pulse in the model (4 mM Ca, median)", fontsize=13, weight="bold", color=INK)
    f.text(0.018, 0.367, "Only the Mg concentration differs between the two lines.", fontsize=10.5, color=INK2)
    f.text(0.365, 0.367, "\u25cf 0 mM Mg", fontsize=11, color=BLUE, weight="bold")
    f.text(0.445, 0.367, "\u25cf 2 mM Mg", fontsize=11, color=ORANGE, weight="bold")
    w, gap, x0 = 0.142, 0.053, 0.042
    panels = [f.add_axes([x0 + i * (w + gap), 0.062, w, 0.225]) for i in range(5)]
    titles = ("Spine voltage (mV)", "NMDA conductance\nfree of Mg (%)", "Free Ca (nM)", "GCaMP6s brightness\nat steady Ca (F/F0)", "GCaMP F/F0\nseen in the image")
    subs = ("Same small, short jump\nin both.", "At this voltage 2 mM Mg\nstill blocks almost all.", "So little Ca enters.", "Low Ca sits at the flat\nfoot of the curve.", "Bright in 0 Mg, almost\nflat in 2 mM Mg.")
    for i, (a, t, s) in enumerate(zip(panels, titles, subs)):
        clean(a)
        a.set_title(t, loc="left", fontsize=10.5, color=INK, weight="bold", pad=33, linespacing=1.1)
        a.text(0, 1.03, s, transform=a.transAxes, fontsize=9, color=INK2, va="bottom", linespacing=1.15)
        badge_ax = f.add_axes([x0 + i * (w + gap) - 0.028, 0.318, 0.018, 0.0217])
        badge_ax.axis("off")
        badge_ax.set_xlim(-1, 1)
        badge_ax.set_ylim(-1, 1)
        badge_ax.add_patch(Circle((0, 0), 0.95, fc=INK))
        badge_ax.text(0, -0.05, ("2", "4", "5", "6", "6")[i], color="white", ha="center", va="center", fontsize=9.5, weight="bold")
        if i < 4:
            f.text(x0 + i * (w + gap) + w + 0.011, 0.175, "\u279c", fontsize=15, color=INK2, ha="center", va="center", family="DejaVu Sans")
    for key, c, ls in (("mg0_1", BLUE, "-"), ("mg2_1", ORANGE, (0, (4, 2)))):
        t, v, ca, ff0, _ = tr[key].T
        panels[0].plot(np.r_[-10, 0, t * 1e3], np.r_[-70, -70, v], color=c, lw=2, ls=ls)
        panels[2].plot(t * 1e3, ca, color=c, lw=2)
        panels[4].plot(t, ff0, color=c, lw=2)
    panels[0].set(xlim=(-10, 60), ylim=(-72, -46), xlabel="Time (ms)")
    panels[0].axhspan(lim.V_low, lim.V_high, color="#ece8de", lw=0, zorder=0)
    panels[0].text(59, -51.5, "range of\nthe peak", fontsize=8.5, color=INK2, ha="right", va="top")
    panels[2].set(xlim=(-10, 500), ylim=(0, None), xlabel="Time (ms)")
    panels[4].axhline(1, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    panels[4].set(xlim=(0, 2.5), ylim=(0, 12), xlabel="Time (s)", yticks=[1, 5, 10])
    vv = np.linspace(-75, 15, 200)
    panels[1].axvspan(-70, lim.V_high, color="#ece8de", lw=0)
    panels[1].text(lim.V_high + 1.5, 45, "one spine\nreaches\nthis range", fontsize=8.5, color=INK2, va="center", bbox={"fc": "white", "ec": "none", "pad": 0.5}, zorder=4)
    panels[1].plot(vv, 100 * unblock(vv, 0), color=BLUE, lw=2)
    for mg, c in ((0.1, "#9a9a9a"), (2, ORANGE)):
        panels[1].plot(vv, 100 * unblock(vv, mg), color=c, lw=2 if mg == 2 else 1.4)
    panels[1].text(-27, 72, "0.1 mM Mg", fontsize=8.5, color=INK2)
    panels[1].set(xlim=(-75, 15), ylim=(0, 105), xlabel="Spine voltage (mV)")
    c = np.geomspace(20, 3000, 300)
    occ = lambda x: x ** 2.9 / (x ** 2.9 + 144 ** 2.9)  # noqa: E731
    base = 1 + 62 * occ(pd.read_csv(DIR / "simulation_parameter_sets.csv").ca_rest.median())
    panels[3].plot(c, (1 + 62 * occ(c)) / base, color=GREEN, lw=2)
    for key, col in (("mg0_1", BLUE), ("mg2_1", ORANGE)):
        top = tr[key][:, 2].max()
        panels[3].plot(top, (1 + 62 * occ(top)) / base, "o", ms=9, mfc=col, mec="white", mew=1.5)
    panels[3].set(xscale="log", xlim=(30, 3000), ylim=(0, 12), xlabel="Free Ca (nM, log scale)", yticks=[1, 5, 10])
    panels[3].set_xticks([50, 150, 500, 2000], ["50", "150", "500", "2000"])
    panels[3].minorticks_off()
    f.savefig(DIR / "simulation_assumptions.png", dpi=150)
    plt.close(f)
    print("2 mM Mg, 1 pulse: voltage", lim.V_low, lim.peak_V_mV, lim.V_high)


def results() -> None:
    """Check against the measured values, and F/F0 for every Mg concentration."""
    fit = pd.read_csv(DIR / "simulation_fit.csv")
    m2 = pd.read_csv(DIR / "simulation_mg_peaks.csv")
    test = pd.read_csv(DIR / "simulation_heldout_points.csv")
    many = lambda n: f"{n:g} pulse{'s' if n > 1 else ''}"  # noqa: E731
    rows = [(f"{r.mg_mM:g} mM Mg, {many(r.pulses)}" + (f", {r.hz:g} Hz" if r.pulses > 1 else ""), r.ff0, r.model_low, r.model_median, r.model_high, r.free_low, r.free_high)
            for r in fit.itertuples()]
    rows += [(f"{r.mg_mM:g} mM Mg, {many(r.pulses)}" + (", 30 Hz" if r.pulses > 1 else ""), r.ff0, r.ff0_low, r.ff0_median, r.ff0_high, np.nan, np.nan) for r in test.itertuples()]
    f = plt.figure(figsize=(14, 7.2), layout="constrained")
    g = f.add_gridspec(1, 5, width_ratios=[2.3, 1, 1, 1, 1])
    ax = f.add_subplot(g[0])
    n_fit = len(fit)
    ys = [1 + i if i < n_fit else 3 + i for i in range(len(rows))]
    for i, (y, (_, obs, lo, mid, hi, flo, fhi)) in enumerate(zip(ys, rows)):
        ax.plot([flo, fhi], [y, y], color="#a8a8a8", lw=1.6, label="Published ranges alone, before fitting" if not i else None)
        ax.plot([lo, hi], [y, y], color=BLUE, lw=7, alpha=0.3, solid_capstyle="round", label="Model, range (10-90 %)" if not i else None)
        ax.plot(mid, y, "o", color=BLUE, ms=7, label="Model, median" if not i else None)
        ax.plot(obs, y, "D", mfc="white", mec=ORANGE, mew=2.2, ms=8, label="Measured" if not i else None)
    ax.text(0.3, 0.15, "Used to fit the model (0 and 2 mM Mg)", fontsize=9.5, weight="bold", color=INK, va="center")
    ax.text(0.3, ys[n_fit] - 0.85, "NOT used for fitting: prediction only", fontsize=9.5, weight="bold", color=INK, va="center")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(ys[-1] + 3.1, -0.4)
    ax.set_xlim(0, 20)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.vlines([1, 1], [0.6, ys[n_fit] - 0.4], [ys[n_fit - 1] + 0.4, ys[-1] + 0.4], color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("GCaMP F/F0 after the first pulse or train")
    ax.set_title("Model against measurements", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncols=2, columnspacing=1)
    clean(ax)
    ax.grid(axis="x", color="#ececec", lw=0.7)
    ax.set_axisbelow(True)
    first = None
    for j, n in enumerate(PULSES):
        a = f.add_subplot(g[j + 1], sharey=first)
        first = first or a
        s = m2[(m2.ca_out_mM == 4) & (m2.pulses == n)]
        x = range(len(MG_MM))
        a.fill_between(x, s.ff0_low, s.ff0_high, color=BLUE, alpha=0.2, lw=0)
        a.plot(x, s.ff0_median, color=BLUE, lw=2, marker="o", ms=4)
        seen = test[test.pulses == n]
        a.plot([MG_MM.index(v) for v in seen.mg_mM], seen.ff0, "D", mfc="white", mec=ORANGE, mew=2, ms=7)
        a.set_xticks(x, [f"{m:g}" for m in MG_MM], rotation=60)
        a.set_ylim(0, 14)
        a.set_yticks([1, 5, 10])
        a.axhline(1, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
        if not j:
            a.text(0, 0.85, "1 = no change", fontsize=8.5, color=INK2, va="top")
            a.plot(0.4, 13.2, "D", mfc="white", mec=ORANGE, mew=2, ms=7)
            a.text(1.4, 13.2, "measured, one spine\n(not fitted)", fontsize=8.5, color=INK, va="center")
            a.plot([0, 0.8], [12.1, 12.1], color=BLUE, lw=2, marker="o", ms=4)
            a.text(1.4, 12.1, "model", fontsize=8.5, color=INK, va="center")
        a.set_xlabel("Mg (mM)")
        a.set_title(f"{n} pulse{'s' if n > 1 else ''}", loc="left", fontsize=11, weight="bold")
        clean(a)
        a.grid(axis="y", color="#ececec", lw=0.7)
        a.set_axisbelow(True)
        if j:
            a.tick_params(labelleft=False)
        else:
            a.set_ylabel("Predicted F/F0 (4 mM Ca)")
    f.savefig(DIR / "simulation_results.png", dpi=160)
    plt.close(f)
    for r in rows:
        print(r[0], *(round(float(x), 1) for x in r[1:5]))


if __name__ == "__main__":
    assumptions()
    results()
