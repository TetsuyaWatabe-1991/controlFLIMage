"""Build the 20261118 experiment note (uncaging protocol vs spine GCaMP in 2 mM Mg).

One self-contained HTML (figures embedded) for pasting into OneNote. The main table has one row per
condition: text, protocol diagram, GCaMP F/F0 images, GCaMP F/F0 traces, quantification. Numbers are computed from the
outputs of ``20261215_1118_GCaMP_protocol_quant.py``; slice information comes from the notebook page
"Daily report 20261118".

Run:
    python 20261215_1118_GCaMP_protocol_note.py
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

DIR = Path(r"G:/ImagingData/Tetsuya/20261118/gcamp_protocol_summary")
OUT = DIR / "20261118_uncaging_protocol_GCaMP_note.html"
BLUE, ORANGE, INK, INK2, RULE = "#257de0", "#f47230", "#191919", "#666666", "#c2c2c2"
T_MAX = 96             # s, common time axis of all diagrams and traces
Y_TOP, Y_TICKS = 18, [1, 5, 10, 15]          # common F/F0 axis of all traces
FF0_CMAP, FF0_MIN, FF0_MAX = "inferno", 1, 10   # usual display of F/F0 images in the lab scripts
Q_MAX = 23             # common F/F0 axis of all quantification panels
MG_COLOR = {"2": "#8a4fd0", "0.1": "#0f8a6a"}
PX_PER_IN = 92         # display size of the panels in the note
KEY = ["n_pulses", "hz", "interval_s", "trains", "power"]


def fig(name: str, caption: str, width: str) -> str:
    """Embedded figure with caption."""
    b = base64.b64encode((DIR / name).read_bytes()).decode()
    return f"<figure><img src='data:image/png;base64,{b}' style='width:{width}'><figcaption>{caption}</figcaption></figure>"


def num(v: float, d: int = 1) -> str:
    """Number, or '-' when not measured."""
    return "-" if pd.isna(v) else f"{v:.{d}f}"


def panel(f) -> str:
    """Embed a matplotlib figure as a table-cell image with a fixed display width."""
    buf = io.BytesIO()
    f.savefig(buf, dpi=2 * PX_PER_IN)
    w = round(f.get_figwidth() * PX_PER_IN)
    plt.close(f)
    return f"<img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}' width='{w}'>"


def style(ax) -> None:
    """Recessive axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8)


def draw_protocol(c: pd.DataFrame) -> str:
    """Diagram to scale: one train on a 1 s axis, and all trains on the common time axis. Height = power."""
    r = c.iloc[0]
    f, (a, b) = plt.subplots(2, 1, figsize=(3.3, 2.0))
    isi = 1 / r.hz
    a.bar([k * isi for k in range(r.n_pulses)], r.power_mW, width=0.006, align="edge", color=INK, lw=0, snap=False)
    a.set_xlim(-0.03, 1.06)
    a.set_xticks([0, 0.5, 1], ["0", "0.5", "1 s"])
    a.set_title("Single pulse (6 ms)" if r.n_pulses == 1 else f"One train: {r.n_pulses} pulses at {r.hz} Hz", fontsize=8.5, color=INK, loc="left", pad=3)
    dur = (r.n_pulses - 1) * isi + 0.006
    got = int(c.delivered.max())
    for k in range(r.trains):
        b.bar(k * r.interval_s, r.power_mW, width=max(dur, 0.25), align="edge", lw=0, snap=False,
              color=INK if k < got else "#d5d5d5")
    b.set_xlim(-5, T_MAX)
    b.set_xticks([0, 20, 40, 60, 80], ["0", "20", "40", "60", "80 s"])
    b.set_title(f"{r.trains} {'pulses' if r.n_pulses == 1 else 'trains'}, one every {r.interval_s:.2f} s", fontsize=8.5, color=INK, loc="left", pad=3)
    for ax in (a, b):
        ax.set_ylim(0, 6.3)
        ax.set_yticks([])
        style(ax)
        ax.spines["left"].set_visible(False)
    f.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.11, hspace=0.75)
    return panel(f)


def smooth(t: pd.DataFrame, col: str) -> pd.Series:
    """3-frame mean of the light-free frames; long light-free runs are not joined across the trains."""
    ok = t[t.valid]
    seg = (t.valid != t.valid.shift()).cumsum()
    runs = t[t.valid & (t.time_s > 0)].groupby(seg).size()
    if len(runs) and runs.min() >= 10:
        y = t[col].where(t.valid).groupby(seg).transform(lambda q: q.rolling(3, center=True, min_periods=1).mean())
        return pd.Series(y.where(t.valid).to_numpy(), index=t.time_s.to_numpy())
    return pd.Series(ok[col].rolling(3, center=True, min_periods=1).mean().to_numpy(), index=ok.time_s.to_numpy())


def grab_maps(z: dict, grab: str) -> dict:
    """Images and ROI positions of one grab from ff0_maps.npz."""
    return {k.split("|")[1]: v for k, v in z.items() if k.split("|")[0] == grab}


def show_maps(axes, m: dict):
    """tdTomato with ROIs, then F/F0 before, at the peak and 5 s after; returns the F/F0 image handle."""
    h, w = m["tdt"].shape
    ext = (m["x0"] - 0.5, m["x0"] + w - 0.5, m["y0"] + h - 0.5, m["y0"] - 0.5)
    cmap = plt.get_cmap(FF0_CMAP).with_extremes(bad="black")
    im = None
    for ax, key in zip(axes, ("tdt", "before", "peak", "after")):
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if key not in m:
            ax.set_facecolor("#eeeeee")
            ax.set_box_aspect(1)
            ax.text(0.5, 0.5, "not\nrecorded", transform=ax.transAxes, ha="center", va="center", fontsize=8, color=INK2)
            continue
        if key == "tdt":
            ax.imshow(m["tdt"], cmap="gray", extent=ext, vmin=0, vmax=np.percentile(m["tdt"], 99.5))
            ax.add_patch(plt.Circle((m["sx"], m["sy"]), m["r"], fill=False, ec=ORANGE, lw=1.2))
            ax.plot(m["ux"], m["uy"], "+", color="yellow", ms=6, mew=1.2)
        else:
            im = ax.imshow(m[key], cmap=cmap, extent=ext, vmin=FF0_MIN, vmax=FF0_MAX, interpolation="nearest")
        ax.add_patch(plt.Circle((m["x"], m["y"]), m["r"], fill=False, ec=BLUE if key == "tdt" else "white", lw=1.2 if key == "tdt" else 0.8))
        ax.set_xlim(m["x"] - m["half"], m["x"] + m["half"])
        ax.set_ylim(m["y"] + m["half"], m["y"] - m["half"])
    x1, y1 = m["x"] - 0.9 * m["half"], m["y"] + 0.88 * m["half"]
    axes[0].plot([x1, x1 + 1 / m["px"]], [y1, y1], color="white", lw=2)
    axes[0].text(x1 + 1.25 / m["px"], y1, "1 um", color="white", fontsize=6.5, va="center")
    return im


def shown_grab(c: pd.DataFrame) -> str:
    """The grab shown in the main table: peak closest to the median of the condition; ties go to a spine not stimulated before."""
    c = c.sort_values(["restimulated", "time"])
    return c.grab.iloc[int((c.spine_peak - c.spine_peak.median()).abs().round(6).to_numpy().argmin())]


COLUMNS = ("tdTomato", "F/F0 before", "F/F0 at peak", "F/F0 5 s after")


def roi_key(fig, items: str = "spine shaft uncaging", **where) -> None:
    """Meaning of the circles and the cross, drawn inside the figure."""
    from matplotlib.lines import Line2D
    look = {"spine": ("o", BLUE, "spine (white on F/F0)"), "shaft": ("o", ORANGE, "shaft"), "uncaging": ("+", "#c9a800", "uncaging")}
    marks = [Line2D([], [], ls="", marker=look[k][0], mfc="none", mec=look[k][1], mew=1.3, ms=5.5, label=look[k][2]) for k in items.split()]
    fig.legend(handles=marks, ncols=len(marks), frameon=False, handletextpad=0.1, columnspacing=1.0, borderpad=0, **where)


def add_bar(f, im, rect: list[float]) -> None:
    """Colour bar of the F/F0 images; the arrow marks that higher values are clipped."""
    bar = f.colorbar(im, cax=f.add_axes(rect), ticks=[1, 4, 7, 10], extend="max")
    bar.ax.tick_params(labelsize=8, colors=INK2, length=2)
    bar.ax.set_title("F/F0", fontsize=8, color=INK, pad=4, loc="left")
    bar.outline.set_visible(False)


def draw_images(c: pd.DataFrame, z: dict) -> str:
    """2 x 2 images of one grab."""
    f, ax = plt.subplots(2, 2, figsize=(2.75, 2.73))
    im = show_maps(ax.flat, grab_maps(z, shown_grab(c)))
    for a, name in zip(ax.flat, COLUMNS):
        a.set_title(name, fontsize=8, color=INK, pad=2.5)
    f.subplots_adjust(left=0.01, right=0.85, top=0.935, bottom=0.075, wspace=0.04, hspace=0.2)
    add_bar(f, im, [0.875, 0.12, 0.03, 0.72])
    roi_key(f, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=7)
    return panel(f)


def draw_gallery(c: pd.DataFrame, z: dict, per_row: int = 3) -> str:
    """Images of every grab of one condition, sorted by peak."""
    c = c.sort_values("spine_peak", ascending=False)
    nrow = -(-len(c) // per_row)
    height = 1.42 * nrow + 0.27
    f = plt.figure(figsize=(4.15 * per_row, height))
    grid = f.add_gridspec(nrow, per_row, left=0.005, right=0.955, top=1 - 0.65 / height, bottom=0.02 / height, wspace=0.04, hspace=0.44)
    roi_key(f, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.02 / height), fontsize=8.5)
    for k, r in enumerate(c.itertuples()):
        sub = grid[k // per_row, k % per_row].subgridspec(1, 4, wspace=0.03)
        ax = [f.add_subplot(sub[0, j]) for j in range(4)]
        im = show_maps(ax, grab_maps(z, r.grab))
        for a, name in zip(ax, COLUMNS):
            a.set_title(name, fontsize=8, color=INK, pad=2.5)
        ax[0].annotate(f"{r.grab.replace('__highmag', ' highmag')}: peak {r.spine_peak:.1f}, aim to spine {r.unc_dist_um:.2f} um", (0, 1), (0, 14),
                       xycoords="axes fraction", textcoords="offset points", fontsize=8.5, color=INK, weight="bold", va="bottom")
    add_bar(f, im, [0.965, 0.08 / height, 0.007, 0.8 / height])
    return panel(f)


def draw_traces(c: pd.DataFrame, tr: dict, y_top: float = Y_TOP, y_ticks: list[int] = Y_TICKS) -> str:
    """Spine and shaft F/F0 on a linear axis; thin = single spines, thick = mean when there are more than 3."""
    f, ax = plt.subplots(figsize=(3.7, 2.0))
    many = len(c) > 3
    ax.axvspan(0, max(tr[g].time_s[tr[g].light & (tr[g].frame < tr[g].frame.max() + 1)].max() for g in c.grab), color="#f1f1f1", lw=0)
    ax.axhline(1, color=RULE, lw=0.8)
    for lab, col in (("shaft", ORANGE), ("spine", BLUE)):
        ys = []
        for r in c.itertuples():
            y = smooth(tr[r.grab], f"{lab}_gcamp")
            ys.append(y)
            ax.plot(y.index, y, color=col, lw=0.7 if many else 1.5, alpha=0.35 if many else 1,
                    ls="--" if r.restimulated and len(c) > 1 else "-")
        if many:
            m = pd.concat(ys, axis=1)
            m = m[m.notna().sum(axis=1) == len(c)].mean(axis=1)
            ax.plot(m.index, m, color=col, lw=2.2)
    ax.set_xlim(-5, T_MAX)
    ax.set_ylim(0, y_top)
    ax.set_yticks(y_ticks)
    ax.set_xticks([0, 20, 40, 60, 80], ["0", "20", "40", "60", "80 s"])
    ax.set_ylabel("GCaMP F/F0", fontsize=8.5, color=INK2)
    for lab, col, y in (("spine", BLUE, 0.97), ("shaft", ORANGE, 0.86)):
        ax.plot([0.84, 0.88], [y - 0.045] * 2, color=col, lw=2.2, transform=ax.transAxes)
        ax.text(0.895, y, lab, transform=ax.transAxes, fontsize=8, color=INK, va="top")
    style(ax)
    f.subplots_adjust(left=0.13, right=0.98, top=0.96, bottom=0.12)
    return panel(f)


def draw_quant(c: pd.DataFrame, q_max: float = Q_MAX, ticks: tuple = (1, 5, 10, 15, 20)) -> str:
    """F/F0 at four times on one linear axis shared by all conditions; tick = median, numbers = medians."""
    f, ax = plt.subplots(figsize=(4.5, 2.0))
    rows = ["After 1st pulse" if c.n_pulses.iloc[0] == 1 else "After 1st train", "Peak", "5 s after last", "Stack, later"]
    m = c.later_min.dropna()
    if len(m):
        rows[3] = f"Stack, {m.min():.1f} min" if m.min() == m.max() else f"Stack, {m.min():.1f}-{m.max():.1f} min"
    for lab, col, off in (("spine", BLUE, 0.17), ("shaft", ORANGE, -0.17)):
        cols = [f"{lab}_first", f"{lab}_peak", f"{lab}_after5s"] + (["later"] if lab == "spine" else [])
        for k, name in enumerate(cols):
            y, v = 3 - k + off, c[name]
            for q, re in zip(v, c.restimulated):
                ax.plot(q, y, "o", ms=6.5, mfc="white" if re else col, mec=col if re else "white", mew=1.3 if re else 0.6,
                        alpha=0.75 if len(c) > 3 else 1, zorder=3)
            if v.notna().sum() > 1:
                ax.plot([v.median()] * 2, [y - 0.17, y + 0.17], color=INK, lw=2, zorder=4)
        for k in range(4):
            v = c[cols[k]].dropna().median() if k < len(cols) and c[cols[k]].notna().any() else float("nan")
            ax.text(q_max * (1.07 if lab == "spine" else 1.2), 3 - k, num(v), fontsize=8.5, ha="center", va="center", color=INK,
                    fontweight="bold" if lab == "spine" and k == 1 else "normal")
        ax.text(q_max * (1.07 if lab == "spine" else 1.2), 3.62, lab, fontsize=8, ha="center", va="center", color=INK)
        ax.plot(q_max * (1.07 if lab == "spine" else 1.2), 3.98, "o", color=col, ms=5, clip_on=False)
    ax.axvline(1, color=RULE, lw=0.8)
    ax.set_yticks([3, 2, 1, 0], rows)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlim(0, q_max)
    ax.set_xticks(ticks)
    ax.grid(axis="x", color="#ececec", lw=0.7)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", length=0, labelsize=8.5, colors=INK)
    f.subplots_adjust(left=0.262, right=0.81, top=0.89, bottom=0.12)
    return panel(f)


def table_row(name: str, c: pd.DataFrame, note: list[str], tr: dict, z: dict, trace_axis: tuple = (), quant_axis: tuple = ()) -> str:
    """One HTML row: text, protocol, images, traces, quantification."""
    r = c.iloc[0]
    what = (f"<b>Single pulses</b><br>{r.trains} pulses, one every {r.interval_s:.2f} s<br>" if r.n_pulses == 1 else
            f"<b>{r.n_pulses} pulses at {r.hz} Hz</b><br>{r.trains} trains, one every {r.interval_s:.2f} s<br>")
    names = f"<br><span class='meta'>{', '.join(c.grab)}</span>" if len(c) <= 3 else ""
    return (f"<tr><td class='cond'><div class='no'>{name}</div>{what}"
            f"<b>{r.power_mW:.1f} mW</b>{'*' if r.power_extrapolated else ''} ({r.power} %)<br><br>{'<br>'.join(note)}{names}</td>"
            f"<td>{draw_protocol(c)}</td><td>{draw_images(c, z)}</td><td>{draw_traces(c, tr, *trace_axis)}</td><td>{draw_quant(c, *quant_axis)}</td></tr>")


def reference_rows(ref: pd.DataFrame) -> str:
    """Rows of the reference recordings (standard protocol), one spine each, shown above the conditions."""
    tr = dict(tuple(pd.read_csv(DIR / "reference_per_frame_traces.csv").groupby("grab")))
    z = dict(np.load(DIR / "reference_ff0_maps.npz"))
    out = ["<tr><td colspan='5' class='fam ref'>For reference: standard protocol, 0 mM Mg, 4 mM Ca (session 20261117, the day before; water and DMSO wells)</td></tr>"]
    for letter, (_, c) in zip("ABC", ref.groupby("grab", sort=False)):
        out.append(table_row(f"Reference {letter}", c, ["<b>0 mM Mg, 4 mM Ca</b>", f"{'water' if c.grab.iloc[0].startswith('water') else 'DMSO'} well", "1 spine", f"aim to spine {c.unc_dist_um.iloc[0]:.2f} um"], tr, z))
    return "".join(out)


def draw_mg_summary(groups: list[tuple[str, str, pd.DataFrame]], stacks: dict[str, pd.DataFrame]) -> str:
    """Left: F/F0 after the first train per row of the comparison. Right: peak against the z-stack 1-5 min later."""
    f, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.0), width_ratios=[1.25, 1])
    for k, (label, mg, c) in enumerate(groups):
        y = len(groups) - 1 - k
        v = np.sort(c.spine_first.to_numpy())
        jit = (np.arange(len(v)) % 4 - 1.5) * 0.11 if len(v) > 3 else np.zeros(len(v))
        a.plot(v, y + jit, "o", color=MG_COLOR[mg], ms=7, mec="white", mew=0.7, alpha=0.85)
        if len(v) > 1:
            a.plot([np.median(v)] * 2, [y - 0.32, y + 0.32], color=INK, lw=2.2, zorder=4)
        a.text(24.3, y, f"{np.median(v):.1f}", fontsize=10.5, weight="bold", va="center", color=INK)
    a.text(24.3, len(groups) - 0.42, "median" , fontsize=8.5, color=INK2, va="bottom")
    a.set_yticks(range(len(groups))[::-1], [g[0] for g in groups])
    a.axhline(len([g for g in groups if g[2].n_pulses.iloc[0] >= 20]) - 0.5, color=RULE, lw=0.8)
    a.set_ylim(-0.55, len(groups) - 0.45)
    a.set_xlim(0, 24)
    a.set_xticks([1, 5, 10, 15, 20])
    a.axvline(1, color=RULE, lw=0.8)
    a.set_xlabel("Spine GCaMP F/F0 after the first train", fontsize=9.5, color=INK)
    a.set_title("One train: how much calcium?", fontsize=11, loc="left", color=INK, pad=20, weight="bold")
    for mg, c in stacks.items():
        b.plot(c.spine_peak, c.later, "o", color=MG_COLOR[mg], ms=7.5, mec="white", mew=0.7, alpha=0.85, label=f"{mg} mM Mg (n={len(c)} recordings)")
    b.axhline(1, color=RULE, lw=0.8)
    b.axhline(3, color=INK2, lw=0.9, ls="--")
    b.axvline(8, color=INK2, lw=0.9, ls="--")
    b.text(40, 3.3, "3x", fontsize=8.5, color=INK2, ha="right")
    b.text(8.3, 25.4, "peak 8", fontsize=8.5, color=INK2, va="top")
    b.set_xlim(0, 41)
    b.set_ylim(0, 26)
    b.set_xticks([1, 10, 20, 30, 40])
    b.set_yticks([1, 5, 10, 15, 20, 25])
    b.set_xlabel("Peak spine GCaMP F/F0 during the trains", fontsize=9.5, color=INK)
    b.set_ylabel("Spine GCaMP in the z-stack\n1-5 min later (x before)", fontsize=9.5, color=INK)
    b.set_title("Does it come back down?", fontsize=11, loc="left", color=INK, pad=20, weight="bold")
    b.legend(loc="upper right", frameon=False, fontsize=9, handletextpad=0.2)
    for ax in (a, b):
        style(ax)
        ax.grid(axis="x" if ax is a else "both", color="#ececec", lw=0.7)
        ax.set_axisbelow(True)
    a.tick_params(axis="y", length=0, labelsize=9.5, colors=INK)
    f.subplots_adjust(left=0.2, right=0.985, top=0.86, bottom=0.14, wspace=0.28)
    return panel(f)


def mg_comparison(use: pd.DataFrame, tr: dict, z: dict, last: pd.DataFrame) -> dict:
    """2 mM and 0.1 mM Mg recordings with similar uncaging: HTML table, summary figure and the numbers for the text."""
    low = pd.read_csv(DIR / "mg01_per_grab.csv")
    low["complete"] = low.complete.astype(str) == "True"
    tr = tr | dict(tuple(pd.read_csv(DIR / "mg01_per_frame_traces.csv").groupby("grab")))
    z = z | dict(np.load(DIR / "mg01_ff0_maps.npz"))
    ten = use[(use.n_pulses == 10) & (use.interval_s.round(2) == 1.02) & (use.trains == 30) & (use.power == 66)]
    thirty = use[use.grab == "teston_11_002"]
    fsk, plain, twenty = low[low.session == "20261120"], low[low.session == "20261119 manual"], low[low.session == "20261119"]
    hi, lo, pk = "<b>2 mM Mg</b>, 2 mM Ca", "<b>0.1 mM Mg</b>, 4 mM Ca", lambda c: f"aim to spine {c.unc_dist_um.min():.2f}" + (f"-{c.unc_dist_um.max():.2f} um" if len(c) > 1 else " um")
    blocks = [("10 pulses per train, about 4 mW", [
                  ("2 mM Mg", "2", ten, [hi, f"{len(ten)} spines (20261118)", f"{(ten.hz == 50).sum()} at 50 Hz (drawn), {(ten.hz == 100).sum()} at 100 Hz"]),
                  ("0.1 mM Mg + forskolin", "0.1", fsk, [lo, "<b>+ forskolin 50 uM</b>", f"{len(fsk)} spines (20261120)"]),
                  ("0.1 mM Mg", "0.1", plain, [lo, "no forskolin", "1 spine (20261119), given 1-pulse and 5-pulse trains 5 min before"])]),
              ("20-30 pulses per train, one train every 4-5 s, 4.0 mW", [
                  ("2 mM Mg", "2", thirty, [hi, "1 spine (20261118)"]),
                  ("0.1 mM Mg", "0.1", twenty, [lo, "no forskolin", f"{len(twenty)} spines (20261119)"])])]
    rows, groups = [], []
    for title, items in blocks:
        rows.append(f"<tr><td colspan='5' class='fam'>{title}</td></tr>")
        for name, mg, c, note in items:
            note = note + [pk(c)] + ([f"images: {shown_grab(c).replace('__highmag', ' highmag')}"] if len(c) > 1 else [])
            rows.append(table_row(f"<b style='color:{MG_COLOR[mg]};font-size:15px'>{name}</b>", c, note, tr, z, (25, [1, 5, 10, 15, 20, 25]), (45, (1, 10, 20, 30, 40))))
            groups.append((f"{name}\n{c.n_pulses.iloc[0]} pulses (n={len(c)})", mg, c))
    rows[1] = rows[1].replace("<b>10 pulses at 50 Hz</b>", "<b>10 pulses at 50 or 100 Hz</b>")
    old = use[use.grab.isin(last.index)].assign(later=lambda q: q.grab.map(last.gcamp_ratio), later_min=lambda q: q.grab.map(last.minutes))
    stacks = {"2": old[["grab", "spine_peak", "later", "later_min"]], "0.1": low.dropna(subset=["later"])[["grab", "spine_peak", "later", "later_min"]]}
    return dict(rows="".join(rows), figure=draw_mg_summary(groups, stacks), ten=ten, fsk=fsk, plain=plain, thirty=thirty, twenty=twenty,
                stacks=stacks, high={mg: c[c.spine_peak >= 8] for mg, c in stacks.items()})


def condition_table(df: pd.DataFrame, use: pd.DataFrame, tr: dict, z: dict) -> tuple[str, dict, str]:
    """HTML rows 'condition | diagram | images | F/F0 | quantification', condition number of every grab, and the galleries."""
    out, number, family, gallery = [], {}, None, []
    for i, (key, c) in enumerate(use.groupby(KEY), 1):
        number.update({g: i for g in c.grab})
        r = c.iloc[0]
        fam = next(name for lim, name in ((5, "3-5 pulses per train"), (12, "10-12 pulses per train"),
                                          (50, "20-50 pulses per train"), (100, "100 pulses per train")) if r.n_pulses <= lim)
        if fam != family:
            out.append(f"<tr><td colspan='5' class='fam'>2 mM Mg, 2 mM Ca: {fam}</td></tr>")
            family = fam
        d = c.unc_dist_um
        note = [f"{len(c)} spine{'s' if c.spine.nunique() > 1 else ''}" if c.spine.nunique() == len(c)
                else f"{len(c)} grabs on {c.spine.nunique()} spine{'s' if c.spine.nunique() > 1 else ''}",
                f"aim to spine {d.min():.2f} um" if len(c) == 1 else f"aim to spine {d.min():.2f}-{d.max():.2f} um"]
        if c.restimulated.any():
            note.append("spine stimulated before" if len(c) == 1 else f"{int(c.restimulated.sum())} on a spine stimulated before (open, dashed)")
        bad = c[~c.complete]
        if len(bad):
            lo, hi = int(bad.delivered.min()), int(bad.delivered.max())
            note.append(f"stopped after {lo if lo == hi else f'{lo}-{hi}'} of {r.trains} trains")
        miss = df[(df.excluded != "") & (df[KEY] == list(key)).all(axis=1)]
        if len(miss):
            note.append(f"{len(miss)} more grab{'s' if len(miss) > 1 else ''} not quantifiable")
        if r.power == 100:
            note.append("GCaMP signal lost during the trains (Result 4)")
        if "teston_6_005" in set(c.grab):
            note.append("no light-free frame during the trains: first and peak are from after the last train")
        if len(c) > 1:
            note.append(f"images: {shown_grab(c).replace('__highmag', ' highmag')}")
            gallery.append(f"<p><b>Condition {i}:</b> {r.n_pulses} pulses at {r.hz} Hz, {r.trains} trains, one every {r.interval_s:.2f} s, {r.power_mW:.1f} mW</p>{draw_gallery(c, z)}")
        out.append(table_row(f"Condition {i}", c, note, tr, z))
    return "".join(out), number, "".join(gallery)


def main() -> None:
    """Compose and write the note."""
    df = pd.read_csv(DIR / "per_grab.csv")
    df["excluded"] = df.excluded.fillna("")
    use = df[df.excluded == ""].copy()
    post = pd.read_csv(DIR / "post_stacks.csv")
    last = post[post.usable].groupby("grab").last()
    use["later"], use["later_min"] = use.grab.map(last.gcamp_ratio), use.grab.map(last.minutes)
    use["spine"] = use.grab.where(~use.restimulated).ffill()   # a re-stimulated spine follows its first grab in time
    use["complete"] = use.complete.astype(str) == "True"
    tr = dict(tuple(pd.read_csv(DIR / "per_frame_traces.csv").groupby("grab")))
    z = dict(np.load(DIR / "ff0_maps.npz"))
    rows_html, no, gallery = condition_table(df, use, tr, z)
    g = use.set_index("grab")
    ref = pd.read_csv(DIR / "reference_per_grab.csv").assign(later=float("nan"), later_min=float("nan"))
    pool = pd.read_csv(DIR / "reference_session_spines.csv")
    pool = pool[pool.first_in_field]

    com = use[(use.n_pulses == 10) & (use.interval_s.round(2) == 1.02) & (use.trains == 30) & (use.power == 66)]
    c50, c100 = com[com.hz == 50], com[com.hz == 100]
    rho = stats.spearmanr(com.unc_dist_um, com.spine_peak)
    near, far = com[com.unc_dist_um < 0.8], com[com.unc_dist_um >= 0.8]
    long = use[(use.n_pulses >= 20) & use.interval_s.between(1, 4.2)].set_index("grab")
    n_long_high = int((last.gcamp_ratio.reindex(long.index) >= 5).sum())
    bleach = stats.spearmanr(com.unc_dist_um, com.tdt_last3)
    mg = mg_comparison(use, tr, z, last)
    high2, high01 = mg["high"]["2"], mg["high"]["0.1"]
    many = use[(use.n_pulses >= 20)]
    stay = last[last.gcamp_ratio > 4].sort_values("gcamp_ratio", ascending=False)

    sim = pd.read_csv(DIR / "simulation_mg_peaks.csv")
    sim = sim[sim.ca_out_mM == 4].set_index(["mg_mM", "pulses"])
    fit, par = pd.read_csv(DIR / "simulation_fit.csv"), pd.read_csv(DIR / "simulation_parameter_sets.csv")
    zero, ten = fit[fit.mg_mM == 0].iloc[0], fit[(fit.mg_mM == 2) & (fit.pulses == 10)]
    test = pd.read_csv(DIR / "simulation_heldout_points.csv")

    def versus(mg: float) -> str:
        """Measured values of one Mg concentration against the predicted range."""
        return "; ".join(f"{r.pulses} pulse{'s' if r.pulses > 1 else ''}: measured {r.ff0:.1f}, predicted {r.ff0_low:.1f}-{r.ff0_high:.1f}" for r in test[test.mg_mM == mg].itertuples()) + "."

    pmc = "<a href='https://pmc.ncbi.nlm.nih.gov/articles/PMC{}'>{}</a>".format
    acker, bartol, nim = pmc(4874537, "Acker 2016"), pmc(4595661, "Bartol 2015"), pmc(6730404, "Nimchinsky 2004")
    gara, helassa, rose, chen = pmc(1158816, "Garaschuk 1996"), pmc(5138832, "Helassa 2016"), pmc(4235368, "Rose 2014 (review)"), pmc(3777791, "Chen 2013")
    harnett = "<a href='https://mcgovern.mit.edu/wp-content/uploads/2019/01/PIIS0896627317310693.pdf'>Beaulieu-Laroche and Harnett 2018</a>"
    sim_rows = "".join(f"<tr><td>{mg:g}</td>" + "".join(
        f"<td><b>{r.ff0_median:.1f}</b> ({r.ff0_low:.1f}-{r.ff0_high:.1f})</td>" for r in (sim.loc[(mg, n)] for n in (1, 5, 10, 20))) + "</tr>"
        for mg in sorted(sim.index.unique("mg_mM")))

    body = []
    for r in use.sort_values("time").sort_values("grab", key=lambda q: q.map(no), kind="stable").itertuples():
        pst = f"{r.later:.1f} ({last.minutes[r.grab]:.1f} min)" if r.grab in last.index else "-"
        body.append(
            f"<tr><td>Condition {no[r.grab]}</td><td>{r.grab.replace('__highmag', ' highmag')}</td><td>{r.time[5:10]} {r.time[11:16]}</td>"
            f"<td>{r.unc_dist_um:.2f}</td><td>{num(r.spine_first)}</td><td><b>{num(r.spine_peak)}</b></td><td>{num(r.spine_after5s)}</td>"
            f"<td>{num(r.shaft_peak)}</td><td>{pst}</td></tr>")

    def one(name: str) -> str:
        return f"{g.spine_peak[name]:.1f}"

    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>20261118: uncaging protocols and spine calcium in 2 mM Mg</title><style>
body{{font-family:Arial,sans-serif;max-width:1590px;margin:auto}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #888;padding:3px 7px;font-size:13px}}
.wide td,.wide th{{font-size:11px;padding:2px 5px}}
th{{background:#eee}}.cond{{width:210px;vertical-align:top}}.no{{color:#555;font-size:12px;border-bottom:1px solid #bbb;margin-bottom:6px;padding-bottom:3px}}.main .fam{{background:#dfe8f3;font-weight:bold;font-size:15px}}.main .ref{{background:#fdebd9}}
figure{{margin:12px 0}}img{{max-width:100%}}figcaption{{font-size:12px;color:#444}}
.meta{{color:#555;font-size:12px}}
.ai{{background:#f3f0ff;border-left:4px solid #7a5cff;padding:5px 10px;margin:6px 0}}
.warn{{background:#fff6e0;border-left:4px solid #e0a000;padding:5px 10px;margin:6px 0}}
</style></head><body>
<h1>20261118: which uncaging protocol raises spine calcium in 2 mM Mg?</h1>
<p class='meta'>Analysis, figures and text prepared by Claude (AI, Anthropic) on 2026-12-15 to 2026-12-17 from the experimenter's data.
Blocks marked "AI interpretation (Claude)" have not been confirmed by the experimenter. Slice and buffer information is
from the notebook pages "Daily report 20261117" to "20261120"; protocols are from the .flim headers.</p>

<p><b>Summary.</b></p>
<ul>
<li><b>With similar uncaging, 0.1 mM Mg gives far more calcium than 2 mM Mg.</b> Spine GCaMP F/F0 after the first train of 10 pulses (about 4 mW): median {mg["ten"].spine_first.median():.1f} in 2 mM Mg (n={len(mg["ten"])})
and {mg["fsk"].spine_first.median():.1f} in 0.1 mM Mg with forskolin (n={len(mg["fsk"])}). In 0.1 mM Mg without forskolin, 20 pulses gave {mg["twenty"].spine_first.median():.1f} (n={len(mg["twenty"])}). Ca also differed (2 and 4 mM).</li>
<li><b>When calcium did rise strongly in 2 mM Mg, it stayed high.</b> All {len(high2)} recordings with a peak F/F0 of 8 or more were still at least 3 times the baseline {high2.later_min.min():.0f}-{high2.later_min.max():.0f} min later; in 0.1 mM Mg, {int((high01.later >= 3).sum())} of {len(high01)} were.</li>
<li><b>Experimenter's conclusion:</b> such a lasting rise after extreme uncaging may reflect serious damage to the membrane or channels and is far from physiological. Working further on 2 mM Mg is not attractive.</li>
<li>{len(df)} uncaging grabs with {df.protocol.nunique()} train patterns at 2.7-6.0 mW were made; {len(use)} could be quantified, in {max(no.values())} conditions (pattern and power).</li>
<li>A short train gives little calcium in 2 mM Mg. With 10 pulses every 1.02 s (4.0 mW, n={len(com)} spines) the median spine
GCaMP F/F0 was {com.spine_first.median():.1f} after the first train and {com.spine_peak.median():.1f} at the peak.</li>
<li>20 or more pulses per train, repeated every 1-4 s, gave the largest signals (peak F/F0 {long.spine_peak.min():.1f} to {long.spine_peak.max():.1f}).
In {n_long_high} of these {len(long)} grabs GCaMP was still 5-22 times the baseline 2-3 min later, and in two fields the dendrite was visibly swollen.</li>
<li>For reference, the standard protocol in 0 mM Mg, 4 mM Ca (20261117: single pulses every 0.51 s, 30 times, {ref.power_mW.iloc[0]:.1f} mW) gave a
peak F/F0 of {ref.spine_peak.min():.1f}-{ref.spine_peak.max():.1f} in the three example spines, and {ref.spine_first.min():.1f}-{ref.spine_first.max():.1f} after the first single pulse.</li>
<li>In 2 mM Mg, the peak F/F0 varied {com.spine_peak.min():.1f}-{com.spine_peak.max():.1f} with one and the same protocol (10 pulses every 1.02 s). It was higher when the uncaging
point was closer to the spine (Spearman rho={rho.statistic:.2f}, n={len(com)}).</li>
<li>A single-spine model (Result 5), built from published values and fitted only to the 0 and 2 mM Mg data, reproduces the weak calcium in 2 mM Mg and predicts a large rise when Mg is lowered.
Its prediction for 0.1 mM Mg is too high for 1 and 5 pulses.</li>
</ul>

<h2>Aim</h2>
<p>Find an uncaging protocol that raises calcium in a single spine in buffer with 2 mM Mg.</p>

<h2>Method</h2>
<table>
<tr><th>Item</th><th>20261118</th></tr>
<tr><td>Slice</td><td>B6 WT slice culture prepared 2026-10-13, cultured with APV; AAV tdTomato + GCaMP6s on 2026-10-21
(36 days after preparation, 28 days after AAV on 11/18)</td></tr>
<tr><td>Buffer</td><td>E4 buffer with MNI-glutamate and 5 uM 2-CA (the notebook says "5mM", a typo confirmed by the experimenter), <b>MgCl2 2 mM, CaCl2 2 mM</b>.
MNI-glutamate concentration, TTX, well: not stated</td></tr>
<tr><td>Manual tests, evening</td><td>test1-test5, 11/18 19:00-19:46 (9 uncaging grabs)</td></tr>
<tr><td>Automated run</td><td>auto1, 11/18 20:02-22:09 and 11/19 10:59-11:41 ({int((df.session == 'auto1').sum())} uncaging grabs)</td></tr>
<tr><td>Manual tests, next day</td><td>teston_1-teston_18, 11/19 11:47-13:44 ({int(df.grab.str.startswith('teston').sum())} uncaging grabs). The notebook does not
mention them. They are saved in the 20261118 folder and start 6 min after the last auto1 uncaging, so the same slice and buffer are assumed</td></tr>
<tr><td>Imaging</td><td>128 x 128 px, 256 ms per frame, one plane; 16 frames before the first train; 6 ms pulses</td></tr>
<tr><td>Power</td><td>45 / 66 / 80 / 88 / 100 % = 2.7 / 4.0 / 4.8 / 5.3 / 6.0 mW (calibration of 11/18 18:05). That calibration stops at
70 %, so the values above 70 % (marked *) are extrapolated</td></tr>
<tr><td>Data</td><td><code>\\\\RY-LAB-WS04\\ImagingData\\Tetsuya\\20261118</code></td></tr>
</table>
<table>
<tr><th>Item</th><th>Reference: 20261117, standard protocol</th></tr>
<tr><td>Slice</td><td>B6 WT slice culture prepared 2026-10-13 with APV; AAV tdTomato + GCaMP6s on 2026-10-21 (same as 20261118).
Recorded on 11/18 00:58-06:05, about 13-18 h before the first 2 mM Mg test</td></tr>
<tr><td>Buffer</td><td>E4 buffer with MNI-glutamate and 5 uM 2-CA (the notebook says "5mM", a typo confirmed by the experimenter), <b>0 mM Mg, 4 mM Ca</b> (stated by the experimenter on 2026-12-16; not written on the notebook page).
Wells A1 (water) and B1 (DMSO 0.1 %), the controls of the NMDA receptor antagonist experiment</td></tr>
<tr><td>Protocol</td><td>1 pulse of 6 ms every 0.512 s, 30 times; 66 % = {ref.power_mW.iloc[0]:.1f} mW (calibration of 11/17 19:06); 8 frames before the first pulse</td></tr>
<tr><td>Choice of examples</td><td>The 3 spines whose peak is closest to the median of all {len(pool)} spines in the two control wells that were the first one uncaged in their field
(median {pool.spine_peak.median():.1f}, middle half {pool.spine_peak.quantile(0.25):.1f}-{pool.spine_peak.quantile(0.75):.1f}, from the ROI table of that session). The values in the rows below were measured again with the ROI method of this note</td></tr>
<tr><td>Data</td><td><code>\\\\RY-LAB-WS04\\ImagingData\\Tetsuya\\20261117\\auto1</code></td></tr>
</table>
<table>
<tr><th>Item</th><th>20261119 (0.1 mM Mg)</th><th>20261120 (0.1 mM Mg + forskolin)</th></tr>
<tr><td>Slice</td><td colspan='2'>B6 WT slice culture prepared 2026-10-13 with APV; AAV tdTomato + GCaMP6s on 2026-10-21 (same as 20261118)</td></tr>
<tr><td>Buffer</td><td>E4 buffer with MNI-glutamate (concentration not stated), 5 uM 2-CA, <b>MgCl2 0.1 mM, Ca 4 mM</b>, TTX 1 uM, GPT 1 U/ml, Na pyruvate 3 mM. Well A3</td>
<td>Same, <b>Mg 0.1 mM, Ca 4 mM</b>, plus <b>forskolin 50 uM</b>. Well A4</td></tr>
<tr><td>Uncaging</td><td>auto1: 20 pulses at 30 Hz every 5.12 s, 12 trains, 67 % = {mg["twenty"].power_mW.iloc[0]:.1f} mW. Manual test A3_test_pos1_d1_005: 10 pulses at 30 Hz every 5.12 s, 12 trains, 63 % = {mg["plain"].power_mW.iloc[0]:.1f} mW</td>
<td>auto1, evening: 10 pulses at 30 Hz every 2.05 s, 30 trains, 66 % = {mg["fsk"].power_mW.iloc[0]:.1f} mW</td></tr>
<tr><td>ROI</td><td colspan='2'>Position from the spine ROIs drawn by AI (Sonnet) and reviewed by the experimenter (manual test: placed by Claude, not reviewed). The measurement is the same as for 20261118</td></tr>
<tr><td>Data</td><td><code>\\\\RY-LAB-WS04\\ImagingData\\Tetsuya\\20261119</code></td><td><code>\\\\RY-LAB-WS04\\ImagingData\\Tetsuya\\20261120\\auto1</code></td></tr>
</table>
<p><b>Quantification.</b> GCaMP (Ch1) in a circle of 0.5 um radius on the stimulated spine and one on the nearby dendritic shaft,
background subtracted, as F/F0 against the 16 frames (reference: 8) before the first train (1 = no change). The uncaging light raises both channels, so
<b>every frame that overlaps a train was left out</b>. Values come from the first light-free frame after each train:
"first" = after train 1; "peak" = highest mean of 3 consecutive trains; "5 s after" = 4-6 s after the last train.
"Stack" = spine GCaMP in the last usable z-stack divided by the stack before uncaging.
The ROIs of 20261118 and 20261117 were placed by Claude (AI) and have not been reviewed by the experimenter.</p>
<p><b>Not quantified:</b> 3_pos1 highmag_7_009, highmag_6_028 and highmag_4_028 (no GCaMP signal, see Result 4) and
6_pos1 highmag_5_004 (no spine near the uncaging point).</p>

<h2>Main result: 2 mM and 0.1 mM Mg with similar uncaging</h2>
{mg["figure"]}
<p class='meta'>Left: one dot = one spine, black tick = median. Right: one dot = one recording that has a z-stack within 5 min after uncaging (all protocols of 20261118; 0.1 mM Mg includes forskolin). The last such stack is shown.
The dashed lines (peak 8, 3 times the baseline) were chosen after seeing the data.</p>
<p>The rows below show the same recordings in detail. <b>All rows use the same scales</b> (traces 0 to 25, quantification 0 to 45, images 1 to 10). Higher values are cut off in the traces and images; with forskolin the traces go above 25, see the quantification for the full values. Thin lines = single spines, thick = mean. Open dot = spine stimulated before.</p>
<table class='main'><tr><th>Condition</th><th>Protocol</th><th>GCaMP F/F0 images</th><th>GCaMP F/F0 traces</th><th>Quantification (F/F0)</th></tr>
{mg["rows"]}</table>
<p><b>Assessment.</b></p>
<ul>
<li><b>10 pulses per train:</b> after the first train F/F0 was {mg["ten"].spine_first.min():.1f}-{mg["ten"].spine_first.max():.1f} in 2 mM Mg and {mg["fsk"].spine_first.min():.1f}-{mg["fsk"].spine_first.max():.1f} in 0.1 mM Mg with forskolin.
The only spine without forskolin gave {mg["plain"].spine_first.iloc[0]:.1f}, so the high signal was not seen with forskolin only.</li>
<li><b>20-30 pulses per train:</b> {mg["thirty"].spine_first.iloc[0]:.1f} in 2 mM Mg (30 pulses, one spine) and a median of {mg["twenty"].spine_first.median():.1f} in 0.1 mM Mg (20 pulses).
Even the strongest trains tested in 2 mM Mg (20 to 100 pulses, {len(many)} recordings) gave only {many.spine_first.min():.1f}-{many.spine_first.max():.1f} after the first train.</li>
<li><b>Recovery:</b> in 0.1 mM Mg the signal falls again between trains, and within 5 min most spines were down to about twice the baseline (median {high01.later.median():.1f} for spines with a peak of 8 or more). Some were not: {int((high01.later >= 3).sum())} of {len(high01)} stayed at 3 times the baseline or more, so a lasting rise is not unique to 2 mM Mg.</li>
<li><b>Dendrite:</b> in the group data of 0.1 mM Mg the shaft rose as well (median peak {mg["twenty"].shaft_peak.median():.1f} with 20 pulses), so the signal is not restricted to the spine.</li>
</ul>
<p style='background:#eaf6ef;border-left:4px solid #0f8a6a;padding:5px 10px;margin:6px 0'><b>Experimenter's assessment:</b> even in 2 mM Mg, extreme uncaging sometimes seems to raise calcium. However, the rise often lasts very long. This suggests that calcium goes up because of, for example,
serious damage to the cell membrane or channels, so these data should be regarded as extremely non-physiological. Further effort on 2 mM Mg is therefore not attractive.</p>
<p><b>Limits of this comparison.</b></p>
<ul>
<li>Mg is not the only difference: Ca was 2 mM in the 2 mM Mg buffer and 4 mM in the 0.1 mM Mg buffer, and the recordings are from different days. Pulse frequency and train interval are similar, not equal.</li>
<li>In 0.1 mM Mg only spines that passed the ROI review of their sLTP analysis are included ({len(mg["twenty"])} of 55 on 20261119, {len(mg["fsk"])} of 12 on 20261120). In 2 mM Mg every measurable spine is included.</li>
<li>F/F0 is not corrected for spine volume, which can add to the signal late in the protocol. The values after the first train are the safest ones to compare.</li>
<li>The z-stacks were measured with slightly different ROIs (2 mM: 0.5 um circle; 0.1 mM: reviewed ROI) and somewhat later in 0.1 mM Mg ({high01.later_min.min():.1f}-{high01.later_min.max():.1f} min) than in 2 mM Mg ({high2.later_min.min():.1f}-{high2.later_min.max():.1f} min) for the spines with a peak of 8 or more.</li>
<li>Damage itself was not measured. The evidence is the lasting calcium and, in two fields, a swollen dendrite (Result 2).</li>
</ul>

<h2>Result 1: all 2 mM Mg conditions side by side</h2>
<p>Top: three reference spines with the standard protocol. Below: the 2 mM Mg conditions, ordered by pulses per train. <b>All rows use the same scales. Blue = spine, orange = dendritic shaft.</b></p>
<ul class='meta'>
<li><b>Protocol:</b> drawn to scale; bar height = power; light grey trains were not delivered.</li>
<li><b>GCaMP F/F0 images:</b> F/F0 of each pixel, from the same frames as the numbers: "before" = last 3 frames before the first train,
"at peak" = the 3 frames behind "Peak", "5 s after" = 4-6 s after the last train. <b>Every image has the same colour scale, 1 to 10</b>; higher values are clipped.
Black = no change (1 or less), or too dim for a ratio. A bright rim or patch can also come from swelling or drift, because the baseline was low there. Circles: spine (blue, or white on the F/F0 images), shaft (orange); yellow + = uncaging point; bar = 1 um. Each view is 6.4 um wide.
With several grabs, the one with the peak closest to the median is shown; all of them are in the appendix.</li>
<li><b>GCaMP F/F0 traces:</b> linear axis, light-free frames only, 3-frame mean; grey area = stimulation period. The axis is 0 to 18 in every row. Conditions with more than 3 spines: thin = each spine, thick = mean.</li>
<li><b>Quantification:</b> F/F0 on the same linear axis in every row. One dot = one grab, black tick = median, numbers = median. Open dot = spine stimulated before.
"Stack" = minutes after uncaging, manual grabs of 20261118 only, so it can cover fewer spines than the other lines.
"Peak" covers the stimulation period only; larger events after the last train (conditions {no['teston_167_002']}, {no['test3_002']} and {no['teston_3_005']}) are visible in the traces but not in "peak".</li>
<li>The reference recordings end 3.6 s after the last pulse, too early for "5 s after".</li>
<li>* = power extrapolated. "Aim to spine" = uncaging point to spine centre.</li>
</ul>
<table class='main'><tr><th>Condition</th><th>Protocol</th><th>GCaMP F/F0 images</th><th>GCaMP F/F0 traces</th><th>Quantification (F/F0)</th></tr>
{reference_rows(ref)}{rows_html}</table>
<p><b>Assessment.</b></p>
<ul>
<li>In the reference (0 mM Mg, 4 mM Ca), one single pulse raised the spine to {ref.spine_first.min():.1f}-{ref.spine_first.max():.1f} times the baseline. In 2 mM Mg at the same power ({ref.power_mW.iloc[0]:.1f} mW),
a whole train of 10 pulses gave a median of {com.spine_first.median():.1f} (n={len(com)}).</li>
<li>In the reference spines the dendritic shaft rose as well (peak {ref.shaft_peak.min():.1f}-{ref.shaft_peak.max():.1f}), so that signal is not restricted to the spine.</li>
<li>Single pulses were not tested in 2 mM Mg, so the two groups cannot be compared with the same protocol. Ca differs as well as Mg (4 mM in the reference, 2 mM here), so the larger reference signal cannot be assigned to Mg alone.</li>
<li>Most conditions rest on one spine, so a difference between two rows is not yet evidence for a difference between protocols.</li>
<li>10 pulses every 1.02 s at 4.0 mW: 50 Hz (n={len(c50)}) and 100 Hz (n={len(c100)}) gave similar median peaks ({c50.spine_peak.median():.1f} and {c100.spine_peak.median():.1f}).
One short train is not enough in 2 mM Mg; calcium builds up over 5-30 s of repeated trains.</li>
<li>The effect of power is unclear. On one spine, raising 4.0 to 5.3 mW increased the peak from {one('teston_16_002')} to {one('teston_16_003')}
(conditions {no['teston_16_002']} and {no['teston_16_003']}).</li>
<li>Two long-train conditions reached a peak of about 5 and mostly recovered within 3 min: condition {no['teston_11_002']} (30 pulses every 4.10 s, 4.0 mW;
stack {last.gcamp_ratio['teston_11_002']:.1f}) and condition {no['teston_9_002']} (100 pulses every 15.36 s, 2.7 mW; stack {last.gcamp_ratio['teston_9_002']:.1f}). One spine each.</li>
</ul>

<h2>Result 2: in some spines GCaMP does not come back down</h2>
<p>GCaMP was still more than 4 times the baseline in the last stack of {len(stay)} manual grabs: {", ".join(f"{k} ({v:.1f}x, condition {no[k]})" for k, v in stay.gcamp_ratio.items())}.
Of these, {int((g.n_pulses.reindex(stay.index) <= 10).sum())} received short trains (5 or 10 pulses), so long trains are not the only way to reach this state.</p>
{fig("before_after_examples.png", "Before and after uncaging. Top two rows: spines with moderate signals. Bottom three rows: GCaMP stays high along the dendrite; in teston_13 and teston_15 the dendrite is swollen. Each channel has the same contrast before and after.", "760px")}
<p class='ai'><i>AI interpretation (Claude):</i> calcium that stays high for minutes, spreads along the dendrite and comes with
swelling looks like overload or damage, not a usable LTP stimulus. The step from too little to too much appears narrow in 2 mM Mg.</p>

<h2>Result 3: the distance of the uncaging point matters</h2>
{fig("peak_vs_uncaging_distance.png", "The 20 spines that received 10 pulses every 1.02 s, 30 trains, 4.0 mW.", "520px")}
<p>Spearman rho={rho.statistic:.2f}, p={rho.pvalue:.1g}. Median peak F/F0 was {near.spine_peak.median():.1f} below 0.8 um (n={len(near)}) and
{far.spine_peak.median():.1f} at 0.8 um or more (n={len(far)}).</p>
<p><b>Assessment.</b> The aiming distance explains much of the spread within one protocol, and it differed between the protocols as
well. This relation was found while exploring the data and needs a planned test.</p>
<p class='ai'><i>AI interpretation (Claude):</i> part of the apparent differences between conditions may be aiming differences. Closer
aiming also came with a larger drop in spine tdTomato during the trains (rho={bleach.statistic:.2f}), which suggests more bleaching.</p>

<h2>Result 4: both detector channels went silent during the 100 % power run</h2>
<ul>
<li>The GCaMP channel dropped to zero photons at frame 133 of 3_pos1 highmag_1_009 (11/18 22:05), the first grab at 100 % power.</li>
<li>The tdTomato channel was also zero in every checked file from 22:10 until the run stopped at 22:50.</li>
<li>Both channels were normal again on 11/19 at 10:47.</li>
</ul>
<p><b>Assessment.</b> The four spines stimulated at 100 % have no usable follow-up.</p>
<p class='ai'><i>AI interpretation (Claude):</i> the timing suggests that the detectors shut off from too much light. The files do not record the cause.</p>

<h2>Result 5: simulation of spine calcium at different Mg concentrations</h2>
<p>Question: why does calcium hardly rise in 2 mM Mg even with many pulses, and how far does Mg have to be lowered?
The model was updated by Claude Opus 5.5 on 2026-12-16.</p>
{fig("simulation_assumptions.png", "What the model assumes (top) and the chain of events after one pulse (bottom, medians). The numbers link the drawing to the plots.", "1080px")}
<p><b>How it was fitted.</b> Uncertain constants were drawn at random from ranges, 60,000 sets in total. The ranges are published ones where a value was found (table below). Each set was weighted by how well it fits the F/F0 measured in
<b>0 mM Mg</b> (20261117, 4 mM Ca, one pulse, {int(zero.n)} spines) and <b>2 mM Mg</b> (20261118, 2 mM Ca, 4.0 mW, 5 to 100 pulses, {int(fit[fit.mg_mM == 2].n.sum())} grabs in seven conditions).
Nothing measured in 0.1 or 0.3 mM Mg was used. All values are the first light-free frame after the first pulse or train.</p>
{fig("simulation_results.png", "Left: model against measured F/F0. Right: prediction for 30 Hz trains in 4 mM Ca, with the values measured in 0.1 mM Mg (20261119, well A3) and 0.3 mM Mg (well B3), one spine each. Band = 10-90 % of the weighted sets. Dashed line: F/F0 = 1, no change.", "1080px")}
<table><tr><th>Mg (mM)</th><th>1 pulse</th><th>5 pulses</th><th>10 pulses</th><th>20 pulses</th></tr>{sim_rows}</table>
<p class='meta'>Predicted F/F0 after one 30 Hz train, 4 mM Ca. Median (10-90 % range).</p>
<p><b>Assessment.</b></p>
<ul>
<li>0 mM Mg: measured {zero.ff0:.1f}, model {zero.model_median:.1f} ({zero.model_low:.1f}-{zero.model_high:.1f}). 2 mM Mg, 10 pulses: measured {ten.ff0.min():.1f} and {ten.ff0.max():.1f},
model {ten.model_median.min():.1f} and {ten.model_median.max():.1f}.</li>
<li>The published ranges alone, before fitting, give too much calcium in 2 mM Mg (median {ten.free_median.min():.1f} and {ten.free_median.max():.1f} with 10 pulses). The fit therefore prefers weak synapses:
about {par.n_nmda.median():.0f} NMDA receptors, close to the lower limit of the published range (5-30).</li>
<li>In 2 mM Mg more pulses help only slowly: with 4 mM Ca the model gives {sim.ff0_median[2, 1]:.1f} with 1 pulse and {sim.ff0_median[2, 20]:.1f} with 20 pulses. One pulse in 0 mM Mg gives {sim.ff0_median[0, 1]:.1f}.</li>
<li>With 10-20 pulses the model predicts nearly the full signal up to about 0.3 mM Mg ({sim.ff0_median[0.3, 10]:.1f}-{sim.ff0_median[0.3, 20]:.1f}). With one pulse, 0.1 mM Mg already lowers it ({sim.ff0_median[0.1, 1]:.1f}).</li>
<li><b>0.1 mM Mg (not fitted):</b> the prediction is too high for few pulses. {versus(0.1)}</li>
<li><b>0.3 mM Mg (not fitted):</b> {versus(0.3)}</li>
</ul>
<p>The model covers one pulse or train only. Repeated trains, the calcium that stays high for minutes (Result 2) and damage are not included.
14 constants were varied and eight values were fitted, so a good fit does not prove the constants. The peak spine voltage is not known from these data (model: {sim.V_low[2, 1]:.0f} to {sim.V_high[2, 1]:.0f} mV).</p>
<p class='ai'><i>AI interpretation (Claude):</i> Mg block alone can explain the weak calcium in 2 mM Mg. The misses in 0.1 mM Mg with 1 and 5 pulses may come from that one spine (for example, less
glutamate because of aiming) or from the model, which grows less steeply with pulse number than the measurement. One spine cannot tell these apart.</p>
<p><b>Where the numbers come from.</b></p>
<table><tr><th>Constant</th><th>Range used</th><th>Source</th></tr>
<tr><td>Spine neck resistance</td><td>23-1000 MOhm</td><td>{acker} (23-521); {harnett} (about 300-1000)</td></tr>
<tr><td>AMPA conductance opened by one pulse</td><td>0.2-2.5 nS</td><td>{harnett}: median 1.47 nS per synapse; older estimates 0.2-0.5 nS. One pulse is taken as one release.</td></tr>
<tr><td>NMDA receptors per spine</td><td>5-30, each 46 pS, open 30 % of the time</td><td>Number: Spruston 1995, cited in {bartol}. Conductance and opening: {nim}</td></tr>
<tr><td>NMDA receptors activated per pulse</td><td>0.5-18 (10-60 % of them)</td><td>{nim}: 0.5-19 per release, median 3.2. The share of 10-60 % is an assumption.</td></tr>
<tr><td>NMDA activation time</td><td>50-150 ms</td><td>{nim}: 100 ms; the width of the range is an assumption</td></tr>
<tr><td>Ca part of the NMDA current</td><td>8.6-12.8 %</td><td>{gara}: 10.7 &plusmn; 2.1 % (abstract only). Applied at 2 mM Ca and -70 mV, an assumption.</td></tr>
<tr><td>Spine head volume</td><td>0.03-0.24 um<sup>3</sup></td><td>{bartol} (mean 0.03); {nim} (0.08; largest class 0.16 &plusmn; 0.08)</td></tr>
<tr><td>Own calcium buffer; removal time</td><td>16-80; 20-40 ms</td><td>Sabatini 2002 as analysed in {bartol}</td></tr>
<tr><td>Resting Ca</td><td>50-100 nM</td><td>Values assumed or quoted in {bartol}, {helassa} and {rose}; no direct measurement was found</td></tr>
<tr><td>GCaMP concentration</td><td>5-130 uM</td><td>{rose}: 5.4-130 uM, measured for GCaMP3</td></tr>
<tr><td>GCaMP6s affinity, brightness, switching off</td><td>144 nM, Hill 2.9, 63x, 1-2 /s</td><td>{chen} (search summary only); {helassa}: half-time 346 ms at 37 C</td></tr>
<tr><td>Local dendrite resistance; AMPA recovery; GCaMP6s switching on</td><td>100-500 MOhm; 150 ms; 5-50 /s</td><td><b>Assumptions of Claude</b>; no published value was found</td></tr>
</table>

<h2>Overall assessment</h2>
<p>In 2 mM Mg, spine calcium could be raised, but it took long trains or many repeated short trains, and the spread between spines was large. The notebook
records "no ltp" for this day. Spine volume was not quantified for this note.</p>
<p>With similar uncaging, 0.1 mM Mg (4 mM Ca) gave a large spine calcium signal after the first train, and in most spines it came down to about twice the baseline within 5 min (main result). The reference spines in 0 mM Mg, 4 mM Ca point the same way
(F/F0 {ref.spine_first.min():.1f}-{ref.spine_first.max():.1f} after one single pulse). For the experimenter, further work on 2 mM Mg is therefore not attractive.</p>
<p class='ai'><i>AI interpretation (Claude):</i> this fits Mg block of NMDA receptors limiting calcium entry in 2 mM Mg. Ca concentration and day also differ, so it is not a clean Mg comparison.</p>
<p><b>Limits.</b></p>
<ul>
<li>20261118: one slice, and one spine for most protocols. Protocols were tried in sequence, so protocol and time in the bath are mixed.</li>
<li>{int(use.restimulated.sum())} grabs were on a spine that had been stimulated minutes earlier.</li>
<li>Baseline GCaMP is dim ({int(use.F0_photons.min())}-{int(use.F0_photons.max())} photons per spine in the 16 baseline frames), so small changes are noisy and the
"peak" is biased slightly upward.</li>
<li>Calcium during a train is not measured. Bleaching by the uncaging light makes the GCaMP values too low in strong protocols.</li>
</ul>

<h2>Plan</h2>
<ol>
<li>Continue with low Mg. 2 mM Mg is not a priority (experimenter).</li>
<li>Suggestion from Claude: keep the uncaging point at one distance from the spine (for example 0.6-0.7 um) when protocols are compared.</li>
<li>Suggestion from Claude: avoid 100 % power, and stop the automated run when a channel reads zero photons.</li>
</ol>

<h2>Appendix: every quantified grab</h2>
<p class='meta'>GCaMP values are F/F0. Distance = uncaging point to spine centre in XY. The condition number refers to Result 1.</p>
<table class='wide'><tr><th>Condition</th><th>Grab</th><th>Time</th><th>Distance (um)</th><th>Spine first</th><th>Spine peak</th>
<th>Spine 5 s after</th><th>Shaft peak</th><th>Spine later (stack)</th></tr>
{"".join(body)}</table>
<h3>F/F0 images of every grab in the conditions with more than one grab</h3>
<p class='meta'>Sorted by peak. Same colour scale as in Result 1 (1 to 10; higher values are clipped).</p>
{gallery}
<h3>ROI placement</h3>
{fig("roi_placement.png", "ROI placement on the mean tdTomato image before uncaging: spine (blue), shaft (orange), uncaging point (yellow +).", "1080px")}
{fig("reference_roi_placement.png", "ROI placement of the three reference spines (mean tdTomato image before uncaging).", "420px")}
{fig("mg01_roi_placement.png", "ROI placement of the 0.1 mM Mg spines (mean tdTomato image before uncaging).", "1080px")}
<p class='meta'>Tables: per_grab.csv, per_frame_traces.csv, post_stacks.csv, mg01_*.csv and reference_*.csv in the same folder. Code:
controlFLIMage/ForUse/temporal_use_1/20261215_1118_GCaMP_protocol_quant.py, 20261217_mg2_vs_mg01_gcamp_quant.py, 20261215_1118_GCaMP_protocol_note.py and
20261216_spine_mg_calcium_ensemble.py (model), 20261216_spine_mg_calcium_figures.py.</p>
</body></html>"""
    OUT.write_text(html, encoding="utf-8")
    print(OUT, len(df), len(use), df.protocol.nunique(), "near/far", len(near), len(far), near.spine_peak.median(), far.spine_peak.median())


if __name__ == "__main__":
    main()
