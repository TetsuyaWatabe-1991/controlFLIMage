"""Figures of the recomputed stability of unstimulated spines (see ``unstim_stability.py``).

Four buffer conditions are kept apart in every figure. ``fig_washin`` shows the field of 20250623 that
was measured before and after adding Mg (``mg_washin.py``). Every figure is drawn from the raw aligned
stacks and the tables in ``unstim_stability.OUT_DIR``, and is written to the same data-side folder.

Run:
    python fig_unstim_stability.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mg_washin as washin  # noqa: E402
import unstim_stability as us  # noqa: E402

FIG_DIR = us.OUT_DIR / "figures"
COLOR = {"0 Mg": "#eb6834", "0.1 mM Mg": "#2a78d6", "0.1 mM Mg + FSK": "#00a085", "2 mM Mg": "#173f7a"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SESSIONS = sorted([(s, c) for s, c, *_ in us.SESSIONS], key=lambda one: us.CONDITIONS.index(one[1]))
CROP_PX = 14

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11})


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fields, per-frame traces and usable spines."""
    spines = pd.read_csv(us.OUT_DIR / "spines.csv")
    return (pd.read_csv(us.OUT_DIR / "fields.csv"), pd.read_csv(us.OUT_DIR / "traces.csv"),
            spines[spines["usable"]].reset_index(drop=True))


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _crop(ax: plt.Axes, image: np.ndarray, x: float, y: float, radius: float, top: float,
          color: str, size: int = CROP_PX) -> None:
    """Draw one spine with its ROI, on a given grey scale."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=top, interpolation="nearest")
    ax.add_patch(plt.Circle((x, y), radius, fill=False, ec=color, lw=1.3))
    ax.set_xlim(x - size, x + size)
    ax.set_ylim(y + size, y - size)
    ax.set_xticks([])
    ax.set_yticks([])


def _top(image: np.ndarray, x: float, y: float, radius: float) -> float:
    """Grey-scale maximum that keeps the spine head itself unsaturated."""
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    return float(1.15 * image[(xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2].max())


def fig_fields(spines: pd.DataFrame) -> Path:
    """One field per session: uncaging point, excluded zone, ROIs and their distances."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.3))
    for ax, (session, condition) in zip(axes.ravel(), SESSIONS):
        here = spines[spines["session"] == session]
        field_id = here["field_id"].value_counts().sort_index().idxmax()
        field = us.load_field(field_id)
        pre = np.nonzero(field["minutes"] < 0)[0][-3:]
        image = field["stacks"][pre].mean(axis=0).max(axis=0)
        ux, uy = float(field["ux"]), float(field["uy"])
        ax.imshow(image, cmap="gray", vmin=0, vmax=np.percentile(image, 99.3))
        ax.add_patch(plt.Circle((ux, uy), us.MIN_SEPARATION_PX, fill=False, ec="white", lw=1.2,
                                ls=(0, (5, 4))))
        ax.plot(ux, uy, "+", c="#ffe14d", ms=13, mew=2.2)
        mine = list(here[here["field_id"] == field_id].itertuples())
        taken = [(p.x, p.y) for p in mine] + [(ux, uy)]
        for p in mine:
            ax.add_patch(plt.Circle((p.x, p.y), p.radius_px, fill=False, ec=COLOR[condition], lw=2.2))
            length = np.hypot(p.x - ux, p.y - uy)
            ax.plot([ux, p.x - (p.x - ux) / length * p.radius_px],
                    [uy, p.y - (p.y - uy) / length * p.radius_px], c="white", lw=0.7, alpha=0.8)
            gap = p.radius_px + 5
            spots = [(p.x, p.y + gap), (p.x, p.y - gap), (p.x + gap + 9, p.y), (p.x - gap - 9, p.y)]
            spots = [q for q in spots if 11 < q[0] < 116 and 5 < q[1] < (112 if q[0] < 50 else 122)] or spots
            # The place whose nearest label or ROI is farthest away; below the ROI if it is free.
            room = [min(np.hypot((q[0] - v[0]) / 2, q[1] - v[1]) for v in taken if v != (p.x, p.y))
                    for q in spots]
            spot = spots[next((k for k, d in enumerate(room) if d > 9), int(np.argmax(room)))]
            taken.append(spot)
            ax.text(*spot, f"{p.distance_um:.1f} µm", color="white", fontsize=10.5,
                    fontweight="bold", ha="center", va="center",
                    bbox=dict(fc="black", ec="none", alpha=0.6, pad=1))
        ax.plot([8, 8 + 5 / us.PX_UM], [122, 122], c="white", lw=3)
        ax.text(8, 119, "5 µm", color="white", fontsize=9, va="bottom")
        ax.set(xlim=(-0.5, 127.5), ylim=(127.5, -0.5), xticks=[], yticks=[])
        ax.set_title(f"{session}   {condition}", fontweight="bold", color=INK)
    handles = [plt.Line2D([], [], marker="+", ls="", c="#c9a800", ms=12, mew=2.2,
                          label="uncaging point"),
               plt.Line2D([], [], c=MUTED, ls=(0, (5, 4)), label="5.0 µm zone, no spine taken inside")]
    handles += [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=COLOR[b], mew=2, ms=11,
                           label=f"measured spine, {b}") for b in COLOR]
    fig.legend(handles=handles, loc="lower center", ncol=6, columnspacing=1.2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return _save(fig, "method_fields.png")


def fig_gallery(spines: pd.DataFrame, traces: pd.DataFrame) -> Path:
    """Every measured spine with its ROI, so that the ROIs can be checked by eye."""
    n_col = 12
    blocks = [spines[spines["session"] == s[0]].sort_values("candidate") for s in SESSIONS]
    heights = [int(np.ceil(len(b) / n_col)) for b in blocks]
    peak = traces.groupby(["field_id", "spine"])["peak_slice"].first()
    fig = plt.figure(figsize=(14, 1.22 * sum(heights) + 0.45 * len(blocks)))
    outer = fig.add_gridspec(len(blocks), 1, height_ratios=[h + 0.3 for h in heights], hspace=0.13)
    for k, ((session, condition), block) in enumerate(zip(SESSIONS, blocks)):
        grid = outer[k].subgridspec(heights[k], n_col, wspace=0.05, hspace=0.05)
        for i, p in enumerate(block.itertuples()):
            ax = fig.add_subplot(grid[divmod(i, n_col)])
            field = us.load_field(p.field_id)
            pre = np.nonzero(field["minutes"] < 0)[0][-3:]
            image = us.focused_image(field["stacks"][pre].mean(axis=0), p.x, p.y, p.radius_px,
                                   int(peak[(p.field_id, p.spine)]))
            _crop(ax, image, p.x, p.y, p.radius_px, _top(image, p.x, p.y, p.radius_px),
                  COLOR[condition], size=18)
            if i == 0:
                ax.set_title(f"{session}   {condition}   ({len(block)} spines)", loc="left",
                             fontweight="bold", color=INK)
    return _save(fig, "method_all_spines.png")


def fig_readout(fields: pd.DataFrame, spines: pd.DataFrame, traces: pd.DataFrame) -> Path:
    """How one spine becomes one number: focus, the two frames used, and the schedules."""
    lo, hi = us.WINDOW_MIN
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), width_ratios=[1, 1.15, 1.35])
    far = spines[(spines["condition"] != "0 Mg") & (spines["photons"] > 2000)].copy()
    info = traces.groupby(["field_id", "spine"])[["peak_slice", "plane"]].first().reset_index()
    far = far.merge(info, on=["field_id", "spine"])
    far["gap"] = (far["peak_slice"] - far["plane"]).abs()
    p = far.sort_values(["gap", "photons"], ascending=False).iloc[0]
    t = traces[(traces["field_id"] == p["field_id"]) & (traces["spine"] == p["spine"]) & traces["ok"]]

    ax = axes[0]
    field = us.load_field(p["field_id"])
    pre = np.nonzero(field["minutes"] < 0)[0][-3:]
    yy, xx = np.mgrid[0:128, 0:128]
    circle = (xx - p["x"]) ** 2 + (yy - p["y"]) ** 2 <= p["radius_px"] ** 2
    profile = field["stacks"][pre].mean(axis=0)[:, circle].mean(axis=1)
    z = np.arange(1, len(profile) + 1)
    peak, plane = int(p["peak_slice"]) + 1, int(p["plane"]) + 1
    ax.axvspan(peak - 1.5, peak + 1.5, color=COLOR["0.1 mM Mg"], alpha=0.2, lw=0)
    ax.axvspan(plane - 1.5, plane + 1.5, color="#999999", alpha=0.25, lw=0)
    ax.plot(z, profile, "-o", c=INK, lw=2, ms=6)
    high = profile.max()
    ax.set_ylim(0, high * 1.35)
    ax.text(peak, high * 1.32, "read here:\nthe spine's\nown focus", ha="center", va="top",
            fontsize=9.5)
    ax.text(plane, high * 1.32, "not here:\nuncaging\nplane", ha="center", va="top", fontsize=9.5,
            color=MUTED)
    ax.set(xlabel="z slice (1 µm apart)", ylabel="tdTomato in the ROI (photons / pixel)",
           title="(a) Depth: each spine at its own focus")

    ax = axes[1]
    before = t[t["minute"] < 0].sort_values("minute")
    win = t[t["minute"].between(lo, hi)]
    last = before.iloc[-1]
    one = win.iloc[(win["minute"] - 30).abs().argmin()]
    rel = t["focus"] / last["focus"]
    ax.axvline(0, c=MUTED, lw=1, ls=":")
    ax.axhline(1, c=GRID, lw=1, zorder=0)
    ax.plot(t["minute"], rel, "-o", c="#b5b5b5", lw=1.5, ms=5)
    for frame, label in ((last, "last frame\nbefore"), (one, "frame nearest\n30 min")):
        value = frame["focus"] / last["focus"]
        ax.plot(frame["minute"], value, "o", c=COLOR["0.1 mM Mg"], ms=11)
        ax.annotate(label, (frame["minute"], value), (0, 24), textcoords="offset points",
                    ha="center", fontsize=9.5)
    ax.text(0, 0.05, " uncaging of\n the neighbour", fontsize=9, color=MUTED, va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set(xlabel="minutes after uncaging", ylabel="F / F in the last pre frame",
           ylim=(0, max(1.7, rel.max() + 0.3)), xlim=(-25, 65),
           title=f"(b) Two frames give one number: {100 * p['single']:+.0f} %")

    ax = axes[2]
    used = set(spines["field_id"])
    y, ticks = 0, []
    for session, condition in SESSIONS:
        start = y
        for row in fields[(fields["session"] == session) & fields["field_id"].isin(used)].itertuples():
            minute = us.load_field(row.field_id)["minutes"]
            ax.plot(minute, np.full(len(minute), y), "|", c=COLOR[condition], ms=4.5, mew=1.1)
            y += 1
        ticks.append(((start + y - 1) / 2, f"{session}\n{condition}"))
        y += 2
    ax.axvspan(lo, hi, color="#999999", alpha=0.25, lw=0, zorder=0)
    ax.axvline(0, c=MUTED, lw=1, ls=":")
    ax.text(30, -2.2, "25-35 min", ha="center", fontsize=9.5)
    ax.set_yticks([v for v, _ in ticks], [s for _, s in ticks], color=INK, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(-25, 65), ylim=(y - 1, -4.5), xlabel="minutes after uncaging",
           title="(c) When each field was imaged (1 row = 1 field)")
    fig.tight_layout()
    return _save(fig, "method_readout.png")


def fig_timecourse(spines: pd.DataFrame, traces: pd.DataFrame) -> Path:
    """Every unstimulated spine over time, one panel per session."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    keys = set(zip(spines["field_id"], spines["spine"]))
    for ax, (session, condition) in zip(axes.ravel(), SESSIONS):
        here = traces[(traces["session"] == session) & traces["ok"]]
        n, binned = 0, []
        for key, t in here.groupby(["field_id", "spine"]):
            if key not in keys:
                continue
            t = t.sort_values("minute")
            rel = t["focus"] / t.loc[t["minute"] < 0, "focus"].tail(3).mean()
            ax.plot(t["minute"], rel, c=COLOR[condition], lw=1, alpha=0.4)
            binned.append(rel.groupby((t["minute"] // 10) * 10 + 5).mean())
            n += 1
        median = pd.concat(binned, axis=1)
        median = median[median.notna().sum(axis=1) >= max(3, n / 2)].median(axis=1)
        ax.plot(median.index, median, c=INK, lw=2.4)
        ax.axvline(0, c=MUTED, lw=1, ls=":")
        ax.axhline(1, c=GRID, lw=1, zorder=0)
        ax.set_title(f"{session}   {condition}   n = {n}", fontweight="bold", color=INK)
        ax.set(xlim=(-30, 62), ylim=(0, 2.2))
    for ax in axes[1]:
        ax.set_xlabel("minutes after the neighbour was uncaged")
    for ax in axes[:, 0]:
        ax.set_ylabel("tdTomato F/F0")
    handles = [plt.Line2D([], [], c=COLOR[c], label=f"one spine, {c}") for c in COLOR]
    handles.append(plt.Line2D([], [], c=INK, lw=2.4, label="median, 10 min bins"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return _save(fig, "result_timecourse.png")


def _dots(ax: plt.Axes, x: float, values: np.ndarray, color: str, rng: np.random.Generator,
          width: float = 0.17) -> None:
    """One jittered dot per spine."""
    ax.scatter(x + rng.uniform(-width, width, len(values)), values, s=34, c=color, alpha=0.75,
               ec="white", lw=0.8)


def fig_change(spines: pd.DataFrame) -> Path:
    """The 30 min change of every spine in the four conditions, with mean and SD."""
    rng = np.random.default_rng(us.SEED)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    at, ticks = 0.0, []
    for condition in us.CONDITIONS:
        sessions = [s for s, c in SESSIONS if c == condition]
        start = at
        for session in sessions:
            _dots(ax, at, 100 * spines.loc[spines["session"] == session, "single"].to_numpy(),
                  COLOR[condition], rng)
            ticks.append((at, session))
            at += 0.6
        v = 100 * spines.loc[spines["condition"] == condition, "single"].to_numpy()
        ax.errorbar(at - 0.2, v.mean(), v.std(ddof=1), fmt="_", c=INK, ms=13, mew=2.2, lw=1.8, capsize=4)
        ax.text((start + at - 0.2) / 2, 112, f"{condition}", ha="center", va="top", color=INK,
                fontweight="bold", fontsize=12)
        ax.text((start + at - 0.2) / 2, 101, f"SD {v.std(ddof=1):.0f} %,  n = {len(v)}", ha="center",
                va="top", color=INK)
        at += 0.75
    ax.axhline(0, c=MUTED, lw=1, zorder=0)
    ax.set_xticks([x for x, _ in ticks], [s for _, s in ticks], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set(ylim=(-75, 114), ylabel="change of tdTomato at 30 min (%)", xlabel="session")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", c=MUTED, label="one spine"),
                       plt.Line2D([], [], marker="_", ls="-", c=INK, ms=12, label="mean ± SD")],
              loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return _save(fig, "result_change_30min.png")


def fig_short(spines: pd.DataFrame, traces: pd.DataFrame) -> Path:
    """Change within 5-10 min per spine: the field of 2025 beside the four conditions of 2026."""
    rng = np.random.default_rng(us.SEED)
    old = pd.read_csv(washin.OUT_DIR / "traces.csv")
    old = old[old["steady"] & old["used"]].assign(ok=True, field_id="2025")
    groups = [(f"{period}\n20250623", period, us.short_term(
        old[old["period"] == period].assign(spine=lambda d: d["candidate"]))["short"])
        for period in ("0 Mg", "0.1 mM Mg")]
    now = us.short_term(traces.merge(spines[["field_id", "spine"]])).merge(
        spines[["field_id", "spine", "condition"]])
    groups += [(condition, condition, now.loc[now["condition"] == condition, "short"])
               for condition in us.CONDITIONS]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for x, (_label, condition, v) in zip((0, 1, 2.7, 3.7, 4.7, 5.7), groups):
        _dots(ax, x, 100 * v.to_numpy(), COLOR[condition], rng)
        ax.plot([x - 0.27, x + 0.27], [100 * v.median()] * 2, c=INK, lw=2.4)
        ax.text(x + 0.3, 100 * v.median(), f"{100 * v.median():.0f} %", va="center", color=INK)
    ax.axvline(1.85, c=GRID, lw=1.5)
    for x, text in ((0.5, "2025: one field, before and after Mg"), (4.2, "2026: separate fields")):
        ax.text(x, 620, text, ha="center", va="top", fontweight="bold", color=INK)
    ax.set_yscale("log")
    ax.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xticks([0, 1, 2.7, 3.7, 4.7, 5.7], [g[0] for g in groups], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set(ylim=(1, 650), xlim=(-0.6, 6.3), ylabel="typical change within 5-10 min (%)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", c=MUTED, label="one spine"),
                       plt.Line2D([], [], c=INK, lw=2.4, label="median")],
              loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return _save(fig, "result_short_term.png")


def fig_washin() -> Path:
    """The field of 20250623: images at four times, every spine over time, and the CV per spine."""
    series = washin.load_series()
    traces = pd.read_csv(washin.OUT_DIR / "traces.csv")
    spines = pd.read_csv(washin.OUT_DIR / "spines.csv")
    traces, spines = traces[traces["used"]], spines[spines["used"]]
    fig = plt.figure(figsize=(14, 9.6))
    rows = fig.add_gridspec(2, 1, height_ratios=[1, 1.12], hspace=0.2)
    top = rows[0].subgridspec(1, 4, wspace=0.04)
    for k, (frame, word) in enumerate(((6, "before"), (9, "a swelling"), (28, "Mg present"),
                                       (45, "Mg present"))):
        ax = fig.add_subplot(top[k])
        period = "0 Mg" if frame <= washin.N_BEFORE else "0.1 mM Mg"
        image = np.nan_to_num(series["stacks"][frame - 1]).max(axis=0)
        ax.imshow(image, cmap="gray", vmin=0, vmax=60)
        for p in traces[traces["frame"] == frame].merge(
                spines.drop(columns=["number", "used"]), on="candidate").itertuples():
            ax.add_patch(plt.Circle((p.x + p.dx, p.y + p.dy), p.radius_px, fill=False,
                                    ec=COLOR[period], lw=1.7))
            # Numbers sit on the side away from the dendrite.
            side = -1 if p.x > 80 or p.x < 35 else 1
            ax.text(p.x + p.dx + side * (p.radius_px + 1.5), p.y + p.dy, f"{p.number:.0f}", color="white",
                    ha="right" if side < 0 else "left", va="center", fontsize=10, fontweight="bold",
                    bbox=dict(fc="black", ec="none", alpha=0.55, pad=0.8))
        ax.plot([58, 58 + 2 / washin.PX_UM], [16, 16], c="white", lw=3)
        ax.text(58, 19, "2 µm", color="white", fontsize=9, va="top")
        ax.set(xlim=(10, 120), ylim=(127.5, 8), xticks=[], yticks=[])
        ax.set_title(f"{period}, {series['minutes'][frame - 1]:.0f} min" + (
            f"  ({word})" if word == "a swelling" else ""), fontweight="bold", color=INK)
    low = rows[1].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.2)
    ax = fig.add_subplot(low[0])
    for k, (number, t) in enumerate(traces.sort_values("frame").groupby("number")):
        base = len(spines) - 1 - k
        scale = t.loc[t["steady"], "focus"].median()
        ax.axhline(base, c=GRID, lw=0.8, zorder=0)
        for period in ("0 Mg", "0.1 mM Mg"):
            part = t[t["period"] == period]
            ax.plot(part["minute"], base + (part["focus"] / scale - 1) / 3, "-o", c=COLOR[period],
                    lw=1.4, ms=3)
        ax.text(-1.5, base, f"{number:.0f}", ha="right", va="center", color=INK, fontweight="bold")
    gap = (series["minutes"][washin.N_BEFORE - 1], series["minutes"][washin.N_BEFORE])
    ax.axvspan(*gap, color="#999999", alpha=0.25, lw=0)
    high = len(spines) + 0.35
    ax.text(np.mean(gap), high, "Mg\nadded", ha="center", va="center", fontsize=10)
    ax.text(gap[0] / 2, high, "0 Mg", ha="center", va="center", fontweight="bold",
            color=COLOR["0 Mg"], fontsize=12)
    ax.text(42, high, "0.1 mM Mg", ha="center", va="center", fontweight="bold",
            color=COLOR["0.1 mM Mg"], fontsize=12)
    ax.plot([57.5, 57.5], [0, 1 / 3], c=INK, lw=2.5)
    ax.text(58.2, 1 / 6, "+100 %", va="center", fontsize=9.5)
    ax.set(xlabel="minutes", ylim=(-0.6, len(spines) + 0.9), xlim=(-3, 63), yticks=[],
           ylabel="spine number (tdTomato, own median = line)")
    ax.spines["left"].set_visible(False)
    ax = fig.add_subplot(low[1])
    for p in spines.itertuples():
        ax.plot([0, 1], [p.cv_zero, p.cv_mg], c="#b5b5b5", lw=1.2, zorder=1)
    for x, name, period in ((0, "cv_zero", "0 Mg"), (1, "cv_mg", "0.1 mM Mg")):
        ax.scatter(np.full(len(spines), x), spines[name], s=48, c=COLOR[period], ec="white", lw=0.8,
                   zorder=2)
        mean = spines[name].mean()
        ax.plot([x - 0.18, x + 0.18], [mean, mean], c=INK, lw=2.4, zorder=3)
        ax.text(x + (0.22 if x else -0.22), mean, f"{mean:.2f}", va="center",
                ha="left" if x else "right", color=INK, fontweight="bold")
    ax.set_xticks([0, 1], ["0 Mg", "0.1 mM Mg"], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.6, 1.6), ylim=(0, None), ylabel="CV over time (SD / mean)",
           title="One line = one spine;\nblack bar = mean")
    return _save(fig, "result_washin_2025.png")


def fig_extremes(spines: pd.DataFrame, traces: pd.DataFrame) -> Path:
    """Images behind the smallest, median and largest change in each condition."""
    fig = plt.figure(figsize=(13, 14.6))
    blocks = fig.add_gridspec(2, 2, wspace=0.12, hspace=0.16)
    for block, condition in zip(blocks, us.CONDITIONS):
        grid = block.subgridspec(3, 3, wspace=0.04, hspace=0.32)
        d = spines[spines["condition"] == condition].sort_values("single").reset_index(drop=True)
        for row, (k, word) in enumerate(((0, "largest decrease"), (len(d) // 2, "median spine"),
                                         (len(d) - 1, "largest increase"))):
            p = d.loc[k]
            field = us.load_field(p["field_id"])
            t = traces[(traces["field_id"] == p["field_id"]) & (traces["spine"] == p["spine"])
                       & traces["ok"]].sort_values("minute")
            win = t[t["minute"].between(*us.WINDOW_MIN)]
            frames = [t[t["minute"] < 0].iloc[-1], t[t["minute"] > 0].iloc[0],
                      win.iloc[(win["minute"] - 30).abs().argmin()]]
            images = []
            for f in frames:
                index = int(np.abs(field["minutes"] - f["minute"]).argmin())
                x, y = p["x"] + f["dx"], p["y"] + f["dy"]
                images.append((us.focused_image(field["stacks"][index], x, y, p["radius_px"],
                                                int(f["peak_slice"])), x, y))
            top = max(_top(i, x, y, p["radius_px"]) for i, x, y in images)
            for col, (f, (image, x, y)) in enumerate(zip(frames, images)):
                ax = fig.add_subplot(grid[row, col])
                _crop(ax, image, x, y, p["radius_px"], top, COLOR[condition])
                change = 100 * (f["focus"] / frames[0]["focus"] - 1)
                ax.set_title(f"{f['minute']:+.0f} min:  {change:+.0f} %" if col
                             else "last frame before", fontsize=10)
                if col == 0:
                    ax.set_ylabel(f"{word}\n{p['session']}", fontsize=10, color=INK)
                if row == 0 and col == 1:
                    ax.text(0.5, 1.2, condition, transform=ax.transAxes, ha="center",
                            fontsize=13, fontweight="bold")
    return _save(fig, "result_extremes.png")


def fig_first_frame(spines: pd.DataFrame, traces: pd.DataFrame) -> Path:
    """Change in the first frame after the neighbour was uncaged, against the distance."""
    first = us.first_frame(traces.merge(spines[["field_id", "spine"]])).merge(
        spines[["field_id", "spine", "distance_um", "condition"]])
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharex=True, sharey=True)
    for ax, condition in zip(axes, us.CONDITIONS):
        d = first[first["condition"] == condition]
        ax.axhline(0, c=MUTED, lw=1, zorder=0)
        ax.scatter(d["distance_um"], 100 * d["first"], s=36, c=COLOR[condition], alpha=0.75,
                   ec="white", lw=0.8)
        ax.set_title(f"{condition}   n = {len(d)}\nfirst frame at {d['first_min'].median():.0f} min "
                     f"(median)", color=INK)
        ax.set(xlabel="distance from uncaging (µm)", ylim=(-75, 75))
    axes[0].set_ylabel("change in the first frame (%)")
    fig.tight_layout()
    return _save(fig, "result_first_frame.png")


def main() -> dict[str, Path]:
    """Draw all figures and return their paths by file stem."""
    fields, traces, spines = load()
    paths = {}
    for path in (fig_fields(spines), fig_gallery(spines, traces), fig_readout(fields, spines, traces),
                 fig_timecourse(spines, traces), fig_change(spines), fig_extremes(spines, traces),
                 fig_short(spines, traces), fig_first_frame(spines, traces), fig_washin()):
        paths[path.stem] = path
    return paths


if __name__ == "__main__":
    for one in main().values():
        print(one.name, one.stat().st_size)
