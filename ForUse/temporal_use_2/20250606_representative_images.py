"""
Representative Ch2 (tdTomato) / GCaMP6s F/F0 image pairs for the 20250606
uncaging titration (control gRNA vs Grin1 gRNA).

Three dendrites per group are picked automatically: the ones whose mean spine
F/F0 (averaged over the four uncaging powers) is closest to the group median,
so the panels are representative rather than hand-picked extremes.

Frames follow flim_analysis_utils.process_flim_image:
  Ch2 (tdTomato) = frame 0, channel 1
  GCaMP F0       = frame 1, channel 0   (pre)
  GCaMP F        = frame 2, channel 0   (uncaging)
  F/F0 map       = median_filter(F, 3) / median_filter(F0, 3), per pixel

Files _001.._004 are the four uncaging powers in ascending order; the mW value
is taken from plot/titration_result.csv so it matches the quantification.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "ForUse"))

from flim_analysis_utils import process_flim_image  # noqa: E402

_DATA_DIR = Path(r"Z:\User-Personal\Tetsuya_Zdrive\Data\inverted_data\20250606")
_CSV_PATH = _DATA_DIR / "plot" / "titration_result.csv"
# Results stay next to the raw data, not in this repository.
_OUTPUT_DIR = _DATA_DIR / "cont_vs_grin1_titration"

CONTROL = "Control gRNA"
GRIN1 = "Grin1 gRNA"

# Which of the four titration files to show. 1 = lowest power (_001).
POWER_INDEX = 2
N_REPRESENTATIVE = 3
CROP_PX = 64  # window around the uncaging spot; 128 px FOV is the full frame
# Scale from 0, not from 1: with vmin=1 the Grin1 panels clip to flat black and
# read as "no data" instead of "small response".
F_F0_VMIN, F_F0_VMAX = 0.0, 8.0
PRE_PHOTON_FLOOR = 3  # mask F/F0 where the baseline is too dim to be meaningful

# Power calibration is not re-derived here: pow_mw_round comes from the CSV.
_POW_SLOPE, _POW_INTCPT = 0.327, 0.1652


def pick_representatives(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-dendrite table, chosen rows) using the median spine F/F0."""
    df = pd.read_csv(csv_path)
    df["cond"] = np.where(
        df["group"].str.lower().str.startswith("cont"), CONTROL, GRIN1
    )
    # File order within a dendrite is ascending uncaging power.
    df["power_rank"] = df.groupby("group").cumcount() + 1

    bydend = df.groupby(["cond", "group"], as_index=False).agg(
        spine_F_F0_mean=("spine_F_F0", "mean")
    )
    chosen = []
    for cond, sub in bydend.groupby("cond"):
        median = sub["spine_F_F0_mean"].median()
        picked = (
            sub.assign(dist=(sub["spine_F_F0_mean"] - median).abs())
            .sort_values(["dist", "group"])
            .head(N_REPRESENTATIVE)
            .sort_values("spine_F_F0_mean")
        )
        picked["group_median"] = median
        chosen.append(picked)
    return df, pd.concat(chosen, ignore_index=True)


def load_panel(group: str, per_file: pd.DataFrame) -> dict:
    """Load the Ch2 and F/F0 maps for one dendrite at POWER_INDEX."""
    row = per_file[
        (per_file["group"] == group) & (per_file["power_rank"] == POWER_INDEX)
    ].iloc[0]
    flim_path = _DATA_DIR / f"{group}_{POWER_INDEX:03d}.flim"
    data = process_flim_image(str(flim_path), _POW_SLOPE, _POW_INTCPT)
    if data is None:
        raise RuntimeError(f"Unsupported frame layout: {flim_path}")

    from scipy.ndimage import median_filter

    gc_pre = median_filter(
        data["imagearray"][1, 0, 0, :, :, :].sum(axis=-1), size=3
    )
    ff0 = np.array(data["GCF_F0"], dtype=float)
    ff0[gc_pre < PRE_PHOTON_FLOOR] = np.nan

    # Pixel size from the scan state, for the scale bar.
    state = data["statedict"]
    um_per_px = (
        state["State.Acq.FOV_default"][0]
        / state["State.Acq.zoom"]
        / state["State.Acq.pixelsPerLine"]
    )
    return {
        "group": group,
        "td": np.array(data["Tdpre"], dtype=float),
        "ff0": ff0,
        "center_x": data["center_x"],
        "center_y": data["center_y"],
        "um_per_px": um_per_px,
        "power_mw": row["pow_mw_round"],
        "spine_F_F0": row["spine_F_F0"],
    }


def crop_window(panel: dict, size: int) -> tuple[slice, slice]:
    """Square window centred on the uncaging spot, clipped to the frame."""
    h, w = panel["td"].shape
    half = size // 2
    cx = int(round(panel["center_x"]))
    cy = int(round(panel["center_y"]))
    x0 = int(np.clip(cx - half, 0, max(w - size, 0)))
    y0 = int(np.clip(cy - half, 0, max(h - size, 0)))
    return slice(y0, min(y0 + size, h)), slice(x0, min(x0 + size, w))


def add_scale_bar(ax, um_per_px: float, length_um: float = 2.0) -> None:
    """Draw the bar inside the image so every panel keeps the same extent."""
    px = length_um / um_per_px
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    width, height = xlim[1] - xlim[0], ylim[0] - ylim[1]
    x0 = xlim[1] - px - 0.07 * width
    y0 = ylim[0] - 0.07 * height
    ax.add_patch(Rectangle((x0, y0), px, 0.022 * height, color="white", lw=0))
    ax.text(
        x0 + px / 2,
        y0 - 0.015 * height,
        f"{length_um:g} µm",
        color="white",
        ha="center",
        va="bottom",
        fontsize=6,
    )


def plot_representatives(panels: dict[str, list[dict]], save_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    conds = [CONTROL, GRIN1]
    n_col = N_REPRESENTATIVE
    fig, axes = plt.subplots(4, n_col, figsize=(2.05 * n_col, 8.4), dpi=200)

    im_ff0 = None
    for block, cond in enumerate(conds):
        for col, panel in enumerate(panels[cond]):
            ys, xs = crop_window(panel, CROP_PX)
            cx = panel["center_x"] - xs.start
            cy = panel["center_y"] - ys.start

            ax_td = axes[block * 2, col]
            td = panel["td"][ys, xs]
            ax_td.imshow(
                td, cmap="gray", vmin=0, vmax=np.percentile(td, 99.5) or 1
            )
            ax_td.plot(cx, cy, "c+", ms=7, mew=1.2)
            ax_td.axis("off")
            ax_td.set_title(
                f"{panel['group']}\nCh2 tdTomato", fontsize=6.5, pad=3
            )
            add_scale_bar(ax_td, panel["um_per_px"])

            ax_ff = axes[block * 2 + 1, col]
            # Pixels below the baseline floor are masked; show them as
            # background, not as white, so they cannot be read as signal.
            cmap = matplotlib.colormaps["inferno"].with_extremes(bad="#101010")
            im_ff0 = ax_ff.imshow(
                panel["ff0"][ys, xs],
                cmap=cmap,
                vmin=F_F0_VMIN,
                vmax=F_F0_VMAX,
            )
            ax_ff.set_facecolor("#101010")
            ax_ff.plot(cx, cy, "c+", ms=7, mew=1.2)
            ax_ff.axis("off")
            ax_ff.set_title(
                f"GCaMP6s $F/F_0$   spine = {panel['spine_F_F0']:.2f}",
                fontsize=6.5,
                pad=3,
            )

        # Row label for this condition.
        axes[block * 2, 0].text(
            -0.12,
            0.5,
            cond,
            transform=axes[block * 2, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#3C5488" if cond == CONTROL else "#E64B35",
        )

    power = panels[CONTROL][0]["power_mw"]
    fig.suptitle(
        "20250606  representative Ch2 / GCaMP6s F/F0 pairs, "
        f"uncaging at {power:g} mW\n"
        "cyan + = uncaging spot; three dendrites per group, closest to the "
        "group median spine F/F0",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.02, 0.05, 1.0, 0.95))

    cax = fig.add_axes((0.30, 0.035, 0.40, 0.012))
    cbar = fig.colorbar(im_ff0, cax=cax, orientation="horizontal")
    cbar.set_label(r"GCaMP6s $F/F_0$", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)

    for ext in ("png", "pdf", "svg"):
        out = save_dir / f"representative_ch2_ff0_pairs.{ext}"
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        print(f"Saved: {out}")
    plt.close(fig)


def main() -> None:
    if not _CSV_PATH.is_file():
        raise FileNotFoundError(_CSV_PATH)
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    per_file, chosen = pick_representatives(_CSV_PATH)
    print(chosen.to_string(index=False))
    chosen.to_csv(_OUTPUT_DIR / "representative_dendrites.csv", index=False)

    panels: dict[str, list[dict]] = {}
    for cond in (CONTROL, GRIN1):
        groups = chosen.loc[chosen["cond"] == cond, "group"].tolist()
        panels[cond] = [load_panel(g, per_file) for g in groups]

    plot_representatives(panels, _OUTPUT_DIR)


if __name__ == "__main__":
    main()
