"""Night-vs-morning maximum-projection comparison for an imaging session.

For every high-magnification field that was imaged both in the evening
(first z-stack after the low-mag assignment acquisition) and again on the
next morning, this script makes side-by-side tdTomato (channel 2) maximum
intensity projections so that dendrite health (beading / blebbing) can be
compared on the same field. It also makes the same comparison for the
low-magnification stacks, and a table of acquisition times.

Outputs are written next to the data (default: ``<session>/note_<date>/``),
never next to this script.

Example:
    python 20261210_night_vs_morning_mip.py G:/ImagingData/Tetsuya/20261209/auto1 \
        --morning-after 2026-12-10T09:00
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, r"C:\Users\yasudalab\Documents\Tetsuya_GIT\controlFLIMage")
from FLIMageFileReader2 import FileReader  # noqa: E402

FILE_RE = re.compile(r"^(?P<series>(?P<lowmag>(?:cnt|Tln12)_pos\d{3}_pos1)(?:__highmag_(?P<hm>\d+))?)_(?P<num>\d{3})\.flim$")


def read_header(path: str) -> dict:
    """Read acquisition time and stack layout from a .flim header."""
    reader = FileReader()
    reader.read_imageFile(path, False)
    acq = reader.State.Acq
    return {
        "path": path,
        "time": datetime.strptime(reader.acqTime[0], "%Y-%m-%dT%H:%M:%S.%f"),
        "n_slices": int(acq.nSlices),
        "zoom": float(acq.zoom),
        "uncaging": bool(getattr(reader.State.Uncaging, "uncage_whileImage", False)) and int(acq.nSlices) == 1,
    }


def mip(path: str, ch: int) -> np.ndarray:
    """Return the maximum intensity projection (Y, X) of one channel, per-frame normalised."""
    reader = FileReader()
    reader.read_imageFile(path, True)
    arr = np.asarray(reader.image)  # (Z, T, C, Y, X, tau)
    intensity = arr[:, 0, ch].sum(axis=-1).astype(np.float32) / max(1, int(reader.State.Acq.nAveFrame))
    return intensity.max(axis=0)


def resize_to(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize so that images of different resolution can share a panel."""
    if img.shape == shape:
        return img
    yy = (np.arange(shape[0]) * img.shape[0] / shape[0]).astype(int)
    xx = (np.arange(shape[1]) * img.shape[1] / shape[1]).astype(int)
    return img[np.ix_(yy, xx)]


def pair_limits(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Shared display range for a night/morning pair (0.5-99.7 percentile of both)."""
    both = np.concatenate([a.ravel(), b.ravel()])
    return float(np.percentile(both, 0.5)), float(np.percentile(both, 99.7))


def collect(session: Path) -> dict[str, list[dict]]:
    """Group the z-stack files (not uncaging frames) of a session by series."""
    series: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(glob.glob(str(session / "*.flim"))):
        name = os.path.basename(path)
        m = FILE_RE.match(name)
        if not m:
            continue  # skips for_align_* and other helper files
        info = read_header(path)
        info.update(series=m["series"], lowmag=m["lowmag"], hm=m["hm"], num=int(m["num"]))
        series[m["series"]].append(info)
    for items in series.values():
        items.sort(key=lambda d: d["time"])
    return series


def pick_pair(items: list[dict], morning_after: datetime) -> tuple[dict, dict] | None:
    """Evening reference stack and the first morning z-stack (before any morning uncaging)."""
    stacks = [d for d in items if not d["uncaging"]]
    night = [d for d in stacks if d["time"] < morning_after]
    morning = [d for d in stacks if d["time"] >= morning_after]
    if not night or not morning:
        return None
    return night[0], morning[0]


def fmt(t: datetime) -> str:
    return t.strftime("%m/%d %H:%M")


def plot_lowmag(series, morning_after, ch, out_dir: Path, tag: str) -> list[str]:
    lowmags = sorted(k for k in series if "__highmag" not in k)
    pairs = [(k, pick_pair(series[k], morning_after)) for k in lowmags]
    pairs = [(k, p) for k, p in pairs if p]
    if not pairs:
        return []
    fig, axes = plt.subplots(2, len(pairs), figsize=(2.6 * len(pairs), 5.6), squeeze=False)
    for j, (name, (n, m)) in enumerate(pairs):
        a, b = mip(n["path"], ch), mip(m["path"], ch)
        b = resize_to(b, a.shape)
        lo, hi = pair_limits(a, b)
        for i, (img, info) in enumerate(((a, n), (b, m))):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{name}\n{fmt(info['time'])}", fontsize=8)
            else:
                ax.set_xlabel(fmt(info["time"]), fontsize=8)
    axes[0, 0].set_ylabel("Evening", fontsize=10)
    axes[1, 0].set_ylabel("Next morning", fontsize=10)
    fig.suptitle(f"{tag} low-mag tdTomato MIP (zoom 2), same display range per column", fontsize=10)
    fig.tight_layout()
    out = out_dir / f"{tag}_lowmag_evening_vs_morning.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return [str(out)]


def plot_highmag(series, morning_after, ch, out_dir: Path, tag: str) -> list[str]:
    by_lowmag: dict[str, list] = defaultdict(list)
    for key, items in series.items():
        if "__highmag" not in key:
            continue
        pair = pick_pair(items, morning_after)
        if pair:
            n_unc = sum(d["uncaging"] for d in items if d["time"] >= morning_after)
            by_lowmag[items[0]["lowmag"]].append((int(items[0]["hm"]), key, pair, n_unc))
    outs = []
    for lowmag, fields in sorted(by_lowmag.items()):
        fields.sort()
        ncol = len(fields)
        fig, axes = plt.subplots(2, ncol, figsize=(2.4 * ncol, 5.2), squeeze=False)
        for j, (hm, key, (n, m), n_unc) in enumerate(fields):
            a, b = mip(n["path"], ch), mip(m["path"], ch)
            lo, hi = pair_limits(a, b)
            for i, (img, info) in enumerate(((a, n), (b, m))):
                ax = axes[i, j]
                ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
                ax.set_xticks([]), ax.set_yticks([])
                stamp = f"{fmt(info['time'])} #{info['num']:03d}"
                if i == 0:
                    tag_unc = " (uncaged later)" if n_unc else ""
                    ax.set_title(f"highmag_{hm}{tag_unc}\n{stamp}", fontsize=8)
                else:
                    ax.set_xlabel(stamp, fontsize=8)
        axes[0, 0].set_ylabel("Evening", fontsize=10)
        axes[1, 0].set_ylabel("Next morning", fontsize=10)
        fig.suptitle(f"{tag} {lowmag} high-mag tdTomato MIP (zoom 15, 11 slices)", fontsize=10)
        fig.tight_layout()
        out = out_dir / f"{tag}_{lowmag}_highmag_evening_vs_morning.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        outs.append(str(out))
    return outs


def write_table(series, morning_after, out_dir: Path, tag: str) -> str:
    out = out_dir / f"{tag}_series_times.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "n_stacks", "n_uncaging", "first", "last", "n_after_morning_cutoff"])
        for key, items in sorted(series.items()):
            w.writerow([
                key,
                sum(not d["uncaging"] for d in items),
                sum(d["uncaging"] for d in items),
                items[0]["time"].isoformat(timespec="seconds"),
                items[-1]["time"].isoformat(timespec="seconds"),
                sum(d["time"] >= morning_after for d in items),
            ])
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="Session folder holding the .flim files")
    ap.add_argument("--morning-after", required=True, help="ISO time; stacks from then on count as 'morning'")
    ap.add_argument("--ch", type=int, default=1, help="Channel index (1 = ch2, tdTomato)")
    ap.add_argument("--tag", default=None, help="File-name prefix (default: session date)")
    ap.add_argument("--out", type=Path, default=None, help="Output folder (default: <session>/note_<date>)")
    args = ap.parse_args()

    session = args.session
    date = session.parent.name
    tag = args.tag or date
    out_dir = args.out or (session / f"note_{date}")
    out_dir.mkdir(parents=True, exist_ok=True)
    morning_after = datetime.fromisoformat(args.morning_after)

    series = collect(session)
    print("series:", len(series))
    print(write_table(series, morning_after, out_dir, tag))
    for p in plot_lowmag(series, morning_after, args.ch, out_dir, tag):
        print(p)
    for p in plot_highmag(series, morning_after, args.ch, out_dir, tag):
        print(p)


if __name__ == "__main__":
    main()
