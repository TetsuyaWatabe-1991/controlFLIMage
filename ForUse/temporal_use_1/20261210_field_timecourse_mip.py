"""Time course of tdTomato maximum projections for selected high-mag fields.

Each row is one field (series); each column is one z-stack chosen by file number.
All panels in a row share one display range so that brightness changes are visible.

Example:
    python 20261210_field_timecourse_mip.py G:/ImagingData/Tetsuya/20261209/auto1 \
        --field Tln12_pos001_pos1__highmag_5:2,3,4,13 --field cnt_pos003_pos1__highmag_19:2,3,12
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, r"C:\Users\yasudalab\Documents\Tetsuya_GIT\controlFLIMage")
from FLIMageFileReader2 import FileReader  # noqa: E402


def load_mip(path: Path, ch: int) -> tuple[np.ndarray, datetime, bool]:
    """Return (MIP, acquisition time, is_uncaging) for one .flim file."""
    reader = FileReader()
    reader.read_imageFile(str(path), True)
    arr = np.asarray(reader.image)
    img = arr[:, 0, ch].sum(axis=-1).astype(np.float32) / max(1, int(reader.State.Acq.nAveFrame))
    t = datetime.strptime(reader.acqTime[0], "%Y-%m-%dT%H:%M:%S.%f")
    unc = int(reader.State.Acq.nSlices) == 1 and bool(getattr(reader.State.Uncaging, "uncage_whileImage", False))
    return img.max(axis=0), t, unc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--field", action="append", required=True, help="series:num,num,... (file numbers)")
    ap.add_argument("--ch", type=int, default=1, help="Channel index (1 = ch2, tdTomato)")
    ap.add_argument("--labels", default="", help="Comma-separated column labels (optional)")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG path (data-side folder)")
    args = ap.parse_args()

    rows = []
    for spec in args.field:
        series, nums = spec.split(":")
        rows.append((series, [int(n) for n in nums.split(",")]))
    ncol = max(len(n) for _, n in rows)
    labels = [s.strip() for s in args.labels.split(",")] if args.labels else []

    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.6 * ncol, 2.8 * len(rows)), squeeze=False)
    for i, (series, nums) in enumerate(rows):
        mips = [load_mip(args.session / f"{series}_{n:03d}.flim", args.ch) for n in nums]
        ref = np.concatenate([m[0].ravel() for m in mips])
        lo, hi = np.percentile(ref, 0.5), np.percentile(ref, 99.7)
        t0 = mips[0][1]
        for j in range(ncol):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if j >= len(mips):
                ax.axis("off")
                continue
            img, t, unc = mips[j]
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
            hours = (t - t0).total_seconds() / 3600
            head = f"{labels[j]}\n" if i == 0 and j < len(labels) else ""
            ax.set_title(f"{head}{t:%m/%d %H:%M} (+{hours:.1f} h) #{nums[j]:03d}{' UNC' if unc else ''}", fontsize=8)
        axes[i, 0].set_ylabel(series.replace("_pos1__", "\n"), fontsize=8)
    fig.suptitle("tdTomato MIP, same display range within each row", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(args.out)


if __name__ == "__main__":
    main()
