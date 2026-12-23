"""Headless RESPAN ROI quantification for one session (no ROI GUI, no viewer).

Same settings as controlFLIMage/gui_roi_analysis/analayze_all_flim_roi_respan.py, but the
FLIM file is given on the command line and the ROI GUI / set review viewer are skipped, so
the run can be started in the background. It writes <session>/combined_df_respan.pkl,
<session>/tif/ and the LTP CSV next to the data.

Example:
    python 20261210_run_respan_quant_20261207.py \
        G:/ImagingData/Tetsuya/20261207/auto1/Tln12_pos001_pos1__highmag_1_002.flim
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(r"C:\Users\yasudalab\Documents\Tetsuya_GIT")
sys.path.insert(0, str(REPO / "controlFLIMage" / "gui_roi_analysis"))
sys.path.insert(0, str(REPO / "controlFLIMage" / "ForUse"))

from gui_roi_respan_seg_masks import run_tiff_uncaging_roi_respan  # noqa: E402
from ltp_group_analysis import GCaMPWindow  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flim_path", help="Any highmag _002.flim of the session")
    ap.add_argument("--time-window", type=float, nargs=2, default=(-40, 60), metavar=("LO", "HI"),
                    help="Minutes from uncaging kept in each set (default -40 60)")
    args = ap.parse_args()

    os.environ.setdefault("MPLBACKEND", "Agg")

    df_path, csv_path = run_tiff_uncaging_roi_respan(
        ch_1or2=2,
        z_plus_minus=1,
        pre_length=3,
        global_align_method="highpass",
        local_align_mode="A",
        local_crop_half_size=60,
        uncaging_frame_num=[33, 34, 35, 36, 55, 80, 96, 144, 264, 280, 304],
        uncaging_roi_keyframe_count=3,
        overwrite_seg_roi_masks=False,
        skip_lifetime_analysis=True,
        uncaging_lifetime_bin_frames=8,
        photon_threshold=15,
        total_photon_threshold=300,
        fast_mode=True,
        spine_roi_source="respan_tracked",
        time_window_min=tuple(args.time_window),
        align_reference="pre1",
        # All these protocols start the first train after 16 frames (header FramesBeforeUncage).
        gcamp_windows={
            96: GCaMPWindow(baseline=(0, 16), response=(18, 20), time_zero=15),
            280: GCaMPWindow(baseline=(0, 16), response=(18, 20), time_zero=15),
            304: GCaMPWindow(baseline=(0, 16), response=(18, 20), time_zero=15),
        },
        reject_sets_without_uncaging=True,
        skip_roi_gui=True,
        flim_path=args.flim_path,
    )
    print("pkl:", df_path)
    print("csv:", csv_path)


if __name__ == "__main__":
    main()
