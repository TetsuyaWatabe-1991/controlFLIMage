# %%
"""Intensity summary of 20260925/auto1, 20261030/auto1 and 20261030/auto2 with Sonnet-drawn ROIs.

Same pipeline as ``20261210_1031_1102_AIroi_quant_summary.py`` (``all`` and ``confident``
variants per session); only the run list and the output folder differ.

* 20260925/auto1 has no RESPAN tracking queue, so its Sonnet runs started from the automatic
  Spine masks of the session (``prepare --prefill-from-session``). It is a TTL z-stack session
  (about 1 um image offset), so uncaging was often off target.
* 20261030: the U6cnt_ (auto2) and auto1 slices carry a control gRNA (AAV FX-tdTomato-U6-cont); the
  experimenter asked to leave control-gRNA slices out, so U6cnt_ is excluded from auto2.
* Drug wells are Plate 1 of the Cayman Kinase Screening Library (item 10505): A3 Doramapimod (p38), A4 Erlotinib (EGFR),
  A6 Phthalazinone pyrazole (Aurora A), A8 Torin 1 (mTOR).

The merged files and plots are written to the data side (``OUT_ROOT``); the original session
folders are only read.
"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

_spec = importlib.util.spec_from_file_location(
    "ai_roi_quant_1031_1102", os.path.join(HERE, "20261210_1031_1102_AIroi_quant_summary.py")
)
base = importlib.util.module_from_spec(_spec)
sys.modules["ai_roi_quant_1031_1102"] = base
_spec.loader.exec_module(base)

RunSpec = base.RunSpec
OUT_ROOT = os.path.join(base.RUN_ROOT, "ai_roi_quant_0925_1030")

RUNS: list[RunSpec] = [
    RunSpec(
        name="20260925_auto1",
        run="sonnet_20260925",
        acquisition_start_datetime_str="2026-09-25T14:30:00.000",
        condition_prefix_map={"DMSO_": "DMSO", "A4_": "Erlotinib (A4)", "A6_": "Phthalazinone pyrazole (A6)"},
        condition_order=["DMSO", "Erlotinib (A4)", "Phthalazinone pyrazole (A6)"],
    ),
    RunSpec(
        name="20261030_auto1",
        run="sonnet_20261030a1",
        acquisition_start_datetime_str="2026-10-30T11:00:00.000",
        condition_prefix_map={"": "cnt_gRNA"},
        condition_order=["cnt_gRNA"],
    ),
    RunSpec(
        name="20261030_auto2",
        run="sonnet_20261030a2",
        acquisition_start_datetime_str="2026-10-30T18:40:00.000",
        condition_prefix_map={"DMSO_": "DMSO", "A3_": "Doramapimod (A3)", "A8_": "Torin 1 (A8)"},
        condition_order=["DMSO", "Doramapimod (A3)", "Torin 1 (A8)"],
        # U6cnt_ = Cas9 slice with AAV FX-tdTomato-U6-cont (control gRNA, no drug); left out on request.
        exclude_prefixes=("U6cnt_",),
    ),
]


# %%
if __name__ == "__main__":
    base.OUT_ROOT = OUT_ROOT  # run_variant writes below base.OUT_ROOT
    only_run: str | None = None  # e.g. "20261030_auto2"
    for run_spec in RUNS:
        if only_run is not None and run_spec.name != only_run:
            continue
        for variant_name in ("all", "confident"):
            base.run_variant(run_spec, variant_name)
