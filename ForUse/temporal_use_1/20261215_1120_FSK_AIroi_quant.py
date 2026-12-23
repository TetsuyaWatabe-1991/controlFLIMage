# %%
"""sLTP summary of 20261120/auto1 (0.1 mM MgCl2 + forskolin 50 uM, well A4) with Sonnet-drawn ROIs.

Notebook (Daily report 20261120): B6 wt slices prepared 2026-10-13 (APV culture), AAV tdTomato +
GCaMP6s on 2026-10-21, E4 MNI buffer with 4 mM Ca, 1 uM TTX, GPT 1 U/ml, Na pyruvate 3 mM,
0.1 mM Mg and 50 uM forskolin.

The session holds two different uncaging protocols, which are never pooled:

* ``FSK_strong`` - 2026-11-20 evening, 280 frames: 30 trains of 10 pulses (30 Hz), one train every
  2.048 s, power 66 %.
* ``FSK_weak``   - 2026-11-21 night, 96 frames: trains of 4 pulses (50 Hz) every 2.048 s, power 46 %.
  30 trains were requested, but the grab ends after 10 of them.

``all_sets`` only exists to hold the per-set review sheet. The two protocols share the group names,
so each set is assigned by its uncaging day.

The session was quantified on a working copy (``SESSION``; .flim files are hard links), because the
original folder holds ROIs of the evening sets that were edited by the experimenter.
Window analysis and dead-frame removal are reused from ``20261215_1119_Mg01_AIroi_quant.py``.
"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "mg01_quant", os.path.join(HERE, "20261215_1119_Mg01_AIroi_quant.py"))
mg01 = importlib.util.module_from_spec(_spec)
sys.modules["mg01_quant"] = mg01
_spec.loader.exec_module(mg01)
base = mg01.base

SESSION = base.RUN_ROOT.replace("\\", "/") + "/session_mirror_20261120_auto1"
mg01.SESSION = SESSION
base.RUN = "sonnet_20261120"
base.SESSION = SESSION
base.OUT_ROOT = os.path.join(base.RUN_ROOT, "ai_roi_quant_20261120")
# Trains are short here (10 or 4 pulses): the uncaging light is gone by frame 18.
mg01.GCAMP_WINDOWS = {n: {"baseline": [0, 16], "response": [18, 20], "time_zero": 15} for n in ("280", "96")}
#: t = 0 of the session: 20261120\20261120_161941_annotated.png (FSK addition time not noted).
base.ACQ_START = "2026-11-20T16:19:41.000"
mg01.HOURS_LABEL = "Hours after the start of the session (2026-11-20 16:19)"
base.CONDITION_PREFIX_MAP = {"pos": "0.1 mM Mg FSK 50uM"}
base.CONDITION_ORDER = ["0.1 mM Mg FSK 50uM"]
base.SHEET_FOR = ("all_sets", "all")
#: Per-set decisions from the review sheet ("Download decisions CSV"); None = not reviewed yet.
base.DECISIONS_CSV = r"\\RY-LAB-WS04\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy\ai_roi_quant_20261120\all_sets_all\set_timeseries\set_decisions_2026-12-16T18-15-03.csv"

ANALYSES = {
    "FSK_strong": (base.AnalysisSpec("FSK_strong", days=["2026-11-20"], prefixes=["pos"]),
                   "20261120 FSK, 30 x 10 pulses (66 %)"),
    "FSK_weak": (base.AnalysisSpec("FSK_weak", days=["2026-11-21"], prefixes=["pos"]),
                 "20261121 night FSK, 10 x 4 pulses (46 %)"),
}
ALL_SETS = base.AnalysisSpec("all_sets", days=["2026-11-20", "2026-11-21"], prefixes=["pos"])

# %%
if __name__ == "__main__":
    for name, (spec, title) in ANALYSES.items():
        # The night sets were almost all aimed at empty space (2 of 15 usable): no statistics there.
        for variant_name in ("all", "confident") if name == "FSK_strong" else ("all",):
            mg01.FIG_TITLE = title
            base.run_variant(spec, variant_name)
            if name == "FSK_strong":
                mg01.persistence(variant_name, name)
    base.run_variant(ALL_SETS, "all")
