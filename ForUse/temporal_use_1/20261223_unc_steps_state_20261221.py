"""p063-style state analysis of the 20261221/auto1 repeated-uncaging run.

Same analysis as 20261215_unc_steps_state_analysis.py (notebook Inverted_2PFLIM p063, session
20261214): the whole series of one spine is a single set with one circle ROI, each step gets a
transient and a sustained plateau measured against the spine BEFORE the first train, and the
number of separable levels per spine is counted with a Bonferroni correction over all plateau
pairs. The other tracked spines of the same fields, never uncaged, are the drift control.

This run differs from 20261214 in two ways that matter here:

* the schedule is 4, 4, 4, 4, 30, 30, 30 pulses instead of 1, 2, 4, 8, 16, 32, so there are seven
  steps (eight plateaus with the pre) and the step/level colour lists must be longer,
* seven of the fields were already uncaged once in the capped run of 2026-12-21, so their step 1
  is not their first uncaging; they are marked in ``prior_uncaging.csv`` and can be dropped.

The example spines are chosen from the data instead of being named, because the 20261214 names do
not exist here.

    python 20261223_unc_steps_state_20261221.py
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
SESSION = Path(r"G:/ImagingData/Tetsuya/20261221/auto1")
RUN_DIR = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/sonnet_20261221_wholeseries")
#: Fields uncaged once in the capped run of 2026-12-21 before this series started.
CAPPED_RUN_END = pd.Timestamp("2026-12-21T20:26:45")


def load_base():
    """The 20261214 analysis module, with this session's paths and longer colour lists."""
    path = HERE / "20261215_unc_steps_state_analysis.py"
    spec = importlib.util.spec_from_file_location("unc_steps_state_base", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["unc_steps_state_base"] = m
    spec.loader.exec_module(m)
    m.SESSION = SESSION
    m.RUN_DIR = RUN_DIR
    m.OUT = SESSION / "unc_steps_analysis"
    # seven steps and up to eight plateaus: the 20261214 lists hold six and four
    m.STEP_BLUES = [plt.cm.Blues(x) for x in (0.30, 0.42, 0.54, 0.66, 0.78, 0.88, 0.97)]
    m.LEVEL_BLUES = [plt.cm.Blues(x) for x in (0.35, 0.50, 0.62, 0.74, 0.84, 0.92, 0.98, 1.0)]
    return m


#: Per-set table of the capped runs, which records for every uncaged spine which run it belongs to.
CAPPED_SETS = Path(r"G:/ImagingData/Tetsuya/_analysis/roi_failure_taxonomy/ai_roi_quant_20261221"
                   r"/capped_by_run_all/per_set_delta.csv")


def prior_uncaging(session: Path = SESSION) -> pd.DataFrame:
    """Per field of the step series: was it already uncaged in the capped run of 2026-12-21?

    Read from the capped-run quantification, which lists every spine uncaged in capped_1221 and
    capped_1222 by field, rather than guessed from file names.
    """
    capped = pd.read_csv(CAPPED_SETS)
    before = set(capped.loc[capped["unc_day"] == "capped_1221", "group"].str.rstrip("_"))
    rows = []
    for csv in sorted(glob.glob(str(session / "*" / "uncaging_steps.csv"))):
        field = os.path.basename(os.path.dirname(csv))
        steps = pd.read_csv(csv)
        rows.append(dict(field=field,
                         first_step=pd.to_datetime(steps["datetime"]).min(),
                         n_steps=len(steps),
                         uncaged_in_capped_run=field in before))
    out = pd.DataFrame(rows).sort_values("field").reset_index(drop=True)
    return out


def main() -> None:
    m = load_base()
    m.OUT.mkdir(parents=True, exist_ok=True)
    prior = prior_uncaging()
    prior.to_csv(m.OUT / "prior_uncaging.csv", index=False)
    print(prior.to_string(index=False), flush=True)
    m.run()


if __name__ == "__main__":
    main()
