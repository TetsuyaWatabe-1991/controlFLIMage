# -*- coding: utf-8 -*-
"""Audit every uncaging grab of a session for parameters that were never applied.

FLIMage sometimes starts an uncaging grab before the State.Uncaging block has been
applied, so the grab records Power=0 and nPulses=0 and delivers no pulse. The
acquisition then continues silently with no induction for that spine.

On 2026-11-30 the header test used here agreed with the uncaging flashes visible in
the images for all 110 uncaging grabs (49 delivered, 61 not), which is why this audit
reads headers only and never loads pixel data.

The uncaging grabs are taken from the session's ``combined_df_respan.pkl`` (rows whose
``uncaging_frame`` is True), so a session must have been prepped before it is audited.

Usage::

    python uncaging_audit.py --session G:\\ImagingData\\Tetsuya\\20261128\\auto1
    python uncaging_audit.py --self-test
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PARAM_KEYS = ("Power", "nPulses", "pulseWidth", "trainRepeat")


def uncaging_files(session: Path) -> pd.DataFrame:
    """Return one row per uncaging grab of a session.

    Parameters
    ----------
    session : pathlib.Path
        Session folder holding ``combined_df_respan.pkl``.

    Returns
    -------
    pandas.DataFrame
        Columns ``group``, ``set_label``, ``file_path``, ``file``.

    Raises
    ------
    FileNotFoundError
        If the session has no ``combined_df_respan.pkl``.
    """
    pkl = session / "combined_df_respan.pkl"
    if not pkl.is_file():
        raise FileNotFoundError(f"{pkl} missing: prep the session first")
    df = pd.read_pickle(pkl)
    unc = df[df["uncaging_frame"].astype(bool)][["group", "nth_set_label", "file_path"]].copy()
    unc = unc.rename(columns={"nth_set_label": "set_label"})
    unc["file"] = unc["file_path"].map(lambda p: os.path.basename(str(p)))
    return unc.drop_duplicates(["group", "set_label"]).reset_index(drop=True)


def audit_row(file_path: str) -> dict:
    """Read one uncaging grab's header and report whether a pulse could be delivered.

    Parameters
    ----------
    file_path : str
        Path of the uncaging ``.flim`` file.

    Returns
    -------
    dict
        ``delivered``, ``reason`` and the four State.Uncaging parameters, plus
        ``uncage_whileImage``. Values are None when the header cannot be read.
    """
    from flim_header_check import read_header, uncaging_pulse_delivered

    delivered, reason = uncaging_pulse_delivered(file_path)
    row: dict = {"delivered": delivered, "reason": reason}
    try:
        unc = read_header(file_path).State.Uncaging
    except Exception as exc:  # noqa: BLE001
        row["header_error"] = repr(exc)
        row.update({f"unc_{k}": None for k in PARAM_KEYS})
        row["unc_whileImage"] = None
        return row
    row["header_error"] = ""
    for key in PARAM_KEYS:
        row[f"unc_{key}"] = getattr(unc, key, None)
    row["unc_whileImage"] = bool(getattr(unc, "uncage_whileImage", False))
    return row


def audit_session(session: Path) -> pd.DataFrame:
    """Audit every uncaging grab of one session.

    Returns
    -------
    pandas.DataFrame
        The table from :func:`uncaging_files` with the columns of :func:`audit_row`.
    """
    base = uncaging_files(session)
    rows = []
    for i, r in enumerate(base.itertuples(index=False), 1):
        rows.append(audit_row(str(r.file_path)))
        if i % 20 == 0:
            print(f"  {i}/{len(base)} grabs read", flush=True)
    return pd.concat([base.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def summarize(audit: pd.DataFrame) -> pd.DataFrame:
    """Per-group counts of delivered and undelivered uncaging grabs."""
    out = audit.copy()
    out["grp"] = out["group"].astype(str).str.split("_").str[0]
    g = out.groupby("grp")["delivered"]
    return pd.DataFrame({"n": g.size(), "delivered": g.sum()}).assign(
        rate=lambda x: (x["delivered"] / x["n"]).round(3)
    )


def _self_test() -> int:
    """Headless checks of the pure helpers. Returns a process exit code."""
    failures: list[str] = []
    n = 0

    def check(name: str, cond: bool) -> None:
        nonlocal n
        n += 1
        if not cond:
            failures.append(name)

    audit = pd.DataFrame(
        {
            "group": ["cnt_pos1_", "cnt_pos1_", "grin1_pos1_", "grin1_pos1_", "camkii_pos1_"],
            "set_label": [0.0, 1.0, 0.0, 1.0, 0.0],
            "delivered": [True, False, False, False, True],
        }
    )
    s = summarize(audit)
    check("summarize counts rows per group", list(s["n"]) == [1, 2, 2])
    check("summarize counts delivered", list(s["delivered"]) == [1, 1, 0])
    check("summarize rate", list(s["rate"]) == [1.0, 0.5, 0.0])
    check("summarize index", list(s.index) == ["camkii", "cnt", "grin1"])

    missing = audit_row("this_file_does_not_exist.flim")
    check("missing file is not delivered", missing["delivered"] is False)
    check("missing file gives a reason", "missing" in missing["reason"])

    for name in failures:
        print(f"FAIL: {name}")
    print(f"self-test: {n - len(failures)}/{n} checks passed")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", help="session folder, e.g. G:\\ImagingData\\Tetsuya\\20261128\\auto1")
    parser.add_argument(
        "--out",
        default=None,
        help="output folder; defaults to <session>/uncaging_audit (next to the data)",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.session:
        parser.error("--session is required unless --self-test is given")

    session = Path(args.session)
    out_dir = Path(args.out) if args.out else session / "uncaging_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = audit_session(session)
    audit.to_csv(out_dir / "uncaging_audit.csv", index=False)

    n = len(audit)
    ok = int(audit["delivered"].sum())
    print(f"session: {session}")
    print(f"out:     {out_dir / 'uncaging_audit.csv'}")
    print(f"uncaging grabs: {n}, delivered {ok}, NOT delivered {n - ok}")
    print(summarize(audit).to_string())
    if n - ok:
        print("\nreasons for the undelivered grabs:")
        print(audit.loc[~audit["delivered"], "reason"].value_counts().head(10).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
