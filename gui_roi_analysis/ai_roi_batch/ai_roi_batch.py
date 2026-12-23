"""Resumable batch runs in which AI sub-agents redraw Spine/Shaft ROIs through the set review API.

The original session is only read. Every batch is a sandbox copy of a few sets (no before_align TIFF):
the Spine ROI is reset to the automatic prefill, human Spine masks go to ``<out>/manual_reference/``,
human reject decisions are recorded in ``<batch>/batch_sets.csv`` and hidden from the AI.

A batch is DONE when ``<out>/agent_reports/<batch>.md`` exists (the agent writes it as its last step).
A batch with API log rows but no report is PARTIAL: reset it and run it again.

Subcommands:
    prepare  --session S --out O [--exclude-selection CSV ...] [--batch-size 5] [--seed N]
             Pick every set of S not in the given selections, write O/selection.csv (with batch names),
             build all missing batch sandboxes. Safe to re-run: existing batches are kept.
    status   --out O             Table of batches: done / partial / pending (+ per-set progress).
    reset    --out O --batch B   Delete batch B (sandbox, log, report, PNGs) and rebuild it from the session.
    serve    --out O [--batches B ...] [--port-base 8851]
             Start one headless API server per batch (default: every batch not done) in the background.
    stop     --out O             Stop the API servers started by serve.
    prompt   --out O --batch B   Print the filled sub-agent prompt for batch B.
    collect  --out O             Concatenate batch_sets.csv files to O/human_rejects.csv (report input).
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GUI_DIR = HERE.parent
TEMPLATE = HERE / "prompt_template.txt"
PORTS_FILE = "api_ports.json"
#: Seconds to wait for a review API server to accept connections. Overridable so tests
#: do not have to sit through the production wait.
SERVE_TIMEOUT_ENV = "AI_ROI_SERVE_TIMEOUT_SEC"
LOG_NAME = "set_review_api_log.csv"
#: Image tiles in the view the agent is served. The panel's own default (18) is filled by
#: the frames inside its 35 min priority window, so in a ~70 min session the agent never
#: sees the second half of the time course and cannot notice an ROI that has left the
#: spine there (20261119 / 20261120). 36 tiles cover both halves.
SERVE_REVIEW_FRAMES = 36


# --------------------------------------------------------------------------- pure helpers
def batch_name(i: int) -> str:
    """1-based batch index -> 'batch_01'."""
    return f"batch_{i:02d}"


def assign_batches(sets: list[tuple[str, float]], batch_size: int) -> pd.DataFrame:
    """Split (group, set_label) pairs, in order, into batches of batch_size."""
    rows = [dict(batch=batch_name(k // batch_size + 1), group=g, set_label=float(s)) for k, (g, s) in enumerate(sets)]
    return pd.DataFrame(rows, columns=["batch", "group", "set_label"])


def set_finished(log: pd.DataFrame, group: str, set_label: float, rejected_flag: bool) -> bool:
    """A set is finished when it was rejected, or got both a Spine circle and a Shaft rectangle."""
    if rejected_flag:
        return True
    if log is None or not len(log):
        return False
    lg = log[(log["group"] == group) & (log["set_label"].astype(float) == float(set_label))]
    return bool((lg["action"] == "set_circle").any() and (lg["action"] == "set_rectangle").any())


def batch_state(report_exists: bool, n_log_rows: int, n_finished: int, n_sets: int) -> str:
    """done / finished_no_report / partial / pending."""
    if report_exists:
        return "done"
    if n_sets and n_finished == n_sets:
        return "finished_no_report"
    return "partial" if n_log_rows else "pending"


def fill_prompt(template: str, port: int, batch: str, out: Path, n_sets: int) -> str:
    """Fill the sub-agent prompt template."""
    return (template.replace("{PORT}", str(port)).replace("{BATCH}", batch)
            .replace("{TOOLDIR}", HERE.as_posix()).replace("{PNGDIR}", (out / "agent_png" / batch).as_posix())
            .replace("{REPORT}", (out / "agent_reports" / f"{batch}.md").as_posix())
            .replace("{NSETS}", str(n_sets)).replace("{LASTIDX}", str(n_sets - 1)))


# --------------------------------------------------------------------------- session access
def _norm_path(path: str) -> str:
    """Backslash-separated, case-folded form of a Windows path for comparison."""
    return path.replace("/", "\\").rstrip("\\").lower()


@functools.lru_cache(maxsize=None)
def _same_dir(a: str, b: str) -> bool:
    """True when two directory strings name the same folder.

    Compares the normalised strings first, then the file system (``os.path.samefile``), so a mapped
    drive and its UNC form (``G:\\ImagingData`` vs ``\\\\RY-LAB-WS04\\ImagingData``) are recognised.
    """
    if _norm_path(a) == _norm_path(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _in_dir(value: str, folder: str | Path) -> bool:
    """True when ``value`` is a file directly inside ``folder`` (any separator style, drive alias)."""
    parent = value.replace("/", "\\").rsplit("\\", 1)[0]
    return _same_dir(parent, str(folder))


def redirect_path(value: object, src_dir: str | Path, dst_dir: str | Path) -> object:
    """Point a file inside ``src_dir`` to the same file name under ``dst_dir``.

    Session pickles store paths in several styles: backslashes, mixed separators
    (``G:/x/auto1\\tif\\a.tif``) or the UNC form of the mapped drive
    (``\\\\RY-LAB-WS04\\ImagingData\\...``). Non-strings and other paths are returned unchanged.
    """
    if not isinstance(value, str) or not _in_dir(value, src_dir):
        return value
    return str(Path(dst_dir) / value.replace("/", "\\").rsplit("\\", 1)[1])


def paths_inside(df: pd.DataFrame, folder: str | Path) -> list[str]:
    """String values of ``df`` naming files directly inside ``folder`` (any style)."""
    hits: list[str] = []
    for col in df.columns:
        if df[col].dtype == object:
            hits += [v for v in df[col].dropna() if isinstance(v, str) and ("\\" in v or "/" in v) and _in_dir(v, folder)]
    return hits


def _session_sets(session: Path) -> list[tuple[str, float]]:
    df = pd.read_pickle(session / "combined_df_respan.pkl")
    df = df[df["nth_set_label"] != -1]
    seen = []
    for g, s in zip(df["group"], df["nth_set_label"]):
        key = (str(g), float(s))
        if key not in seen:
            seen.append(key)
    return seen


def _build_batches(session: Path, out: Path, sel: pd.DataFrame, only: set[str] | None = None,
                   session_prefill: bool = False) -> None:
    """Build sandboxes for the batches in sel that do not exist yet (or only those in `only`).

    A set whose RESPAN-tracked prefill cannot be rebuilt is skipped (and listed in
    skipped_no_prefill.csv), unless ``session_prefill``: then it keeps the Spine mask the
    session already holds. Use that only for sessions whose masks were never edited by hand.
    """
    sys.path.insert(0, str(GUI_DIR / "roi_align_qc"))
    sys.path.insert(0, str(GUI_DIR))
    import tifffile
    import classify_manual_roi_edits as c

    todo = [b for b in sel["batch"].unique() if (only is None or b in only) and not (out / b).exists()]
    if not todo:
        print("no batch to build")
        return
    wanted = {(g, float(s)) for b, g, s in sel[sel["batch"].isin(todo)][["batch", "group", "set_label"]].itertuples(index=False)}
    info = {}
    for grp, sl, sdf, tiff, records in c.iter_session_sets(session):
        if (grp, float(sl)) in wanted:
            info[(grp, float(sl))] = (sdf, tiff, records)
    df = pd.read_pickle(session / "combined_df_respan.pkl")
    src_tif = session / "tif"
    (out / "manual_reference").mkdir(parents=True, exist_ok=True)
    for b in todo:
        D = out / b
        part = sel[sel["batch"] == b]
        batch = [(str(g), float(s)) for g, s in zip(part["group"], part["set_label"])]
        tmp = out / f".{b}_building"
        if tmp.exists():
            shutil.rmtree(tmp)
        (tmp / "tif").mkdir(parents=True)
        groups = {g for g, _ in batch}
        keep = df.apply(lambda r: (r.group, float(r.nth_set_label)) in batch
                        or (r.group in groups and r.nth_set_label == -1), axis=1)
        sub = df[keep].copy()
        for col in sub.columns:
            if sub[col].dtype == object:
                sub[col] = sub[col].map(lambda v: redirect_path(v, src_tif, D / "tif"))
        leaks = paths_inside(sub, src_tif)  # .flim paths may stay: only tif/ is written
        if leaks:  # the API would write into the original session: never build such a sandbox
            shutil.rmtree(tmp)
            raise RuntimeError(f"{b}: {len(leaks)} paths still point into {src_tif}, e.g. {leaks[0]}")
        rows, skipped = [], []
        for g, sl in batch:
            prefix = f"{g}_{sl:.1f}_"
            m = sub["group"].eq(g) & sub["nth_set_label"].eq(sl)
            rb = meta = tiff = None
            if (g, sl) in info:
                sdf, tiff, records = info[(g, sl)]
                if tiff is None:
                    # iter_session_sets yields tiff=None when no aligned TIFF was written for
                    # the set (e.g. the acquisition was auto-rejected before alignment), so
                    # there is no image for the AI to work on.
                    print(f"  SKIP {g} {sl:g}: no aligned tiff in the session", flush=True)
                    skipped.append(dict(session=str(session), batch=b, group=g, set_label=sl,
                                        reason="no_aligned_tiff"))
                    sub = sub[~m]
                    continue
                meta_p = tiff.with_name(f"{tiff.stem}_Spine_roi_mask_source.json")
                meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
                rb = c.rebuild_set(sdf, records, session, tiff, source=meta.get("source"))
                if "stack" not in rb and session_prefill:  # caller vouched the session masks are automatic
                    print(f"  {g} {sl:g}: prefill from session mask ({rb.get('error', 'unknown')})", flush=True)
                    rb = None
                elif "stack" not in rb:  # no automatic prefill: the AI would start from the human ROI
                    print(f"  SKIP {g} {sl:g}: prefill not rebuilt ({rb.get('error', 'unknown')})", flush=True)
                    skipped.append(dict(session=str(session), batch=b, group=g, set_label=sl,
                                        reason=rb.get("error", "unknown")))
                    sub = sub[~m]
                    continue
            human_rej = bool(glob.glob(str(session / "tif" / (prefix + "*_rejected.flag"))))
            if "reject" in sub.columns:
                orig = pd.to_numeric(df.loc[df["group"].eq(g) & df["nth_set_label"].eq(sl), "reject"], errors="coerce")
                human_rej = human_rej or bool(orig.fillna(0).ge(1).any())
                sub.loc[m, "reject"] = 0
            for f in glob.glob(str(session / "tif" / (prefix + "*"))):
                name = os.path.basename(f)
                if name.endswith("_before_align_full.tif") or name.endswith("_rejected.flag") or ".bak" in name:
                    continue
                shutil.copy2(f, tmp / "tif" / name)
            exact = None
            if rb is None and tiff is not None:  # session prefill: keep a copy as the reference
                cur = tmp / "tif" / f"{tiff.stem}_Spine_roi_mask.tif"
                ref = out / "manual_reference" / f"{tiff.stem}_Spine_roi_mask_manual_reference.tif"
                if cur.exists() and not ref.exists():
                    shutil.copy2(cur, ref)
            elif rb is not None:
                exact = rb.get("sha") == meta.get("sha1")
                dst = tmp / "tif" / f"{tiff.stem}_Spine_roi_mask.tif"
                ref = out / "manual_reference" / f"{tiff.stem}_Spine_roi_mask_manual_reference.tif"
                if dst.exists() and not ref.exists():
                    shutil.copy2(dst, ref)
                tifffile.imwrite(dst, (rb["stack"] > 0).astype("uint8"), photometric="minisblack")
            if tiff is None:
                print(f"  WARNING {g} {sl:g}: not found by iter_session_sets; Spine ROI left as in the session")
            rows.append(dict(batch=b, group=g, set_label=sl, human_reject=human_rej, prefill_exact=exact,
                             prefill_source="tracked" if rb is not None else "session"))
        if skipped:  # keep selection.csv in step with what the batches really hold
            sk = out / "skipped_no_prefill.csv"
            parts = ([pd.read_csv(sk)] if sk.exists() else []) + [pd.DataFrame(skipped)]
            pd.concat(parts, ignore_index=True).to_csv(sk, index=False)
            drop = {(r["group"], r["set_label"]) for r in skipped}
            sel_now = pd.read_csv(out / "selection.csv")
            sel_now = sel_now[~sel_now.apply(lambda r: (r["group"], float(r["set_label"])) in drop, axis=1)]
            sel_now.to_csv(out / "selection.csv", index=False)
        sub.to_pickle(tmp / "combined_df_respan.pkl")
        pd.DataFrame(rows).to_csv(tmp / "batch_sets.csv", index=False)
        for attempt in range(10):  # a batch folder only appears when it is complete
            try:
                tmp.rename(D)
                break
            except PermissionError:  # a scanner or indexer briefly holding a fresh file
                if attempt == 9:
                    raise
                time.sleep(2)
        print(D.name, [f"{g} {s:g}" for g, s in batch], flush=True)


# --------------------------------------------------------------------------- subcommands
def cmd_prepare(a: argparse.Namespace) -> None:
    out, session = Path(a.out), Path(a.session)
    out.mkdir(parents=True, exist_ok=True)
    sel_path = out / "selection.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
        print(f"using existing {sel_path} ({len(sel)} sets)")
    else:
        done = set()
        for p in a.exclude_selection or []:
            d = pd.read_csv(p)
            done |= {(str(g), float(s)) for g, s in zip(d["group"], d["set_label"])}
        rest = [k for k in _session_sets(session) if k not in done]
        rest = pd.DataFrame(rest, columns=["group", "set_label"]).sample(frac=1, random_state=a.seed)
        sel = assign_batches(list(zip(rest["group"], rest["set_label"])), a.batch_size)
        sel.insert(0, "session", str(session))
        sel.to_csv(sel_path, index=False)
        print(f"wrote {sel_path}: {len(sel)} sets in {sel['batch'].nunique()} batches")
    write_run_config(out, prefill_from_session=bool(a.prefill_from_session))
    _build_batches(session, out, sel, session_prefill=a.prefill_from_session)


def _status_table(out: Path) -> pd.DataFrame:
    sel = pd.read_csv(out / "selection.csv")
    rows = []
    for b, part in sel.groupby("batch"):
        D = out / b
        log = pd.read_csv(D / LOG_NAME) if (D / LOG_NAME).exists() else None
        n_fin = 0
        for g, s in zip(part["group"], part["set_label"]):
            flag = bool(glob.glob(str(D / "tif" / f"{g}_{float(s):.1f}_*_rejected.flag")))
            n_fin += set_finished(log, g, s, flag)
        state = batch_state((out / "agent_reports" / f"{b}.md").exists(), 0 if log is None else len(log), n_fin, len(part))
        if not D.exists():
            state = "not_built"
        rows.append(dict(batch=b, state=state, sets=len(part), sets_finished=n_fin))
    return pd.DataFrame(rows)


def cmd_status(a: argparse.Namespace) -> None:
    t = _status_table(Path(a.out))
    if t.empty:
        print("selection.csv holds no sets")
        return
    print(t.to_string(index=False))
    print(t["state"].value_counts().to_dict())


#: How a run's batches were built, written by prepare and read by reset. Without it a reset
#: of a run prepared with --prefill-from-session silently drops every set whose tracked
#: prefill cannot be rebuilt (20261119: 35 of 55 sets), leaving a smaller run behind.
RUN_CONFIG_NAME = "run_config.json"


def write_run_config(out: Path, **values) -> None:
    """Record (merging into any existing file) how this run's batches are built."""
    cfg = read_run_config(out)
    cfg.update(values)
    (out / RUN_CONFIG_NAME).write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def read_run_config(out: Path) -> dict:
    """What prepare recorded for this run; empty for a run prepared before it was written."""
    p = out / RUN_CONFIG_NAME
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}


def cmd_reset(a: argparse.Namespace) -> None:
    out = Path(a.out)
    sel = pd.read_csv(out / "selection.csv")
    for b in a.batch:
        for p in (out / b, out / "agent_png" / b):
            if p.exists():
                shutil.rmtree(p)
        rep = out / "agent_reports" / f"{b}.md"
        if rep.exists():
            rep.unlink()
        print(f"reset {b}")
    cfg = read_run_config(out)
    session_prefill = (a.prefill_from_session if a.prefill_from_session
                       else bool(cfg.get("prefill_from_session", False)))
    if session_prefill:
        print("rebuilding with the session Spine mask where the tracked prefill cannot be rebuilt")
    _build_batches(Path(sel["session"].iloc[0]), out, sel, only=set(a.batch),
                   session_prefill=session_prefill)


def port_is_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    """True when something accepts a TCP connection on ``host:port``."""
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_until_listening(port: int, proc: subprocess.Popen | None = None,
                         timeout: float = 90.0, poll: float = 0.5) -> str:
    """Wait for a server to accept connections.

    Returns an empty string once the port is listening, otherwise why it is not:
    the server exited, or it never started listening in time. A server that imports
    scipy and tifffile from a network share can take tens of seconds to come up,
    hence the generous default timeout.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_is_listening(port):
            return ""
        if proc is not None and proc.poll() is not None:
            return f"server exited with code {proc.returncode} before listening"
        time.sleep(poll)
    return f"not listening after {timeout:g} s"


def _log_tail(path: Path, n: int = 12) -> str:
    """Last ``n`` lines of a server log, for an error message."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"(log unreadable: {exc})"
    return "\n".join("    " + line for line in lines[-n:]) or "    (log empty)"


def cmd_serve(a: argparse.Namespace) -> None:
    out = Path(a.out)
    t = _status_table(out)
    batches = a.batches or t[t["state"].isin(["pending", "partial"])]["batch"].tolist()
    ports = json.loads((out / PORTS_FILE).read_text()) if (out / PORTS_FILE).exists() else {}
    (out / "api_logs").mkdir(exist_ok=True)
    flags = 0
    if os.name == "nt":
        # CREATE_NO_WINDOW: the server gets a hidden console that its own console children inherit;
        # DETACHED_PROCESS left it without one, so every console child opened a visible window.
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    sessions = pd.read_csv(out / "selection.csv")["session"].unique()
    timeout = float(os.environ.get(SERVE_TIMEOUT_ENV, 90.0))
    started = []
    for b in batches:
        sandbox = pd.read_pickle(out / b / "combined_df_respan.pkl")
        leaks = [v for sess in sessions for v in paths_inside(sandbox, Path(sess) / "tif")]
        if leaks:  # an old sandbox built before the path fix would edit the original session
            raise SystemExit(f"{b}: sandbox points into the original session ({leaks[0]}); run reset for it first")
        port = a.port_base + int(b.split("_")[1])
        if port_is_listening(port):
            # A leftover server from an earlier run holds the port and serves a different
            # sandbox, so agents would silently edit the wrong sets. Stop it first.
            raise SystemExit(f"{b}: port {port} is already in use; run stop (or kill that process) first")
        log_path = out / "api_logs" / f"{b}.log"
        log = open(log_path, "w")
        p = subprocess.Popen([sys.executable, "-u", str(GUI_DIR / "set_review_api.py"), "--pkl",
                              str(out / b / "combined_df_respan.pkl"), "--port", str(port),
                              "--max-review-frames", str(getattr(a, "max_review_frames", SERVE_REVIEW_FRAMES))],
                             stdout=log, stderr=subprocess.STDOUT, cwd=str(GUI_DIR), creationflags=flags)
        started.append((b, port, p, log_path))

    # Popen succeeding only means python launched: a server can still die while importing
    # (out of memory, missing DLL). Agents started against a dead port burn tokens doing
    # nothing, so wait until each one really accepts connections before reporting success.
    failed = []
    for b, port, p, log_path in started:
        why = wait_until_listening(port, p, timeout=timeout)
        if why:
            if p.poll() is None:
                # Still alive but not serving: kill it now, because its pid is kept out of
                # the ports file and stop would never reach it.
                p.kill()
            failed.append((b, port, why, log_path))
            print(f"{b}: port {port} FAILED to start ({why})")
            continue
        ports[b] = dict(port=port, pid=p.pid)
        print(f"{b}: port {port} pid {p.pid} listening")
    (out / PORTS_FILE).write_text(json.dumps(ports, indent=1))
    if failed:
        msg = [f"{len(failed)} of {len(started)} servers did not come up; do not start agents for them:"]
        for b, port, why, log_path in failed:
            msg.append(f"  {b} (port {port}): {why}\n  log {log_path}\n{_log_tail(log_path)}")
        raise SystemExit("\n".join(msg))


def cmd_stop(a: argparse.Namespace) -> None:
    out = Path(a.out)
    pf = out / PORTS_FILE
    if not pf.exists():
        print("no servers recorded")
        return
    ports = json.loads(pf.read_text())
    for b, v in ports.items():
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(v["pid"]), "/F"], capture_output=True)
        else:
            try:
                os.kill(v["pid"], 15)
            except OSError:
                pass
    pf.unlink()
    print(f"stopped {len(ports)} servers")


def cmd_prompt(a: argparse.Namespace) -> None:
    out = Path(a.out)
    ports = json.loads((out / PORTS_FILE).read_text()) if (out / PORTS_FILE).exists() else {}
    port = ports.get(a.batch, {}).get("port", a.port_base + int(a.batch.split("_")[1]))
    n = int((pd.read_csv(out / "selection.csv")["batch"] == a.batch).sum())
    template = Path(a.template) if a.template else TEMPLATE
    print(fill_prompt(template.read_text(encoding="utf-8"), port, a.batch, out, n))


def cmd_collect(a: argparse.Namespace) -> None:
    out = Path(a.out)
    parts = [pd.read_csv(p) for p in sorted(glob.glob(str(out / "batch_*" / "batch_sets.csv")))]
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "human_rejects.csv", index=False)
    print(f"wrote {out / 'human_rejects.csv'} ({len(df)} sets)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--session", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--exclude-selection", nargs="*")
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--prefill-from-session", action="store_true",
                   help="when the tracked prefill cannot be rebuilt, start from the session's Spine mask "
                        "(only for sessions whose masks are automatic, never hand-edited)")
    for name in ("status", "stop", "collect"):
        sp.add_parser(name).add_argument("--out", required=True)
    p = sp.add_parser("reset")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", nargs="+", required=True)
    p.add_argument("--prefill-from-session", action="store_true",
                   help="rebuild as prepare --prefill-from-session did; not needed when the run "
                        "holds a " + RUN_CONFIG_NAME + " that already records it")
    p = sp.add_parser("serve")
    p.add_argument("--max-review-frames", type=int, default=SERVE_REVIEW_FRAMES,
                   help="image tiles in the view each agent is served (default %(default)s)")
    p.add_argument("--out", required=True)
    p.add_argument("--batches", nargs="*")
    p.add_argument("--port-base", type=int, default=8850)
    p = sp.add_parser("prompt")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--port-base", type=int, default=8850)
    p.add_argument("--template", help="prompt template file (default prompt_template.txt; "
                   "prompt_template_long_series.txt for uncaging-steps sessions)")
    a = ap.parse_args(argv)
    dict(prepare=cmd_prepare, status=cmd_status, reset=cmd_reset, serve=cmd_serve, stop=cmd_stop,
         prompt=cmd_prompt, collect=cmd_collect)[a.cmd](a)


if __name__ == "__main__":
    main()
