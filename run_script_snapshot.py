# -*- coding: utf-8 -*-
"""Save a copy of the acquisition script that was run into the folder that receives the FLIM files.

Acquisition scripts are edited before almost every run (paths, power, uncaging protocol), so the
file in the repository no longer shows what a given session used. ``save_run_snapshot`` copies, at
start-up, the script file as it was run plus the setting files it read, and writes a small JSON with
the run context, into::

    <session folder>/run_scripts/<YYYYMMDD_HHMMSS>_<script name>/
        <script name>.py           exact copy of the script file that was started
        <setting files>            e.g. uncaging setting .txt, lowmag list files
        run_info.json              time, host, Python, argv, TPEM_* overrides, git commit/dirty state,
                                   sha256 of every copied file, the lowmag paths of the run

Two ways to use it:

* ``save_run_snapshot(__file__, folders, extra_files, info)`` - explicit call from a script that wants to
  store its setting files and values too.
* ``snapshot_main_script(folder)`` - automatic, called by shared acquisition code
  (``multipos_inverted.Multiarea_from_lowmag.send_lowmag_acq_info`` / ``send_highmag_acq_info``,
  ``ongoing/ASIcontroller/acq_save_folder.pin_save_folder``) with the folder FLIMage saves into. It saves
  the script that was started (``__main__``) once per folder and run, so every acquisition script that
  uses that code is covered without editing it.

The started script is read when this module is first imported (start-up), so a copy written later in
the run still holds the script as it was started, even if the file was edited meanwhile.
Set ``RUN_SNAPSHOT_DISABLE=1`` to switch it off; scripts named ``test_*`` are never snapshotted
automatically. Nothing here talks to FLIMage or the stage; a failure only prints a warning, it never
stops the run.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from typing import Iterable, Mapping, Sequence

SNAPSHOT_DIR_NAME = "run_scripts"
ENV_PREFIXES = ("TPEM_",)
DISABLE_ENV = "RUN_SNAPSHOT_DISABLE"


def _main_script_path() -> str | None:
    """Absolute path of the started script, or None (interactive session, notebook, -c)."""
    path = getattr(sys.modules.get("__main__"), "__file__", None)
    return os.path.abspath(path) if path and os.path.isfile(path) else None


def _read_start_copy() -> tuple[str | None, bytes | None, datetime.datetime]:
    path = _main_script_path()
    try:
        data = open(path, "rb").read() if path else None
    except OSError:
        data = None
    return path, data, datetime.datetime.now()


# Content of the started script at start-up (this module is imported at the top of the run).
_START_PATH, _START_BYTES, _START_TIME = _read_start_copy()
# Folders already holding a snapshot of this run (one copy per folder and run).
_SAVED_FOLDERS: set[str] = set()


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(path).strip().strip('"'))))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_state(script_path: str) -> dict:
    """Commit of the repository holding the script and whether the script differs from it."""
    repo_dir = os.path.dirname(os.path.abspath(script_path))
    out: dict = {}
    try:
        out["commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=10
        ).stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", os.path.basename(script_path)],
            cwd=repo_dir, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        out["script_modified_vs_commit"] = bool(status)
    except Exception as exc:  # git missing or not a repository: record and go on
        out["error"] = repr(exc)
    return out


def _unique_dir(base: str) -> str:
    """base, or base_2, base_3, ... when two runs start in the same second."""
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = f"{base}_{n}"
    return path


def save_run_snapshot(
    script_path: str,
    session_folders: Iterable[str],
    extra_files: Sequence[str] = (),
    info: Mapping | None = None,
    now: datetime.datetime | None = None,
) -> list[str]:
    """Copy the running script and its setting files into every session folder.

    Args:
        script_path: path of the script being run (pass ``__file__``).
        session_folders: folders that receive the FLIM files of this run (duplicates are ignored).
        extra_files: setting files read by the run; missing files are listed in run_info.json.
        info: extra JSON-serialisable values to store (e.g. lowmag paths, power list).
        now: time stamp (tests only).

    Returns:
        The snapshot folders that were written (empty when nothing could be saved).
    """
    now = now or datetime.datetime.now()
    script_path = os.path.abspath(script_path)
    script_name = os.path.basename(script_path)
    stem = os.path.splitext(script_name)[0]
    folders = list(dict.fromkeys(os.path.abspath(f) for f in session_folders if f))
    files = [script_path] + [os.path.abspath(f) for f in extra_files if f]
    files = list(dict.fromkeys(files))
    present = [f for f in files if os.path.isfile(f)]
    missing = [f for f in files if not os.path.isfile(f)]
    # The started script: use its content at start-up, not the file as it is now.
    start_bytes = _START_BYTES if (_START_PATH and _norm(_START_PATH) == _norm(script_path)) else None
    run_info = {
        "started": now.isoformat(timespec="seconds"),
        "script": script_path,
        "host": platform.node(),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "env_overrides": {k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIXES)},
        "git": _git_state(script_path),
        "script_copy_taken": "at start-up" if start_bytes is not None else "when saved",
        "files": [{"source": f, "copied_as": os.path.basename(f),
                   "sha256": hashlib.sha256(start_bytes).hexdigest() if (f == script_path and start_bytes is not None)
                   else _sha256(f)} for f in present],
        "missing_files": missing,
        "info": dict(info or {}),
    }
    written = []
    for folder in folders:
        try:
            dest = _unique_dir(os.path.join(folder, SNAPSHOT_DIR_NAME, f"{now:%Y%m%d_%H%M%S}_{stem}"))
            os.makedirs(dest)
            used = set()
            for entry in run_info["files"]:
                name = entry["copied_as"]
                if name in used:  # two setting files with the same name from different folders
                    name = f"{len(used)}_{name}"
                    entry["copied_as"] = name
                used.add(name)
                if entry["source"] == script_path and start_bytes is not None:
                    with open(os.path.join(dest, name), "wb") as f:
                        f.write(start_bytes)
                else:
                    shutil.copy2(entry["source"], os.path.join(dest, name))
            with open(os.path.join(dest, "run_info.json"), "w", encoding="utf-8") as f:
                json.dump(run_info, f, indent=2, ensure_ascii=False, default=str)
            written.append(dest)
            _SAVED_FOLDERS.add(_norm(folder))
            print(f"Run script saved: {dest}", flush=True)
        except Exception as exc:
            print(f"WARNING run script not saved in {folder}: {exc!r}", flush=True)
    return written


def snapshot_main_script(folder: str, extra_files: Sequence[str] = (), info: Mapping | None = None) -> list[str]:
    """Save the started script into ``folder`` once per run; safe to call before every grab.

    Does nothing when the folder already has this run's snapshot, when no script file was started
    (interactive use), for ``test_*`` scripts, or when ``RUN_SNAPSHOT_DISABLE=1``.

    Args:
        folder: folder FLIMage saves the FLIM files of this run into.
        extra_files: setting files to copy as well.
        info: extra values for run_info.json.

    Returns:
        The snapshot folders written by this call (usually empty after the first call).
    """
    try:
        if not folder or os.environ.get(DISABLE_ENV, "").strip() in ("1", "true", "True"):
            return []
        if _norm(folder) in _SAVED_FOLDERS:
            return []
        script = _START_PATH or _main_script_path()
        if not script or os.path.basename(script).startswith("test_"):
            return []
        if not os.path.isdir(folder):
            return []  # FLIMage creates the folder on the first save; try again on the next grab
        return save_run_snapshot(script, [folder], extra_files=extra_files, info=info, now=_START_TIME)
    except Exception as exc:  # never stop an acquisition for this
        print(f"WARNING run script snapshot failed: {exc!r}", flush=True)
        return []
