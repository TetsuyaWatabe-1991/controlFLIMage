# -*- coding: utf-8 -*-
"""Headless test of run_script_snapshot (no rig needed; everything happens in a temporary folder).

Usage:
    python test_run_script_snapshot.py
"""

import datetime
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_script_snapshot import SNAPSHOT_DIR_NAME, save_run_snapshot  # noqa: E402


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def main() -> int:
    failures = []

    def check(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            failures.append(msg)

    with tempfile.TemporaryDirectory() as tmp:
        script = _write(os.path.join(tmp, "code", "acq_script.py"), "laser_mW = 4.0\n")
        unc = _write(os.path.join(tmp, "init", "uncaging_2Hz30pulses.txt"), "trainRepeat 30\n")
        unc_same_name = _write(os.path.join(tmp, "init2", "uncaging_2Hz30pulses.txt"), "other\n")
        sess_a = os.path.join(tmp, "data", "20261211", "auto1")
        sess_b = os.path.join(tmp, "data", "20261211", "auto2")
        os.makedirs(sess_a)
        os.makedirs(sess_b)
        now = datetime.datetime(2026, 12, 11, 9, 30, 0)
        os.environ["TPEM_MINUTES_AFTER_UNCAGING"] = "2"

        out = save_run_snapshot(
            script, [sess_a, sess_a, sess_b], extra_files=[unc, unc_same_name, os.path.join(tmp, "missing.txt")],
            info={"laser_mW_ms": [[4.0, 6]]}, now=now,
        )
        check(len(out) == 2, "one snapshot per unique session folder (duplicate folder ignored)")
        expect = os.path.join(sess_a, SNAPSHOT_DIR_NAME, "20261211_093000_acq_script")
        check(out[0] == expect, f"snapshot folder name {out[0]}")
        copied = os.path.join(expect, "acq_script.py")
        check(os.path.isfile(copied), "script copied")
        with open(script, "rb") as f1, open(copied, "rb") as f2:
            check(f1.read() == f2.read(), "script copy is byte-identical")
        names = sorted(os.listdir(expect))
        check(len([n for n in names if n.endswith("uncaging_2Hz30pulses.txt")]) == 2,
              f"both same-name setting files kept: {names}")
        info = json.load(open(os.path.join(expect, "run_info.json"), encoding="utf-8"))
        sha = hashlib.sha256(open(script, "rb").read()).hexdigest()
        check(info["files"][0]["sha256"] == sha, "sha256 of the script recorded")
        check(info["env_overrides"].get("TPEM_MINUTES_AFTER_UNCAGING") == "2", "TPEM_* override recorded")
        check(any(p.endswith("missing.txt") for p in info["missing_files"]), "missing setting file listed, no crash")
        check(info["info"]["laser_mW_ms"] == [[4.0, 6]], "run info values stored")
        check("git" in info, "git state recorded (or its error)")

        # The script is edited and run again in the same second: a new folder, the old copy unchanged.
        _write(script, "laser_mW = 6.0\n")
        out2 = save_run_snapshot(script, [sess_a], now=now)
        check(out2 and out2[0] == expect + "_2", "second run in the same second gets its own folder")
        check(open(copied, encoding="utf-8").read() == "laser_mW = 4.0\n", "earlier copy not overwritten")
        check(open(os.path.join(out2[0], "acq_script.py"), encoding="utf-8").read() == "laser_mW = 6.0\n",
              "new copy holds the edited script")

        # A folder that cannot be written only warns.
        bad = os.path.join(tmp, "not_a_folder.txt")
        _write(bad, "x")
        out3 = save_run_snapshot(script, [bad], now=now)
        check(out3 == [], "unwritable session folder -> warning, no exception")
        del os.environ["TPEM_MINUTES_AFTER_UNCAGING"]

    # Automatic snapshot_main_script in a real child process: the started script edits itself after
    # start-up, then calls the hook twice; a second folder gets its own copy.
    here = os.path.dirname(os.path.abspath(__file__))
    asi = os.path.join(os.path.dirname(here), "ongoing", "ASIcontroller")
    with tempfile.TemporaryDirectory() as tmp:
        f1, f2 = os.path.join(tmp, "sess1"), os.path.join(tmp, "sess2")
        os.makedirs(f1)
        os.makedirs(f2)
        child = os.path.join(tmp, "acq_child.py")
        body = (
            "import sys\n"
            f"sys.path.insert(0, {here!r})\n"
            f"sys.path.insert(0, {asi!r})\n"
            "import run_script_snapshot as r\n"
            "open(__file__, 'a').write('# edited after start\\n')\n"
            f"a = r.snapshot_main_script({f1!r})\n"
            f"b = r.snapshot_main_script({f1!r})\n"
            "print('CALLS', len(a), len(b))\n"
            "from acq_save_folder import pin_save_folder\n"
            "class F:\n"
            "    def __init__(s): s.p = ''\n"
            "    def sendCommand(s, c): s.p = c.split('=', 1)[1].strip().strip('\"')\n"
            "class C:\n"
            "    def __init__(s): s.flim = F()\n"
            "    def get_val_sendCommand(s, k): return s.flim.p\n"
            f"pin_save_folder(C(), {f2!r})\n"
            f"pin_save_folder(C(), {f2!r})\n"
        )
        _write(child, body)
        import subprocess
        res = subprocess.run([sys.executable, child], capture_output=True, text=True, timeout=60,
                             env={k: v for k, v in os.environ.items() if k != "RUN_SNAPSHOT_DISABLE"})
        print(res.stdout.strip())
        check("CALLS 1 0" in res.stdout, "hook saves once per folder and run (second call does nothing)")
        snaps1 = os.listdir(os.path.join(f1, SNAPSHOT_DIR_NAME)) if os.path.isdir(os.path.join(f1, SNAPSHOT_DIR_NAME)) else []
        check(len(snaps1) == 1, f"one snapshot folder in session 1: {snaps1}")
        if snaps1:
            saved = open(os.path.join(f1, SNAPSHOT_DIR_NAME, snaps1[0], "acq_child.py"), encoding="utf-8").read()
            check(saved == body, "copy holds the script as started, not the later edit")
            info = json.load(open(os.path.join(f1, SNAPSHOT_DIR_NAME, snaps1[0], "run_info.json"), encoding="utf-8"))
            check(info["script_copy_taken"] == "at start-up", "run_info says the copy was taken at start-up")
        snaps2 = os.listdir(os.path.join(f2, SNAPSHOT_DIR_NAME)) if os.path.isdir(os.path.join(f2, SNAPSHOT_DIR_NAME)) else []
        check(len(snaps2) == 1, f"pin_save_folder hook saved once in session 2: {snaps2}")

        # Off switch and test_* scripts: nothing written.
        res = subprocess.run([sys.executable, child], capture_output=True, text=True, timeout=60,
                             env={**os.environ, "RUN_SNAPSHOT_DISABLE": "1"})
        check(len(os.listdir(os.path.join(f1, SNAPSHOT_DIR_NAME))) == 1, "RUN_SNAPSHOT_DISABLE=1 writes nothing")
        test_child = os.path.join(tmp, "test_child.py")
        _write(test_child, f"import sys\nsys.path.insert(0, {here!r})\nimport run_script_snapshot as r\n"
                           f"print('N', len(r.snapshot_main_script({f2!r} + '_t')))\n")
        os.makedirs(f2 + "_t")
        res = subprocess.run([sys.executable, test_child], capture_output=True, text=True, timeout=60)
        check("N 0" in res.stdout and not os.path.exists(os.path.join(f2 + "_t", SNAPSHOT_DIR_NAME)),
              "test_* scripts are never snapshotted")

    print(f"{'ALL PASSED' if not failures else str(len(failures)) + ' FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
