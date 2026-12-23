"""Headless tests for ai_roi_batch.py (pure helpers and status logic; no session data needed).

Run:
    python test_ai_roi_batch.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_roi_batch as b  # noqa: E402


def test_assign_batches():
    sets = [(f"g{i}", 0.0) for i in range(12)]
    df = b.assign_batches(sets, 5)
    assert df["batch"].tolist() == ["batch_01"] * 5 + ["batch_02"] * 5 + ["batch_03"] * 2
    assert df.iloc[11].group == "g11"


def test_set_finished_and_state():
    log = pd.DataFrame(dict(group=["a", "a", "b"], set_label=["0", "0", "1"],
                            action=["set_circle", "set_rectangle", "set_circle"]))
    assert b.set_finished(log, "a", 0.0, False)
    assert not b.set_finished(log, "b", 1.0, False)  # no rectangle yet
    assert b.set_finished(log, "b", 1.0, True)  # rejected counts as finished
    assert not b.set_finished(None, "a", 0.0, False)
    assert b.batch_state(True, 0, 0, 5) == "done"
    assert b.batch_state(False, 12, 5, 5) == "finished_no_report"
    assert b.batch_state(False, 3, 1, 5) == "partial"
    assert b.batch_state(False, 0, 0, 5) == "pending"


def test_run_config_roundtrip_and_merge():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        assert b.read_run_config(out) == {}  # a run prepared before the file existed
        b.write_run_config(out, prefill_from_session=True)
        b.write_run_config(out, note="second call")
        cfg = b.read_run_config(out)
        assert cfg["prefill_from_session"] is True and cfg["note"] == "second call"


def test_reset_repeats_the_session_prefill_of_prepare():
    """20261119: reset dropped the 35 sets that need it, leaving a smaller run behind."""
    calls = []
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        (out / "batch_01").mkdir()
        pd.DataFrame(dict(session=[td], batch=["batch_01"], group=["g"], set_label=[0.0])).to_csv(
            out / "selection.csv", index=False)
        original = b._build_batches
        b._build_batches = lambda *a_, **k: calls.append(k)
        try:
            args = argparse.Namespace(out=str(out), batch=["batch_01"], prefill_from_session=False)
            b.cmd_reset(args)  # no run_config: the old behaviour
            assert calls[-1]["session_prefill"] is False
            b.write_run_config(out, prefill_from_session=True)
            b.cmd_reset(args)  # the run says how it was built
            assert calls[-1]["session_prefill"] is True
            args.prefill_from_session = True  # or the flag says so
            (out / b.RUN_CONFIG_NAME).unlink()
            b.cmd_reset(args)
            assert calls[-1]["session_prefill"] is True
        finally:
            b._build_batches = original


def test_fill_prompt_has_no_placeholders():
    text = b.TEMPLATE.read_text(encoding="utf-8")
    out = Path("G:/x/out")
    filled = b.fill_prompt(text, 8861, "batch_11", out, 3)
    assert "{" + "PORT}" not in filled and "{" + "REPORT}" not in filled and "{" + "NSETS}" not in filled
    assert "--port 8861" in filled and "agent_reports/batch_11.md" in filled and "index 0..2" in filled


def test_status_table_from_files():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        b.assign_batches([("g1", 0.0), ("g2", 0.0), ("g3", 1.0)], 2).assign(session="S").to_csv(
            out / "selection.csv", index=False)
        (out / "batch_01" / "tif").mkdir(parents=True)
        pd.DataFrame(dict(time=["t", "t"], actor="ai", group=["g1", "g1"], set_label=["0", "0"],
                          action=["set_circle", "set_rectangle"], params="{}", result="")).to_csv(
            out / "batch_01" / b.LOG_NAME, index=False)
        (out / "batch_01" / "tif" / "g2_0.0_after_align_full_rejected.flag").write_text("")
        (out / "batch_02" / "tif").mkdir(parents=True)
        t = b._status_table(out).set_index("batch")
        assert t.loc["batch_01", "state"] == "finished_no_report" and t.loc["batch_01", "sets_finished"] == 2
        assert t.loc["batch_02", "state"] == "pending"
        (out / "agent_reports").mkdir()
        (out / "agent_reports" / "batch_01.md").write_text("ok")
        assert b._status_table(out).set_index("batch").loc["batch_01", "state"] == "done"


def test_redirect_path_all_separator_styles():
    session_tif = Path(r"G:\ImagingData\Tetsuya\20261031\auto2") / "tif"
    dst = Path(r"G:\out\batch_01\tif")
    styles = [
        r"G:\ImagingData\Tetsuya\20261031\auto2\tif\A_0.0_after_align_full.tif",  # all backslashes (1031/1102)
        "G:/ImagingData/Tetsuya/20261031/auto2\\tif\\A_0.0_after_align_full.tif",  # mixed (1117)
        "G:/ImagingData/Tetsuya/20261031/auto2/tif/A_0.0_after_align_full.tif",  # all slashes
        r"g:\imagingdata\tetsuya\20261031\AUTO2\tif\A_0.0_after_align_full.tif",  # other case
    ]
    for v in styles:
        assert b.redirect_path(v, session_tif, dst) == str(dst / "A_0.0_after_align_full.tif"), v
    flim = r"G:\ImagingData\Tetsuya\20261031\auto2\A_011.flim"  # not in tif/: unchanged
    assert b.redirect_path(flim, session_tif, dst) == flim
    assert b.redirect_path(3.0, session_tif, dst) == 3.0
    other = r"G:\ImagingData\Tetsuya\20261031\auto2b\tif\A.tif"  # sibling folder with the same prefix
    assert b.redirect_path(other, session_tif, dst) == other


def test_redirect_path_unc_alias_of_mapped_drive():
    """UNC and mapped-drive forms of one folder are recognised through the file system."""
    with tempfile.TemporaryDirectory() as td:
        real = Path(td) / "auto1" / "tif"
        real.mkdir(parents=True)
        drive, rest = os.path.splitdrive(str(real))
        unc = "\\\\localhost\\" + drive[0] + "$" + rest  # administrative share = same folder
        if not os.path.isdir(unc):
            print("  (skip UNC check: admin share not reachable)")
            return
        v = unc + "\\A_0.0_after_align_full.tif"
        out = Path(td) / "batch_01" / "tif"
        assert b.redirect_path(v, real, out) == str(out / "A_0.0_after_align_full.tif")
        assert b.paths_inside(pd.DataFrame(dict(a=[v])), real) == [v]


def test_paths_inside_detects_leaks():
    session_tif = Path(r"G:\S\auto1") / "tif"
    df = pd.DataFrame(dict(a=["G:/S/auto1\\tif\\x.tif", r"G:\out\tif\x.tif"], b=[r"G:\S\auto1\x.flim", None], n=[1, 2]))
    assert b.paths_inside(df, session_tif) == ["G:/S/auto1\\tif\\x.tif"]
    df["a"] = df["a"].map(lambda v: b.redirect_path(v, session_tif, Path(r"G:\out\batch_01\tif")))
    assert b.paths_inside(df, session_tif) == []



def _free_port() -> int:
    """A port number that nothing is listening on right now."""
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_port_is_listening():
    import socket
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)  # backlog > 1: unaccepted probes from the checks below must not fill it
    port = srv.getsockname()[1]
    try:
        assert b.port_is_listening(port)
        assert b.wait_until_listening(port, timeout=2.0) == ""
    finally:
        srv.close()
    assert not b.port_is_listening(port)


def test_wait_until_listening_reports_why():
    import subprocess
    port = _free_port()
    assert "not listening" in b.wait_until_listening(port, timeout=1.0, poll=0.1)
    dead = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"])
    dead.wait()
    why = b.wait_until_listening(port, dead, timeout=5.0, poll=0.1)
    assert "exited with code 7" in why, why


def _serve_fixture(td: str, server_src: str, nbatches: int = 1):
    """Build a minimal out/ directory and a fake set_review_api.py, return (out, args)."""
    out = Path(td) / "out"
    out.mkdir(parents=True)
    sets = [(f"g{i}", 0.0) for i in range(nbatches)]
    b.assign_batches(sets, 1).assign(session=str(Path(td) / "S")).to_csv(out / "selection.csv", index=False)
    for i in range(1, nbatches + 1):
        d = out / f"batch_{i:02d}"
        (d / "tif").mkdir(parents=True)
        pd.DataFrame(dict(group=["g"], set_label=[0.0])).to_pickle(d / "combined_df_respan.pkl")
    gui = Path(td) / "gui"
    gui.mkdir()
    (gui / "set_review_api.py").write_text(server_src, encoding="utf-8")
    b.GUI_DIR = gui  # fake server stands in for the real API
    base = _free_port() - 1
    return out, argparse.Namespace(out=str(out), batches=None, port_base=base)


def test_cmd_serve_fails_loudly_when_server_dies():
    """A server that dies while importing must not be reported as started."""
    src = "import sys\nprint('MemoryError: fake import failure', file=sys.stderr)\nraise SystemExit(1)\n"
    gui_dir = b.GUI_DIR
    os.environ[b.SERVE_TIMEOUT_ENV] = "10"
    try:
        with tempfile.TemporaryDirectory() as td:
            out, args = _serve_fixture(td, src)
            try:
                b.cmd_serve(args)
            except SystemExit as exc:
                msg = str(exc)
            else:
                raise AssertionError("cmd_serve did not raise for a dead server")
            assert "did not come up" in msg and "fake import failure" in msg, msg
            import json as _json
            assert _json.loads((out / b.PORTS_FILE).read_text()) == {}
    finally:
        b.GUI_DIR = gui_dir
        os.environ.pop(b.SERVE_TIMEOUT_ENV, None)


def test_cmd_serve_records_a_server_that_listens():
    """The happy path still records port and pid, and only after the port answers."""
    src = ("import socket, sys, time\n"
           "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
           "time.sleep(1.0)\n"
           "s = socket.socket(); s.bind(('127.0.0.1', port)); s.listen(5)\n"
           "time.sleep(60)\n")
    gui_dir = b.GUI_DIR
    os.environ[b.SERVE_TIMEOUT_ENV] = "30"
    try:
        with tempfile.TemporaryDirectory() as td:
            out, args = _serve_fixture(td, src)
            b.cmd_serve(args)
            import json as _json
            rec = _json.loads((out / b.PORTS_FILE).read_text())
            assert list(rec) == ["batch_01"], rec
            assert b.port_is_listening(rec["batch_01"]["port"])
            b.cmd_stop(argparse.Namespace(out=str(out)))
    finally:
        b.GUI_DIR = gui_dir
        os.environ.pop(b.SERVE_TIMEOUT_ENV, None)


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
