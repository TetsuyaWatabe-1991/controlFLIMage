"""Self-test for deleting a RESPAN run folder while its log is still open."""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from respan_runner.run_dir_reset import release_logger_handlers, remove_tree


def test_remove_tree_closes_open_log() -> None:
    parent = Path(tempfile.mkdtemp(prefix="respan_run_dir_"))
    run_dir = parent / "highmag_002"
    run_dir.mkdir()
    log_path = run_dir / "RESPAN_Log_test.log"
    logger = logging.getLogger("respan_from_flim")
    release_logger_handlers(logger)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.info("still open")
    handler.flush()

    remove_tree(run_dir, delay_sec=0)

    assert not run_dir.exists()
    assert handler not in logger.handlers
    assert handler.stream is None
    shutil.rmtree(parent, ignore_errors=True)


def test_remove_tree_retries_permission_error() -> None:
    parent = Path(tempfile.mkdtemp(prefix="respan_run_dir_retry_"))
    run_dir = parent / "highmag_003"
    run_dir.mkdir()
    (run_dir / "keep.txt").write_text("x", encoding="utf-8")
    real_rmtree = shutil.rmtree
    calls = {"n": 0}

    def flaky_rmtree(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("busy")
        return real_rmtree(path, *args, **kwargs)

    shutil.rmtree = flaky_rmtree
    try:
        remove_tree(run_dir, delay_sec=0)
    finally:
        shutil.rmtree = real_rmtree

    assert calls["n"] == 2
    assert not run_dir.exists()
    shutil.rmtree(parent, ignore_errors=True)


def main() -> None:
    test_remove_tree_closes_open_log()
    test_remove_tree_retries_permission_error()
    print("PASS test_run_dir_reset")


if __name__ == "__main__":
    main()
