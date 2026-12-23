"""Delete a RESPAN run folder without tripping over an open log file.

Windows keeps a file locked until ``FileHandler.close()`` runs. Dropping a
handler with ``handlers.clear()`` does not close it, so the next rerun's
``shutil.rmtree`` hits ``WinError 32`` until garbage collection happens to
release the handle.
"""

from __future__ import annotations

import gc
import logging
import shutil
import time
from pathlib import Path


def release_logger_handlers(logger: logging.Logger) -> None:
    """Detach and close every handler on ``logger``.

    ``FileHandler.close()`` releases the Windows file lock.
    ``StreamHandler.close()`` flushes and leaves shared streams such as
    stdout open.
    """
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def close_file_handlers_under(directory: Path) -> None:
    """Close file handlers whose log path is inside ``directory``."""
    root = directory.resolve()
    loggers: list[logging.Logger] = [logging.getLogger()]
    for candidate in logging.Logger.manager.loggerDict.values():
        if isinstance(candidate, logging.Logger):
            loggers.append(candidate)
    for logger in loggers:
        for handler in list(logger.handlers):
            base_name = getattr(handler, "baseFilename", None)
            if not base_name:
                continue
            try:
                Path(base_name).resolve().relative_to(root)
            except ValueError:
                continue
            logger.removeHandler(handler)
            handler.close()


def remove_tree(
    path: Path,
    *,
    attempts: int = 10,
    delay_sec: float = 0.3,
) -> None:
    """Delete ``path``, releasing our log locks and retrying a sharing violation.

    Args:
        path: Directory to remove. Missing paths are ignored.
        attempts: How many times to retry after ``PermissionError``.
        delay_sec: Pause between attempts so a transient lock can clear.

    Raises:
        PermissionError: The directory is still locked after every attempt.
    """
    target = Path(path)
    if not target.exists():
        return
    last_error: PermissionError | None = None
    for attempt in range(1, attempts + 1):
        close_file_handlers_under(target)
        gc.collect()
        try:
            shutil.rmtree(target)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(delay_sec)
    raise PermissionError(
        f"Could not remove {target} after {attempts} attempts: {last_error}"
    ) from last_error
