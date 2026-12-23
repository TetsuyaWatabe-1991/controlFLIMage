"""Header-only checks of acquired FLIM files.

FLIMage records the State it used for a grab in the file header. These checks read
only the header (no pixel data) to catch two failures seen on 2026-11-30:

* An uncaging grab whose State.Uncaging fields were 0 (no pulse was delivered).
* A highmag z-stack grabbed with the uncaging Acq settings (11 slices x 80 frames),
  which needed 3.4 GiB to load and crashed the alignment with a MemoryError.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from FLIMageFileReader2 import FileReader


@dataclass(frozen=True)
class GrabShape:
    """Acquisition layout of one FLIM file."""

    n_pages: int
    z_stack: bool
    n_slices: int
    n_frames: int
    lines: int
    pixels: int

    def describe(self) -> str:
        return (
            f"pages={self.n_pages} ZStack={self.z_stack} nSlices={self.n_slices} "
            f"nFrames={self.n_frames} {self.lines}x{self.pixels}"
        )


def read_header(path: str) -> FileReader:
    """Read the header of every page of a FLIM file without the image data."""
    reader = FileReader()
    reader.read_imageFile(path, readImage=False)
    return reader


def grab_shape(path: str) -> GrabShape:
    """Return the acquisition layout recorded in the file header."""
    r = read_header(path)
    a = r.State.Acq
    return GrabShape(
        n_pages=int(r.n_images),
        z_stack=bool(a.ZStack),
        n_slices=int(a.nSlices),
        n_frames=int(a.nFrames),
        lines=int(a.linesPerFrame),
        pixels=int(a.pixelsPerLine),
    )


def shape_mismatch(reference: GrabShape, grabbed: GrabShape) -> str | None:
    """Return why ``grabbed`` cannot be compared with ``reference``, or None if it can.

    Only the fields that set the loaded array shape are compared (saved pages and
    image size), the same rule flim_files_to_nparray already applied after loading.
    ZStack / nSlices / nFrames may differ while the saved pages match (e.g. frame
    averaging), so they appear in the message but do not reject a file.
    """
    fields = ("n_pages", "lines", "pixels")
    diffs = [
        f"{name} {getattr(reference, name)} -> {getattr(grabbed, name)}"
        for name in fields
        if getattr(reference, name) != getattr(grabbed, name)
    ]
    return ", ".join(diffs) if diffs else None


def grab_matches_reference(reference_path: str, grabbed_path: str) -> tuple[bool, str]:
    """Check that a new grab has the same layout as the reference file.

    Returns:
        (ok, reason). reason is empty when ok.
    """
    try:
        ref = grab_shape(reference_path)
        new = grab_shape(grabbed_path)
    except Exception as exc:  # noqa: BLE001 - unreadable file is a failed grab
        return False, f"header not readable: {exc!r}"
    reason = shape_mismatch(ref, new)
    if reason is None:
        return True, ""
    return False, f"{reason} (reference {ref.describe()}; grabbed {new.describe()})"


# --------------------------------------------------------------------------- uncaging

# Fields that must be equal to the setting file. Power and pulseWidth are
# overridden by the script and are passed explicitly.
UNCAGING_KEYS_FROM_SETTING = (
    "uncage_whileImage",
    "sync_withFrame",
    "sync_withSlice",
    "nPulses",
    "trainRepeat",
    "FramesBeforeUncage",
)

_SETTING_LINE = re.compile(r"^\s*State\.Uncaging\.(\w+)\s*=\s*(.+?)\s*;?\s*$")


def _parse_value(text: str) -> Any:
    text = text.strip().rstrip(";").strip()
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text.strip('"')


def read_uncaging_setting(setting_path: str) -> dict[str, Any]:
    """Read the State.Uncaging.* lines of a FLIMage setting text file."""
    values: dict[str, Any] = {}
    with open(setting_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = _SETTING_LINE.match(line)
            if m:
                values[m.group(1)] = _parse_value(m.group(2))
    return values


def expected_uncaging(
    setting_path: str, power_percent: float, pulse_width_ms: float
) -> dict[str, Any]:
    """Uncaging values the grab must use: the setting file plus the script overrides."""
    from_file = read_uncaging_setting(setting_path)
    expected = {k: from_file[k] for k in UNCAGING_KEYS_FROM_SETTING if k in from_file}
    expected["Power"] = float(power_percent)
    expected["pulseWidth"] = float(pulse_width_ms)
    return expected


def uncaging_mismatch(header_uncaging: Any, expected: dict[str, Any]) -> str | None:
    """Compare State.Uncaging of a file header with the expected values."""
    diffs = []
    for key, want in expected.items():
        got = getattr(header_uncaging, key, None)
        if isinstance(want, bool) or isinstance(got, bool):
            same = bool(got) == bool(want)
        else:
            try:
                same = abs(float(got) - float(want)) < 1e-6
            except (TypeError, ValueError):
                same = got == want
        if not same:
            diffs.append(f"{key}={got} (expected {want})")
    return ", ".join(diffs) if diffs else None


def uncaging_pulse_delivered(flim_path: str) -> tuple[bool, str]:
    """Check from the header that an uncaging grab could deliver a pulse at all.

    Unlike ``uncaging_was_applied`` this needs no setting file: the grab fires only
    when uncage_whileImage is on and Power, nPulses, pulseWidth and trainRepeat are
    all above 0. On the 2026-11-30 session this matched the uncaging flashes seen
    in the images for all 110 uncaging grabs (49 delivered, 61 not).

    Returns:
        (delivered, reason). reason lists the fields that prevent a pulse.
    """
    if not os.path.isfile(flim_path):
        return False, f"file missing: {flim_path}"
    try:
        unc = read_header(flim_path).State.Uncaging
    except Exception as exc:  # noqa: BLE001
        return False, f"header not readable: {exc!r}"
    problems = []
    if not bool(getattr(unc, "uncage_whileImage", False)):
        problems.append("uncage_whileImage=False")
    for key in ("Power", "nPulses", "pulseWidth", "trainRepeat"):
        try:
            value = float(getattr(unc, key, 0))
        except (TypeError, ValueError):
            value = 0.0
        if value <= 0:
            problems.append(f"{key}={getattr(unc, key, None)}")
    return (not problems), ", ".join(problems)


def uncaging_was_applied(flim_path: str, expected: dict[str, Any]) -> tuple[bool, str]:
    """Check from the header that an uncaging grab used the expected settings.

    Returns:
        (ok, reason). reason is empty when ok.
    """
    if not os.path.isfile(flim_path):
        return False, f"file missing: {flim_path}"
    try:
        unc = read_header(flim_path).State.Uncaging
    except Exception as exc:  # noqa: BLE001
        return False, f"header not readable: {exc!r}"
    reason = uncaging_mismatch(unc, expected)
    return (reason is None), (reason or "")
