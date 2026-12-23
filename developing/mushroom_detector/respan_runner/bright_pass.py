# -*- coding: utf-8 -*-
"""Second nnU-Net pass that finds dim branches next to a much brighter structure.

Why: nnU-Net z-score-normalizes every stack with the stack's own mean and standard
deviation. A soma or a thick, bright shaft in the field inflates that standard
deviation, so a dimmer dendrite in the same stack (usually the branch the field was
chosen for) ends up close to zero after normalization and is labelled background.
Its spines are then never detected.

What: the bright pass segments a copy of the stack whose brightness is equalized
locally (``equalize_local_brightness``), so a dim branch gets values comparable to a
bright shaft after the normalization. Its labels are merged into the normal labels
without changing them (``merge_bright_pass_labels``): every normal-pass label is kept,
and bright-pass labels are only added away from the normal-pass structures and well
away from every normal-pass spine (added dendrite stays beyond RESPAN's
spine-to-dendrite limit from every normal-pass spine).

Two RESPAN analyses keep the spines of the normal pass exactly as they are without the
bright pass. RESPAN measures spines in batches, so adding labels anywhere in the stack
can shift the measurements of an unrelated spine; therefore:

1. the run folder keeps the normal labels, and RESPAN's usual analysis runs on them:
   its tables, labels and volumes are those of a run without the bright pass;
2. only when the bright pass added labels, a second analysis runs on the merged labels
   in ``<run_dir>/bright_pass/merged_run/``. Of its spines, only those on bright-pass
   labels are used (``attribute_bright_pass_rows``); they get ids
   ``BRIGHT_ID_OFFSET + id`` (``bright_pass_spine_id``) so their files never collide
   with those of normal-pass spines.

How it is wired: ``bright_pass_hook`` wraps ``run_nnunet_predict`` of RESPAN's
segmentation module (resident nnU-Net or the nnUNetv2_predict launcher alike). The
equalized copy is written next to the normal nnU-Net input, both are predicted in one
call, the merged labels are saved in ``<run_dir>/bright_pass/``, and the bright-pass
files are removed from RESPAN's folders so RESPAN only sees the usual one input and one
label file per stack. ``prepare_merged_run`` then sets up the second analysis.

Failures: whatever fails in the bright pass (equalized copy, nnU-Net with the copies,
merge, record, second analysis, e.g. a path beyond the Windows MAX_PATH limit), the
normal labels and their analysis remain the result of the run; the failure is logged.
If nnU-Net fails with the copies, the normal inputs are segmented again on their own.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import tifffile
from scipy import ndimage as ndi

BRIGHT_PASS_SUFFIX = "__brightpass"
BRIGHT_PASS_DIRNAME = "bright_pass"
MERGED_RUN_DIRNAME = "merged_run"
RECORD_FILENAME = "bright_pass_record.json"
# Spines found only by the bright pass get this offset on their RESPAN id (files _id1xxx).
BRIGHT_ID_OFFSET = 1000
# Bright-pass labels are added only farther than this (XY) from any normal-pass label ...
KEEPOUT_UM = 1.0
# ... bright-pass spine voxels only farther than this from any normal-pass spine ...
SPINE_GUARD_UM = 3.0
# ... and bright-pass dendrite voxels only farther than RESPAN's spine-to-dendrite limit
# (settings.neuron_spine_dist, 4 um in our settings) plus this margin from any
# normal-pass spine, so no normal-pass spine gets a new dendrite within RESPAN's reach.
DEFAULT_SPINE_DIST_UM = 4.0
DENDRITE_GUARD_MARGIN_UM = 0.5
DENDRITE_GUARD_UM = DEFAULT_SPINE_DIST_UM + DENDRITE_GUARD_MARGIN_UM
# Local brightness equalization of the nnU-Net input (model grid).
ENVELOPE_UM = 3.0
FLOOR_SNR = 8.0
BACKGROUND_PERCENTILE = 20.0
MIN_OUTPUT_MAX = 1000.0
_NNUNET_INPUT_TAIL = "_0000.tif"


def _robust_noise(sig: np.ndarray) -> float:
    low = sig[sig <= np.percentile(sig, 50)]
    return float(1.4826 * np.median(np.abs(low - np.median(low)))) + 1e-3


def equalize_local_brightness(
    vol: np.ndarray,
    *,
    xy_um: float,
    envelope_um: float = ENVELOPE_UM,
    floor_snr: float = FLOOR_SNR,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Divide the background-subtracted stack by its local brightness envelope.

    The envelope is the smoothed local maximum (``envelope_um`` wide) of the z-MIP, so
    a dim branch and a bright shaft both end up near 1 on their own ridge. Where the
    envelope is below ``floor_snr`` times the noise, the noise floor is used instead,
    so empty background is not blown up. The result is rescaled to the input's maximum
    (at least ``MIN_OUTPUT_MAX``) as uint16; nnU-Net's z-score normalization removes
    the scale.
    """
    v = np.asarray(vol, dtype=np.float32)
    bg = float(np.percentile(v, BACKGROUND_PERCENTILE))
    sig = np.clip(v - bg, 0.0, None)
    smooth = ndi.gaussian_filter(sig, (0.5, 1.5, 1.5))
    size = max(3, int(round(float(envelope_um) / float(xy_um))))
    envelope = ndi.gaussian_filter(ndi.maximum_filter(smooth.max(axis=0), size=size), size / 2.0)
    floor = float(floor_snr) * _robust_noise(smooth)
    out = sig / np.maximum(envelope, floor)[None]
    peak = float(out.max())
    if peak > 0:
        out *= max(float(v.max()), MIN_OUTPUT_MAX) / peak
    info = {"background": bg, "noise_floor": floor, "envelope_px": size, "input_max": float(v.max())}
    return np.clip(np.round(out), 0, 65535).astype(np.uint16), info


def respan_spine_dist_um(settings: Any) -> float:
    """RESPAN's spine-to-dendrite limit in um (``neuron_spine_dist`` is in XY voxels).

    Falls back to ``DEFAULT_SPINE_DIST_UM`` when the settings do not carry a usable
    value.
    """
    try:
        dist_vox = float(getattr(settings, "neuron_spine_dist"))
        res_xy = float(getattr(settings, "input_resXY"))
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_SPINE_DIST_UM
    if not (np.isfinite(dist_vox) and np.isfinite(res_xy)) or dist_vox <= 0 or res_xy <= 0:
        return DEFAULT_SPINE_DIST_UM
    return dist_vox * res_xy


def merge_bright_pass_labels(
    lab_normal: np.ndarray,
    lab_bright: np.ndarray,
    *,
    xy_um: float,
    keepout_um: float = KEEPOUT_UM,
    spine_guard_um: float = SPINE_GUARD_UM,
    dendrite_guard_um: float = DENDRITE_GUARD_UM,
    spine_value: int = 1,
    dendrite_value: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Merge bright-pass labels into normal-pass labels (both ZYX, same grid).

    Every normal-pass voxel keeps its label. A bright-pass voxel is added only where the
    normal pass is background and, in the XY projection over all z, farther than
    ``keepout_um`` from any normal-pass label. In addition, a bright-pass spine voxel
    must be farther than ``spine_guard_um`` and a bright-pass dendrite voxel farther
    than ``dendrite_guard_um`` (at least ``spine_guard_um``) from any normal-pass
    spine. Distances in the XY projection are never larger than the 3-D distances
    RESPAN measures, so the guards hold in 3-D as well.

    Returns (merged labels, mask of added voxels, statistics).
    """
    if lab_normal.shape != lab_bright.shape:
        raise ValueError(f"label shapes differ: {lab_normal.shape} vs {lab_bright.shape}")
    dendrite_guard_um = max(float(dendrite_guard_um), float(spine_guard_um))
    near_normal = np.zeros(lab_normal.shape[1:], dtype=bool)
    normal_mip = (lab_normal > 0).any(axis=0)
    if normal_mip.any():
        near_normal = ndi.distance_transform_edt(~normal_mip) <= float(keepout_um) / float(xy_um)
    spine_mip = (lab_normal == spine_value).any(axis=0)
    if spine_mip.any():
        spine_dist_px = ndi.distance_transform_edt(~spine_mip)
    else:
        spine_dist_px = np.full(lab_normal.shape[1:], np.inf)
    blocked_spine = near_normal | (spine_dist_px <= float(spine_guard_um) / float(xy_um))
    blocked_dend = near_normal | (spine_dist_px <= dendrite_guard_um / float(xy_um))
    background = lab_normal == 0
    add_dend = (lab_bright == dendrite_value) & background & ~blocked_dend[None]
    add_spine = (lab_bright == spine_value) & background & ~blocked_spine[None]

    merged = np.array(lab_normal, copy=True)
    merged[add_dend] = dendrite_value
    merged[add_spine] = spine_value
    added = add_dend | add_spine
    stats = {
        "added_dendrite_vox": int(add_dend.sum()),
        "added_spine_vox": int(add_spine.sum()),
        "added_spine_components": int(ndi.label(add_spine)[1]),
        "normal_fg_vox": int((lab_normal > 0).sum()),
        "bright_fg_vox": int((lab_bright > 0).sum()),
        "keepout_um": float(keepout_um),
        "spine_guard_um": float(spine_guard_um),
        "dendrite_guard_um": float(dendrite_guard_um),
    }
    return merged, added, stats


def bright_input_name(normal_input_name: str) -> str:
    """``case_0000.tif`` -> ``case__brightpass_0000.tif``."""
    if not normal_input_name.endswith(_NNUNET_INPUT_TAIL):
        raise ValueError(f"not an nnU-Net input name: {normal_input_name}")
    return normal_input_name[: -len(_NNUNET_INPUT_TAIL)] + BRIGHT_PASS_SUFFIX + _NNUNET_INPUT_TAIL


def bright_pass_spine_id(merged_run_spine_id: int) -> int:
    """Id under which a spine found only by the bright pass is reported (files _idNNNN)."""
    return BRIGHT_ID_OFFSET + int(merged_run_spine_id)


def audit_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / BRIGHT_PASS_DIRNAME


def merged_run_dir(run_dir: str | Path) -> Path:
    """Folder of the second RESPAN analysis (merged labels)."""
    return audit_dir(run_dir) / MERGED_RUN_DIRNAME


def merged_labels_path(run_dir: str | Path, case: str) -> Path:
    """Merged labels on the model grid, as RESPAN's analysis expects them."""
    return audit_dir(run_dir) / f"{case}_labels_merged.tif"


def added_mask_path(run_dir: str | Path, case: str) -> Path:
    """Mask of bright-pass-added voxels on the final label grid (written after RESPAN)."""
    return audit_dir(run_dir) / f"{case}_added_mask.tif"


def _log(logger: Any, message: str) -> None:
    if logger is not None:
        logger.info(message)
    else:
        print(message, flush=True)


def _merge_one_case(
    case: str,
    output_dir: Path,
    audit: Path,
    xy_um: float,
    padded: bool = False,
    dendrite_guard_um: float = DENDRITE_GUARD_UM,
) -> dict[str, Any]:
    """Merge one case; the normal label file in ``output_dir`` is left untouched."""
    normal_path = output_dir / f"{case}.tif"
    bright_path = output_dir / f"{case}{BRIGHT_PASS_SUFFIX}.tif"
    record: dict[str, Any] = {"case": case}
    if not normal_path.is_file():
        record["status"] = "normal labels missing"
        return record
    if not bright_path.is_file():
        record["status"] = "bright-pass labels missing; normal labels only"
        return record
    lab_normal = tifffile.imread(normal_path)
    lab_bright = tifffile.imread(bright_path)
    merged, added, stats = merge_bright_pass_labels(lab_normal, lab_bright, xy_um=xy_um,
                                                    dendrite_guard_um=dendrite_guard_um)
    record.update(stats)
    # RESPAN removes its z padding from the normal labels after this step; the merged
    # copy must be in the same state when the second analysis reads it.
    unpad = (lambda a: a[2:-2]) if padded and lab_normal.shape[0] > 4 else (lambda a: a)
    shutil.move(str(bright_path), str(audit / f"{case}_labels_bright.tif"))
    tifffile.imwrite(audit / f"{case}_added_mask_model_grid.tif", unpad(added).astype(np.uint8),
                     compression="zlib")
    tifffile.imwrite(merged_labels_path(audit.parent, case), unpad(merged).astype(np.uint8),
                     compression="zlib")
    record["status"] = "merged"
    return record


def read_record(run_dir: str | Path) -> dict[str, Any] | None:
    path = audit_dir(run_dir) / RECORD_FILENAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def added_voxels(run_dir: str | Path, case: str) -> int:
    """Voxels the bright pass added for ``case`` (0 when it ran but added nothing, -1 if absent)."""
    rec = read_record(run_dir)
    if rec is None:
        return -1
    for r in rec.get("records", []):
        if r.get("case") == case:
            return int(r.get("added_dendrite_vox", 0)) + int(r.get("added_spine_vox", 0))
    return -1


def prepare_merged_run(run_dir: str | Path, case: str, image_path: str | Path) -> Path | None:
    """Folder for the second RESPAN analysis, or None when the bright pass added nothing.

    Holds the stack (hard link or copy), the run's Analysis_Settings.yaml and the merged
    labels as ``Validation_Data/Segmentation_Labels/<case>.tif`` (RESPAN's layout).
    """
    run_dir = Path(run_dir)
    image_path = Path(image_path)
    labels = merged_labels_path(run_dir, case)
    if added_voxels(run_dir, case) <= 0 or not labels.is_file():
        return None
    mdir = merged_run_dir(run_dir)
    if mdir.exists():
        shutil.rmtree(mdir)
    label_dir = mdir / "Validation_Data" / "Segmentation_Labels"
    label_dir.mkdir(parents=True)
    target = mdir / image_path.name
    try:
        os.link(image_path, target)
    except OSError:
        shutil.copy2(image_path, target)
    settings_yaml = run_dir / "Analysis_Settings.yaml"
    if settings_yaml.is_file():
        shutil.copy2(settings_yaml, mdir / settings_yaml.name)
    shutil.copy2(labels, label_dir / image_path.name)
    return mdir


def merged_run_outputs(run_dir: str | Path, case: str) -> tuple[Path, Path, Path] | None:
    """(merged run folder, its final labels, its spine table) once the second analysis ran."""
    mdir = merged_run_dir(run_dir)
    labels = mdir / "Validation_Data" / "Segmentation_Labels" / f"{case}.tif"
    table = mdir / "Tables" / f"{case}_detected_spines.csv"
    if labels.is_file() and table.is_file() and added_mask_path(run_dir, case).is_file():
        return mdir, labels, table
    return None


def write_added_mask_on_label_grid(run_dir: str | Path, case: str, label_path: str | Path) -> Path | None:
    """Resize the model-grid added-voxel mask to the final label grid (as RESPAN does labels).

    Call after RESPAN's analysis, which rescales the labels back to the stack's own
    grid. Returns the written mask path, or None when the bright pass added nothing.
    """
    from skimage.transform import resize

    src = audit_dir(run_dir) / f"{case}_added_mask_model_grid.tif"
    label_path = Path(label_path)
    if not src.is_file() or not label_path.is_file():
        return None
    mask = tifffile.imread(src)
    shape = tifffile.imread(label_path).shape
    if mask.shape != shape:
        mask = resize(mask, shape, order=0, mode="constant", preserve_range=True, anti_aliasing=None)
    out = added_mask_path(run_dir, case)
    tifffile.imwrite(out, (np.asarray(mask) > 0).astype(np.uint8), compression="zlib")
    return out


def load_added_mask(run_dir: str | Path, case: str) -> np.ndarray | None:
    """Bright-pass-added voxels on the final label grid, or None if absent."""
    path = added_mask_path(run_dir, case)
    if not path.is_file():
        return None
    return tifffile.imread(path) > 0


def clear_bright_pass_outputs(run_dir: str | Path) -> None:
    """Remove bright-pass files of an earlier run so they cannot be mistaken for this run's."""
    path = audit_dir(run_dir)
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def attribute_bright_pass_rows(
    merged_labels_zyx: np.ndarray,
    normal_labels_zyx: np.ndarray,
    added_zyx: np.ndarray,
    spine_positions_yx: list[tuple[float, float]],
    *,
    spine_value: int = 1,
) -> list[bool]:
    """Per spine of the merged-label analysis: True if it sits on bright-pass spine labels.

    A spine is attributed to the pass whose spine labels lie nearest to its (y, x)
    position; the two kinds of spine labels are at least ``SPINE_GUARD_UM`` apart.
    Spines of the normal pass are reported from the normal analysis instead, so they
    are never taken from the merged-label analysis.
    """
    added_spine_mip = (np.asarray(added_zyx, bool) & (np.asarray(merged_labels_zyx) == spine_value)).any(axis=0)
    flags = [False] * len(spine_positions_yx)
    if not added_spine_mip.any():
        return flags
    d_added = ndi.distance_transform_edt(~added_spine_mip)
    normal_spine_mip = (np.asarray(normal_labels_zyx) == spine_value).any(axis=0)
    d_normal = (ndi.distance_transform_edt(~normal_spine_mip) if normal_spine_mip.any()
                else np.full(added_spine_mip.shape, np.inf))
    h, w = added_spine_mip.shape
    for i, (y, x) in enumerate(spine_positions_yx):
        yi = int(np.clip(round(float(y)), 0, h - 1))
        xi = int(np.clip(round(float(x)), 0, w - 1))
        flags[i] = bool(d_added[yi, xi] < d_normal[yi, xi])
    return flags


def _clear_bright_files(bright_inputs: list[Path], output_dir: Path, audit: Path, logger: Any) -> None:
    """Take every bright-pass file out of RESPAN's folders; never raises.

    Equalized inputs are kept in the audit folder for the record (deleted if that fails);
    nnU-Net outputs of the equalized copies are deleted.
    """
    for bright_in in bright_inputs:
        if not bright_in.is_file():
            continue
        try:
            shutil.move(str(bright_in), str(audit / bright_in.name))
        except OSError:
            try:
                bright_in.unlink()
            except OSError as exc:
                _log(logger, f"  WARNING: could not remove {bright_in} ({exc!r}).")
    try:
        leftovers = [p for p in output_dir.glob(f"*{BRIGHT_PASS_SUFFIX}*") if p.is_file()]
    except OSError as exc:
        _log(logger, f"  WARNING: could not list {output_dir} ({exc!r}).")
        return
    for leftover in leftovers:
        try:
            leftover.unlink()
        except OSError as exc:
            _log(logger, f"  WARNING: could not remove {leftover} ({exc!r}).")


def _write_record(audit: Path, payload: dict[str, Any], logger: Any) -> None:
    """Write the bright-pass record. Without it no second analysis runs (added_voxels < 0)."""
    try:
        audit.mkdir(parents=True, exist_ok=True)
        (audit / RECORD_FILENAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        _log(logger, f"  WARNING: bright-pass record not written ({exc!r}); normal-pass spines only.")


@contextmanager
def bright_pass_hook(
    sr_module: Any,
    run_dir: str | Path,
    *,
    enabled: bool = True,
    logger: Any = None,
) -> Iterator[None]:
    """Run the bright pass inside RESPAN's nnU-Net step (see module docstring)."""
    if not enabled:
        yield
        return
    original = sr_module.run_nnunet_predict
    run_dir = Path(run_dir)

    def _predict_with_bright_pass(
        nnunet_predict_bat: str,
        input_dir: str,
        output_dir: str,
        dataset_id: str,
        nnunet_type: str,
        settings: Any,
        logger_: Any,
    ) -> int:
        # Whatever fails in the bright pass, the normal inputs are still segmented and their
        # labels are those of a run without it; the pass is then recorded as skipped.
        t0 = time.time()
        log = logger_ if logger_ is not None else logger
        args = (nnunet_predict_bat, input_dir, output_dir, dataset_id, nnunet_type, settings, logger_)
        in_dir, out_dir = Path(input_dir), Path(output_dir)
        audit = audit_dir(run_dir)
        cases = [p for p in sorted(in_dir.glob(f"*{_NNUNET_INPUT_TAIL}")) if BRIGHT_PASS_SUFFIX not in p.name]
        xy_um = float(getattr(settings, "model_resXY", 0.102))
        spine_dist_um = respan_spine_dist_um(settings)
        dendrite_guard_um = max(SPINE_GUARD_UM, spine_dist_um + DENDRITE_GUARD_MARGIN_UM)
        transform_info: dict[str, Any] = {}
        bright_inputs: list[Path] = []
        records: list[dict[str, Any]] = []

        def _skipped(reason: str) -> list[dict[str, Any]]:
            return [{"case": p.name[: -len(_NNUNET_INPUT_TAIL)], "status": f"skipped: {reason}"} for p in cases]

        def _payload() -> dict[str, Any]:
            return {
                "seconds": round(time.time() - t0, 1),
                "respan_spine_dist_um": round(spine_dist_um, 4),
                "dendrite_guard_um": round(dendrite_guard_um, 4),
                "records": records,
            }

        try:
            audit.mkdir(parents=True, exist_ok=True)
            for path in cases:
                vol = tifffile.imread(path)
                equalized, info = equalize_local_brightness(vol, xy_um=xy_um)
                bright_in = in_dir / bright_input_name(path.name)
                bright_inputs.append(bright_in)  # listed first, so a partial file is removed too
                tifffile.imwrite(bright_in, equalized, photometric="minisblack")
                transform_info[path.name] = info
        except Exception as exc:  # never lose the normal segmentation
            reason = f"equalized copy failed: {exc!r}"
            _log(log, f"  WARNING: bright pass skipped ({reason}); normal segmentation only.")
            _clear_bright_files(bright_inputs, out_dir, audit, log)
            returncode = original(*args)
            records = _skipped(reason)
            _write_record(audit, _payload(), log)
            return returncode

        _log(log, f"  Bright pass: also segmenting {len(cases)} brightness-equalized copy(ies).")
        try:
            try:
                returncode = original(*args)
                failure = "" if returncode == 0 else f"return code {returncode}"
            except Exception as exc:
                failure = repr(exc)
            if failure:
                # Same call without the equalized copies, so they cannot cost the normal labels
                # (an error of this call propagates, as it would without the bright pass).
                reason = f"nnU-Net failed with the equalized copies ({failure})"
                _log(log, f"  WARNING: {reason}; segmenting the normal input(s) alone.")
                _clear_bright_files(bright_inputs, out_dir, audit, log)
                bright_inputs = []
                records = _skipped(reason)
                returncode = original(*args)
            else:
                padding = np.asarray(getattr(settings, "padding_req", []), dtype=float).ravel()
                for index, path in enumerate(cases):
                    case = path.name[: -len(_NNUNET_INPUT_TAIL)]
                    padded = bool(index < padding.size and padding[index] == 1)
                    try:
                        rec = _merge_one_case(case, out_dir, audit, xy_um, padded=padded,
                                              dendrite_guard_um=dendrite_guard_um)
                    except Exception as exc:  # never lose the normal labels
                        rec = {"case": case, "status": f"merge failed: {exc!r}; normal labels only"}
                    rec["transform"] = transform_info.get(path.name, {})
                    records.append(rec)
                    _log(log, f"  Bright pass {case}: {rec.get('status')} "
                              f"(+{rec.get('added_dendrite_vox', 0)} dendrite, "
                              f"+{rec.get('added_spine_vox', 0)} spine voxels)")
        finally:
            # RESPAN must only see its own one input and one label file per stack.
            _clear_bright_files(bright_inputs, out_dir, audit, log)
        _write_record(audit, _payload(), log)
        return returncode

    sr_module.run_nnunet_predict = _predict_with_bright_pass
    try:
        yield
    finally:
        sr_module.run_nnunet_predict = original
