"""Self-tests for the bright-structure pass (no GPU, no RESPAN install needed).

Run with:  python -m pytest test_bright_pass.py -q
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import tifffile

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from respan_runner.bright_pass import (  # noqa: E402
    BRIGHT_ID_OFFSET,
    BRIGHT_PASS_DIRNAME,
    RECORD_FILENAME,
    added_voxels,
    attribute_bright_pass_rows,
    bright_input_name,
    bright_pass_hook,
    bright_pass_spine_id,
    clear_bright_pass_outputs,
    equalize_local_brightness,
    load_added_mask,
    merge_bright_pass_labels,
    merged_labels_path,
    merged_run_dir,
    merged_run_outputs,
    prepare_merged_run,
    respan_spine_dist_um,
    write_added_mask_on_label_grid,
)

XY_UM = 0.1  # 1 um = 10 px: keep-out 10 px, spine guard 30 px, dendrite guard 45 px
CASE = "stack_ch2_zyx"


def _empty(shape=(6, 80, 80)) -> np.ndarray:
    return np.zeros(shape, dtype=np.uint8)


# --- label merge -------------------------------------------------------------------------

def test_merge_never_changes_normal_labels() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        lab_a = rng.choice([0, 0, 0, 1, 2], size=(5, 40, 40)).astype(np.uint8)
        lab_b = rng.choice([0, 1, 2], size=(5, 40, 40)).astype(np.uint8)
        merged, added, _ = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM)
        assert np.array_equal(merged[lab_a > 0], lab_a[lab_a > 0])
        assert not added[lab_a > 0].any()


def test_far_branch_is_added_near_one_is_not() -> None:
    lab_a = _empty()
    lab_a[:, 10:70, 10:13] = 2          # bright shaft found by the normal pass
    lab_b = _empty()
    lab_b[:, 10:70, 11:14] = 2          # same shaft in the bright pass
    lab_b[:, 10:70, 50:53] = 2          # dim branch only the bright pass finds
    lab_b[2:4, 30:33, 53:56] = 1        # spine on the dim branch
    lab_b[2:4, 30:33, 15:18] = 1        # spine 3 px from the normal shaft: inside keep-out
    merged, added, stats = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM)
    assert (merged[:, 10:70, 50:53] == 2).all()
    assert (merged[2:4, 30:33, 53:56] == 1).all()
    assert (merged[2:4, 30:33, 15:18] == 0).all()
    assert stats["added_spine_components"] == 1
    assert added.sum() == stats["added_dendrite_vox"] + stats["added_spine_vox"]


def _distance_to_spines_px(lab: np.ndarray) -> np.ndarray:
    """XY distance (px) of every pixel to the nearest spine voxel of ``lab``."""
    from scipy import ndimage as ndi

    return ndi.distance_transform_edt(~(lab == 1).any(axis=0))


def test_nothing_is_added_near_a_normal_spine() -> None:
    lab_a = _empty((6, 120, 120))
    lab_a[:, 10:110, 10:13] = 2                 # normal dendrite
    lab_a[2:4, 58:61, 13:16] = 1                # normal spine
    lab_b = _empty((6, 120, 120))
    lab_b[:, 10:110, 40:43] = 2                 # new branch, 25-28 px from the spine
    lab_b[2:4, 30:33, 43:46] = 1                # new spine far from the normal spine
    merged, added, stats = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM)
    dist = _distance_to_spines_px(lab_a)
    assert not added[:, dist <= 30].any()                 # spine guard 3 um
    assert not (added & (merged == 2))[:, dist <= 45].any()   # dendrite guard 4.5 um
    assert (merged[:, 102:110, 40:43] == 2).all()         # far part of the branch added
    assert (merged[2:4, 30:33, 43:46] == 1).all()
    assert np.array_equal(merged[lab_a > 0], lab_a[lab_a > 0])
    assert stats["dendrite_guard_um"] == pytest.approx(4.5)


def test_added_dendrite_cannot_rescue_a_dropped_normal_spine() -> None:
    """Regression (20261124 DMSO_3_pos1__highmag_10): RESPAN drops a normal-pass spine
    label with no dendrite within 4 um. A bright-pass branch 3.5 um away must not be
    added there, or RESPAN keeps that spine and it changes its neighbours' scores."""
    lab_a = _empty((6, 160, 160))
    lab_a[:, 10:150, 10:13] = 2                 # normal dendrite
    lab_a[2:4, 78:81, 70:73] = 1                # spine label ~5.8 um from it: RESPAN drops it
    lab_b = _empty((6, 160, 160))
    lab_b[:, 10:150, 107:110] = 2               # bright-pass branch 3.5 um from that label
    lab_b[2:4, 30:33, 104:107] = 1              # spine on the branch, far from the label
    merged, added, _ = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM)
    dist = _distance_to_spines_px(lab_a)
    new_dendrite = added & (merged == 2)
    assert new_dendrite.any()
    assert not new_dendrite[:, dist <= 45].any()
    # Everything RESPAN could still attach to the dropped label lies beyond 4 um.
    assert dist[new_dendrite.any(axis=0)].min() > 40
    assert (merged[:, 10:30, 107:110] == 2).all()
    assert (merged[2:4, 30:33, 104:107] == 1).all()


def test_spine_and_dendrite_guards_differ() -> None:
    lab_a = _empty((6, 160, 160))
    lab_a[:, 10:150, 10:13] = 2
    lab_a[2:4, 78:81, 13:16] = 1                # normal spine
    lab_b = _empty((6, 160, 160))
    lab_b[:, 10:150, 50:53] = 2                 # branch 35-38 px from the spine
    lab_b[2:4, 76:79, 47:50] = 1                # bright spine 32 px from the normal spine
    merged, _, _ = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM)
    assert (merged[2:4, 76:79, 47:50] == 1).all()          # beyond the 3 um spine guard
    assert (merged[:, 70:90, 50:53] == 0).all()            # within the 4.5 um dendrite guard
    assert (merged[:, 10:30, 50:53] == 2).all()
    # A smaller dendrite guard never undercuts the spine guard.
    merged_small, added_small, stats = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM,
                                                                dendrite_guard_um=1.0)
    assert stats["dendrite_guard_um"] == pytest.approx(3.0)
    assert not (added_small & (merged_small == 2))[:, _distance_to_spines_px(lab_a) <= 30].any()
    assert (merged_small[:, 70:90, 50:53] == 2).all()      # 3.5 um away: allowed with a 3 um guard


def test_respan_spine_dist_from_settings() -> None:
    settings = types.SimpleNamespace(neuron_spine_dist=round(4.0 / 0.142, 2), input_resXY=0.142)
    assert respan_spine_dist_um(settings) == pytest.approx(4.0, abs=0.01)
    assert respan_spine_dist_um(types.SimpleNamespace()) == pytest.approx(4.0)
    assert respan_spine_dist_um(types.SimpleNamespace(neuron_spine_dist=0, input_resXY=0.1)) == pytest.approx(4.0)
    assert respan_spine_dist_um(types.SimpleNamespace(neuron_spine_dist=60, input_resXY=0.1)) == pytest.approx(6.0)


def test_fragment_inside_keepout_is_not_added() -> None:
    lab_a = _empty()
    lab_a[:, 10:70, 10:13] = 2
    lab_b = _empty()
    lab_b[:, 30:34, 15:20] = 2                  # only inside the 1 um zone
    merged, added, _ = merge_bright_pass_labels(lab_a, lab_b, xy_um=XY_UM)
    assert np.array_equal(merged, lab_a)
    assert not added.any()


def test_empty_normal_pass_takes_bright_labels() -> None:
    lab_b = _empty()
    lab_b[:, 10:70, 40:43] = 2
    lab_b[3, 30:32, 43:45] = 1
    merged, _, _ = merge_bright_pass_labels(_empty(), lab_b, xy_um=XY_UM)
    assert np.array_equal(merged, lab_b)


# --- equalization, names -----------------------------------------------------------------

def test_equalization_brings_dim_branch_close_to_bright_shaft() -> None:
    rng = np.random.default_rng(1)
    vol = rng.normal(100, 5, size=(5, 120, 120)).clip(0).astype(np.float32)
    vol[:, :, 20:26] += 5000             # bright shaft
    vol[:, :, 80:84] += 300              # dim branch, ~17x dimmer
    vol = vol.astype(np.uint16)
    out, info = equalize_local_brightness(vol, xy_um=0.1)
    assert out.dtype == np.uint16 and out.shape == vol.shape
    bright = float(np.median(out[:, :, 21:25]))
    dim = float(np.median(out[:, :, 81:83]))
    background = float(np.median(out[:, :, 50:60]))
    assert bright / dim < 2.0            # was ~17 before equalization
    assert dim > 5 * max(background, 1.0)
    assert int(out.max()) == int(vol.max())
    assert info["envelope_px"] == 30


def test_bright_input_name_and_ids() -> None:
    assert bright_input_name("a_002_ch2_zyx_0000.tif") == "a_002_ch2_zyx__brightpass_0000.tif"
    with pytest.raises(ValueError):
        bright_input_name("a.tif")
    assert bright_pass_spine_id(7) == BRIGHT_ID_OFFSET + 7 == 1007


# --- hook inside RESPAN's nnU-Net step ---------------------------------------------------

def _fake_sr(predicted: dict[str, np.ndarray], calls: list[list[str]], fail: bool = False):
    """Stand-in for RESPAN's segmentation module: one label file per nnU-Net input."""

    def run_nnunet_predict(bat, input_dir, output_dir, dataset_id, nnunet_type, settings, logger):
        names = sorted(p.name for p in Path(input_dir).glob("*_0000.tif"))
        calls.append(names)
        if fail:
            raise RuntimeError("nnU-Net crashed")
        for name in names:
            case = name[: -len("_0000.tif")]
            key = "bright" if case.endswith("__brightpass") else "normal"
            tifffile.imwrite(Path(output_dir) / f"{case}.tif", predicted[key])
            (Path(output_dir) / f"{case}.json").write_text("{}", encoding="utf-8")
        return 0

    return types.SimpleNamespace(run_nnunet_predict=run_nnunet_predict)


def _make_run(tmp: Path, shape=(6, 80, 80)) -> tuple[Path, Path, Path]:
    run_dir = tmp / "run"
    in_dir = run_dir / "nnUnet_input"
    out_dir = run_dir / "Validation_Data" / "Segmentation_Labels"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    vol = np.full(shape, 50, dtype=np.uint16)
    vol[:, 10:70, 10:13] = 5000
    vol[:, 10:70, 50:53] = 400
    tifffile.imwrite(in_dir / f"{CASE}_0000.tif", vol)
    return run_dir, in_dir, out_dir


def _run_hook(run_dir: Path, in_dir: Path, out_dir: Path, lab_a: np.ndarray, lab_b: np.ndarray,
              padding: np.ndarray | None = None) -> list[list[str]]:
    calls: list[list[str]] = []
    sr = _fake_sr({"normal": lab_a, "bright": lab_b}, calls)
    original = sr.run_nnunet_predict
    settings = types.SimpleNamespace(model_resXY=XY_UM,
                                     padding_req=np.zeros(1) if padding is None else padding)
    with bright_pass_hook(sr, run_dir, enabled=True):
        assert sr.run_nnunet_predict is not original
        rc = sr.run_nnunet_predict("bat", str(in_dir) + "/", str(out_dir) + "/", "220", "3d_fullres",
                                   settings, None)
    assert rc == 0
    assert sr.run_nnunet_predict is original
    return calls


def _labels_with_dim_branch(shape=(6, 80, 80)) -> tuple[np.ndarray, np.ndarray]:
    lab_a = _empty(shape)
    lab_a[:, 10:70, 10:13] = 2
    lab_b = lab_a.copy()
    lab_b[:, 10:70, 50:53] = 2
    return lab_a, lab_b


def test_hook_keeps_normal_labels_and_writes_merged_copy() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_hook_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a, lab_b = _labels_with_dim_branch()
        calls = _run_hook(run_dir, in_dir, out_dir, lab_a, lab_b)
        assert calls == [[f"{CASE}_0000.tif", f"{CASE}__brightpass_0000.tif"]]
        # RESPAN sees exactly its own input and label files, the label file unchanged.
        assert sorted(p.name for p in in_dir.iterdir()) == [f"{CASE}_0000.tif"]
        assert sorted(p.name for p in out_dir.glob("*.tif")) == [f"{CASE}.tif"]
        assert np.array_equal(tifffile.imread(out_dir / f"{CASE}.tif"), lab_a)
        # The merged labels for the second analysis live in the audit folder.
        merged = tifffile.imread(merged_labels_path(run_dir, CASE))
        assert np.array_equal(merged[lab_a > 0], lab_a[lab_a > 0])
        assert (merged[:, 10:70, 50:53] == 2).all()
        audit = run_dir / BRIGHT_PASS_DIRNAME
        record = json.loads((audit / RECORD_FILENAME).read_text(encoding="utf-8"))
        assert record["records"][0]["status"] == "merged"
        assert record["records"][0]["added_dendrite_vox"] == 6 * 60 * 3
        assert record["respan_spine_dist_um"] == pytest.approx(4.0)   # settings without the value
        assert record["dendrite_guard_um"] == pytest.approx(4.5)
        for name in (f"{CASE}_labels_bright.tif", f"{CASE}__brightpass_0000.tif",
                     f"{CASE}_added_mask_model_grid.tif", f"{CASE}_labels_merged.tif"):
            assert (audit / name).is_file(), name
        assert not (audit / f"{CASE}_labels_normal.tif").exists()
        assert added_voxels(run_dir, CASE) == 6 * 60 * 3

        # Labels are rescaled to the stack's own grid by RESPAN afterwards.
        final_labels = run_dir / "final_labels.tif"
        tifffile.imwrite(final_labels, np.zeros((6, 40, 40), dtype=np.uint8))
        written = write_added_mask_on_label_grid(run_dir, CASE, final_labels)
        assert written is not None
        mask = load_added_mask(run_dir, CASE)
        assert mask.shape == (6, 40, 40)
        assert mask[:, 5:35, 25:26].all() and not mask[:, :, :20].any()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hook_removes_z_padding_from_the_merged_copy() -> None:
    """RESPAN pads short stacks by 2 slices on each side and unpads its own labels later."""
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_pad_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp, shape=(10, 80, 80))
        lab_a, lab_b = _labels_with_dim_branch((10, 80, 80))
        _run_hook(run_dir, in_dir, out_dir, lab_a, lab_b, padding=np.ones(1))
        assert tifffile.imread(out_dir / f"{CASE}.tif").shape == (10, 80, 80)   # RESPAN unpads it
        assert tifffile.imread(merged_labels_path(run_dir, CASE)).shape == (6, 80, 80)
        audit = run_dir / BRIGHT_PASS_DIRNAME
        assert tifffile.imread(audit / f"{CASE}_added_mask_model_grid.tif").shape == (6, 80, 80)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hook_disabled_changes_nothing() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_off_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        calls: list[list[str]] = []
        sr = _fake_sr({"normal": _empty(), "bright": _empty()}, calls)
        original = sr.run_nnunet_predict
        with bright_pass_hook(sr, run_dir, enabled=False):
            assert sr.run_nnunet_predict is original
        assert not (run_dir / BRIGHT_PASS_DIRNAME).exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hook_cleans_up_when_prediction_fails() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_fail_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        calls: list[list[str]] = []
        sr = _fake_sr({}, calls, fail=True)
        original = sr.run_nnunet_predict
        settings = types.SimpleNamespace(model_resXY=XY_UM, padding_req=np.zeros(1))
        with pytest.raises(RuntimeError):
            with bright_pass_hook(sr, run_dir, enabled=True):
                sr.run_nnunet_predict("bat", str(in_dir), str(out_dir), "220", "3d_fullres", settings, None)
        assert sr.run_nnunet_predict is original
        assert sorted(p.name for p in in_dir.iterdir()) == [f"{CASE}_0000.tif"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _call_hook(sr, run_dir: Path, in_dir: Path, out_dir: Path) -> int:
    settings = types.SimpleNamespace(model_resXY=XY_UM, padding_req=np.zeros(1))
    with bright_pass_hook(sr, run_dir, enabled=True):
        return sr.run_nnunet_predict("bat", str(in_dir), str(out_dir), "220", "3d_fullres", settings, None)


def test_hook_segments_the_normal_input_when_the_equalized_copy_fails(monkeypatch) -> None:
    import respan_runner.bright_pass as bp

    def boom(*args, **kwargs):
        raise MemoryError("no memory for the equalized copy")

    monkeypatch.setattr(bp, "equalize_local_brightness", boom)
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_eqfail_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a, lab_b = _labels_with_dim_branch()
        calls: list[list[str]] = []
        assert _call_hook(_fake_sr({"normal": lab_a, "bright": lab_b}, calls), run_dir, in_dir, out_dir) == 0
        assert calls == [[f"{CASE}_0000.tif"]]
        assert sorted(p.name for p in in_dir.iterdir()) == [f"{CASE}_0000.tif"]
        assert np.array_equal(tifffile.imread(out_dir / f"{CASE}.tif"), lab_a)
        record = json.loads((run_dir / BRIGHT_PASS_DIRNAME / RECORD_FILENAME).read_text(encoding="utf-8"))
        assert record["records"][0]["status"].startswith("skipped: equalized copy failed")
        assert added_voxels(run_dir, CASE) == 0
        assert prepare_merged_run(run_dir, CASE, in_dir / f"{CASE}_0000.tif") is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hook_retries_without_the_copies_when_nnunet_fails_with_them() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_retry_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a, lab_b = _labels_with_dim_branch()
        calls: list[list[str]] = []
        fake = _fake_sr({"normal": lab_a, "bright": lab_b}, calls)

        def predict(bat, input_dir, output_dir, dataset_id, nnunet_type, settings, logger):
            names = sorted(p.name for p in Path(input_dir).glob("*_0000.tif"))
            if any("__brightpass" in n for n in names):
                calls.append(names)
                tifffile.imwrite(Path(output_dir) / f"{CASE}__brightpass.tif", lab_b)  # partial output
                return 1
            return fake.run_nnunet_predict(bat, input_dir, output_dir, dataset_id, nnunet_type, settings, logger)

        sr = types.SimpleNamespace(run_nnunet_predict=predict)
        assert _call_hook(sr, run_dir, in_dir, out_dir) == 0
        assert calls == [[f"{CASE}_0000.tif", f"{CASE}__brightpass_0000.tif"], [f"{CASE}_0000.tif"]]
        assert sorted(p.name for p in in_dir.iterdir()) == [f"{CASE}_0000.tif"]
        assert sorted(p.name for p in out_dir.glob("*.tif")) == [f"{CASE}.tif"]
        assert np.array_equal(tifffile.imread(out_dir / f"{CASE}.tif"), lab_a)
        record = json.loads((run_dir / BRIGHT_PASS_DIRNAME / RECORD_FILENAME).read_text(encoding="utf-8"))
        assert record["records"][0]["status"].startswith("skipped: nnU-Net failed with the equalized copies")
        assert added_voxels(run_dir, CASE) == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hook_returns_the_normal_failure_when_nnunet_fails_alone_too() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_fail_code_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        calls: list[list[str]] = []

        def predict(bat, input_dir, output_dir, dataset_id, nnunet_type, settings, logger):
            calls.append(sorted(p.name for p in Path(input_dir).glob("*_0000.tif")))
            return 3

        sr = types.SimpleNamespace(run_nnunet_predict=predict)
        assert _call_hook(sr, run_dir, in_dir, out_dir) == 3   # RESPAN then fails as without the pass
        assert calls[-1] == [f"{CASE}_0000.tif"]
        assert sorted(p.name for p in in_dir.iterdir()) == [f"{CASE}_0000.tif"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_merged_analysis_setup_failure_keeps_the_normal_result(monkeypatch) -> None:
    """The 2026-12-14 regression failure: the merged-run folder could not be set up
    (path beyond MAX_PATH); the run must go on with the normal analysis."""
    import logging

    rff = pytest.importorskip("respan_runner.run_from_flim")   # needs the RESPAN environment
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_setup_fail_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a, lab_b = _labels_with_dim_branch()
        _run_hook(run_dir, in_dir, out_dir, lab_a, lab_b)
        tiff_path = run_dir / f"{CASE}.tif"
        tifffile.imwrite(tiff_path, tifffile.imread(in_dir / f"{CASE}_0000.tif"))

        def setup_fails(run_dir_, case, image_path):
            merged_run_dir(run_dir_).mkdir(parents=True)     # partly set up, then fails
            raise FileNotFoundError("path too long")

        monkeypatch.setattr(rff, "prepare_merged_run", setup_fails)
        logger = logging.getLogger("bright_pass_test")
        assert rff._analyze_merged_labels(run_dir, tiff_path, None, 0, logger) is None
        assert not merged_run_dir(run_dir).exists()
        assert merged_run_outputs(run_dir, CASE) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_missing_bright_labels_keep_normal_labels() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_missing_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a = _empty()
        lab_a[:, 10:70, 10:13] = 2

        def run_nnunet_predict(bat, input_dir, output_dir, dataset_id, nnunet_type, settings, logger):
            tifffile.imwrite(Path(output_dir) / f"{CASE}.tif", lab_a)  # bright case not written
            return 0

        sr = types.SimpleNamespace(run_nnunet_predict=run_nnunet_predict)
        settings = types.SimpleNamespace(model_resXY=XY_UM, padding_req=np.zeros(1))
        with bright_pass_hook(sr, run_dir, enabled=True):
            sr.run_nnunet_predict("bat", str(in_dir), str(out_dir), "220", "3d_fullres", settings, None)
        assert np.array_equal(tifffile.imread(out_dir / f"{CASE}.tif"), lab_a)
        record = json.loads((run_dir / BRIGHT_PASS_DIRNAME / RECORD_FILENAME).read_text(encoding="utf-8"))
        assert record["records"][0]["status"].startswith("bright-pass labels missing")
        assert added_voxels(run_dir, CASE) == 0
        assert prepare_merged_run(run_dir, CASE, in_dir / f"{CASE}_0000.tif") is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- second analysis of the merged labels -------------------------------------------------

def test_prepare_merged_run_lays_out_a_respan_folder() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_merged_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a, lab_b = _labels_with_dim_branch()
        _run_hook(run_dir, in_dir, out_dir, lab_a, lab_b)
        image = run_dir / f"{CASE}.tif"
        tifffile.imwrite(image, np.ones((6, 80, 80), dtype=np.uint16))
        (run_dir / "Analysis_Settings.yaml").write_text("roi_min: 1\n", encoding="utf-8")
        assert merged_run_outputs(run_dir, CASE) is None
        mdir = prepare_merged_run(run_dir, CASE, image)
        assert mdir == merged_run_dir(run_dir)
        assert (mdir / image.name).is_file()
        assert (mdir / "Analysis_Settings.yaml").read_text(encoding="utf-8") == "roi_min: 1\n"
        labels = tifffile.imread(mdir / "Validation_Data" / "Segmentation_Labels" / image.name)
        assert (labels[:, 10:70, 50:53] == 2).all() and (labels[:, 10:70, 10:13] == 2).all()
        # Outputs count only once RESPAN's analysis wrote its table and the mask was resized.
        (mdir / "Tables").mkdir()
        (mdir / "Tables" / f"{CASE}_detected_spines.csv").write_text("spine_id,x,y,z\n", encoding="utf-8")
        assert merged_run_outputs(run_dir, CASE) is None
        write_added_mask_on_label_grid(run_dir, CASE, mdir / "Validation_Data" / "Segmentation_Labels" / image.name)
        out = merged_run_outputs(run_dir, CASE)
        assert out is not None and out[0] == mdir
        # Preparing again starts from a clean folder.
        mdir2 = prepare_merged_run(run_dir, CASE, image)
        assert not (mdir2 / "Tables").exists()
        assert np.array_equal(tifffile.imread(out_dir / f"{CASE}.tif"), lab_a)   # never touched
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_added_voxels_without_a_bright_pass() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_none_"))
    try:
        assert added_voxels(tmp, CASE) == -1
        assert prepare_merged_run(tmp, CASE, tmp / "x.tif") is None
        assert merged_run_outputs(tmp, CASE) is None
        assert load_added_mask(tmp, CASE) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_attribute_rows_to_their_pass() -> None:
    normal = _empty((6, 120, 120))
    normal[:, 10:110, 10:13] = 2
    normal[2:4, 58:61, 13:16] = 1
    merged = normal.copy()
    merged[:, 10:110, 80:83] = 2
    merged[2:4, 30:33, 83:86] = 1
    added = merged != normal
    flags = attribute_bright_pass_rows(merged, normal, added, [(59.4, 14.6), (31.0, 84.2), (90.0, 70.0)])
    assert flags == [False, True, True]          # the third sits nearer the added spine
    assert attribute_bright_pass_rows(normal, normal, np.zeros_like(added), [(31.0, 84.2)]) == [False]
    # Without normal spine labels every spine near added spine labels is a bright-pass spine.
    assert attribute_bright_pass_rows(merged, np.zeros_like(normal), added, [(31.0, 84.2)]) == [True]


def test_clear_bright_pass_outputs() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_pass_clear_"))
    try:
        run_dir, in_dir, out_dir = _make_run(tmp)
        lab_a, lab_b = _labels_with_dim_branch()
        _run_hook(run_dir, in_dir, out_dir, lab_a, lab_b)
        assert (run_dir / BRIGHT_PASS_DIRNAME).is_dir()
        clear_bright_pass_outputs(run_dir)
        assert not (run_dir / BRIGHT_PASS_DIRNAME).exists()
        clear_bright_pass_outputs(run_dir)              # no error when already gone
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
