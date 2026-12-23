"""Self-tests: the bright-structure pass never changes how normal-pass spines are judged.

The normal-pass spines come from RESPAN's usual analysis; spines found only by the bright
pass come from a second analysis of the merged labels (ids BRIGHT_ID_OFFSET + id). Runs
without GPU or RESPAN outputs, with pytest or as a plain script:
    python test_bright_pass_core.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import respan_mushroom_core as core  # noqa: E402
from respan_runner.bright_pass import BRIGHT_ID_OFFSET, BRIGHT_PASS_DIRNAME, MERGED_RUN_DIRNAME  # noqa: E402

STEM = "stack_ch2_zyx"
SHAPE = (6, 120, 120)


# --- nearest neighbour -------------------------------------------------------------------

def _rows() -> list[dict]:
    # 0.1 um/px: normal spines 1 and 2 are 6 um apart, bright-pass spine 1003 sits between them.
    normal = [{"spine_id": "1", "x": "0", "y": "0"}, {"spine_id": "2", "x": "60", "y": "0"}]
    bright = [{"spine_id": "1003", "x": "30", "y": "0"}]
    return normal + bright


def test_nearest_neighbor_unchanged_by_default() -> None:
    rows = _rows()
    core._add_nearest_neighbor_xy(rows, 0.1)
    assert rows[0]["nearest_neighbor_spine_id"] == 1003
    assert np.isclose(rows[0]["nearest_neighbor_xy_um"], 3.0)


def test_nearest_neighbor_of_normal_spines_ignores_bright_pass_spines() -> None:
    rows = _rows()
    normal, bright = rows[:2], rows[2:]
    core._add_nearest_neighbor_xy(normal, 0.1)
    core._add_nearest_neighbor_xy(bright, 0.1, reference_rows=normal + bright)
    assert normal[0]["nearest_neighbor_spine_id"] == 2
    assert np.isclose(normal[0]["nearest_neighbor_xy_um"], 6.0)
    assert normal[1]["nearest_neighbor_spine_id"] == 1
    assert np.isclose(bright[0]["nearest_neighbor_xy_um"], 3.0)      # sees every spine
    assert bright[0]["nearest_neighbor_spine_id"] in (1, 2)


def test_nearest_neighbor_excludes_only_the_row_itself() -> None:
    # Two spines at the same position in different analyses are neighbours at 0 um.
    normal = [{"spine_id": "4", "x": "10", "y": "10"}]
    bright = [{"spine_id": "1004", "x": "10", "y": "10"}]
    core._add_nearest_neighbor_xy(bright, 0.1, reference_rows=normal + bright)
    assert bright[0]["nearest_neighbor_spine_id"] == 4
    assert np.isclose(bright[0]["nearest_neighbor_xy_um"], 0.0)


# --- fake run folder with a second (merged-label) analysis --------------------------------

def _labels() -> tuple[np.ndarray, np.ndarray]:
    normal = np.zeros(SHAPE, dtype=np.uint8)
    normal[:, 10:110, 10:13] = 2
    normal[2:4, 58:61, 13:16] = 1
    merged = normal.copy()
    merged[:, 10:110, 80:83] = 2
    merged[2:4, 30:33, 83:86] = 1
    return normal, merged


def _vols(spines_filtered: np.ndarray) -> np.ndarray:
    """Validation_Vols layout (z, channel, y, x) with only spines_filtered filled in."""
    vol = np.zeros((SHAPE[0], 6, SHAPE[1], SHAPE[2]), dtype=np.uint16)
    vol[:, core.VOL_CH_SPINES_FILTERED] = spines_filtered
    return vol


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    lines = [",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_run(tmp: Path, *, with_vols: bool = True) -> tuple[Path, Path]:
    """Run folder: normal spine id 1; merged analysis: normal spine id 2, bright spine id 1."""
    normal, merged = _labels()
    run_dir = tmp / "run"
    label_path = run_dir / "Validation_Data" / "Segmentation_Labels" / f"{STEM}.tif"
    label_path.parent.mkdir(parents=True)
    tifffile.imwrite(label_path, normal)
    mdir = run_dir / BRIGHT_PASS_DIRNAME / MERGED_RUN_DIRNAME
    (mdir / "Validation_Data" / "Segmentation_Labels").mkdir(parents=True)
    tifffile.imwrite(mdir / "Validation_Data" / "Segmentation_Labels" / f"{STEM}.tif", merged)
    _write_csv(mdir / "Tables" / f"{STEM}_detected_spines.csv", [
        {"spine_id": 1, "x": 84.2, "y": 31.0, "z": 2.5, "head_vol": 0.2},
        {"spine_id": 2, "x": 14.6, "y": 59.4, "z": 2.5, "head_vol": 0.3},
    ])
    tifffile.imwrite(run_dir / BRIGHT_PASS_DIRNAME / f"{STEM}_added_mask.tif",
                     (merged != normal).astype(np.uint8))
    if with_vols:
        sf_normal = np.zeros(SHAPE, dtype=np.uint16)
        sf_normal[2:4, 58:61, 13:16] = 1
        (run_dir / "Validation_Data" / "Validation_Vols").mkdir(parents=True)
        tifffile.imwrite(core.validation_vols_path(run_dir, STEM), _vols(sf_normal))
        sf_merged = np.zeros(SHAPE, dtype=np.uint16)
        sf_merged[2:4, 58:61, 13:16] = 2
        sf_merged[2:4, 30:33, 83:86] = 1
        (mdir / "Validation_Data" / "Validation_Vols").mkdir(parents=True)
        tifffile.imwrite(core.validation_vols_path(mdir, STEM), _vols(sf_merged))
    return run_dir, label_path


def test_load_bright_pass_spines_keeps_only_bright_pass_rows() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_core_load_"))
    try:
        run_dir, label_path = _make_run(tmp)
        bright = core.load_bright_pass_spines(run_dir, STEM, label_path, verbose=False)
        assert bright is not None
        assert [r["spine_id"] for r in bright.rows] == [str(BRIGHT_ID_OFFSET + 1)]
        assert bright.rows[0]["bright_pass_respan_id"] == 1
        assert bright.merged_id == {BRIGHT_ID_OFFSET + 1: 1}
        assert bright.is_bright(1001) and not bright.is_bright(1) and not bright.is_bright(2)
        assert (bright.class_labels_zyx[:, 10:110, 80:83] == 2).all()
        assert bright.respan_volumes is not None
        assert (bright.respan_volumes["spines_filtered"] == 1).sum() == 2 * 3 * 3
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_load_bright_pass_spines_none_without_outputs_or_on_mismatch() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_core_none_"))
    try:
        run_dir, label_path = _make_run(tmp)
        assert core.load_bright_pass_spines(tmp / "elsewhere", STEM, label_path, verbose=False) is None
        tifffile.imwrite(label_path, np.zeros((6, 60, 60), dtype=np.uint8))   # labels edited/rescaled
        assert core.load_bright_pass_spines(run_dir, STEM, label_path, verbose=False) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_load_bright_pass_spines_none_when_outputs_are_unreadable() -> None:
    """A damaged second analysis must never cost the normal-pass spines."""
    tmp = Path(tempfile.mkdtemp(prefix="bright_core_damaged_"))
    try:
        run_dir, label_path = _make_run(tmp)
        merged_labels = run_dir / BRIGHT_PASS_DIRNAME / MERGED_RUN_DIRNAME / "Validation_Data" \
            / "Segmentation_Labels" / f"{STEM}.tif"
        merged_labels.write_bytes(b"not a tiff")
        assert core.load_bright_pass_spines(run_dir, STEM, label_path, verbose=False) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- typicality per source ----------------------------------------------------------------

def _bright_spines(labels_value: int) -> core.BrightPassSpines:
    labels = np.full((2, 4, 4), labels_value, dtype=np.uint8)
    return core.BrightPassSpines(rows=[], class_labels_zyx=labels, respan_volumes=None,
                                 merged_id={1003: 3}, run_dir=Path("."))


def test_typicality_uses_each_spines_own_labels() -> None:
    seen: dict[int, int] = {}
    calls: list[list[int]] = []

    def fake_typicality(zyx, labels, mushrooms, xy_um, z_um):
        calls.append(sorted(mushrooms))
        for sid in mushrooms:
            seen[int(sid)] = int(labels.max())
        return {sid: {"score": 0.9, "score_model": 0.9, "gates_failed": ""} for sid in mushrooms}, 0.6

    original = core.typicality_for_mushrooms
    core.typicality_for_mushrooms = fake_typicality
    try:
        normal_labels = np.full((2, 4, 4), 5, dtype=np.uint8)
        mushrooms = {1: {}, 2: {}, 1003: {}}
        scores, thr = core._typicality_for_sources(None, normal_labels, _bright_spines(7), mushrooms, 0.1, 1.0)
        assert seen == {1: 5, 2: 5, 1003: 7}
        assert calls == [[1, 2], [1003]]          # normal spines scored together, as before
        assert set(scores) == {1, 2, 1003} and thr == 0.6
        seen.clear()
        calls.clear()
        core._typicality_for_sources(None, normal_labels, None, {1: {}, 2: {}}, 0.1, 1.0)
        assert seen == {1: 5, 2: 5} and calls == [[1, 2]]   # no bright pass: as before
    finally:
        core.typicality_for_mushrooms = original


def test_typicality_failures() -> None:
    original = core.typicality_for_mushrooms
    try:
        core.typicality_for_mushrooms = lambda *a, **k: None
        assert core._typicality_for_sources(None, np.zeros((1, 2, 2)), _bright_spines(7),
                                            {1: {}, 1003: {}}, 0.1, 1.0) is None

        def only_normal(zyx, labels, mushrooms, xy_um, z_um):
            if int(labels.max()) == 7:
                return None
            return {sid: {"score": 0.8, "score_model": 0.8, "gates_failed": ""} for sid in mushrooms}, 0.6

        core.typicality_for_mushrooms = only_normal
        scores, thr = core._typicality_for_sources(None, np.full((1, 2, 2), 5), _bright_spines(7),
                                                   {1: {}, 1003: {}}, 0.1, 1.0)
        assert set(scores) == {1} and thr == 0.6          # bright spine falls back to auto_rating
    finally:
        core.typicality_for_mushrooms = original


# --- review bundle --------------------------------------------------------------------------

def _review_bundle(run_dir: Path, label_path: Path, *, extra_rows: dict | None = None) -> dict:
    normal_volumes = core.load_respan_volumes(run_dir, STEM)
    rows = {1: {"spine_id": "1", "x": "14.6", "y": "59.4", "z": "2.5"}}
    rows.update(extra_rows or {})
    bundle = {
        "class_labels_zyx": tifffile.imread(label_path),
        "respan_volumes": normal_volumes,
        "detected_rows": rows,
    }
    core._attach_bright_pass_to_review_bundle(bundle, run_dir, STEM, label_path)
    return bundle


def test_review_bundle_lists_bright_pass_spines_without_touching_normal_ones() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_core_review_"))
    try:
        run_dir, label_path = _make_run(tmp)
        normal_labels, merged_labels = _labels()
        normal_sf = core.load_respan_volumes(run_dir, STEM)["spines_filtered"].copy()
        bundle = _review_bundle(run_dir, label_path)
        assert sorted(bundle["detected_rows"]) == [1, 1001]
        assert bundle["detected_rows"][1001]["bright_pass_respan_id"] == 1
        # Normal labels and the normal spine's instance mask are unchanged.
        assert np.array_equal(bundle["class_labels_zyx"], normal_labels)
        shown = bundle["respan_volumes"]["spines_filtered"]
        assert np.array_equal(shown == 1, normal_sf == 1)
        assert (shown == 1001).sum() == 2 * 3 * 3 and (shown[2:4, 30:33, 83:86] == 1001).all()
        assert np.array_equal(shown[shown != 1001], normal_sf[shown != 1001])
        # Per-spine views: the normal spine sees the bundle itself, the bright one its own analysis.
        assert core.review_bundle_for_spine(bundle, 1) is bundle
        view = core.review_bundle_for_spine(bundle, 1001)
        assert np.array_equal(view["class_labels_zyx"], merged_labels)
        own = view["respan_volumes"]["spines_filtered"]
        assert (own[2:4, 30:33, 83:86] == 1001).all() and not (own == 1).any()
        assert bundle["class_labels_zyx"] is not view["class_labels_zyx"]
        assert core.review_label_source_columns(bundle, 1001) == {
            "respan_label_source": "bright_pass", "bright_pass_respan_id": 1}
        cols = core.review_label_source_columns(bundle, 1)
        assert cols["respan_label_source"] == "normal" and np.isnan(cols["bright_pass_respan_id"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_review_bundle_keeps_a_hand_drawn_row_with_the_same_id() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_core_manual_"))
    try:
        run_dir, label_path = _make_run(tmp)
        manual = {"spine_id": "1001", "x": "50", "y": "50", "z": "3"}
        bundle = _review_bundle(run_dir, label_path, extra_rows={1001: manual})
        assert bundle["detected_rows"][1001] is manual
        assert "bright_pass" not in bundle
        assert core.review_bundle_for_spine(bundle, 1001) is bundle
        assert core.review_label_source_columns(bundle, 1001) == {}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_review_bundle_without_bright_pass_is_unchanged() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bright_core_plain_"))
    try:
        run_dir, label_path = _make_run(tmp)
        shutil.rmtree(run_dir / BRIGHT_PASS_DIRNAME)
        bundle = _review_bundle(run_dir, label_path)
        assert sorted(bundle["detected_rows"]) == [1] and "bright_pass" not in bundle
        assert bundle["respan_volumes"]["spines_filtered"].max() == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_feature_upsert_keeps_label_source_columns() -> None:
    try:
        import pandas as pd
    except ImportError:  # e.g. a pytest-only env; the feature CSV code needs pandas anyway
        import pytest

        pytest.skip("pandas not installed in this environment")

    tmp = Path(tempfile.mkdtemp(prefix="bright_core_upsert_"))
    try:
        pd.DataFrame([{"respan_spine_id": 1001, "spine_index": 1001, "typicality_score": 0.8,
                       "respan_label_source": "bright_pass", "bright_pass_respan_id": 1}]).to_csv(
            tmp / "f_respan_mushroom_features.csv", index=False)
        core.upsert_feature_csv_row(tmp, "f", {"respan_spine_id": 1001, "spine_index": 1001, "head_vol": 0.2})
        row = pd.read_csv(tmp / "f_respan_mushroom_features.csv").iloc[0]
        assert row["respan_label_source"] == "bright_pass" and int(row["bright_pass_respan_id"]) == 1
        assert np.isclose(row["typicality_score"], 0.8) and np.isclose(row["head_vol"], 0.2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} passed")
