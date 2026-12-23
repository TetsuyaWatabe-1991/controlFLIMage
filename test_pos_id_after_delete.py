# -*- coding: utf-8 -*-
"""Headless checks for which position is shown after Delete in the lowmag clicker."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from multidim_tiff_viewer import (  # noqa: E402
    is_pointer_motion_event,
    key_event_is_repeat,
    pos_id_after_delete,
    pos_slider_upper,
    step_assigned_pos,
    step_z_slice,
    viewer_should_redraw,
)


def test_delete_middle_stays_on_the_position_that_slides_into_the_slot() -> None:
    # Positions 1,2,3,4. Delete 2. Old 3 is the new 2.
    assert pos_id_after_delete(2, 3) == 2


def test_delete_last_returns_to_position_1() -> None:
    assert pos_id_after_delete(4, 3) == 1
    assert pos_id_after_delete(1, 0) == 0


def test_delete_first_lands_on_the_new_first() -> None:
    assert pos_id_after_delete(1, 3) == 1


def test_arrow_keys_step_position_and_z() -> None:
    assert step_assigned_pos(2, 4, 1) == 3
    assert step_assigned_pos(2, 4, -1) == 1
    assert step_assigned_pos(1, 4, -1) == 1
    assert step_assigned_pos(4, 4, 1) == 4
    assert step_assigned_pos(0, 4, 1) == 1
    assert step_assigned_pos(0, 4, -1) == 4
    assert step_assigned_pos(0, 0, 1) == 0
    assert step_z_slice(3, 11, 1) == 4
    assert step_z_slice(1, 11, -1) == 1
    assert step_z_slice(11, 11, 1) == 11
    assert pos_slider_upper(25) == 25
    assert pos_slider_upper(3) == 20
    assert viewer_should_redraw("Assign")
    assert viewer_should_redraw("Z")
    assert not viewer_should_redraw("-GRAPH-+MOVE")
    assert is_pointer_motion_event("-GRAPH-+MOVE")
    assert is_pointer_motion_event("-GRAPH-+UP")
    assert not is_pointer_motion_event("-GRAPH-")
    assert not key_event_is_repeat(200, None)
    assert key_event_is_repeat(250, 200)
    assert not key_event_is_repeat(400, 200)


if __name__ == "__main__":
    test_delete_middle_stays_on_the_position_that_slides_into_the_slot()
    test_delete_last_returns_to_position_1()
    test_delete_first_lands_on_the_new_first()
    test_arrow_keys_step_position_and_z()
    print("PASS test_pos_id_after_delete")
