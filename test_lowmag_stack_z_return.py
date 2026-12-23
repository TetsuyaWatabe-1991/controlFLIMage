"""Headless checks for the lowmag TTL Z return guard."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from controlflimage_threading import z_after_stack_should_return


def test_small_return_error_is_left_alone() -> None:
    assert z_after_stack_should_return(100.0, 100.4) is None
    assert z_after_stack_should_return(100.0, 101.5) is None
    assert z_after_stack_should_return(100.0, 98.6) is None


def test_leftover_ttl_step_returns_to_the_pre_grab_z() -> None:
    assert z_after_stack_should_return(377.5, 386.6) == 377.5
    assert z_after_stack_should_return(377.5, 368.0) == 377.5


def test_missing_reading_does_not_command_a_move() -> None:
    assert z_after_stack_should_return(None, 10.0) is None
    assert z_after_stack_should_return(10.0, None) is None


if __name__ == "__main__":
    test_small_return_error_is_left_alone()
    test_leftover_ttl_step_returns_to_the_pre_grab_z()
    test_missing_reading_does_not_command_a_move()
    print("PASS")
