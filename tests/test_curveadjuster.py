# tests/test_curveadjuster.py
import math

import pytest

from core.curveadjuster import adjust_radii


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        adjust_radii([(0, 0), (1000, 100), (2000, 0)], [])


def test_no_change_when_curves_fit():
    assert adjust_radii([(0, 0), (1000, 100), (2000, 0)], [3000.0]) == [3000.0]


def test_curve_past_end_point_is_reduced():
    """마지막 곡선의 접선장이 종점을 넘으면 반경을 줄인다."""
    [r] = adjust_radii([(0, 0), (5000, 0), (5300, 150)], [5000.0])
    assert r * math.tan(math.atan2(150, 300) / 2) <= math.hypot(300, 150)


def test_infeasible_returns_none():
    assert adjust_radii([(0, 0), (5000, 0), (5050, 50)], [5000.0]) is None
    assert adjust_radii([(0, 0), (1000, 100), (2000, 0)], [3000.0],
                        min_arc_to_arc_distance=2000) is None


def test_overlap_shrinks_only_overlapping_pair():
    """겹치지 않은 앞 곡선의 반경은 그대로."""
    radii = adjust_radii(
        [(0, 0), (20000, 0), (40000, 4000), (43000, 2000), (60000, 2000)],
        [10000.0, 6000.0, 6000.0])
    assert radii[0] == 10000.0
    assert min(radii[1:]) < 6000.0
