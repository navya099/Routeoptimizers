# tests/test_plan_creator.py
import pytest
from shapely import Point

from core.randomlinestringcreator import RandomLineStringCreator


@pytest.mark.parametrize("distance", [10, 1000, 1999])
def test_close_points_give_straight_line(distance):
    """가까운 두 점에서 무한 루프에 빠지지 않는다."""
    rlc = RandomLineStringCreator()
    rlc.generate_random_linestring(Point(0, 0), Point(distance, 0))
    assert list(rlc.linestring.coords) == [(0, 0), (distance, 0)]


def test_same_points_raise():
    with pytest.raises(ValueError):
        RandomLineStringCreator().generate_random_linestring(Point(1, 1), Point(1, 1))
