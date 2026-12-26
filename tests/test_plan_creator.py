# tests/test_plan_creator.py
import pytest
from shapely import LineString, Point

from core.linestringprocessor import LineStringProcessor
from core.plan_creator import PlanCreator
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


def test_plan_lists_match_when_ip_has_no_curve():
    """교각 0 인 IP 가 있어도 반경/BC/EC 목록이 1:1 대응한다."""
    ls = LineString([(200000, 550000), (203000, 550000), (206000, 550000), (209000, 551000)])
    angles = LineStringProcessor(ls).compute_angles_only()
    pc = PlanCreator((37.5, 127.0), (37.6, 127.1), 25)
    plan = pc.reconstruct_full_plan(ls, angles, [3000.0, 4000.0], 25)
    assert plan["radius_list"] == [4000.0]
    assert len(plan["bc_stations"]) == len(plan["ec_stations"]) == 1
    # 곡선 측점으로 구한 종점과 재샘플링 종점이 같다 (호를 현으로 근사한 오차 이내)
    seg = plan["segments"][0]
    end = seg.ec_sta + seg.ec_coord.distance(Point(ls.coords[-1]))
    assert plan["station_list"][-1] == pytest.approx(end, abs=0.1)
