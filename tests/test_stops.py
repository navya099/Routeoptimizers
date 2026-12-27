# tests/test_stops.py
import copy
import dataclasses
import json

import numpy as np
import pytest

from core.costs import load_costs
from core.sections import SiteSamples, build_sections
from core.route import Curve
from core.stops import access_time_price, excess_depth, place_stops, platform_radius, terminal_heights, underground_cost

COSTS = load_costs()
STATIONS = np.arange(0, 10001, 50.0)
N = len(STATIONS) - 1
SURFACE_COST = 11300 + 6580


def stops(height, design=None, site=None, costs=COSTS, curves=()):
    height = np.broadcast_to(np.asarray(height, dtype=float), STATIONS.shape)
    design = np.full(N + 1, 100.0) if design is None else design
    sections = build_sections(STATIONS, design, design - height,
                              site or SiteSamples.empty(N), costs)
    return place_stops(STATIONS, sections, costs, curves)


def test_even_spacing_on_uniform_route():
    found = stops(0.0)
    assert [s.name for s in found] == ["시점", "중간1", "종점"]
    assert [s.station for s in found] == [100, 5000, 9900]
    assert all(s.kind == "지상" and s.cost == SURFACE_COST for s in found)


def test_cost_by_kind():
    elevated = stops(20.0)
    assert {s.kind for s in elevated} == {"고가"} and elevated[1].cost == 53500 + 5690
    under = stops(-25.4)[1]
    assert under.kind == "지하" and under.cost == pytest.approx(91600 + 22000)


def test_urban_station_price():
    site = SiteSamples.empty(N)
    site.urban[:] = True
    assert stops(0.0, site=site)[1].cost == 15600 + 6580


def test_underground_cost_by_depth():
    c = COSTS.station
    depth = np.array([5, 14.3, 17.4, 31.1, 41.1])
    slope = (116900 - 91600) / (31.1 - 25.4)
    np.testing.assert_allclose(
        underground_cost(depth, c) - 22000,
        [51800, 51800, 59000, 116900, 116900 + 10 * slope])


def test_underground_cost_by_platform_length():
    """120m 는 표의 값 그대로, 그 사이는 보간한다. 역사 건축은 길이에 비례한다."""
    c = copy.deepcopy(COSTS.station)
    c.platform_length = 120.0
    assert underground_cost(20.5, c) == pytest.approx(50600 + 22000 * 0.6)
    c.platform_length = 160.0
    assert underground_cost(20.5, c) == pytest.approx((50600 + 66200) / 2 + 22000 * 0.8)


def test_station_avoids_excessive_depth():
    """산 아래 깊은 곳 대신 허용 범위 안의 얕은 곳을 고르고, 피할 수 없으면 위반이다."""
    height = np.where((STATIONS > 4000) & (STATIONS < 9000), -150.0, -50.0)
    assert stops(height)[1].height == pytest.approx(-50)
    assert stops(-150.0)[1].height == pytest.approx(-150)
    assert excess_depth([-150.0, -60.0, 5.0], COSTS.station).tolist() == [90, 0, 0]


def test_deep_station_becomes_cavern():
    """터널정거장은 토피가 나오는 깊이부터, 개착보다 쌀 때만 쓰고 깊을수록 비싸다."""
    c = copy.deepcopy(COSTS.station)
    cut, at_limit, deeper = underground_cost(np.array([42.9, 43.0, 60.0]), c)
    assert at_limit < deeper < cut
    c.platform_length = 168.0       # 모란역의 공사비(보고서)와 건축비
    assert underground_cost(c.cavern_access_depth, c) == pytest.approx(
        89691 / 1.205 + c.cavern_building * 168 / 200, rel=0.005)
    c.cavern = 1e9
    assert underground_cost(43.0, c) == pytest.approx(underground_cost(42.99, c), rel=0.01)


def test_deep_open_cut_is_underground():
    assert stops(-7.0)[1].kind == "지상" and stops(-10.0)[1].kind == "지하"


def test_intermediate_moves_to_cheaper_place():
    """가운데가 깊은 터널이면 허용 범위 안의 지상 구간으로 옮긴다."""
    height = np.where((STATIONS > 4000) & (STATIONS < 9000), -40.0, 0.0)
    middle = stops(height)[1]
    assert middle.kind == "지상" and 3750 <= middle.station <= 4000


def test_station_site_compensation():
    site = SiteSamples.empty(N)
    site.building[:] = 0.2
    # 노선 폭(16m) 밖으로 넓어지는 14m x 200m
    surface, under = stops(0.0, site=site)[1], stops(-30.0, site=site)[1]
    assert surface.compensation == pytest.approx(14 * 200 * 0.2 * COSTS.building.per_m2)
    assert under.compensation == pytest.approx(surface.compensation)    # 개착이므로 같다


def test_intermediate_avoids_water_and_steep_grade():
    site = SiteSamples.empty(N)
    site.water[90:105] = True                       # 4500~5250m
    assert stops(6.0, site=site)[1].station < 4500 or stops(6.0, site=site)[1].station > 5250
    # 4000~7000m 는 20 permil
    design = 100 + 0.02 * np.clip(STATIONS - 4000, 0, 3000)
    middle = stops(0.0, design)[1]
    assert middle.excess_grade == 0 and middle.station <= 4000


def test_steep_terminal_is_reported():
    first, *_ = stops(0.0, 100 + 0.02 * STATIONS)
    assert first.excess_grade == pytest.approx(0.012, abs=1e-5)


@pytest.mark.parametrize("count", [2, 5])
def test_count(count):
    costs = copy.deepcopy(COSTS)
    costs.station.count = count
    found = stops(0.0, costs=costs)
    assert len(found) == count
    assert np.diff([s.station for s in found]) == pytest.approx(10000 / (count - 1), abs=250)


def test_route_shorter_than_platform():
    s = np.array([0.0, 50, 100])
    sections = build_sections(s, np.zeros(3), np.zeros(3), SiteSamples.empty(2), COSTS)
    assert [x.station for x in place_stops(s, sections, COSTS)] == [50, 50, 50]


def test_intermediate_avoids_curve():
    curve = Curve(4600, 5400, 1000.0, 1, 100, 100)
    middle = stops(0.0, curves=[curve])[1]
    assert middle.radius == float("inf")
    assert middle.station + 100 <= 4500 or middle.station - 100 >= 5500


def test_platform_on_unavoidable_curve_reports_radius():
    curve = Curve(100, 9900, 500.0, 1, 100, 50)
    assert [s.radius for s in stops(0.0, curves=[curve])] == [500.0] * 3
    assert platform_radius(0, 50, [curve]) == float("inf")


def test_results_can_be_sent_as_json():
    """numpy 값이 섞이면 웹 응답이 실패한다. 측점이 numpy 값인 실제 노선과 같은 조건."""
    length = STATIONS[-1]
    assert isinstance(length, np.generic)
    sections = build_sections(STATIONS, np.full(len(STATIONS), 10.0), np.full(len(STATIONS), 10.0),
                              SiteSamples.empty(len(STATIONS) - 1), COSTS)
    json.dumps([dataclasses.asdict(s) for s in place_stops(STATIONS, sections, COSTS)])


def test_terminals_share_the_station_depth_limit():
    station = load_costs().station
    assert terminal_heights(station, None)[0] == -station.max_depth


def test_riders_prefer_shallow_stations():
    """이용객 이동시간은 위아래 어느 쪽이든 지상역보다 더한 높이에 비례하고, 공사비에는 들어가지 않는다."""
    station = load_costs().station
    assert access_time_price(-20.0, station) == pytest.approx(access_time_price(20.0, station))
    free = station.open_cut_depth
    assert access_time_price(free, station) == 0
    assert access_time_price(-free - 20, station) == pytest.approx(2 * access_time_price(-free - 10, station))
    busy = copy.deepcopy(COSTS)
    busy.station.daily_riders *= 3
    height = np.where(STATIONS < 5000, -25.0, -20.0)
    assert stops(height, costs=busy)[0].cost == stops(height)[0].cost
