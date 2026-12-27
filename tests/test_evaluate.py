# tests/test_evaluate.py
import dataclasses

import numpy as np
import pytest
from myalignment.alignment import Alignment
from myalignment.profile import Profile, ProfileType

from core.costs import load_costs
from core.evaluate import HARD_PENALTY, Evaluator, find_violations
from core.route import Route
from core.sections import BRIDGE, EARTH, OFFSETS, TUNNEL, SiteSamples, build_sections, to_structures

COSTS = load_costs()
N = 100          # 100m 구간 100개 = 10km


def site(**arrays):
    return dataclasses.replace(SiteSamples.empty(N), **arrays)


def where(start, end, value=1.0):
    """구간 [start, end) 만 value."""
    a = np.zeros(N)
    a[start:end] = value
    return a


def make_route(height=0.0, samples=None, crossings=(), radius=None, grade=0.0):
    """height: 계획고 - 지반고 (값 하나 또는 측점별)."""
    coords = [(0, 0), (5000, 0), (10000, 1000)] if radius else [(0, 0), (10000, 0)]
    plan = Alignment.from_pi_coords(coords, radii=[None, radius, None] if radius else None)
    stations = np.linspace(0, plan.length, N + 1)
    design = 10 + grade * stations
    sections = build_sections(stations, design, design - height, samples or site(), COSTS)
    fg = Profile.from_pvis([(0, 10), (plan.length, design[-1])], profile_type=ProfileType.FG)
    alignment = Alignment(entities=plan.entities, profiles=(fg,),
                          structures=to_structures(stations, sections.kind))
    points = [plan.point_at(s) for s in stations]
    return Route(alignment, stations.tolist(), [(p.x, p.y) for p in points], [], [], [],
                 sections, list(crossings))


def evaluate(*args, **kwargs):
    return Evaluator().evaluate(make_route(*args, **kwargs))


@pytest.mark.parametrize("route", [
    None,                        # 곡선 배치 불가
    make_route(radius=300.0),
    make_route(grade=0.04),
    make_route(grade=-0.04),
])
def test_hard_penalty(route):
    r = Evaluator().evaluate(route)
    assert r.fitness == HARD_PENALTY
    assert r.cost is None
    assert not r.constraints_ok


def test_straight_earthwork_is_the_baseline():
    r = evaluate()
    assert r.fitness == pytest.approx(100)
    assert r.cost == pytest.approx(10 * (10500 + 2910 + 5080 + 1160 + 2240) + 3 * (11300 + 6580))
    assert r.violations == {}


def test_cost_is_sum_of_breakdown_and_drives_fitness():
    cheap, dear = evaluate(), evaluate(9.0, site(building=np.full((N, len(OFFSETS)), 0.1)))
    assert dear.cost == pytest.approx(sum(dear.breakdown.values()))
    # 사업비와 이용객 이동시간의 합이 k 배면 적합도는 1/k
    assert dear.access_time > 0 == cheap.access_time
    assert dear.fitness / cheap.fitness == pytest.approx(cheap.cost / (dear.cost + dear.access_time))


def test_deep_mountain_tunnel_is_valid():
    """산 밑 300m 를 지나는 터널은 탈락이 아니라 터널비로 평가."""
    r = evaluate(np.where((np.arange(N + 1) > 20) & (np.arange(N + 1) < 60), -300.0, 0.0))
    assert r.fitness > 50 and r.violations == {}
    assert r.breakdown["터널"] == pytest.approx(4.0 * 19200 + 2 * 6600)    # 환기구 2개소


def test_deep_open_cut_only_when_cheaper():
    assert (make_route(-13.0).sections.kind == EARTH).all()
    assert (make_route(-40.0).sections.kind == TUNNEL).all()
    # 같은 깎기라도 건물이 있으면 터널
    built = site(building=np.full((N, len(OFFSETS)), 0.3))
    assert (make_route(-18.0, built).sections.kind == TUNNEL).all()


def test_shallow_tunnel_is_priced_as_box():
    """얕은 터널은 개착 BOX, 깊으면 NATM."""
    built = site(building=np.full((N, len(OFFSETS)), 0.3))
    box, natm = evaluate(-18.0, built), evaluate(-25.0, built)
    assert box.breakdown["터널"] == pytest.approx(10 * 82700)
    assert natm.breakdown["터널"] == pytest.approx(10 * 19200 + 6 * 6600)


def test_urban_prices():
    urban = site(urban=np.ones(N, bool))
    for height, item, price in ((0.0, "토공", 13300), (20.0, "교량", 41200)):
        assert evaluate(height, urban).breakdown[item] == pytest.approx(10 * price)
    assert evaluate(-30.0, urban).breakdown["터널"] == pytest.approx(10 * 25300 + 6 * 6600)


def test_cut_and_fill_have_different_prices():
    volume = (12 * 11.5 + 1.5 * 11.5 ** 2) - (12 * 10 + 1.5 * 100)
    base = 10 * 10500
    assert evaluate(-11.5).breakdown["토공"] == pytest.approx(base + 10000 * volume * 0.018)
    assert evaluate(11.5).breakdown["토공"] == pytest.approx(base + 10000 * volume * 0.024)


def test_short_cut_between_tunnels_is_tunnel():
    building = np.full((N, len(OFFSETS)), 0.3)
    building[50] = 0                      # 건물이 없는 100m
    assert (make_route(-18.0, site(building=building)).sections.kind == TUNNEL).all()


def test_high_fill_is_bridge():
    assert (make_route(20.0).sections.kind == BRIDGE).all()


def test_water_is_always_bridged():
    route = make_route(6.0, site(water=where(50, 51) > 0, bank=where(50, 51, 50.0)))
    assert route.sections.kind.tolist() == [BRIDGE if i == 50 else EARTH for i in range(N)]
    assert [s.start_station for s in route.alignment.structures] == [5000]
    assert Evaluator().evaluate(route).violations == {}


def test_low_bridge_over_water_is_penalised():
    water = site(water=where(50, 51) > 0, bank=where(50, 51, 50.0))
    low, high = evaluate(2.0, water), evaluate(6.0, water)
    assert low.violations == {"하천 여유고 부족": 100}
    assert low.fitness < high.fitness


def test_following_a_river_is_penalised():
    """폭 1km 하천: 직각 횡단은 허용, 강을 따라 4km 는 벌점."""
    crossing = evaluate(6.0, site(water=where(50, 60) > 0, bank=where(50, 60, 500.0)))
    along = evaluate(6.0, site(water=where(30, 70) > 0, bank=where(30, 70, 500.0)))
    assert crossing.violations == {}
    assert along.violations == {"하천 종단 통과": pytest.approx(4000 - 1500)}


def test_building_compensation_by_structure():
    def pay(height):
        r = evaluate(height, site(building=np.full((N, len(OFFSETS)), 0.2)))
        return r.breakdown["건물보상"] - sum(s.compensation for s in r.stops)    # 정거장 부지 제외

    assert pay(0.0) == pytest.approx(10000 * 12.0 * 0.2 * 10)      # 노반 폭
    assert pay(20.0) == pytest.approx(10000 * 16.0 * 0.2 * 10)     # 교량 폭
    assert pay(-40.0) == pytest.approx(10000 * 16.0 * 0.2 * 10 * 0.005)   # 지하보상


def test_crossings_cost_only_on_earthwork():
    crossings = [(500.0, "motorway"), (10000.0, "waterway")]
    assert evaluate(0.0, crossings=crossings).breakdown["입체교차"] == 5600 + 500
    assert evaluate(20.0, crossings=crossings).breakdown["입체교차"] == 0


def test_road_and_restricted():
    r = evaluate(0.0, site(road=where(0, 10), restricted=where(20, 23)))
    assert r.breakdown["도로이설"] == pytest.approx(1000 * 5)
    assert r.violations == {"보호구역/범위 밖 지상 통과": 300}
    # 터널로 지나면 위반이 아니다
    assert evaluate(-40.0, site(restricted=where(20, 23))).violations == {}


def tube(start, end, elevation):
    """기존 지하시설이 있는 구간."""
    low, high = np.full(N, np.inf), np.full(N, -np.inf)
    low[start:end] = high[start:end] = elevation
    return site(existing_low=low, existing_high=high)


def test_existing_tunnel_needs_clearance():
    """계획고 10m 고정. 지반은 높이(-30)에 따라 40m."""
    near, touching = evaluate(-30.0, tube(40, 42, 16.0)), evaluate(-30.0, tube(40, 42, 10.0))
    assert near.violations == touching.violations == {"기존 지하시설 저촉": 200}
    assert touching.fitness < near.fitness
    for elevation in (-5.0, 25.0):      # 충분히 아래/위로 비켜 지난다
        assert evaluate(-30.0, tube(40, 42, elevation)).violations == {}


def test_surface_route_ignores_existing_tunnel():
    assert evaluate(0.0, tube(40, 42, 5.0)).violations == {}


def test_existing_gap_uses_nearest_facility():
    low, high = np.full(N, np.inf), np.full(N, -np.inf)
    low[5], high[5] = -40.0, 12.0       # 두 시설이 겹친 곳
    gap = make_route(-30.0, site(existing_low=low, existing_high=high)).sections.existing_gap()
    assert gap[5] == -2 and np.isinf(gap[4])


def test_costs_file_can_be_replaced(tmp_path, monkeypatch):
    path = tmp_path / "c.toml"
    path.write_text("[per_km]\nbridge = 1\n", encoding="utf-8")
    monkeypatch.setenv("ROUTEOPT_COSTS", str(path))
    assert load_costs().per_km.bridge == 1


def test_deep_station_is_a_violation():
    costs = load_costs()
    r = make_route(-80.0, site())
    e = Evaluator(costs=costs).evaluate(r)
    n = len(e.stops)
    assert e.violations["깊은 정거장"] == pytest.approx(n * costs.station.platform_length)
    found = [v for v in find_violations(r, e.stops, costs) if v.kind == "깊은 정거장"]
    assert len(found) == n and "80 m (한도 60 m)" in found[0].detail
    assert "깊은 정거장" not in Evaluator(costs=costs).evaluate(make_route(-50.0, site())).violations
