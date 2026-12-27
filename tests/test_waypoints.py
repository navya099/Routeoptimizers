"""지정 정거장을 지나는 노선."""
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from core.evaluate import Evaluator
from core.profilecreator import create_profile, level_blocks
from core.run import run_process, straight_legs
from core.standards import OptionError, class_names, load_standard, spread
from core.stops import stop_windows
from core.waypoints import PASS_TOLERANCE, locate, straight_room, thread, via_stations
from ga.ga import GeneticAlgorithm
from out.out_ga import format_top10
from tests.fakes import FakeDem

START = (37.5665, 126.9780)
LAYOUTS = {
    "곧음": ([(37.53, 127.09)], (37.49, 127.20)),
    "V자": ([(37.45, 127.10)], (37.56, 127.22)),
    "되돌아감": ([(37.56, 127.12)], (37.50, 126.99)),
    "여럿": ([(37.55, 127.03), (37.50, 127.08), (37.50, 127.16)], (37.45, 127.25)),
}


@pytest.fixture(autouse=True)
def fake_dem(monkeypatch):
    monkeypatch.setattr("core.route_builder.SrtmDEM30", FakeDem)
    random.seed(0)


def test_locate_keeps_order():
    """노선이 같은 곳을 두 번 스쳐도 지정한 순서대로 찾는다."""
    line = [(0, 0), (1000, 0), (1000, 10), (0, 10), (0, 1000)]
    assert locate(line, [(500, 5), (500, 5)])[0] == [0, 0]
    assert locate(line, [(900, 10), (100, 9)])[0] == [2, 2]
    legs, t, away = locate(line, [(250, 0), (0, 510)])
    assert legs == [0, 3] and t == pytest.approx([0.25, 500 / 990]) and away == pytest.approx([0, 0])


def test_via_stations():
    line, sta = [(0, 0), (1000, 0), (1000, 1000)], [0, 1000, 2000]
    assert via_stations(line, sta, [(400, 10), (1000, 300)]) == pytest.approx((400, 1300))
    assert via_stations(line, sta, [(400, PASS_TOLERANCE + 1)]) is None
    assert via_stations(line, sta, [(1000, 300), (400, 0)]) is None       # 순서가 반대
    assert via_stations(line, sta, []) == ()


@pytest.mark.parametrize("ips", [
    [(0, 0), (20000, 0)],
    [(0, 0), (4000, 3000), (20000, 0)],
    [(0, 0), (4000, 3000), (9000, -2000), (13000, 4000), (20000, 0)],
    [(0, 0), (6000, 1000), (20000, 0)],               # IP 가 지정점 바로 위
])
def test_thread_passes_every_point(ips):
    vias = [(6000, 1000), (11000, -1500), (14000, 2000)]
    for _ in range(50):
        out, radii = thread(ips, [2000.0] * (len(ips) - 2), vias, 300.0, 1500.0)
        assert len(radii) == len(out) - 2 and (out[0], out[-1]) == (ips[0], ips[-1])
        assert max(locate(out, vias)[2]) <= PASS_TOLERANCE
        assert min(straight_room(out, vias, 0.0)) >= 300.0 - PASS_TOLERANCE


def test_spread_and_windows():
    assert spread([3000, 10000], 3) == [0, 3] and spread([5000, 5000], 0) == [0, 0]
    station = load_standard("도시철도", station_count=4).costs.station
    windows = stop_windows(12000, station, (3000,))
    assert windows[0] == (3000, 3000)
    assert np.mean(windows[1]) == pytest.approx(7500) and len(windows) == 2


def test_profile_is_level_at_fixed_station():
    s = np.arange(0, 10001, 50.0)
    ground = 100 + 0.02 * s
    sta, elev = create_profile(s, ground, [2000, 3300, 3600, 7000], [120, 160, 190, 230],
                               terminal_grade=0.008, fixed=(3500.0,))
    assert {3250.0, 3750.0} <= set(sta)
    assert not any(3250 < x < 3750 for x in sta)
    assert abs(np.interp(3750, sta, elev) - np.interp(3250, sta, elev)) <= 0.008 * 500 + 1e-9
    assert level_blocks(10000, 500, (900,)) is None         # 시점 승강장과 겹친다


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", ["도시철도", "일반철도"])
def test_every_alternative_stops_at_designated_places(name, layout):
    vias, end = LAYOUTS[layout]
    standard = load_standard(name, station_count=len(vias) + 3)      # 하나는 자동 배치
    top = run_process(START, end, 10, 2, 50, standard=standard, vias=vias)
    assert top
    for c, entry in zip(top, format_top10(top, 99)):
        stops = entry["정거장목록"]
        assert len(stops) == len(vias) + 3
        fixed = [s for s in stops if s["fixed"]]
        assert len(fixed) == len(vias)
        for stop, (lat, lon) in zip(fixed, vias):
            assert straight_legs((stop["lat"], stop["lon"]), (lat, lon))[0] <= PASS_TOLERANCE + 50
            assert stop["radius"] is None                            # 승강장은 직선에
        assert "정거장 급기울기" not in entry["조건위반"]
        half = standard.costs.station.platform_length / 2
        for v in c.route.via_stations:
            assert all(v + half <= k.bc_sta - k.spiral + PASS_TOLERANCE
                       or v - half >= k.ec_sta + k.spiral - PASS_TOLERANCE for k in c.route.curves)
        for k in c.route.curves:
            if k.radius < standard.min_radius:       # 역 앞뒤에서만 급하다
                nearest = min(max(k.ec_sta + k.spiral - s, s - k.bc_sta + k.spiral)
                              for s in (0, *c.route.via_stations, c.route.alignment.length))
                assert k.radius >= standard.station_radius
                assert nearest <= standard.slow_reach(k.radius) + PASS_TOLERANCE


def test_genes_keep_the_profile_at_designated_station():
    """유전자로 되돌린 종단을 다시 지으면 같은 종단이 나온다."""
    vias, end = LAYOUTS["V자"]
    ga = GeneticAlgorithm(START, end, 6, 1, 50, dem=FakeDem(),
                          standard=load_standard("도시철도"), vias=vias)
    for c in ga.evolve():
        again = ga.builder.build(c.genes.ips, c.genes.radii, c.genes.vips)
        assert np.max(np.abs(np.subtract(again.design_elevs, c.route.design_elevs))) < 0.5


def test_unreachable_layout_is_explained():
    vias, end = LAYOUTS["여럿"]
    standard = load_standard("고속철도", station_count=5)
    assert run_process(START, end, 6, 1, 50, vias=vias, standard=standard)
    # 역 앞뒤의 급곡선 없이는 이을 수 없다
    with pytest.raises(OptionError, match="이을 수 없습니다"):
        run_process(START, end, 6, 1, 50, vias=vias,
                    standard=replace(standard, station_radius=standard.min_radius))


def test_station_count_and_spacing_are_checked():
    with pytest.raises(OptionError, match="4개 이상"):
        load_standard("도시철도", station_count=3).for_distance(5000, 5000, 5000)
    with pytest.raises(OptionError, match="너무 가깝"):
        load_standard("고속철도", station_count=3).for_distance(1500, 20000)
    for name in class_names():
        assert load_standard(name, station_count=3).for_distance(9000, 9000)


def test_corridors_visit_designated_stations():
    vias, end = LAYOUTS["되돌아감"]
    ga = GeneticAlgorithm(START, end, 10, 1, 50, dem=FakeDem(),
                          standard=load_standard("도시철도"), vias=vias)
    genes = ga._corridor_genes(3)
    assert genes
    assert all(max(locate(g.ips, ga.vias)[2]) <= PASS_TOLERANCE for g in genes)


def test_direct_distance_goes_through_vias():
    vias, end = LAYOUTS["되돌아감"]
    ga = GeneticAlgorithm(START, end, 4, 1, 50, dem=FakeDem(),
                          standard=load_standard("도시철도"), vias=vias)
    route = next(c.route for c in ga.evolve() if c.route)
    assert route.direct_distance == pytest.approx(sum(straight_legs(START, *vias, end)), rel=1e-3)
    assert route.direct_distance > 2 * math.dist(route.tm_coords[0], route.tm_coords[-1])
    assert Evaluator(route.standard).evaluate(route).constraints_ok
