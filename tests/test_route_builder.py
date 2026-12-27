# tests/test_route_builder.py
import copy
import math

import numpy as np
import pytest

from core.costs import load_costs
from core.standards import load_standard
from core.route_builder import RouteBuilder, drop_straight_ips, sample_stations
from core.sections import SiteSamples, build_sections, to_structures
from tests.fakes import FakeDem

IPS = [(200000, 550000), (205000, 550000), (210000, 552000), (216000, 552000)]


def test_samples_share_index():
    route = RouteBuilder(FakeDem(), 50).build(IPS, [4000.0, 5000.0])
    n = len(route.stations)
    assert n == len(route.tm_coords) == len(route.wgs_coords)
    assert n == len(route.ground_elevs) == len(route.design_elevs)
    assert route.stations[:3] == [0, 50, 100]
    assert route.stations[-1] == route.alignment.length
    # 양 끝은 시종점
    assert route.tm_coords[0] == pytest.approx(IPS[0])
    assert route.tm_coords[-1] == pytest.approx(IPS[-1], abs=1e-6)


def test_profiles_match_samples():
    route = RouteBuilder(FakeDem(), 50).build(IPS, [4000.0, 5000.0])
    fg, eg = route.alignment.fg_profile, route.alignment_with_ground().eg_profile
    np.testing.assert_allclose([fg.elevation_at(s) for s in route.stations], route.design_elevs)
    np.testing.assert_allclose([eg.elevation_at(s) for s in route.stations], route.ground_elevs)


def test_vips_are_placed_by_progress():
    """종단 유전자는 시종점 축 위의 위치로 지정한다."""
    end = (210000, 550000)
    route = RouteBuilder(FakeDem(), 50).build(
        [IPS[0], (205000, 552000), end], [3000.0], [(0.5, 90.0)])
    [sta] = [s for s, e in route.pvis if e == pytest.approx(90)]
    assert route.alignment.point_at(sta).x == pytest.approx(205000, abs=1)


def test_terminal_elevation_is_a_gene_within_limits():
    def ends(costs, *elevations):
        vips = list(zip((0.0, 1.0), elevations))
        route = RouteBuilder(FakeDem(), 50, costs=costs).build(IPS, [4000.0, 5000.0], vips)
        return [route.design_elevs[i] - route.ground_elevs[i] for i in (0, -1)]

    costs = copy.deepcopy(load_costs())
    ground = RouteBuilder(FakeDem(), 50).build(IPS, [4000.0, 5000.0]).ground_elevs
    assert ends(costs, ground[0] - 20, ground[-1] - 999) == pytest.approx([-20, -costs.station.max_depth])
    costs.station.underground_terminals = False
    assert ends(costs, ground[0] - 20, ground[-1] - 999) == pytest.approx([5, 5])


def test_curve_stations():
    """측점 = 직선 + 호 길이 누적."""
    route = RouteBuilder(FakeDem(), 50).build(IPS, [4000.0, 5000.0])
    a, b = route.curves
    ia = math.atan2(2000, 5000)
    assert (a.radius, b.radius) == (4000.0, 5000.0)
    assert a.bc_sta == pytest.approx(5000 - 4000 * math.tan(ia / 2))
    assert a.ec_sta == pytest.approx(a.bc_sta + 4000 * ia)
    assert a.signed_radius == -4000.0   # 좌향
    assert b.signed_radius == 5000.0    # 우향


def test_straight_ip_is_skipped_with_its_radius():
    ips = [(0, 0), (3000, 0), (6000, 0), (9000, 1000)]
    alignment = RouteBuilder.build_alignment(ips, [3000.0, 4000.0], load_standard())
    assert [e.geometry.radius for e in alignment if hasattr(e.geometry, "radius")
            and e.entity_type.name == "Arc"] == [4000.0]
    assert alignment.start_station == 0


def test_duplicate_ips_are_dropped():
    coords, radii = drop_straight_ips(
        [(0, 0), (0, 0), (100, 0), (100, 0), (200, 50), (200, 50)], [1, 2, 3, 4])
    assert coords == [(0, 0), (100, 0), (200, 50)]
    assert len(radii) == 1


def test_straight_route():
    route = RouteBuilder(FakeDem(), 100).build([(200000, 550000), (205050, 550000)], [])
    assert route.curves == []
    assert route.alignment.length == pytest.approx(5050)


def test_infeasible_returns_none():
    assert RouteBuilder(FakeDem()).build([(0, 0), (5000, 0), (5050, 50)], [5000.0]) is None


def test_sample_stations_no_duplicate_end():
    assert sample_stations(100, 50) == [0, 50, 100]
    assert sample_stations(120, 50) == [0, 50, 100, 120]
    assert sample_stations(30, 50) == [0, 30]


def test_short_structures_are_dropped():
    """20m 쌓기: 400m 는 교량, 100m 는 토공."""
    stations = np.arange(0, 2001, 50)
    dz = np.zeros(41)
    dz[5:13] = 20
    dz[20:22] = 20
    sections = build_sections(stations, dz, np.zeros(41), SiteSamples.empty(40), load_costs())
    found = to_structures(stations, sections.kind)
    assert [(s.name, s.start_station, s.end_station) for s in found] == [("Bridge_1", 250, 600)]
