"""노선 등급별 기준과, 그 기준으로 만든 노선."""
import math
import random

import numpy as np
import pytest

from core.costs import load_costs
from core.profilecreator import create_profile
from core.route_builder import RouteBuilder
from core.evaluate import LONG_GRADE, Evaluator, long_grades
from core.route import Curve
from core.run import run_process
from core.sections import SiteSamples
from core.standards import OptionError, class_names, load_standard
from ga.genes import Genes, fit_plan
from out.out_ga import format_top10
from tests.fakes import FakeDem

STANDARDS = [load_standard(name) for name in class_names()]
by_class = pytest.mark.parametrize("standard", STANDARDS, ids=lambda s: s.name)
IPS = [(200000, 550000), (212000, 550000), (222000, 556000), (235000, 556000)]


class Mountains:
    """2km 마다 100m 를 오르내리는 지형."""
    def get_elevations(self, coords):
        return [100 + 50 * np.sin(lon * 280) for lon, _ in coords]


def test_speeds():
    assert {s.name: s.speed for s in STANDARDS} == {
        "일반철도": 150, "도시철도": 100, "준고속철도": 250, "고속철도": 350}


def test_unknown_class():
    with pytest.raises(ValueError, match="노선 등급"):
        load_standard("자기부상")


def test_class_costs_do_not_leak():
    assert load_standard("고속철도").costs.track.signal == 1512
    assert load_standard("도시철도").costs.track.signal == load_costs().track.signal == 1160


@by_class
def test_cant_stays_within_limits(standard):
    for radius in np.geomspace(standard.min_radius, 30000, 200):
        assert 0 < standard.cant(radius) <= standard.max_cant
        assert standard.deficiency(radius) <= standard.max_deficiency
        if radius < standard.spiral_below:
            assert standard.spiral_length(radius) >= standard.spiral_factor * standard.cant(radius) - 1e-9
    # 표의 최소곡선반경은 캔트 한도에서 정해진 값이다
    limit = 11.8 * standard.speed ** 2 / (standard.max_cant + standard.max_deficiency)
    assert limit <= standard.min_radius <= limit * 1.1


def check_route(route, standard):
    assert min(route.radii, default=1e9) >= standard.min_radius - 1e-6
    assert max(abs(g) for _, g in route.grades) <= standard.max_grade + 1e-6
    for c in route.curves:
        assert c.spiral == standard.spiral_length(c.radius)
        assert c.ec_sta - c.bc_sta >= standard.min_element - 1e-6
    grades = [g for _, g in route.grades]
    big = [i for i, d in enumerate(np.abs(np.diff(grades)), start=1) if d >= standard.min_break - 1e-9]
    curves = route.vertical_curves
    assert len(curves) == len(big)
    assert all(v.radius >= standard.vertical_radius - 1e-3 and v.length >= 20 - 1e-6 for v in curves)
    # 이웃 종곡선 사이에 승강장이 들어갈 직선이 남는다
    platform = standard.costs.station.platform_length
    for a, b in zip(curves, curves[1:]):
        assert (b.station - b.length / 2) - (a.station + a.length / 2) >= platform - 1e-3


@by_class
def test_route_follows_standard(standard):
    """최적화한 종단, 억지로 준 종단 모두 기준을 지킨다."""
    builder = RouteBuilder(Mountains(), 25, standard=standard)
    check_route(builder.build(IPS, [100.0, 100.0]), standard)
    random.seed(1)
    built = 0
    for _ in range(10):
        vips = [(u, random.uniform(20, 180)) for u in np.linspace(0, 1, 60)]
        route = builder.build(IPS, [100.0, 100.0], vips)
        if route is not None:
            built += 1
            check_route(route, standard)
    assert built >= 8


def test_design_elevation_follows_vertical_curve():
    standard = load_standard("고속철도")
    route = RouteBuilder(Mountains(), 25, standard=standard).build(IPS, [100.0, 100.0])
    v = max(route.vertical_curves, key=lambda v: v.length)
    middle = np.interp(v.station, route.stations, route.design_elevs)
    offset = (v.grade_out - v.grade_in) * v.length / 8
    assert middle - v.elevation == pytest.approx(offset, abs=0.02)


@by_class
def test_optimized_profile_is_kept(standard):
    """탐색이 고른 종단을 create_profile 이 다시 고치지 않는다."""
    from core.profile_optimizer import optimize_profile
    stations = np.arange(0, 20001, 25.0)
    ground = 100 + 60 * np.sin(stations / 900)
    vips, z = optimize_profile(stations, ground, SiteSamples.empty(800), [],
                               standard.costs, standard)
    s, e = create_profile(stations, ground, vips, z, end_elevations=(z[0], z[-1]),
                          max_grade=standard.max_grade, spacing=standard.vip_spacing,
                          terminal_grade=standard.costs.station.max_grade,
                          max_break=standard.max_break)
    assert s == pytest.approx(vips)
    assert e == pytest.approx(z, abs=1e-3)


def test_cant_raises_outer_rail():
    route = RouteBuilder(FakeDem(), 25, standard=load_standard("일반철도")).build(IPS, [100.0, 100.0])
    left, right = route.curves
    at = route.alignment.cant_at
    assert at(left.bc_sta + 1).cant_value == pytest.approx(0.15)       # 좌향: 오른쪽 레일이 높다
    assert at(right.bc_sta + 1).cant_value == pytest.approx(-0.15)
    assert at(left.bc_sta - left.spiral / 2).cant_value == pytest.approx(0.075)


def test_bve_pieces_are_continuous():
    route = RouteBuilder(FakeDem(), 25, standard=load_standard("고속철도")).build(IPS, [100.0, 100.0])
    pieces, curve = route.curve_pieces(), route.curves[0]
    first = pieces[:len(pieces) // 2]
    assert first[0].bc_sta == pytest.approx(curve.bc_sta - curve.spiral)
    assert all(a.ec_sta == pytest.approx(b.bc_sta) for a, b in zip(first, first[1:]))
    # 조각들이 돌린 각의 합은 완화곡선과 원곡선이 돌린 각과 같다
    turned = sum((p.ec_sta - p.bc_sta) / p.radius for p in first)
    assert turned == pytest.approx((curve.ec_sta - curve.bc_sta + curve.spiral) / curve.radius)
    climbed = np.diff([s for s, _ in route.grade_pieces()] + [route.alignment.length])
    assert sum(d * g for d, (_, g) in zip(climbed, route.grade_pieces())) == pytest.approx(
        route.design_elevs[-1] - route.design_elevs[0], abs=1e-6)


def test_fit_plan_drops_ips_that_cannot_hold_a_curve():
    genes = Genes(((0, 0), (5000, 0), (5600, 300), (6200, 0), (20000, 1000)),
                  (3000.0,) * 3)
    assert len(fit_plan(genes, load_standard("도시철도")).ips) == 5
    fitted = fit_plan(genes, load_standard("고속철도"))
    assert len(fitted.ips) < 5
    assert (fitted.ips[0], fitted.ips[-1]) == (genes.ips[0], genes.ips[-1])


@by_class
def test_search_uses_one_class(standard, monkeypatch):
    monkeypatch.setattr("core.route_builder.SrtmDEM30", FakeDem)
    random.seed(0)
    top = run_process((37.5665, 126.9780), (37.45, 127.25), 10, 2, 50, standard=standard)
    assert top
    for c in top:
        check_route(c.route, standard)
        assert max(c.route.radii, default=0) <= 20000
    assert {e["등급"]["이름"] for e in format_top10(top, 10)} == {standard.name}


def test_options_change_only_this_search():
    chosen = load_standard("준고속철도", 4, 250, 0.03)
    assert (chosen.costs.station.count, chosen.costs.station.platform_length,
            chosen.max_grade) == (4, 250, 0.03)
    default = load_standard("준고속철도")
    assert (default.costs.station.count, default.costs.station.platform_length,
            default.max_grade) == (2, 300, 0.025)


@pytest.mark.parametrize("options", [
    {"station_count": 1}, {"platform_length": 20}, {"platform_length": 1000},
    {"max_grade": 0.036}, {"max_grade": 0.001}, {"max_grade": math.nan}])
def test_options_out_of_range(options):
    with pytest.raises(OptionError):
        load_standard("도시철도", **options)


def test_option_limits_are_allowed():
    assert load_standard("일반철도", max_grade=35 / 1000).max_grade == 0.035
    assert load_standard("일반철도", max_grade=5 / 1000).max_grade == 0.005


def test_too_many_stations_for_distance():
    standard = load_standard("고속철도", station_count=10)
    with pytest.raises(OptionError, match="정거장 간격"):
        standard.for_distance(20000)
    close = load_standard("도시철도", station_count=10).for_distance(10000)
    assert close.vip_spacing < load_standard("도시철도").vip_spacing
    assert close.for_distance(10000) == close


def test_passenger_only_depends_on_grade():
    assert not load_standard("일반철도").passenger_only
    assert load_standard("일반철도", max_grade=0.03).passenger_only
    assert load_standard("고속철도").passenger_only
    assert not load_standard("도시철도").passenger_only       # 전기동차전용선


def test_grade_is_reduced_on_curves():
    standard = load_standard("도시철도")
    limits = standard.grade_limits([0, 1000, 2000, 3000], [Curve(1100, 1500, 700.0, 1, 100, 50)])
    assert limits == pytest.approx([0.035, 0.034, 0.035])


def test_long_grades():
    s = np.arange(0, 20001, 25.0)
    assert long_grades(s, 0.025 * s) == []
    average = long_grades(s, 0.026 * s)
    assert len(average) == 1 and average[0][:2] == (0, 20000)
    assert average[0][2] == pytest.approx(10)
    steep = long_grades(s, 0.035 * np.minimum(s, 7000))
    assert [round(x[2]) for x in steep] == [35]
    assert long_grades(s, 0.035 * np.minimum(s, 6000)) == []


def test_options_reach_the_route(monkeypatch):
    monkeypatch.setattr("core.route_builder.SrtmDEM30", FakeDem)
    random.seed(0)
    standard = load_standard("일반철도", station_count=5, platform_length=300, max_grade=0.015)
    top = run_process((37.5665, 126.9780), (37.45, 127.25), 10, 2, 50, standard=standard)
    assert top
    for c in top:
        check_route(c.route, c.route.standard)
        assert max(abs(g) for _, g in c.route.grades) <= 0.015 + 1e-6
        assert len(c.evaluation.stops) == 5
    assert {e["승강장길이"] if "승강장길이" in e else e["등급"]["승강장길이"]
            for e in format_top10(top, 10)} == {300}


def test_only_passenger_lines_have_long_grade_limit():
    route = RouteBuilder(FakeDem(), 25, standard=load_standard("도시철도")).build(IPS, [500.0, 500.0])
    assert Evaluator(load_standard("도시철도")).evaluate(route).violations.get(LONG_GRADE, 0) == 0


def test_main_line_ventilation_differs_from_metro():
    """본선 환기구 간격과 단가는 도시철도와 간선철도가 다르다."""
    metro = load_standard("도시철도").costs.tunnel
    for name in ("일반철도", "준고속철도", "고속철도"):
        t = load_standard(name).costs.tunnel
        assert t.ventilation_spacing > metro.ventilation_spacing and t.ventilation > metro.ventilation
        assert t.box == metro.box and t.natm_min_depth == metro.natm_min_depth
