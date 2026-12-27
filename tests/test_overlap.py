"""종곡선과 완화곡선의 겹침 (건설기준 규정 제11조 5항)."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

from core.costs import with_strict_penalties
from core.evaluate import SPIRAL_OVERLAP, Evaluator, find_violations
from core.overlap import find_overlaps, overlap_length, place_vips, spiral_spans
from core.profile_optimizer import optimize_profile
from core.route_builder import RouteBuilder
from core.run import run_process
from core.sections import SiteSamples
from core.standards import class_names, load_standard
from out.out_ga import FOLLOW_UP, format_top10
from tests.fakes import FakeDem


def curve(bc, ec, spiral, radius=1500.0):
    return SimpleNamespace(bc_sta=bc, ec_sta=ec, spiral=spiral, radius=radius)


def vertical(station, length):
    return SimpleNamespace(station=station, length=length)


CURVES = [curve(1200, 1800, 200), curve(4000, 4500, 0)]        # 완화곡선 1000~1200, 1800~2000


@pytest.mark.parametrize("station, length, shared", [
    (900, 200, 0), (950, 200, 50), (1100, 100, 100), (1500, 600, 0), (1500, 800, 200),
    (1500, 2000, 400), (4000, 300, 0),          # 완화곡선이 없는 곡선의 경계
])
def test_overlap_length(station, length, shared):
    assert overlap_length(station, length, spiral_spans(CURVES)) == pytest.approx(shared)
    found = find_overlaps([vertical(station, length)], CURVES)
    assert [o.length for o in found] == ([shared] if shared else [])


def test_place_vips():
    spans = spiral_spans(CURVES)
    even = np.linspace(0, 5000, 11)
    np.testing.assert_allclose(place_vips(0, 5000, 500, spiral_spans([]), 50), even)
    for end in (5000, 5230, 5499):
        x = place_vips(0, end, 500, spans, 50)
        assert x[0] == 0 and x[-1] == end and np.diff(x).min() >= 500 - 1e-6
        assert np.diff(x).max() <= 1000 + 1e-6 and len(x) >= 9
        assert not overlap_length(x[1:-1], np.full(len(x) - 2, 50.0), spans).any()
    # 옮길 여유가 없는 짧은 구간은 그대로
    np.testing.assert_allclose(place_vips(1000, 1500, 500, spans, 50), [1000, 1500])


@pytest.mark.parametrize("name", class_names())
def test_vertical_length_of_arrays(name):
    s = load_standard(name)
    breaks = np.array([0.0, s.min_break / 2, s.min_break, 0.01, -0.03])
    assert s.vertical_lengths(breaks).tolist() == [s.vertical_length(b) for b in breaks]
    assert s.vertical_length(0) == 0 and s.vertical_length(0.03) == pytest.approx(s.vertical_radius * 0.03)


def test_optimized_profile_avoids_spirals():
    standard = load_standard("일반철도")
    s = np.arange(0, 12001, 25.0)
    ground = 100 + 40 * np.sin(s / 900)
    curves = [curve(b, b + 700, 180) for b in (2400, 5300, 8200)]
    vips, elev = optimize_profile(s, ground, SiteSamples.empty(len(s) - 1), [], standard.costs,
                                  standard, curves=curves)
    breaks = np.diff(np.diff(elev) / np.diff(vips))
    assert np.abs(breaks).max() > 0.005
    assert not overlap_length(vips[1:-1], standard.vertical_lengths(breaks), spiral_spans(curves)).any()


def overlapped(name):
    """완화곡선 위에 변화점을 둔 노선."""
    standard = load_standard(name)
    ips = [(200000, 550000), (208000, 550000), (216000, 554000)]
    builder = RouteBuilder(FakeDem(), 25, standard=standard)
    plan = builder.build(ips, [standard.min_radius * 1.2])
    at = plan.curves[0].bc_sta - plan.curves[0].spiral / 2
    along = float(np.interp(at, plan.stations, builder.progress(plan.tm_coords, plan.stations, ())))
    z = plan.ground_elevs[0]
    return builder.build(ips, [standard.min_radius * 1.2], [(0, z), (along, z + 60), (1, z)])


@pytest.mark.parametrize("name", class_names())
def test_only_ballasted_track_violates(name):
    route = overlapped(name)
    assert find_overlaps(route.vertical_curves, route.curves)
    e = Evaluator(route.standard).evaluate(route)
    kinds = [v.kind for v in find_violations(route, e.stops, route.standard.costs)]
    assert (SPIRAL_OVERLAP in e.violations) == (SPIRAL_OVERLAP in kinds) == (name == "일반철도")
    assert SPIRAL_OVERLAP in FOLLOW_UP


def test_price():
    ballast, slab = load_standard("일반철도"), load_standard("고속철도")
    strict = with_strict_penalties(ballast.costs, 20)
    assert ballast.spiral_overlap_price(strict) == 20 * ballast.spiral_overlap_price(ballast.costs)
    assert 0 < slab.spiral_overlap_price(strict) < ballast.spiral_overlap_price(ballast.costs)


def test_alternatives_report_overlaps(monkeypatch):
    monkeypatch.setattr("core.route_builder.SrtmDEM30", FakeDem)
    random.seed(0)
    top = run_process((37.5665, 126.9780), (37.45, 127.35), 10, 3, 50, standard=load_standard("일반철도"))
    entries = format_top10(top, 99)
    assert not entries[0]["조건위반"].get(SPIRAL_OVERLAP)
    for e in entries:
        crossed = [v for v in e["종곡선"] if v["spiral_overlap"]]
        assert len(crossed) == e["완화곡선겹침수"] == sum(
            v["kind"] == SPIRAL_OVERLAP for v in e["위반구간"])
