# tests/test_curveadjuster.py
import math
from dataclasses import replace

import pytest
from myalignment.alignment import Alignment
from myalignment.enum.spiraltype import SpiralType

from core.curveadjuster import fit_curves, radius_range, smallest_radius, tangent_length, turns
from core.standards import class_names, load_standard

STANDARDS = [load_standard(name) for name in class_names()]
URBAN = load_standard("도시철도")


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        fit_curves([(0, 0), (1000, 100), (2000, 0)], [], URBAN)


def test_no_change_when_curves_fit():
    assert fit_curves([(0, 0), (1000, 100), (2000, 0)], [3000.0], URBAN) == ([3000.0], None)


def test_infeasible_reports_the_blocking_ip():
    assert fit_curves([(0, 0), (5000, 0), (5050, 50)], [5000.0], URBAN) == (None, 0)


def test_overlap_shrinks_only_overlapping_pair():
    """겹치지 않은 앞 곡선의 반경은 그대로."""
    radii, _ = fit_curves(
        [(0, 0), (20000, 0), (40000, 4000), (43000, 2000), (60000, 2000)],
        [10000.0, 6000.0, 6000.0], URBAN)
    assert radii[0] == 10000.0
    assert min(radii[1:]) < 6000.0


@pytest.mark.parametrize("standard", STANDARDS, ids=lambda s: s.name)
@pytest.mark.parametrize("wish", [100.0, 30000.0])
def test_elements_keep_minimum_length(standard, wish):
    """실제 선형에서 재어 본 직선과 원곡선의 길이."""
    coords = [(0, 0), (12000, 0), (24000, 7000), (36000, 7500)]
    radii, _ = fit_curves(coords, [wish, wish], standard)
    spirals = [standard.spiral_length(r) for r in radii]
    plan = Alignment.from_pi_coords(coords, radii=[None, *radii, None],
                                    entry_lengths=[0.0, *spirals, 0.0],
                                    spiral_type=SpiralType.CubicParabola)
    kinds = {}
    for e in plan:
        kinds.setdefault(e.entity_type.name, []).append(e.length)
    assert len(kinds["Arc"]) == 2 and min(kinds["Arc"]) >= standard.min_element - 1e-6
    assert min(length for name, v in kinds.items() if name not in ("Arc", "Spiral")
               for length in v) >= standard.min_element - 1e-6
    first = next(iter(plan))
    assert first.length == pytest.approx(
        12000 - tangent_length(radii[0], spirals[0], turns(coords)[0]), abs=0.01)


def test_small_turn_needs_large_radius():
    express = load_standard("고속철도")
    r = smallest_radius(math.radians(1), express)
    assert r * math.radians(1) - express.spiral_length(r) >= express.min_element
    assert r > express.min_radius


EXPRESS = load_standard("준고속철도")


def test_tight_curve_only_when_needed_near_a_station():
    """역 앞이고 큰 반경이 들어가지 않을 때만 최소곡선반경보다 급하다."""
    roomy = [(0, 0), (3000, 0), (13000, 10000)]
    assert fit_curves(roomy, [500.0], EXPRESS)[0] == [EXPRESS.min_radius]
    cramped = [(0, 0), (1200, 0), (11200, 10000)]
    (radius,), _ = fit_curves(cramped, [3000.0], EXPRESS)
    assert EXPRESS.station_radius <= radius < EXPRESS.min_radius
    assert fit_curves(cramped, [3000.0], replace(EXPRESS, station_radius=EXPRESS.min_radius)) == (None, 0)


def test_tight_curve_at_designated_station():
    coords = [(0, 0), (19300, 0), (20700, 1400), (40000, 1400)]
    assert fit_curves(coords, [3000.0, 3000.0], EXPRESS)[0] is None
    radii, _ = fit_curves(coords, [3000.0, 3000.0], EXPRESS, [(20000, 700)])
    assert max(radii) < EXPRESS.min_radius


@pytest.mark.parametrize("standard", STANDARDS, ids=lambda s: s.name)
def test_radius_near_station_follows_train_speed(standard):
    lows = [radius_range(math.radians(40), d, standard).lowest for d in range(0, 8000, 100)]
    assert lows == sorted(lows) and lows[0] >= standard.station_radius
    assert lows[-1] == smallest_radius(math.radians(40), standard)
    for radius in {r for r in lows if standard.is_slow(r)}:
        v = standard.speed_at(radius)
        assert v <= standard.speed and standard.cant(radius) <= 110        # 서 있는 열차의 초과캔트
        assert 11.8 * v ** 2 / radius - standard.cant(radius) <= standard.max_deficiency + 1e-6
