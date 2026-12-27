# tests/test_curveadjuster.py
import math

import pytest
from myalignment.alignment import Alignment
from myalignment.enum.spiraltype import SpiralType

from core.curveadjuster import fit_curves, smallest_radius, tangent_length, turns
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
