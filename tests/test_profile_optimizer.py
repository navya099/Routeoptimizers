import copy
from itertools import pairwise

import numpy as np
import pytest

from core.standards import load_standard
from core.costs import load_costs
from core.evaluate import Evaluator
from core.profile_optimizer import height_table, optimize_profile
from core.profilecreator import create_profile
from core.route_builder import RouteBuilder
from core.sections import BRIDGE_HALF_WIDTH, TUNNEL, SiteSamples, building_cost

COSTS = load_costs()
STATIONS = np.arange(0.0, 10025.0, 25.0)
N = len(STATIONS) - 1


def solve(ground, site=None, crossings=(), costs=COSTS):
    return optimize_profile(STATIONS, ground, site or SiteSamples.empty(N), crossings, costs, load_standard())


def at(solution, station):
    return float(np.interp(station, *solution))


def test_flat_ground_stays_on_surface():
    s, z = solve(np.full(N + 1, 50.0))
    assert (np.abs(z - 50) <= 8).all() and len(set(z)) == 1


def test_result_respects_grade_and_survives_create_profile():
    """만든 종단은 기울기 한도 안이고 create_profile 이 바꾸지 않는다."""
    ground = 60 + 50 * np.sin(STATIONS / 900) + 20 * np.sin(STATIONS / 310)
    s, z = solve(ground)
    grade = np.abs(np.diff(z) / np.diff(s))
    assert grade.max() <= 0.035 and max(grade[0], grade[-1]) <= COSTS.station.max_grade + 1e-9
    s2, z2 = create_profile(STATIONS, ground, s, z, end_elevations=(z[0], z[-1]),
                            terminal_grade=COSTS.station.max_grade)
    np.testing.assert_allclose(s2, s)
    np.testing.assert_allclose(z2, z, atol=1e-3)


def test_mountain_is_tunnelled():
    ground = 20 + 200 * np.exp(-((STATIONS - 5000) / 900) ** 2)
    assert at(solve(ground), 5000) < 120


def test_passes_below_existing_subway():
    """건물 때문에 지하로 가되 기존 지하철(높이 20)과는 떨어진다."""
    site = SiteSamples.empty(N)
    site.building[80:320] = 0.6
    free = at(solve(np.full(N + 1, 50.0), site), 5000)
    site.existing_low[190:210] = site.existing_high[190:210] = free
    moved = at(solve(np.full(N + 1, 50.0), site), 5000)
    assert free < 35 and abs(moved - free) >= 8


def test_repeated_site_prices_buildings_like_a_plain_copy():
    """비용표에서 건물 표본을 베끼지 않고 행 번호로 가리켜도 보상비가 같다."""
    rng = np.random.default_rng(0)
    site = SiteSamples.empty(N)
    site.building[:] = rng.random(site.building.shape)
    index = np.repeat(np.arange(N), 7)
    length = np.full(len(index), 25.0)
    for width in (BRIDGE_HALF_WIDTH, rng.uniform(0, 45, len(index))):
        np.testing.assert_allclose(building_cost(length, width, site.repeat(7), COSTS),
                                   building_cost(length, width, site.take(index), COSTS))


def test_table_keeps_a_margin_to_the_limits():
    """높이를 칸에 맞추고 종곡선을 넣으면 몇십 cm 어긋나므로, 하저터널의 한도에 딱 붙은 칸에도 벌점을 매긴다."""
    site = SiteSamples.empty(N)
    site.water[:] = True
    cover = COSTS.constraint.water_cover
    heights = -cover + np.array([-3.0, -2.0, -1.0, 0.0, 1.0])
    args = np.diff(STATIONS), np.full(N, 50.0), site, COSTS, heights
    extra = height_table(*args, guard=1)[0][0] - height_table(*args)[0][0]
    assert (extra[:3] == 0).all() and extra[3] > 0


def test_intermediate_station_is_on_gentle_grade():
    ground = np.interp(STATIONS, [0, 10000], [20, 300])      # 계속 28 permil 로 오르는 지형
    s, z = solve(ground)
    low, high = 5000 - 2500, 5000 + 2500
    gentle = [abs(b - a) / (t - r) <= COSTS.station.max_grade + 1e-9
              for (r, a), (t, b) in pairwise(zip(s, z)) if low <= (r + t) / 2 <= high]
    assert any(gentle)


def test_unusable_cases_return_none():
    assert optimize_profile(STATIONS[:41], np.full(41, 50.0), SiteSamples.empty(40), [], COSTS, load_standard()) is None
    cliff = np.where(STATIONS < 5000, 0.0, 900.0)             # 35 permil 로 오를 수 없다
    assert solve(cliff) is None


def test_terminals_fixed_on_surface():
    costs = copy.deepcopy(COSTS)
    costs.station.underground_terminals = False
    s, z = solve(np.full(N + 1, 50.0), costs=costs)
    assert abs(z[0] - 55) <= 2 and abs(z[-1] - 55) <= 2


class Hills:
    def get_elevations(self, coords):
        return [60 + 40 * np.sin(lon * 700) * np.cos(lat * 600) for lon, lat in coords]


@pytest.mark.parametrize("bend", [0, 1500, -1500])
def test_better_than_shifted_profiles(bend):
    """최적 종단을 통째로 올리거나 내리면 더 비싸진다."""
    builder, evaluator = RouteBuilder(Hills()), Evaluator()
    ips = ((200000, 550000), (206000, 550000 + bend), (212000, 550000))
    radii = (2000,)
    best = builder.build(ips, radii)
    score = evaluator.evaluate(best).fitness
    axis = [(p[0] - 200000) / 12000 for p in best.tm_coords]
    for shift in (-20, -10, 10):
        vips = [(float(np.interp(s, best.stations, axis)), z + shift) for s, z in best.pvis]
        vips[0], vips[-1] = (0.0, vips[0][1]), (1.0, vips[-1][1])
        assert evaluator.evaluate(builder.build(ips, radii, vips)).fitness < score
    assert TUNNEL in best.sections.kind or best.sections.kind.max() <= 1
