import math

import numpy as np
import shapely

from core.corridor import CorridorFinder, separation, simplify, study_area
from core.costs import load_costs
from core.evaluate import Evaluation
from core.sections import SiteSamples
from ga.candidate import Candidate
from ga.diversity import differs, distinct, group

START, END = (200000.0, 550000.0), (212000.0, 550000.0)


class Flat:
    def get_elevations(self, coords):
        return [30.0] * len(coords)


class BlockedMiddle:
    """직선 경로 한가운데 폭 4km 의 보호구역이 있는 현장."""
    def coarse(self, x0, y0, cell, shape, coverage):
        row, col = np.indices(shape)
        x, y = x0 + (col + .5) * cell, y0 - (row + .5) * cell
        s = SiteSamples.empty(shape[0] * shape[1])
        blocked = (np.abs(x - 206000) < 1000) & (np.abs(y - 550000) < 2000)
        s.building[blocked.ravel()] = 1.0
        s.restricted[blocked.ravel()] = 1.0
        s.existing_low[blocked.ravel()] = s.existing_high[blocked.ravel()] = -5.0   # 지하도 막힘
        return s


def finder(site=None):
    return CorridorFinder(START, END, Flat(), site, load_costs())


def test_flat_ground_gives_nearly_straight_line():
    path = finder().find(1)[0]
    assert tuple(path[0]) == START and tuple(path[-1]) == END
    assert np.abs(path[:, 1] - 550000).max() <= 300


def test_goes_around_blocked_area():
    costs = load_costs()
    costs.underground.penalty = 3000
    path = CorridorFinder(START, END, Flat(), BlockedMiddle(), costs).find(1)[0]
    near = path[np.abs(path[:, 0] - 206000) < 900]
    assert (np.abs(near[:, 1] - 550000) > 1900).all()


def test_corridors_are_different():
    paths = finder().find(3)
    lines = [shapely.LineString(p) for p in paths]
    limit = separation(math.dist(START, END))
    for i, a in enumerate(lines):
        for b in lines[:i]:
            assert shapely.hausdorff_distance(a, b) > 1.5 * limit


def test_simplify_keeps_ends_and_spacing():
    path = [START, *((200000 + x, 550000 + 900 * math.sin(x / 900)) for x in range(100, 12000, 100)), END]
    ips = simplify(path, 50)
    assert ips[0] == START and ips[-1] == END and len(ips) > 4
    assert min(math.dist(a, b) for a, b in zip(ips, ips[1:])) >= 700


def test_study_area_contains_margin():
    assert study_area(START, END) == (195800, 545800, 216200, 554200)


def test_study_area_keeps_the_grid_in_place():
    area = study_area(START, (START[0] + 1234.5, START[1] - 678.9))
    assert all(v % 10 == 0 for v in area)


class FakeRoute:
    def __init__(self, bulge):
        self.tm_coords = [START, (206000.0, 550000.0 + bulge), END]
        self.direct_distance = 12000.0


def candidate(fitness, bulge):
    route = None if bulge is None else FakeRoute(bulge)
    return Candidate(None, route, Evaluation(fitness))


def test_distinct_keeps_best_of_each_corridor():
    ranked = [candidate(f, b) for f, b in (
        (50, 0), (49, 100), (48, 3000), (47, 2900), (46, -3000), (30, 6000), (20, None))]
    assert differs(ranked[0].route, ranked[2].route)
    assert not differs(ranked[0].route, ranked[1].route)
    assert [c.fitness for c in distinct(ranked)] == [50, 48, 46]       # 점수가 크게 낮은 30 은 제외
    assert [[c.fitness for c in g] for g in group(ranked, 2)] == [[50, 49], [48, 47]]
    assert distinct([candidate(1, None)]) == []
