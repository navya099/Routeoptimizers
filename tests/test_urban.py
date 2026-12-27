"""시가지 판정과 밀집 시가지 지상 통과."""
import dataclasses

import numpy as np
import pytest
import shapely

from core.costs import load_costs, with_strict_penalties
from core.evaluate import Evaluator, find_violations
from core.sections import BRIDGE, DENSE_SURFACE, EARTH, TUNNEL
from core.standards import load_standard
from core.stops import SURFACE
from gis import osm
from gis.site import SiteMap
from gis.station_check import check_stations
from out.out_ga import FOLLOW_UP
from tests.test_evaluate import N, make_route, site, where
from xref.utils.coordinate_utils import convert_coordinates

X, Y = 200000, 550000


class Level:
    def get_elevations(self, coords):
        return [50.0] * len(coords)


def layer(shapes):
    return osm.Layer(np.array(shapes, dtype=object), ["x"] * len(shapes), [""] * len(shapes),
                     np.zeros(len(shapes), bool))


def streets(spacing, size=1000):
    """한 변 size 인 정사각형의 격자 도로망. 밀도는 약 2000 / spacing km/km2."""
    at = np.arange(-size / 2, size / 2 + 1, spacing)
    return ([shapely.LineString([(X + a, Y - size / 2), (X + a, Y + size / 2)]) for a in at]
            + [shapely.LineString([(X - size / 2, Y + a), (X + size / 2, Y + a)]) for a in at])


def houses(share, size=1000, block=100):
    """건폐율이 share 인 건물들."""
    side = block * share ** 0.5
    at = np.arange(-size / 2, size / 2, block)
    return [shapely.box(X + a, Y + b, X + a + side, Y + b + side) for a in at for b in at]


def town(**layers):
    return SiteMap(osm.OsmLayers({k: layer(v) for k, v in layers.items()}),
                   (X - 3000, Y - 3000, X + 3000, Y + 3000), Level())


def middle(site_map):
    s = site_map.sample([(X - 25, Y), (X + 25, Y)], 0.2)
    return bool(s.urban[0]), bool(s.dense[0]), float(s.building.mean())


def test_street_is_not_a_crossing_road():
    assert osm.classify_line({"highway": "residential"}) == (osm.STREET, "residential")
    assert osm.classify_line({"highway": "tertiary"}) == (osm.ROAD, "tertiary")
    assert town(street=streets(100)).crossings([(X - 1000, Y + 10), (X + 1000, Y + 10)]) == []


@pytest.mark.parametrize("layers, urban, dense", [
    ({}, False, False),
    ({osm.STREET: streets(500)}, False, False),                             # 농촌 마을길
    ({osm.STREET: streets(170)}, True, False),
    ({osm.STREET: streets(100)}, True, True),                               # 건물이 빠진 시가지
    ({osm.BUILDING: houses(0.12)}, True, False),
    ({osm.BUILDING: houses(0.3)}, True, True),
    ({osm.BUILDING: houses(0.12), osm.STREET: streets(200)}, True, True),
    ({osm.BUILTUP: [shapely.box(X - 1000, Y - 1000, X + 1000, Y + 1000)]}, True, True),
])
def test_urban_score(layers, urban, dense):
    assert middle(town(**layers))[:2] == (urban, dense)


def test_missing_buildings_are_assumed():
    assert middle(town(street=streets(100)))[2] == pytest.approx(0.2)
    assert middle(town(street=streets(500)))[2] == 0
    # 건물이 입력된 시가지에는 더하지 않는다
    with_houses = town(street=streets(100), building=houses(0.3))
    assert not (with_houses.grid[300, 300] & 2)


def dense_route(height, **arrays):
    return make_route(height, site(dense=where(20, 40).astype(bool), **arrays))


def test_only_surface_in_dense_town_violates():
    e = Evaluator()
    for height, kind in ((5.0, EARTH), (20.0, BRIDGE)):
        r = dense_route(height)
        assert (r.sections.kind == kind).all()
        assert e.evaluate(r).violations[DENSE_SURFACE] == pytest.approx(2000)
        [v] = [v for v in find_violations(r, (), e.costs) if v.kind == DENSE_SURFACE]
        assert (v.start, v.end) == pytest.approx((2000, 4000)) and v.kind in FOLLOW_UP
    assert DENSE_SURFACE not in e.evaluate(dense_route(-30.0)).violations
    river = dense_route(20.0, water=where(20, 40).astype(bool))
    assert DENSE_SURFACE not in e.evaluate(river).violations


def test_deep_cut_in_dense_town_is_covered():
    kind = dense_route(-13.0).sections.kind
    assert (kind[20:40] == TUNNEL).all() and (kind[:20] == EARTH).all()


def test_metro_viaduct_may_follow_a_road():
    r = dense_route(20.0, road=np.ones(N))
    metro, rail = (load_standard(n).costs for n in ("도시철도", "일반철도"))
    assert not [v for v in find_violations(r, (), metro) if v.kind == DENSE_SURFACE]
    assert [v for v in find_violations(r, (), rail) if v.kind == DENSE_SURFACE]
    ground = dense_route(5.0, road=np.ones(N))      # 도로 위 토공은 안 된다
    assert [v for v in find_violations(ground, (), metro) if v.kind == DENSE_SURFACE]


def test_strict_penalty():
    costs = load_costs()
    assert with_strict_penalties(costs, 20).constraint.dense_penalty == 20 * costs.constraint.dense_penalty


def test_station_check_warns():
    start, via, end = ((*convert_coordinates((X + dx, Y), 5186, 4326)[::-1],) for dx in (-2500, 0, 2500))
    costs = load_costs()

    def notes(kinds):
        c = dataclasses.replace(load_standard(), costs=costs).costs
        c.station.kinds = kinds
        return [any("밀집 시가지" in n for n in s.notes) for s in check_stations(
            start, [via], end, town(street=streets(100)), Level(), c, False)]
    assert notes(()) == [False, True, False]
    assert notes((None, SURFACE, None)) == [False, True, False]
    assert notes((None, "지하", None)) == [False, False, False]
