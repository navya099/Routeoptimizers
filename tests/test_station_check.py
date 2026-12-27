"""정거장 부지 점검."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import shapely

from core.standards import load_standard
from gis import osm
from gis.site import SiteMap
from gis.station_check import (
    BAD, CAUTION, DIRECTIONS, EXISTING, GOOD, RESTRICTED, RIVER, check_stations, summary_lines,
)
from local import localentry
from xref.utils.coordinate_utils import convert_coordinates

X, Y = 200000.0, 550000.0
COSTS = load_standard("도시철도").costs


def chosen(kind):
    return load_standard("도시철도", 3, kinds=(None, kind, None)).costs


class Level:
    def get_elevations(self, coords):
        return [50.0] * len(coords)


def layer(*items, underground=False):
    """items: (도형, 이름)"""
    return osm.Layer(np.array([g for g, _ in items], dtype=object), ["x"] * len(items),
                     [n for _, n in items], np.full(len(items), underground))


def box(x0, y0, x1, y1):
    return shapely.box(X + x0, Y + y0, X + x1, Y + y1)


def check(layers, suggest=False, vias=((0, 0),), costs=COSTS):
    site = SiteMap(osm.OsmLayers(layers), (X - 6000, Y - 3000, X + 6000, Y + 3000), Level())
    def wgs(x, y):
        return convert_coordinates((X + x, Y + y), 5186, 4326)[::-1]
    return check_stations(wgs(-5000, 0), [wgs(*v) for v in vias], wgs(5000, 0),
                          site, Level(), costs, suggest)


def test_open_field_is_good():
    found = check({})
    assert [c.name for c in found] == ["시점", "지정 1", "종점"]
    assert all(c.verdict == GOOD and not c.notes and c.better is None for c in found)
    assert all(f.free == f.clear == DIRECTIONS for f in found[1].forms)
    surface, elevated, under = (f.cost for f in found[1].forms)
    assert surface < elevated < under


@pytest.mark.parametrize("kind, problem", [(osm.WATER, RIVER), (osm.PROTECTED, RESTRICTED)])
def test_blocked_site(kind, problem):
    start, via, end = check({kind: layer((box(-300, -300, 300, 300), "큰물"))}, suggest=True)
    assert (start.verdict, via.verdict, end.verdict) == (GOOD, BAD, GOOD)
    assert all(f.problems == (problem,) and f.cost is None for f in via.forms)
    assert any("큰물" in n for n in via.notes)
    assert via.better["verdict"] == GOOD and via.better["distance"] == 400
    x, y = convert_coordinates((via.better["lon"], via.better["lat"]), 4326, 5186)
    assert np.hypot(x - X, y - Y) == pytest.approx(400, abs=1)


def test_no_better_place_nearby():
    via = check({osm.WATER: layer((box(-900, -900, 900, 900), "호수"))}, suggest=True)[1]
    assert via.verdict == BAD and via.better is None


def test_river_beside_the_site_limits_directions():
    via = check({osm.WATER: layer((box(-500, 60, 500, 200), "강"))})[1]
    assert 0 < via.forms[0].free < DIRECTIONS
    assert any(f"중 {via.forms[0].free}가지만" in n for n in via.notes)


def test_crowded_site():
    via = check({osm.BUILDING: layer((box(-200, -200, 200, 200), "상가"))}, suggest=True)[1]
    assert via.verdict == CAUTION and "건물 밀집" in via.notes[0]
    assert via.forms[0].building == pytest.approx(1, abs=0.01)
    assert via.better["verdict"] == GOOD
    open_field = check({})[1]
    paid = via.forms[0].cost - open_field.forms[0].cost
    assert paid >= 200 * 30 * COSTS.building.per_m2 * 0.99


def test_existing_subway_pushes_the_platform_down():
    line = shapely.LineString([(X, Y - 2000), (X, Y + 2000)])
    via = check({osm.RAIL: layer((line, "시험선"), underground=True)})[1]
    under = via.forms[2]
    # 심도 20m 의 시설과 12m 떨어져야 한다
    assert via.verdict == GOOD and under.free == DIRECTIONS
    assert under.depths == pytest.approx((32, 32), abs=2)
    assert any("시험선" in n and "32" in n for n in via.notes)
    assert EXISTING not in under.problems


def test_verdict_follows_the_chosen_kind():
    """형식을 고르면 그 형식만으로 판정한다."""
    line = shapely.LineString([(X, Y - 2000), (X, Y + 2000)])
    rail = {osm.RAIL: layer((line, "시험선"), underground=True)}
    with patch("gis.station_check.DEPTHS", np.array([14.0, 20.0])):       # 피할 깊이가 없다
        under, surface = (check(rail, costs=chosen(k))[1] for k in ("지하", "지상"))
    assert (under.verdict, surface.verdict) == (BAD, GOOD)
    assert "지하로는 둘 수 없음 (가능한 형식: 지상, 고가)" in under.notes
    assert summary_lines(under.to_dict())[0].startswith("지정 1, 지하 지정: 부적합")


def test_result_is_json_and_readable():
    found = [c.to_dict() for c in check(
        {osm.WATER: layer((box(-300, -300, 300, 300), "강"))}, suggest=True)]
    json.dumps(found)
    lines = summary_lines(found[1])
    assert lines[0].startswith("지정 1: 부적합 (지상 불가") and "400 m 옆에 적합" in lines[-1]


def test_site_map_is_reused_for_the_same_area(tmp_path):
    pbf = tmp_path / "a.pbf"
    pbf.touch()
    start, end = (37.5, 127.0), (37.6, 127.2)
    localentry._site_within.cache_clear()
    with (patch("local.localentry.settings.osm_pbf", return_value=Path(pbf)),
          patch("local.localentry.SiteMap.within", side_effect=lambda *a: object()) as build):
        first = localentry.load_site(start, end, [(37.55, 127.1)])
        assert localentry.load_site(start, end, [(37.56, 127.11)]) is first     # 범위가 같다
        assert localentry.load_site(start, end, [(37.70, 127.1)]) is not first
        assert build.call_count == 2
    localentry._site_within.cache_clear()
