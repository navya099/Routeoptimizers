# tests/test_gis.py
"""합성 pbf 를 만들어 OSM 추출과 횡단/저촉 분석을 확인한다."""
import json

import numpy as np
import osmium
import pyproj
import pytest
import shapely
from osmium.osm import mutable as m
from shapely import LineString

from core.costs import load_costs
from core.route_builder import RouteBuilder
from gis import osm
from gis.crossings import _merge, analyze_route
from gis.site import SiteMap
from gis.subway_depth import MeasuredLine, average_depths, line_number, normalize, station_depths
from gis.underground import UndergroundMap, facility_points

X0, Y0 = 200000, 550000      # 노선 시점. 동쪽으로 10km 직선
TO_TM = pyproj.Transformer.from_crs(4326, 5186, always_xy=True).transform
TO_WGS = pyproj.Transformer.from_crs(5186, 4326, always_xy=True).transform


class FlatDem:
    """5000~7000m 구간만 100m 높은 산."""
    def get_elevations(self, coords):
        x = np.linspace(0, 10000, len(coords))
        return [150.0 if 5000 <= v <= 7000 else 50.0 for v in x]


@pytest.fixture(scope="module")
def pbf(tmp_path_factory):
    path = tmp_path_factory.mktemp("osm") / "t.osm.pbf"
    w = osmium.SimpleWriter(str(path))
    ids = iter(range(1, 10000))
    ways, relations = [], []

    def way(points, closed=False, **tags):
        refs = []
        for x, y in points:
            nid = next(ids)
            w.add_node(m.Node(id=nid, version=1, location=TO_WGS(X0 + x, Y0 + y)))
            refs.append(nid)
        if closed:
            refs.append(refs[0])
        wid = 10000 + next(ids)
        ways.append(m.Way(id=wid, version=1, nodes=refs, tags=tags))
        return wid

    def rect(x0, y0, x1, y1, **tags):
        return way([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, **tags)

    # 하천: 수면(이름 없음, 두 조각)과 중심선(이름 있음)
    rect(1000, -500, 1200, 0, natural="water")
    rect(1000, 0, 1200, 500, natural="water")
    rect(1200, -500, 1300, 500, natural="water")
    way([(1150, -500), (1150, 500)], waterway="river", name="한강")
    # 수면이 없는 소하천
    way([(2000, -500), (2000, 500)], waterway="stream", name="실개천")
    # 상하행 분리 도로, 지하차도, 등급 외 도로
    way([(3000, -500), (3000, 500)], highway="motorway", name="고속도로")
    way([(3030, 500), (3030, -500)], highway="motorway", name="고속도로")
    way([(3080, -500), (3080, 500)], highway="motorway_link")          # 본선 곁 램프
    way([(3400, -500), (3400, 500)], highway="trunk_link")             # 떨어진 연결로
    way([(3500, -500), (3500, 500)], highway="primary", tunnel="yes", name="지하차도")
    way([(3600, -500), (3600, 500)], highway="footway")
    # 산 구간 철도
    way([(6000, -500), (6000, 500)], railway="rail", name="경부선")
    # 건물: 지상 저촉(폭 15m 안 5m 만 걸침), 노선에서 먼 건물, 산 위 건물
    rect(4000, 10, 4020, 30, building="yes")
    rect(4100, 100, 4120, 120, building="yes")
    rect(6100, -10, 6120, 10, building="house")
    rect(8000, -200, 8600, 200, landuse="residential", name="아파트단지")
    # 구멍 뚫린 멀티폴리곤 보호구역
    outer, inner = rect(9000, -300, 9800, 300), rect(9300, -100, 9500, 100)
    relations.append(m.Relation(
        id=1, version=1, members=[("w", outer, "outer"), ("w", inner, "inner")],
        tags={"type": "boundary", "boundary": "protected_area", "name": "습지"}))
    # 범위 밖
    way([(90000, 0), (90000, 100)], highway="primary", name="먼 도로")
    for obj in ways + relations:
        (w.add_way if isinstance(obj, m.Way) else w.add_relation)(obj)
    w.close()
    return path


@pytest.fixture(scope="module")
def layers(pbf, tmp_path_factory):
    lon0, lat0 = TO_WGS(X0, Y0 - 1000)
    lon1, lat1 = TO_WGS(X0 + 10000, Y0 + 1000)
    return osm.load_layers(pbf, (lon0, lat0, lon1, lat1), tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def result(layers):
    # 산 밑을 평평하게 지나는 종단
    route = RouteBuilder(FlatDem(), 50).build([(X0, Y0), (X0 + 10000, Y0)], [], [(0.5, 55.0)])
    return route, analyze_route(route, layers)


def test_layers(layers):
    assert {k: len(v) for k, v in layers.items()} == {
        osm.WATER: 3, osm.RIVER: 2, osm.ROAD: 5, osm.RAIL: 1,
        osm.BUILDING: 3, osm.BUILTUP: 1, osm.PROTECTED: 1}
    assert len(layers["없는 레이어"]) == 0


def test_crossings(result):
    _, gis = result
    got = [(c.kind, c.name, round(c.station), round(c.length)) for c in gis.crossings]
    assert got == [
        ("하천/호수", "한강", 1150, 300),    # 수면 조각은 합치고 이름은 중심선에서
        ("하천", "실개천", 2000, 0),
        ("도로", "고속도로", 3015, 30),       # 상하행은 하나로, 곁의 램프는 흡수
        ("도로", "", 3400, 0),
        ("지하도로", "지하차도", 3500, 0),
        ("철도", "경부선", 6000, 0),
    ]


def test_crossing_structure_and_position(result):
    route, gis = result
    rail = gis.crossings[-1]
    assert rail.structure == "터널" and rail.height < -40
    assert (rail.lon, rail.lat) == pytest.approx(TO_WGS(X0 + 6000, Y0), abs=1e-5)
    assert gis.crossings[1].structure == "토공"


def test_gap_to_existing_underpass(layers):
    """지반 50m, 지하차도 추정 깊이 8m."""
    site = SiteMap(layers, (X0 - 500, Y0 - 1000, X0 + 10500, Y0 + 1000), LevelDem())
    route = RouteBuilder(FlatDem(), 50, site).build(
        [(X0, Y0), (X0 + 10000, Y0)], [], [(0.2, 20.0), (0.5, 20.0)])
    [c] = [c for c in analyze_route(route, layers).crossings if c.kind == "지하도로"]
    assert c.gap == pytest.approx(20 - 42, abs=0.1)


def test_encroachments(result):
    _, gis = result
    got = [(e.kind, e.name, round(e.start), round(e.end)) for e in gis.encroachments]
    assert got == [
        ("시가지", "아파트단지", 8000, 8600),
        ("보호구역", "습지", 9000, 9300),     # 가운데 구멍은 제외
        ("보호구역", "습지", 9500, 9800),
    ]


def test_buildings_split_by_tunnel(result):
    _, gis = result
    assert gis.building_count == 1
    assert gis.building_area == pytest.approx(20 * 5, rel=0.01)
    assert gis.building_count_tunnel == 1


def test_json_serializable(result):
    json.dumps(result[1].to_dict(), allow_nan=False)


def test_no_osm_objects():
    route = RouteBuilder(FlatDem(), 50).build([(X0, Y0), (X0 + 10000, Y0)], [])
    gis = analyze_route(route, osm.OsmLayers())
    assert gis.crossings == [] and gis.encroachments == [] and gis.building_count == 0


def test_cache_is_reused(pbf, tmp_path, monkeypatch):
    lon, lat = TO_WGS(X0 + 1000, Y0)
    first = osm.load_layers(pbf, (lon, lat, lon + 0.01, lat + 0.01), tmp_path)
    osm._load_cached.cache_clear()
    monkeypatch.setattr(osm, "_extract", lambda *a: pytest.fail("캐시를 쓰지 않음"))
    again = osm.load_layers(pbf, (lon, lat, lon + 0.02, lat + 0.01), tmp_path)
    assert {k: len(v) for k, v in first.items()} == {k: len(v) for k, v in again.items()}


def test_wider_cache_is_reused(pbf, tmp_path, monkeypatch):
    lon, lat = TO_WGS(X0 + 1000, Y0)
    osm.load_layers(pbf, (lon - 0.2, lat - 0.2, lon + 0.2, lat + 0.2), tmp_path)
    with monkeypatch.context() as m_:
        m_.setattr(osm, "_extract", lambda *a: pytest.fail("캐시를 쓰지 않음"))
        assert len(osm.load_layers(pbf, (lon, lat, lon + 0.01, lat + 0.01), tmp_path)[osm.WATER]) == 3
    # 벗어나는 범위는 새로 추출
    calls = []
    monkeypatch.setattr(osm, "_extract", lambda *a: calls.append(a) or {})
    osm.load_layers(pbf, (lon, lat, lon + 0.5, lat + 0.01), tmp_path)
    assert len(calls) == 1


def test_missing_pbf(tmp_path):
    with pytest.raises(FileNotFoundError):
        osm.load_layers(tmp_path / "x.pbf", (127, 37, 128, 38))


def test_merge_keeps_different_names_apart():
    spans = [(0, 0, "primary", "a"), (10, 10, "primary", "b"), (20, 20, "primary", "a")]
    assert _merge(spans, 60, same_name=True) == [(0, 20, "primary", "a"), (10, 10, "primary", "b")]


class LevelDem:
    def get_elevations(self, coords):
        return [50.0] * len(coords)


class TestUndergroundMap:
    """지하시설 높이 추정. 격자 원점 (0, 1000), 셀 10m."""
    DEPTHS = load_costs().underground

    class HillDem:
        """x=500 에서 300m 높은 산. 갱구(x=0, 1000)는 50m."""
        def get_elevations(self, coords):
            x = np.array(TO_TM(*zip(*coords))[0])
            return (50 + 300 * np.clip(1 - np.abs(x - 500) / 400, 0, 1)).tolist()

    def build(self, dem, kind, *ways, underground=True):
        """ways: (이름, 좌표)."""
        names, lines = zip(*ways)
        layer = osm.Layer(np.array([LineString(p) for p in lines]), ["x"] * len(ways),
                          list(names), np.full(len(ways), underground))
        layers = osm.OsmLayers({kind: layer})
        return UndergroundMap(layers, dem, self.DEPTHS, 0, 1000, (100, 100), 10)

    def test_depth_by_line(self):
        m_ = self.build(LevelDem(), osm.RAIL, ("수도권광역급행철도에이선", [(0, 500), (1000, 500)]),
                        ("이름 모를 선", [(500, 0), (500, 1000)]))
        low, high = m_.lookup(np.array([50, 10, 50, 10]), np.array([10, 50, 50, 10]))
        assert low[:3] == pytest.approx([5, 30, 5], abs=0.01)
        assert high[:3] == pytest.approx([5, 30, 30], abs=0.01)    # 교차 지점은 둘 다
        assert np.isinf(low[3]) and np.isinf(high[3])                 # 시설 없음

    def test_measured_depth_between_stations(self):
        """실측 역(광화문 25.53m, 종로3가 31.3m) 사이는 보간하고, 역에서 멀면 노선 평균."""
        line = LineString([(0, 0), (6000, 0)])
        layer = osm.Layer(np.array([line]), ["subway"], ["서울지하철 5호선"], np.array([True]))
        stations = osm.Layer(shapely.points([(0, 50), (1000, -50), (1000, 9000)]), ["station"] * 3,
                             ["광화문", "종로3가역", "종로3가"], np.zeros(3, bool))
        xy, z = facility_points(layer, stations, LevelDem(), 20, {})
        at = lambda x: z[np.abs(xy[:, 0] - x).argmin()]
        assert at(0) == pytest.approx(50 - 25.53, abs=0.3)
        assert at(500) == pytest.approx(50 - (25.53 + 31.3) / 2, abs=0.1)
        assert at(1000) == pytest.approx(50 - 31.3, abs=0.3)
        assert at(5000) == pytest.approx(50 - average_depths()[5])

    def test_surface_facility_is_not_included(self):
        m_ = self.build(LevelDem(), osm.RAIL, ("a", [(0, 500), (1000, 500)]), underground=False)
        assert len(m_.cells) == 0
        assert np.isinf(m_.lookup(np.array([50]), np.array([10]))[0]).all()

    def test_mountain_tunnel_stays_between_portals(self):
        """두 조각으로 나뉜 산악 도로터널은 산 높이를 따라 올라가지 않는다."""
        m_ = self.build(self.HillDem(), osm.ROAD, ("터널", [(0, 500), (450, 500)]),
                        ("터널", [(450, 500), (1000, 500)]))
        _, high = m_.lookup(np.full(3, 50), np.array([10, 50, 90]))
        assert high.max() <= 51


def test_measured_line_on_slope():
    """지반이 솟은 곳에서는 높이 보간(30)과 깊이 보간(80 - 20)의 가운데."""
    line = MeasuredLine(np.array([[0.0, 0], [1000, 0]]), np.array([50.0, 50]), np.array([20.0, 20]))
    z = line.elevation_at(np.array([[0.0, 0], [500, 0], [9000, 0]]), np.array([50.0, 80, 50]))
    np.testing.assert_allclose(z, [30, 45, np.nan])


def test_station_names():
    assert [normalize(n) for n in ("서울역", "서울역 (1호선)", "DMC", "종로 3가")] == [
        "서울", "서울", "디지털미디어시티", "종로3가"]
    assert line_number("서울지하철 7호선") == 7 and line_number("하남선") == 5
    assert line_number("인천 도시철도 1호선") is None
    assert station_depths()[8]["산성"] == 55.79 and station_depths()[2]["뚝섬"] == 0


@pytest.mark.parametrize("tunnel, expected", [
    (None, False), ("no", False), ("yes", True), ("building_passage", False)])
def test_is_underground(tunnel, expected):
    assert osm.is_underground({"tunnel": tunnel} if tunnel else {}) is expected


class TestSiteMap:
    @pytest.fixture
    def samples(self, layers):
        site = SiteMap(layers, (X0 - 500, Y0 - 1000, X0 + 9900, Y0 + 1000), LevelDem())
        xy = [(X0 + x, Y0 + 5) for x in range(0, 10001, 50)]
        return site, site.sample(xy, assumed_coverage=0.2), xy

    @staticmethod
    def where(values):
        i = np.flatnonzero(values)
        return i.min() * 50, (i.max() + 1) * 50

    def test_water(self, samples):
        _, s, _ = samples
        lo, hi = self.where(s.water)
        assert abs(lo - 1000) <= 50 and abs(hi - 1300) <= 50
        assert s.bank.max() == pytest.approx(150, abs=15)   # 폭 300m 의 절반

    def test_buildings_and_sparse_builtup(self, samples):
        _, s, _ = samples
        # 4000~4020 건물은 중심선 북쪽 5~25m
        assert s.building[80].sum() > 0 and s.building[80][:4].sum() == 0
        # 건물이 입력되지 않은 아파트단지는 가정 건폐율
        assert s.building[165] == pytest.approx(np.full(9, 0.2))

    def test_urban(self, samples):
        """아파트단지(8000~8600) 안은 도시부, 들판은 일반부."""
        _, s, _ = samples
        assert s.urban[165] and not s.urban[60]

    def test_restricted_includes_outside(self, samples):
        _, s, _ = samples
        assert s.restricted[182] == 1 and s.restricted[188] == 0    # 보호구역과 그 안의 구멍
        assert s.restricted[-1] == 1                                # 지도 범위 밖

    def test_road_ignores_underground(self, samples):
        _, s, _ = samples
        assert s.road[59:62].max() > 0 and s.road[70] == 0

    def test_crossings(self, samples):
        site, _, xy = samples
        got = sorted((round(sta), cls) for sta, cls in site.crossings(xy))
        # 지하차도와 수면이 있는 한강 중심선은 제외
        assert got == [(2000, "waterway"), (3015, "motorway"), (3400, "trunk"), (6000, "rail")]

    def test_every_crossing_class_has_a_price(self):
        prices = vars(load_costs().crossing)
        assert set(osm.ROAD_CLASSES) | {"rail", "waterway"} <= set(prices)


def test_site_map_without_objects():
    s = SiteMap(osm.OsmLayers(), (0, 0, 1000, 1000), LevelDem()).sample([(100, 500), (200, 500)], 0.2)
    assert not s.water.any() and s.building.sum() == 0 and s.restricted.sum() == 0
