# gis/crossings.py
"""노선과 OSM 객체의 횡단/저촉 분석. 적합도에는 아직 반영하지 않는다."""
from dataclasses import asdict, dataclass

import numpy as np
import shapely
from shapely import LineString

from core.route import Route
from gis import osm

CORRIDOR_HALF_WIDTH = 15.0   # 저촉 판정 폭 (노선 중심에서 한쪽, m)
MERGE_DISTANCE = 100.0       # 상하행 분리 도로 등 같은 시설로 묶을 측점 간격 (m)
EARTHWORK = "토공"

_LABELS = {
    osm.WATER: "하천/호수", osm.RIVER: "하천", osm.ROAD: "도로", osm.RAIL: "철도",
    osm.BUILTUP: "시가지", osm.PROTECTED: "보호구역",
}


@dataclass(frozen=True)
class Crossing:
    """하천, 도로, 철도 횡단."""
    kind: str
    cls: str
    name: str
    station: float       # 횡단 중심 측점
    length: float        # 수면은 횡단 폭, 선형 시설은 묶인 구간 길이
    structure: str       # 그 지점의 노선 형식 (교량/터널/토공)
    height: float        # 계획고 - 지반고
    lat: float
    lon: float


@dataclass(frozen=True)
class Encroachment:
    """시가지, 보호구역 통과 구간."""
    kind: str
    cls: str
    name: str
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class RouteGis:
    crossings: list[Crossing]
    encroachments: list[Encroachment]
    building_count: int          # 터널이 아닌 구간에서 저촉되는 건물
    building_area: float         # 위 건물의 저촉 면적 (m2)
    building_count_tunnel: int   # 터널 위에 있는 건물

    def to_dict(self) -> dict:
        """json 직렬화 가능한 dict."""
        return {
            "crossings": [asdict(c) for c in self.crossings],
            "encroachments": [{**asdict(e), "length": e.length} for e in self.encroachments],
            "building_count": self.building_count,
            "building_area": self.building_area,
            "building_count_tunnel": self.building_count_tunnel,
        }


def analyze_route(route: Route, layers: osm.OsmLayers,
                  half_width: float = CORRIDOR_HALF_WIDTH) -> RouteGis:
    line = LineString(route.tm_coords)
    crossings = _water_crossings(route, line, layers)
    for kind in (osm.ROAD, osm.RAIL):
        crossings += _line_crossings(route, line, layers[kind], kind)
    crossings.sort(key=lambda c: c.station)

    encroachments = []
    for kind in (osm.BUILTUP, osm.PROTECTED):
        encroachments += _encroachments(line, layers[kind], kind)
    encroachments.sort(key=lambda e: e.start)

    return RouteGis(crossings, encroachments, *_buildings(route, line, layers, half_width))


# ------------------------------------------------------------------
# 횡단
# ------------------------------------------------------------------
def _water_crossings(route, line, layers) -> list[Crossing]:
    """수면(면) 횡단. 면이 없는 하천은 중심선으로 보완한다."""
    water, rivers = layers[osm.WATER], layers[osm.RIVER]
    spans = [
        (start, end, water.classes[i], water.names[i])
        for i in water.intersecting(line)
        if not water.underground[i]
        for start, end in _spans(line, water.geometries[i])
    ]
    merged = _merge(spans, gap=1.0)

    centers = _line_hits(line, rivers)
    out = []
    for start, end, cls, name in merged:
        # 수면에는 이름이 없는 경우가 많아 그 안을 지나는 중심선 이름을 쓴다
        inside = [c for c in centers if start - 1 <= c[0] <= end + 1]
        name = name or next((c[3] for c in inside if c[3]), "")
        out.append(_crossing(route, osm.WATER, cls, name, start, end))
        centers = [c for c in centers if c not in inside]
    out += [_crossing(route, osm.RIVER, cls, name, start, end)
            for start, end, cls, name in _merge(centers, MERGE_DISTANCE, same_name=True)]
    return out


def _line_crossings(route, line, layer, kind) -> list[Crossing]:
    """도로/철도 횡단. 이름 있는 시설 곁의 이름 없는 램프, 측선은 그 시설로 본다."""
    hits = _line_hits(line, layer)
    named = _merge([h for h in hits if h[3]], MERGE_DISTANCE, same_name=True)
    unnamed = _merge([
        h for h in hits if not h[3] and not any(
            h[0] - end <= MERGE_DISTANCE and start - h[1] <= MERGE_DISTANCE
            for start, end, _, _ in named)
    ], MERGE_DISTANCE)
    return [_crossing(route, kind, cls, name, start, end)
            for start, end, cls, name in named + unnamed]


def _line_hits(line, layer) -> list[tuple]:
    """지상 선형 시설과 만나는 구간 [(시작, 끝, 등급, 이름)]."""
    return [
        (start, end, layer.classes[i], layer.names[i])
        for i in layer.intersecting(line)
        if not layer.underground[i]
        for start, end in _spans(line, layer.geometries[i])
    ]


def _crossing(route, kind, cls, name, start, end) -> Crossing:
    station = (start + end) / 2
    # 수면처럼 넓은 횡단은 양 끝까지 같은 구조물이어야 그 형식으로 본다
    types = {_structure_at(route, s) for s in (start, station, end)}
    lon, lat = (np.interp(station, route.stations, v) for v in zip(*route.wgs_coords))
    height = (np.interp(station, route.stations, route.design_elevs)
              - np.interp(station, route.stations, route.ground_elevs))
    return Crossing(
        kind=_LABELS[kind], cls=cls, name=name,
        station=float(station), length=float(end - start),
        structure=types.pop() if len(types) == 1 else EARTHWORK,
        height=float(height), lat=float(lat), lon=float(lon),
    )


def _structure_at(route, station) -> str:
    kind = route.alignment.structure_type_at(station)
    return kind.value if kind else EARTHWORK


# ------------------------------------------------------------------
# 저촉
# ------------------------------------------------------------------
def _encroachments(line, layer, kind) -> list[Encroachment]:
    spans = [
        (start, end, layer.classes[i], layer.names[i])
        for i in layer.intersecting(line)
        for start, end in _spans(line, layer.geometries[i])
        if end > start
    ]
    return [Encroachment(_LABELS[kind], cls, name, float(start), float(end))
            for start, end, cls, name in _merge(spans, gap=1.0)]


def _buildings(route, line, layers, half_width) -> tuple[int, float, int]:
    layer = layers[osm.BUILDING]
    corridor = line.buffer(half_width, cap_style="flat")
    hits = layer.geometries[layer.intersecting(corridor)]
    if not len(hits):
        return 0, 0.0, 0
    areas = shapely.area(shapely.intersection(hits, corridor))
    stations = shapely.line_locate_point(line, shapely.centroid(hits))
    tunnel = np.array([_structure_at(route, s) == "터널" for s in stations])
    return int((~tunnel).sum()), float(areas[~tunnel].sum()), int(tunnel.sum())


# ------------------------------------------------------------------
# 측점 구간 계산
# ------------------------------------------------------------------
def _spans(line, geometry) -> list[tuple[float, float]]:
    """line 이 geometry 와 겹치는 측점 구간. 점으로 만나면 길이 0."""
    # get_parts 두 번: GeometryCollection 안의 Multi* 까지 푼다
    parts = shapely.get_parts(shapely.get_parts(shapely.intersection(line, geometry)))
    is_line = shapely.get_dimensions(parts) == 1
    merged = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(parts[is_line])))
    out = []
    for part in [*parts[~is_line], *merged]:
        if part.is_empty:
            continue
        stations = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(part)))
        out.append((float(stations.min()), float(stations.max())))
    return out


def _merge(spans, gap: float, same_name: bool = False) -> list[tuple]:
    """
    gap 이내로 이어지는 구간을 합친다. 속성은 이름이 있는 쪽, 긴 쪽을 우선한다.

    same_name 이면 이름이 같은 것끼리만 합친다.
    """
    groups: dict = {}
    for span in spans:
        groups.setdefault(span[3] if same_name else None, []).append(span)

    out = []
    for members in groups.values():
        members.sort()
        run = [members[0]]
        end = members[0][1]
        for span in members[1:]:
            if span[0] - end <= gap:
                run.append(span)
            else:
                out.append(_join(run))
                run = [span]
                end = span[1]
            end = max(end, span[1])
        out.append(_join(run))
    return sorted(out)


def _join(run) -> tuple:
    best = max(run, key=lambda s: (bool(s[3]), s[1] - s[0]))
    return min(s[0] for s in run), max(s[1] for s in run), best[2], best[3]
