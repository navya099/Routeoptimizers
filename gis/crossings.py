# gis/crossings.py
"""노선과 OSM 객체의 횡단/저촉 분석. 평가용 요약은 crossing_points."""
from dataclasses import asdict, dataclass, replace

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
    gap: float | None = None    # 기존 지하시설이면 (계획고 - 시설 추정 높이)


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
        crossings += _underground_crossings(route, line, layers[kind], kind)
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
    merged = _merge(_layer_spans(line, water), gap=1.0)

    centers = _layer_spans(line, rivers)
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
    return [_crossing(route, kind, cls, name, start, end)
            for start, end, cls, name in _facility_spans(line, layer)]


def _underground_crossings(route, line, layer, kind) -> list[Crossing]:
    gaps = route.sections.existing_gap()
    out = []
    for start, end, cls, name in _facility_spans(line, layer, underground=True):
        first, last = (route.section_index(s) for s in (start, end))
        gap = float(min(gaps[first:last + 1], key=abs))
        out.append(replace(
            _crossing(route, kind, cls, name, start, end),
            kind=f"지하{_LABELS[kind]}", gap=gap if np.isfinite(gap) else None))
    return out


def _facility_spans(line, layer, underground=False) -> list[tuple]:
    """도로/철도 횡단. 이름 있는 시설 곁의 이름 없는 램프, 측선은 그 시설로 본다."""
    hits = _layer_spans(line, layer, underground)
    named = _merge([h for h in hits if h[3]], MERGE_DISTANCE, same_name=True)
    unnamed = _merge([
        h for h in hits if not h[3] and not any(
            h[0] - end <= MERGE_DISTANCE and start - h[1] <= MERGE_DISTANCE
            for start, end, _, _ in named)
    ], MERGE_DISTANCE)
    return named + unnamed


def crossing_points(line, layers) -> list[tuple[float, str]]:
    """평가용 횡단 [(측점, 등급)]. 수면은 구간 조건으로 따로 다루므로 제외한다."""
    out = [((start + end) / 2, cls)
           for start, end, cls, _ in _facility_spans(line, layers[osm.ROAD])]
    out += [((start + end) / 2, "rail")
            for start, end, _, _ in _facility_spans(line, layers[osm.RAIL])]
    water = _merge(_layer_spans(line, layers[osm.WATER]), gap=1.0)
    out += [
        ((start + end) / 2, "waterway")
        for start, end, _, _ in _merge(
            _layer_spans(line, layers[osm.RIVER]), MERGE_DISTANCE, same_name=True)
        if not any(w[0] - 1 <= start <= w[1] + 1 for w in water)
    ]
    return out


def _crossing(route, kind, cls, name, start, end) -> Crossing:
    station = (start + end) / 2
    # 수면처럼 넓은 횡단은 양 끝까지 같은 구조물이어야 그 형식으로 본다
    types = {_structure_at(route, s) for s in (start, station, end)}
    lon, lat = route.wgs_at(station)
    height = (np.interp(station, route.stations, route.design_elevs)
              - np.interp(station, route.stations, route.ground_elevs))
    return Crossing(
        kind=_LABELS[kind], cls=cls, name=name,
        station=float(station), length=float(end - start),
        structure=types.pop() if len(types) == 1 else EARTHWORK,
        height=float(height), lat=lat, lon=lon,
    )


def _structure_at(route, station) -> str:
    kind = route.alignment.structure_type_at(station)
    return kind.value if kind else EARTHWORK


# ------------------------------------------------------------------
# 저촉
# ------------------------------------------------------------------
def _encroachments(line, layer, kind) -> list[Encroachment]:
    spans = [s for s in _layer_spans(line, layer) if s[1] > s[0]]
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
def _layer_spans(line, layer, underground=False) -> list[tuple[float, float, str, str]]:
    """지상(또는 지하) 객체와 겹치는 측점 구간 [(시작, 끝, 등급, 이름)]. 점으로 만나면 길이 0."""
    index = layer.intersecting(line)
    index = index[layer.underground[index] == underground]
    if not len(index):
        return []
    parts, owner = shapely.get_parts(
        shapely.intersection(line, layer.geometries[index]), return_index=True)
    # GeometryCollection 안의 Multi* 까지 푼다
    parts, nested = shapely.get_parts(parts, return_index=True)
    owner = owner[nested]
    coords, part_of = shapely.get_coordinates(parts, return_index=True)
    stations = shapely.line_locate_point(line, shapely.points(coords))
    first = np.flatnonzero(np.diff(part_of, prepend=-1))   # 도형별 첫 좌표
    if not len(first):
        return []
    return [
        (float(lo), float(hi), layer.classes[i], layer.names[i])
        for lo, hi, i in zip(np.minimum.reduceat(stations, first),
                             np.maximum.reduceat(stations, first),
                             index[owner[part_of[first]]])
    ]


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
