# gis/station_check.py
"""
사용자가 고른 정거장 자리(시점, 지정 정거장, 종점)가 부지로 알맞은지 탐색 전에 점검한다.

노선이 어느 방향으로 지날지 아직 모르므로 승강장을 여러 방향으로 놓아 본다. 판정에 쓰는
하천, 보호구역, 건물, 기존 지하시설 자료와 기준은 노선 평가와 같다.
"""
import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import shapely

from core.profilecreator import MIN_COVER
from core.sections import (
    BRIDGE_HEIGHT, TUNNEL, TUNNEL_DEPTH, Sections, building_cost, section_shortfalls,
)
from core.stops import ELEVATED, SURFACE, UNDERGROUND, structure_cost
from gis import osm
from xref.utils.coordinate_utils import convert_coordinates

GOOD, CAUTION, BAD = "적합", "주의", "부적합"
RIVER, RESTRICTED, EXISTING = "하천·호수", "보호구역·군사시설", "기존 지하시설"

DIRECTIONS = 12              # 승강장을 놓아 보는 방향 수 (180도를 나눈다)
STEP = 25.0                  # 승강장을 따라가는 표본 간격 (m)
CROWDED = 0.2                # 부지의 이 비율보다 건물이 많으면 비어 있지 않은 것으로 본다
DEPTHS = np.arange(TUNNEL_DEPTH + 2, 61.0, 2.0)      # 지하 승강장으로 따져 볼 깊이 (m)
SEARCH = (100.0, 200.0, 300.0, 400.0, 500.0)         # 더 나은 자리를 찾는 반경 (m)
_RANK = {GOOD: 0, CAUTION: 1, BAD: 2}


@dataclass(frozen=True)
class Form:
    """한 형식으로 정거장을 놓을 때."""
    kind: str               # 지상 / 고가 / 지하
    free: int               # 저촉이 없는 방향 수
    clear: int              # 그 가운데 건물도 적은 방향 수
    problems: tuple[str, ...]        # 저촉이 없는 방향이 없을 때, 그 까닭
    height: float | None = None      # 가장 나은 방향의 계획고 - 지반고 (m)
    depths: tuple[float, float] | None = None    # 저촉이 없는 방향들의 가장 얕은/깊은 깊이 (지하만, m)
    building: float | None = None    # 그 방향의 부지 안 건물 비율
    cost: float | None = None        # 그 방향의 공사비 + 건물 보상비 (백만원). 시종점 추가 비용 제외


@dataclass(frozen=True)
class SiteCheck:
    name: str
    lat: float
    lon: float
    verdict: str
    notes: tuple[str, ...]
    forms: tuple[Form, ...]
    wanted: str | None = None        # 사용자가 고른 형식. 판정은 이 형식만 본다
    better: dict | None = None       # 가까운 더 나은 자리 {lat, lon, distance, verdict}

    def to_dict(self) -> dict:
        """json 직렬화 가능한 dict."""
        out = asdict(self)
        return {**out, "notes": list(self.notes), "directions": DIRECTIONS,
                "forms": [{**f, "problems": list(f["problems"])} for f in out["forms"]]}


def summary_lines(check: dict) -> list[str]:
    """to_dict 한 점검 결과를 글로. 첫 줄은 판정."""
    forms = ", ".join(form_text(f) for f in check["forms"])
    chosen = f', {check["wanted"]} 지정' if check["wanted"] else ""
    lines = [f'{check["name"]}{chosen}: {check["verdict"]} ({forms})', *check["notes"]]
    if check["better"]:
        b = check["better"]
        lines.append(f'{b["distance"]:.0f} m 옆에 {b["verdict"]} 자리: {b["lat"]:.5f}, {b["lon"]:.5f}')
    return lines


def form_text(form: dict) -> str:
    if not form["free"]:
        return f'{form["kind"]} 불가'
    return f'{form["kind"]} 약 {form["cost"] / 100:,.0f}억'


def check_stations(start, vias, end, site, dem, costs, suggest: bool = True) -> list[SiteCheck]:
    """
    Args:
        start, vias, end: (위도, 경도)
        site: gis.site.SiteMap
        costs: 등급의 단가 (Standard.costs). 형식을 골랐으면(station.kinds) 그 형식으로 판정한다
        suggest: 적합하지 않은 자리에 가까운 더 나은 자리를 찾아 줄지
    """
    names = ["시점", *(f"지정 {k}" for k in range(1, len(vias) + 1)), "종점"]
    out = []
    places = (start, *vias, end)
    for name, (lat, lon), wanted in zip(
            names, places, costs.station.kinds or [None] * len(places), strict=True):
        x, y = convert_coordinates((lon, lat), 4326, 5186)
        forms = _forms((x, y), site, dem, costs)
        verdict = _verdict(forms, wanted)
        check = SiteCheck(name, float(lat), float(lon), verdict,
                          _notes((x, y), forms, site.layers, costs, wanted, _dense((x, y), site, costs)), forms, wanted)
        if suggest and verdict != GOOD:
            check = replace(check, better=_better((x, y), verdict, site, dem, costs, wanted))
        out.append(check)
    return out


def _forms(point, site, dem, costs) -> tuple[Form, ...]:
    """형식별 판정."""
    c = costs.station
    n = max(2, math.ceil(c.platform_length / STEP))
    along = np.linspace(-0.5, 0.5, n + 1) * c.platform_length
    angles = np.arange(DIRECTIONS) * math.pi / DIRECTIONS
    axes = np.column_stack([np.cos(angles), np.sin(angles)])
    lines = np.asarray(point, float) + along[None, :, None] * axes[:, None, :]
    ground = np.asarray(dem.get_elevations(
        convert_coordinates(lines.reshape(-1, 2).tolist(), 5186, 4326)), float).reshape(DIRECTIONS, -1)

    found = {SURFACE: [], ELEVATED: [], UNDERGROUND: []}
    for line, g in zip(lines, ground):
        samples = site.sample(line, costs.building.assumed_coverage)
        length = np.full(n, c.platform_length / n)
        middle = (g[:-1] + g[1:]) / 2
        urban = samples.urban.mean() > 0.5
        land = float(building_cost(length, c.half_width, samples, costs).sum())
        share = land / (costs.building.per_m2 * 2 * c.half_width * c.platform_length)
        blocked = [name for name, on in ((RIVER, samples.water.any()),
                                         (RESTRICTED, samples.restricted.any())) if on]

        def price(height, kind):
            return land + float(structure_cost(
                height, kind == UNDERGROUND, kind == ELEVATED, urban, c))

        found[SURFACE].append((blocked, MIN_COVER, share, price(MIN_COVER, SURFACE)))
        found[ELEVATED].append((blocked, BRIDGE_HEIGHT, share, price(BRIDGE_HEIGHT, ELEVATED)))
        depth = next((d for d in DEPTHS if not _hits_existing(-d, length, middle, samples, costs)), None)
        found[UNDERGROUND].append(
            ([*blocked, EXISTING] if depth is None else blocked, -float(depth or DEPTHS[-1]), share,
             price(-float(depth or DEPTHS[-1]), UNDERGROUND)))
    return tuple(_summarize(kind, tries) for kind, tries in found.items())


def _hits_existing(height, length, ground, samples, costs) -> bool:
    level = ground.mean() + height         # 승강장은 수평에 가깝다
    s = Sections(length, level - ground, np.full(len(length), level),
                 np.full(len(length), TUNNEL), samples)
    return bool(section_shortfalls(s, costs)["기존 지하시설 저촉"].any())


def _summarize(kind, tries) -> Form:
    free = [t for t in tries if not t[0]]
    if not free:
        return Form(kind, 0, 0, tuple(sorted({p for t in tries for p in t[0]})))
    _, height, share, cost = min(free, key=lambda t: t[3])
    return Form(kind, len(free), sum(t[2] <= CROWDED for t in free), (),
                float(height), (-max(t[1] for t in free), -min(t[1] for t in free)) if kind == UNDERGROUND else None,
                float(share), float(cost))


def _verdict(forms, wanted=None) -> str:
    forms = [f for f in forms if wanted in (None, f.kind)]
    if not any(f.free for f in forms):
        return BAD
    # 노선이 지나는 방향을 고를 여지가 절반은 있어야 한다
    return GOOD if any(f.clear * 2 >= DIRECTIONS for f in forms) else CAUTION


def _dense(point, site, costs) -> bool:
    x, y = point
    half = costs.station.platform_length / 2
    return bool(site.sample([(x - half, y), (x, y), (x + half, y)], costs.building.assumed_coverage).dense.any())


def _notes(point, forms, layers, costs, wanted=None, dense=False) -> tuple[str, ...]:
    """부지의 문제를 사람이 읽을 말로."""
    c = costs.station
    notes = []
    others = [f.kind for f in forms if f.free]
    if wanted and wanted not in others and others:
        notes.append(f"{wanted}로는 둘 수 없음 (가능한 형식: {', '.join(others)})")
    surface = forms[0]
    if surface.free < DIRECTIONS:
        reach = shapely.Point(point).buffer(c.platform_length / 2)
        for label, kind in ((RIVER, osm.WATER), (RESTRICTED, osm.PROTECTED)):
            layer = layers[kind]
            hit = [i for i in layer.intersecting(reach) if not layer.underground[i]] if len(layer) else []
            if hit:
                notes.append(f"{label}에 걸림{_named(layer, hit)}")
        if surface.free:
            notes.append(f"승강장 방향 {DIRECTIONS}가지 중 {surface.free}가지만 가능")
    best = min((f for f in forms if f.free), key=lambda f: f.building, default=None)
    if best is not None and best.clear * 2 < DIRECTIONS:
        area = best.building * 2 * c.half_width * c.platform_length
        notes.append(f"건물 밀집: 건물이 적은 방향 {best.clear}/{DIRECTIONS}, "
                     f"가장 나은 방향도 부지의 {best.building:.0%} (약 {area:,.0f} m²)")
    if dense and wanted != UNDERGROUND:
        notes.append("밀집 시가지: 지상이나 고가로 지나는 구간은 협의·보완이 필요한 안이 된다")
    under = forms[2]
    near = shapely.Point(point).buffer(c.platform_length / 2)
    names = []
    for kind in (osm.RAIL, osm.ROAD):
        layer = layers[kind]
        if len(layer):
            names += [layer.names[i] or "이름 없는 시설" for i in layer.intersecting(near)
                      if layer.underground[i]]
    if names:
        text = f"기존 지하시설: {', '.join(list(dict.fromkeys(names))[:3])}"
        if under.free:
            low, high = under.depths
            depth = f"{low:.0f}" if low == high else f"{low:.0f}~{high:.0f}"
            text += f". 지하로 하면 저촉을 피하는 깊이는 약 {depth} m (승강장 방향에 따라 다름)"
        elif EXISTING in under.problems:
            text += ". 지하 정거장은 어려움"
        notes.append(text)
    return tuple(notes)


def _named(layer, index) -> str:
    names = list(dict.fromkeys(layer.names[i] for i in index if layer.names[i]))
    return f" ({', '.join(names[:3])})" if names else ""


def _better(point, verdict, site, dem, costs, wanted=None) -> dict | None:
    """가장 가까운 더 나은 자리. 적합한 곳이 없으면 주의인 곳."""
    fallback = None
    for radius in SEARCH:
        for k in range(DIRECTIONS):
            angle = 2 * math.pi * k / DIRECTIONS
            p = (point[0] + radius * math.cos(angle), point[1] + radius * math.sin(angle))
            found = _verdict(_forms(p, site, dem, costs), wanted)
            if _RANK[found] >= _RANK[verdict] or (fallback and found != GOOD):
                continue
            lon, lat = convert_coordinates(p, 5186, 4326)
            spot = {"lat": float(lat), "lon": float(lon), "distance": radius, "verdict": found}
            if found == GOOD:
                return spot
            fallback = spot
    return fallback
