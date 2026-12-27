# core/stops.py
"""정거장 위치 선정과 공사비."""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from core.sections import BRIDGE, BRIDGE_HALF_WIDTH, TUNNEL, Sections, building_cost

SURFACE, ELEVATED, UNDERGROUND = "지상", "고가", "지하"


@dataclass(frozen=True)
class Stop:
    name: str
    station: float         # 승강장 중심 측점
    kind: str              # 지상 / 고가 / 지하
    height: float          # 승강장 평균 (계획고 - 지반고)
    cost: float            # 공사비 (백만원)
    compensation: float    # 노선 폭 밖 정거장 부지의 건물 보상비
    excess_grade: float    # 허용치를 넘는 기울기 (넘지 않으면 0)


def underground_cost(depth, station) -> np.ndarray:
    """깊이별 지하정거장 공사비. 표의 범위를 넘으면 마지막 기울기로 늘린다."""
    x, y = station.underground_depths, station.underground
    slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
    structure = np.interp(depth, x, y) + np.maximum(np.asarray(depth) - x[-1], 0.0) * slope
    return structure + station.underground_area * station.underground_building_per_m2


def place_stops(stations, sections: Sections, costs) -> list[Stop]:
    """
    시점, 종점과 그 사이 중간 정거장을 둔다.

    중간 정거장은 등간격 위치 주변에서 공사비와 기울기 조건이 가장 유리한 곳을 고른다.
    """
    c = costs.station
    stations = np.asarray(stations, dtype=float)
    m = len(sections.length)
    n = min(m, max(1, round(c.platform_length / float(np.median(sections.length)))))

    # 승강장이 i 번째 구간에서 시작할 때의 조건
    height = sliding_window_view(sections.height, n).mean(axis=1)
    grade = np.abs(np.diff(sections.design)) / sections.length
    excess = np.maximum(sliding_window_view(grade, n).max(axis=1) - c.max_grade - 1e-6, 0.0)
    kinds = sliding_window_view(sections.kind, n)
    under = (kinds == TUNNEL).any(axis=1) | (height < -c.open_cut_depth)
    elevated = ~under & (kinds == BRIDGE).any(axis=1)
    urban = sliding_window_view(sections.site.urban, n).mean(axis=1) > 0.5
    cost = np.select(
        [under, elevated],
        [underground_cost(-height, c), np.asarray(c.elevated)[urban.astype(int)] + c.elevated_building],
        np.asarray(c.surface)[urban.astype(int)] + c.surface_building)
    land = sliding_window_view(
        building_cost(sections.length, c.half_width, sections.site, costs)
        - building_cost(sections.length, BRIDGE_HALF_WIDTH, sections.site, costs), n).sum(axis=1)
    center = (stations[:m - n + 1] + stations[n:]) / 2

    unusable = sliding_window_view(
        sections.site.water | (sections.site.restricted > 0), n).any(axis=1)
    spacing = stations[-1] / (c.count - 1)
    stops = []
    for k in range(c.count):
        if k == 0:
            i, name = 0, "시점"
        elif k == c.count - 1:
            i, name = m - n, "종점"
        else:
            off = np.abs(center - k * spacing)
            near = np.flatnonzero(off <= max(off.min(), c.search_ratio * spacing))
            score = (cost + land + excess * 1000 * c.grade_penalty + unusable * 1e6
                     + off * 1e-3)[near]     # 조건이 같으면 등간격에 가까운 곳
            i, name = int(near[score.argmin()]), f"중간{k}"
        stops.append(Stop(
            name, float(center[i]),
            UNDERGROUND if under[i] else ELEVATED if elevated[i] else SURFACE,
            float(height[i]), float(cost[i]), float(land[i]), float(excess[i])))
    return stops
