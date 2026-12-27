# core/stops.py
"""정거장 위치 선정과 공사비."""
import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from core.sections import (
    BRIDGE, BRIDGE_HALF_WIDTH, BRIDGE_HEIGHT, TUNNEL, Sections, SiteSamples, building_cost,
)

SURFACE, ELEVATED, UNDERGROUND = "지상", "고가", "지하"
ON_CURVE = 1e5      # 직선에 둘 수 있으면 곡선을 피하게 하는 벌점. 사업비와 점수에는 넣지 않는다
UNUSABLE = 1e6      # 하천 위나 보호구역 안을 피하게 하는 벌점


@dataclass(frozen=True)
class Stop:
    name: str
    station: float         # 승강장 중심 측점
    kind: str              # 지상 / 고가 / 지하
    height: float          # 승강장 평균 (계획고 - 지반고)
    cost: float            # 공사비 (백만원)
    compensation: float    # 노선 폭 밖 정거장 부지의 건물 보상비
    excess_grade: float    # 허용치를 넘는 기울기 (넘지 않으면 0)
    radius: float = math.inf   # 승강장이 걸친 곡선의 최소 반경. 직선이면 inf


def underground_cost(depth, station) -> np.ndarray:
    """깊이별 지하정거장 공사비. 표의 범위를 넘으면 마지막 기울기로 늘린다."""
    x, y = station.underground_depths, station.underground
    slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
    structure = np.interp(depth, x, y) + np.maximum(np.asarray(depth) - x[-1], 0.0) * slope
    longer = station.platform_length / station.priced_platform
    return longer * (structure + station.underground_area * station.underground_building_per_m2)


def stop_windows(length: float, station) -> list[tuple[float, float]]:
    """중간 정거장마다 승강장 중심을 둘 수 있는 측점 범위."""
    spacing = length / (station.count - 1)
    reach = station.search_ratio * spacing
    return [(k * spacing - reach, k * spacing + reach) for k in range(1, station.count - 1)]


def structure_cost(height, under, elevated, urban, station) -> np.ndarray:
    """형식별 중간 정거장 공사비 (역사 건축, 역 통신 포함)."""
    area = np.asarray(urban, dtype=int)
    longer = station.platform_length / station.priced_platform
    return np.select(
        [under, elevated],
        [underground_cost(-height, station),
         np.asarray(station.elevated)[area] * longer + station.elevated_building],
        np.asarray(station.surface)[area] * longer + station.surface_building) + station.communication


def station_costs(height, length, site: SiteSamples, costs) -> np.ndarray:
    """승강장이 놓이는 구간들(length, site)에 높이 height 로 정거장을 둘 때의 공사비와 부지 보상비."""
    c = costs.station
    height = np.asarray(height, dtype=float)
    water = site.water.any()
    under = height < (-costs.constraint.water_cover / 2 if water else -c.open_cut_depth)
    elevated = ~under & (water | (height >= BRIDGE_HEIGHT))
    unusable = water or site.restricted.any()
    return (structure_cost(height, under, elevated, site.urban.mean() > 0.5, c)
            + extra_land(length, site, costs).sum() + unusable * UNUSABLE)


def extra_land(length, site: SiteSamples, costs) -> np.ndarray:
    """노선 폭 밖 정거장 부지의 건물 보상비."""
    return (building_cost(length, costs.station.half_width, site, costs)
            - building_cost(length, BRIDGE_HALF_WIDTH, site, costs))


def platform_radius(start: float, end: float, curves) -> float:
    """측점 start~end 에 걸친 곡선(완화곡선 포함)의 최소 반경. 없으면 inf."""
    return min((c.radius for c in curves
                if c.bc_sta - c.spiral < end - 1e-6 and c.ec_sta + c.spiral > start + 1e-6),
               default=math.inf)


def curve_dislike(radius: float, station) -> float:
    """승강장 위치를 고를 때만 쓰는, 곡선에 두는 것의 불리함."""
    if math.isinf(radius):
        return 0.0
    return ON_CURVE + (radius < station.min_curve_radius) * ON_CURVE


def place_stops(stations, sections: Sections, costs, curves=()) -> list[Stop]:
    """
    시점, 종점과 그 사이 중간 정거장을 둔다.

    중간 정거장은 등간격 위치 주변에서 공사비와 기울기 조건이 가장 유리한 곳을 고른다.
    직선에 둘 수 있으면 곡선(curves)을 피한다.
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
    cost = structure_cost(height, under, elevated, urban, c)
    land = sliding_window_view(extra_land(sections.length, sections.site, costs), n).sum(axis=1)
    center = (stations[:m - n + 1] + stations[n:]) / 2
    radius = [platform_radius(a, b, curves) for a, b in zip(stations[:m - n + 1], stations[n:])]
    bend = np.array([curve_dislike(r, c) for r in radius])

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
            score = (cost + land + excess * 1000 * c.grade_penalty + unusable * UNUSABLE + bend
                     + off * 1e-3)[near]     # 조건이 같으면 등간격에 가까운 곳
            i, name = int(near[score.argmin()]), f"중간{k}"
        stops.append(Stop(
            name, float(center[i]),
            UNDERGROUND if under[i] else ELEVATED if elevated[i] else SURFACE,
            float(height[i]), float(cost[i]) + (k in (0, c.count - 1)) * c.terminal_building, float(land[i]), float(excess[i]), radius[i]))
    return stops
