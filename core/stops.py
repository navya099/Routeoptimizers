# core/stops.py
"""정거장 위치 선정과 공사비."""
import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from core.profilecreator import MIN_COVER
from core.standards import STATION_KINDS, spread
from core.sections import (
    BRIDGE, BRIDGE_HALF_WIDTH, BRIDGE_HEIGHT, EARTH, TOLERANCE, TUNNEL, TUNNEL_DEPTH,
    Sections, SiteSamples, building_cost,
)

SURFACE, ELEVATED, UNDERGROUND = STATION_KINDS
MAX_TERMINAL_HEIGHT = 15.0      # 시종점 최대 높이 (m)
MAX_ELEVATED_TERMINAL = 25.0    # 고가로 정한 시종점의 최대 높이 (m)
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
    fixed: bool = False    # 사용자가 위치를 지정한 정거장
    radius: float = math.inf   # 승강장이 걸친 곡선의 최소 반경. 직선이면 inf
    wanted: str | None = None  # 사용자가 고른 형식
    mismatch: float = 0.0      # 고른 형식이 되기에 모자란 높이 (m). 지켰으면 0


def kind_heights(kind: str, station) -> tuple[float, float]:
    """형식을 고른 정거장이 지켜야 할 승강장 평균 (계획고 - 지반고)의 범위."""
    return {UNDERGROUND: (-math.inf, -TUNNEL_DEPTH),
            SURFACE: (-station.open_cut_depth, BRIDGE_HEIGHT),
            ELEVATED: (BRIDGE_HEIGHT, math.inf)}[kind]


def kind_shortfall(kind: str | None, height, water, station, margin: float = 0.0) -> np.ndarray:
    """
    고른 형식이 되기에 모자란 높이 (m). 고르지 않았거나 지켰으면 0.

    Args:
        water: 승강장이 수면에 걸리는지. 수면 위에는 지상 정거장을 둘 수 없다
    """
    height = np.asarray(height, dtype=float)
    if kind is None:
        return np.zeros_like(height)
    low, high = kind_heights(kind, station)
    short = np.maximum(np.maximum(low + margin - height, height - high + margin), 0.0)
    if kind == SURFACE:
        short = np.where(water, np.maximum(short, BRIDGE_HEIGHT), short)
    return np.where(short > TOLERANCE, short, 0.0)


def chosen_stops(length: float, station, fixed=()) -> list[tuple[float, str]]:
    """형식을 고른 정거장의 [(승강장 중심 측점, 형식)]."""
    half = station.platform_length / 2
    centers = (half, *fixed, length - half)
    return [(c, k) for c, k in zip(centers, station.kinds) if k is not None]


def held_kinds(stations, design, ground, site: SiteSamples, station, fixed=()) -> np.ndarray | None:
    """승강장 구간의 구조물을 고른 형식에 맞춘 구간별 형식. 정하지 않은 구간은 -1."""
    chosen = chosen_stops(stations[-1], station, fixed)
    if not chosen:
        return None
    sta = np.asarray(stations, dtype=float)
    middle = (sta[:-1] + sta[1:]) / 2
    dz = np.subtract(design, ground)
    height = (dz[:-1] + dz[1:]) / 2
    out = np.full(len(middle), -1)
    for center, kind in chosen:
        on = np.abs(middle - center) <= station.platform_length / 2
        if on.any() and not kind_shortfall(kind, height[on].mean(), site.water[on].any(), station):
            out[on] = {SURFACE: EARTH, ELEVATED: BRIDGE, UNDERGROUND: TUNNEL}[kind]
    return out


def terminal_heights(station, kind: str | None) -> tuple[float, float]:
    """시종점 계획고의 (지반에서의 최저, 최고) 높이. 지상 높이로 고정했으면 둘이 같다."""
    if kind is None and not station.underground_terminals:
        return MIN_COVER, MIN_COVER
    return -station.max_depth, (
        MAX_ELEVATED_TERMINAL if kind == ELEVATED else MAX_TERMINAL_HEIGHT)


def terminal_kinds(station) -> tuple[str | None, str | None]:
    """시점과 종점에 고른 형식."""
    return (station.kinds[0], station.kinds[-1]) if station.kinds else (None, None)


def terminal_grounds(stations, ground, station) -> tuple[float, float]:
    """시종점 높이의 기준 지반고. 형식을 골랐으면 급경사지의 끝점 대신 승강장 구간의 평균으로 잰다."""
    s, g = np.asarray(stations, dtype=float), np.asarray(ground, dtype=float)
    middle, mid_ground = (s[:-1] + s[1:]) / 2, (g[:-1] + g[1:]) / 2
    first, last = terminal_kinds(station)
    length = station.platform_length
    return (float(g[0] if first is None else mid_ground[middle <= length].mean()),
            float(g[-1] if last is None else mid_ground[middle >= s[-1] - length].mean()))


def underground_cost(depth, station) -> np.ndarray:
    """
    깊이별 지하정거장 공사비 (역사 건축 포함).

    개착은 표의 범위를 넘으면 마지막 기울기로 늘린다. 터널정거장을 둘 수 있는 깊이에서는 둘 중 싼 쪽이다.
    터널정거장은 승강장 터널이 길이에, 출입과 환기 시설의 일부가 깊이에 비례한다.
    """
    depth = np.asarray(depth, dtype=float)
    x, long = station.underground_depths, np.asarray(station.underground, dtype=float)
    short = np.asarray(station.underground_short, dtype=float)
    # 층수마다 고정비가 있어 승강장 길이에 비례하지 않는다
    y = short + (long - short) * ((station.platform_length - station.short_platform)
                                  / (station.priced_platform - station.short_platform))
    slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
    structure = np.interp(depth, x, y) + np.maximum(depth - x[-1], 0.0) * slope
    longer = station.platform_length / station.priced_platform
    cut = structure + longer * station.underground_area * station.underground_building_per_m2
    deeper = 1 + station.cavern_depth_share * (depth / station.cavern_access_depth - 1)
    cavern = longer * (station.cavern + station.cavern_building) + station.cavern_access * deeper
    return np.where(depth >= station.cavern_min_depth, np.minimum(cut, cavern), cut)


def access_time_price(height, station) -> np.ndarray:
    """
    이용객이 승강장과 지상을 오르내리는 시간의 현재가치 (백만원). 공사비가 아니다.

    지상역에서도 선로를 건너느라 open_cut_depth 만큼은 오르내리므로 그보다 더한 높이만 센다.
    """
    climb = np.maximum(np.abs(np.asarray(height, dtype=float)) - station.open_cut_depth, 0.0)
    hours = climb * station.seconds_per_metre / 3600
    return hours * station.daily_riders * 365 * station.time_value * station.present_worth / 1e6


def excess_depth(height, station) -> np.ndarray:
    """승강장이 최대 깊이를 넘는 정도 (m)."""
    return np.maximum(-np.asarray(height, dtype=float) - station.max_depth, 0.0)


def stop_windows(length: float, station, fixed=()) -> list[tuple[float, float]]:
    """
    중간 정거장마다 승강장 중심을 둘 수 있는 측점 범위.

    Args:
        fixed: 지정 정거장의 측점. 범위의 폭이 0 이다. 나머지는 지정 정거장 사이에 고르게 나눈다
    """
    marks = [0.0, *fixed, length]
    legs = [b - a for a, b in zip(marks, marks[1:])]
    out = []
    for start, leg, n in zip(marks, legs, spread(legs, station.count - 2 - len(fixed))):
        spacing = leg / (n + 1)
        reach = station.search_ratio * spacing
        out += [(start + k * spacing - reach, start + k * spacing + reach) for k in range(1, n + 1)]
        out.append((start + leg, start + leg))
    return out[:-1]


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
    """승강장이 놓이는 구간들(length, site)에 높이 height 로 정거장을 둘 때의 공사비, 부지 보상비, 이용객 이동시간."""
    c = costs.station
    height = np.asarray(height, dtype=float)
    water = site.water.any()
    under = height < (-costs.constraint.water_cover / 2 if water else -c.open_cut_depth)
    elevated = ~under & (water | (height >= BRIDGE_HEIGHT))
    unusable = water or site.restricted.any()
    return (structure_cost(height, under, elevated, site.urban.mean() > 0.5, c)
            + extra_land(length, site, costs).sum() + unusable * UNUSABLE
            + excess_depth(height, c) * c.depth_penalty + access_time_price(height, c))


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


def _platforms(stations, sections: Sections, costs):
    """승강장이 i 번째 구간에서 시작할 때의 (구간 수, 중심 측점, 높이, 지하, 고가, 공사비, 부지 보상비)."""
    c = costs.station
    m = len(sections.length)
    n = min(m, max(1, round(c.platform_length / float(np.median(sections.length)))))
    height = sliding_window_view(sections.height, n).mean(axis=1)
    kinds = sliding_window_view(sections.kind, n)
    under = (kinds == TUNNEL).any(axis=1) | (height < -c.open_cut_depth)
    elevated = ~under & (kinds == BRIDGE).any(axis=1)
    urban = sliding_window_view(sections.site.urban, n).mean(axis=1) > 0.5
    cost = structure_cost(height, under, elevated, urban, c)
    land = sliding_window_view(extra_land(sections.length, sections.site, costs), n).sum(axis=1)
    return n, (stations[:m - n + 1] + stations[n:]) / 2, height, under, elevated, cost, land


def reprice_stops(stations, sections: Sections, costs, stops) -> list[Stop]:
    """이미 정한 위치와 형식은 그대로 두고 단가 costs 로 다시 계산한 정거장."""
    _, center, *_, cost, land = _platforms(np.asarray(stations, dtype=float), sections, costs)
    out = []
    for k, stop in enumerate(stops):
        i = int(np.abs(center - stop.station).argmin())
        terminal = (k in (0, len(stops) - 1)) * costs.station.terminal_building
        out.append(replace(stop, cost=float(cost[i]) + terminal, compensation=float(land[i])))
    return out


def place_stops(stations, sections: Sections, costs, curves=(), fixed=()) -> list[Stop]:
    """
    시점, 종점과 그 사이 중간 정거장을 둔다.

    중간 정거장은 등간격 위치 주변에서 공사비와 기울기 조건이 가장 유리한 곳을 고른다.
    직선에 둘 수 있으면 곡선(curves)을 피한다. 지정 정거장(측점 fixed)은 그 자리에 둔다.
    """
    c = costs.station
    stations = np.asarray(stations, dtype=float)
    m = len(sections.length)
    n, center, height, under, elevated, cost, land = _platforms(stations, sections, costs)
    grade = np.abs(np.diff(sections.design)) / sections.length
    excess = np.maximum(sliding_window_view(grade, n).max(axis=1) - c.max_grade - 1e-6, 0.0)
    radius = [platform_radius(a, b, curves) for a, b in zip(stations[:m - n + 1], stations[n:])]
    bend = np.array([curve_dislike(r, c) for r in radius])

    water = sliding_window_view(sections.site.water, n).any(axis=1)
    unusable = sliding_window_view(
        sections.site.water | (sections.site.restricted > 0), n).any(axis=1)
    windows = stop_windows(stations[-1], c, fixed)
    step = float(np.median(sections.length))
    stops = []
    kinds_left = iter(c.kinds)          # 시점, 지정 정거장, 종점 순
    for k in range(len(windows) + 2):
        pinned = False
        if k == 0:
            wanted, i, name = next(kinds_left, None), 0, "시점"
        elif k == len(windows) + 1:
            wanted, i, name = next(kinds_left, None), m - n, "종점"
        else:
            low, high = windows[k - 1]
            pinned = bool(low == high)      # numpy 값이면 웹 응답(JSON)으로 못 보낸다
            wanted = next(kinds_left, None) if pinned else None
            off = np.abs(center - (low + high) / 2)
            # 지정 정거장은 측점 간격 안에서 승강장이 종곡선에 걸리지 않는 쪽으로 맞춘다
            near = np.flatnonzero(off <= max(off.min(), step if pinned else (high - low) / 2))
            score = (cost + land + excess * 1000 * c.grade_penalty
                     + excess_depth(height, c) * c.depth_penalty + access_time_price(height, c) + unusable * UNUSABLE + bend
                     + kind_shortfall(wanted, height, water, c) * UNUSABLE
                     + off * 1e-3)[near]     # 조건이 같으면 가운데에 가까운 곳
            i, name = int(near[score.argmin()]), f"중간{k}"
        mismatch = float(kind_shortfall(wanted, height[i], water[i], c))
        kind = UNDERGROUND if under[i] else ELEVATED if elevated[i] else SURFACE
        stops.append(Stop(
            name, float(center[i]), kind if wanted is None or mismatch else wanted,
            float(height[i]), float(cost[i]) + (k in (0, len(windows) + 1)) * c.terminal_building,
            float(land[i]), float(excess[i]), pinned, radius[i], wanted, mismatch))
    return stops
