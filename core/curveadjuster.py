# core/curveadjuster.py
"""완화곡선까지 넣은 곡선이 이웃과 겹치지 않도록 반경을 정한다. 형상 생성은 MyAlignment 담당."""
import math
from dataclasses import dataclass
from itertools import accumulate

from core.standards import Standard
from core.waypoints import locate, straight_room

ROUND_TO = 10.0           # 반경 단위 (m)


def tangent_length(radius: float, spiral: float, turn: float) -> float:
    """IP 에서 완화곡선 시점까지의 거리 (3차 포물선). turn: 교각 (rad)."""
    angle = math.atan(spiral / (2 * radius))
    shift = spiral ** 2 / (6 * radius) - radius * (1 - math.cos(angle))
    ahead = spiral - radius * math.sin(angle)
    return (radius + shift) * math.tan(turn / 2) + ahead


def smallest_radius(turn: float, standard: Standard) -> float:
    """원곡선이 최소 길이를 확보하는, 어디서나 쓸 수 있는 가장 작은 반경."""
    radius = standard.min_radius
    while (radius * (turn - 2 * math.atan(standard.spiral_length(radius) / (2 * radius)))
           < standard.min_element):
        needed = (standard.min_element + standard.spiral_length(radius)) / turn
        radius = max(radius + ROUND_TO, math.ceil(needed / ROUND_TO) * ROUND_TO)
    return radius


def turns(coords) -> list[float]:
    """중간 IP 별 교각 (rad)."""
    azimuths = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(coords, coords[1:])]
    return [abs(math.remainder(b - a, math.tau)) for a, b in zip(azimuths, azimuths[1:])]


@dataclass(frozen=True)
class RadiusRange:
    """한 IP 에서 쓸 수 있는 반경. normal 이상, 또는 역 앞뒤라면 slow 이상 min_radius 미만."""
    normal: float
    slow: float | None
    below: float            # 급곡선 가운데 가장 큰 반경

    @property
    def lowest(self) -> float:
        return self.normal if self.slow is None else self.slow

    def shrink(self, radius: float) -> float:
        """한 단계 작은 반경."""
        smaller = math.floor(radius * 0.9 / ROUND_TO) * ROUND_TO
        if smaller >= self.normal or self.slow is None:
            return max(self.normal, smaller)
        return max(self.slow, min(smaller, self.below))


def radius_range(turn: float, distance: float, standard: Standard) -> RadiusRange:
    """
    Args:
        turn: 교각 (rad)
        distance: 가장 가까운 정거장(시종점, 지정 정거장)에서 IP 까지의 거리
    """
    below = (math.ceil(standard.min_radius / ROUND_TO) - 1) * ROUND_TO
    slow = None
    if distance < standard.slow_reach(below):
        radius = standard.station_radius
        while radius <= below:
            spiral = standard.spiral_length(radius)
            arc = radius * (turn - 2 * math.atan(spiral / (2 * radius)))
            if (distance + tangent_length(radius, spiral, turn) <= standard.slow_reach(radius)
                    and arc >= standard.element_length(radius)):
                slow = radius
                break
            radius += 5 * ROUND_TO
    return RadiusRange(smallest_radius(turn, standard), slow, below)


def radius_ranges(coords, standard: Standard, vias=()) -> list[RadiusRange]:
    """중간 IP 별로 쓸 수 있는 반경. vias: 지정 정거장."""
    legs = [math.dist(a, b) for a, b in zip(coords, coords[1:])]
    along = [0.0, *accumulate(legs)]
    stops = [0.0, along[-1]]
    if len(vias):
        at, share, _ = locate(coords, vias)
        stops += [along[j] + u * legs[j] for j, u in zip(at, share)]
    return [radius_range(turn, min(abs(s - stop) for stop in stops), standard)
            for turn, s in zip(turns(coords), along[1:-1])]


def fit_curves(coords, radii, standard: Standard, vias=()) -> tuple[list[float] | None, int | None]:
    """
    곡선 사이에 최소 길이 이상, 정거장에 승강장 길이 이상의 직선이 남도록 반경을 정한다.

    정거장 앞뒤에서는 등급의 최소곡선반경으로 배치할 수 없을 때만 더 급한 곡선을 쓴다.

    Args:
        coords: BP, IP..., EP. 모든 IP 는 교각이 0 이 아니어야 한다
        radii: IP 별 희망 반경
        vias: 직선으로 지나야 하는 지정 정거장
    Returns:
        (반경, None). 배치할 수 없으면 (None, 빼면 도움이 되는 중간 IP 의 번호)
    """
    if len(radii) != len(coords) - 2:
        raise ValueError(f"길이 불일치: radii={len(radii)}, IP={len(coords) - 2}")
    n = len(radii)
    legs = [math.dist(a, b) for a, b in zip(coords, coords[1:])]
    turn = turns(coords)
    ranges = radius_ranges(coords, standard, vias)
    radii = [max(r, a.normal) for r, a in zip(radii, ranges)]

    def tangent(i):
        return tangent_length(radii[i], standard.spiral_length(radii[i]), turn[i])

    tangents = [tangent(i) for i in range(n)]
    platform = max(standard.min_element, standard.costs.station.platform_length)
    for j, leg in enumerate(legs):
        sides = [i for i in (j - 1, j) if 0 <= i < n]        # 이 직선에 접하는 곡선
        while True:
            straight = (platform if j in (0, n)
                        else max(standard.element_length(radii[i]) for i in sides))
            if sum(tangents[i] for i in sides) + straight <= leg:
                break
            free = [i for i in sides if radii[i] > ranges[i].lowest]
            if not free:
                return None, min(sides, key=lambda i: turn[i]) if sides else None
            i = max(free, key=lambda i: radii[i])
            radii[i] = ranges[i].shrink(radii[i])
            tangents[i] = tangent(i)
    for i, limit in enumerate(straight_room(coords, vias, standard.costs.station.platform_length / 2)):
        while tangents[i] > limit:
            if radii[i] <= ranges[i].lowest:
                return None, i
            radii[i] = ranges[i].shrink(radii[i])
            tangents[i] = tangent(i)
    return radii, None
