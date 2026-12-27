# core/curveadjuster.py
"""완화곡선까지 넣은 곡선이 이웃과 겹치지 않도록 반경을 정한다. 형상 생성은 MyAlignment 담당."""
import math

from core.standards import Standard

ROUND_TO = 10.0           # 반경 단위 (m)


def tangent_length(radius: float, spiral: float, turn: float) -> float:
    """IP 에서 완화곡선 시점까지의 거리 (클로소이드). turn: 교각 (rad)."""
    shift = spiral ** 2 / (24 * radius) - spiral ** 4 / (2688 * radius ** 3)
    ahead = spiral / 2 - spiral ** 3 / (240 * radius ** 2)
    return (radius + shift) * math.tan(turn / 2) + ahead


def smallest_radius(turn: float, standard: Standard) -> float:
    """원곡선이 최소 길이를 확보하는 가장 작은 반경."""
    radius = standard.min_radius
    while radius * turn - standard.spiral_length(radius) < standard.min_element:
        needed = (standard.min_element + standard.spiral_length(radius)) / turn
        radius = max(radius + ROUND_TO, math.ceil(needed / ROUND_TO) * ROUND_TO)
    return radius


def turns(coords) -> list[float]:
    """중간 IP 별 교각 (rad)."""
    azimuths = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(coords, coords[1:])]
    return [abs(math.remainder(b - a, math.tau)) for a, b in zip(azimuths, azimuths[1:])]


def fit_curves(coords, radii, standard: Standard) -> tuple[list[float] | None, int | None]:
    """
    곡선 사이와 시종점 앞뒤에 standard.min_element 이상의 직선이 남도록 반경을 정한다.

    Args:
        coords: BP, IP..., EP. 모든 IP 는 교각이 0 이 아니어야 한다
        radii: IP 별 희망 반경
    Returns:
        (반경, None). 배치할 수 없으면 (None, 빼면 도움이 되는 중간 IP 의 번호)
    """
    if len(radii) != len(coords) - 2:
        raise ValueError(f"길이 불일치: radii={len(radii)}, IP={len(coords) - 2}")
    n = len(radii)
    legs = [math.dist(a, b) for a, b in zip(coords, coords[1:])]
    turn = turns(coords)
    lowest = [smallest_radius(t, standard) for t in turn]
    radii = [max(r, low) for r, low in zip(radii, lowest)]
    tangents = [tangent_length(r, standard.spiral_length(r), t) for r, t in zip(radii, turn)]

    for j, leg in enumerate(legs):
        sides = [i for i in (j - 1, j) if 0 <= i < n]        # 이 직선에 접하는 곡선
        while sum(tangents[i] for i in sides) + standard.min_element > leg:
            free = [i for i in sides if radii[i] > lowest[i]]
            if not free:
                return None, min(sides, key=lambda i: turn[i]) if sides else None
            i = max(free, key=lambda i: radii[i])
            radii[i] = max(lowest[i], math.floor(radii[i] * 0.9 / ROUND_TO) * ROUND_TO)
            tangents[i] = tangent_length(radii[i], standard.spiral_length(radii[i]), turn[i])
    return radii, None
