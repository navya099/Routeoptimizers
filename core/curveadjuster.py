# core/curveadjuster.py
"""이웃 곡선이 겹치지 않도록 반경을 조정한다. 형상 생성은 MyAlignment 담당."""
import logging
import math

logger = logging.getLogger(__name__)


def adjust_radii(coords, radii, *, min_arc_to_arc_distance: float = 100.0,
                 min_radius: float = 600, decrement: float = 500,
                 max_iterations: int = 200) -> list[float] | None:
    """
    곡선 사이와 시점 앞 직선이 min_arc_to_arc_distance 이상이고
    마지막 곡선이 종점을 넘지 않을 때까지 반경을 줄인다.

    Args:
        coords: BP, IP..., EP. 모든 IP 는 교각이 0 이 아니어야 한다.
        radii: IP 별 초기 반경
    Returns:
        조정된 반경. 최소반경으로도 해소되지 않으면 None.
    """
    if len(radii) != len(coords) - 2:
        raise ValueError(f"길이 불일치: radii={len(radii)}, IP={len(coords) - 2}")
    radii = list(radii)
    n = len(radii)
    if n == 0:
        return radii

    legs = [math.dist(a, b) for a, b in zip(coords, coords[1:])]
    azimuths = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(coords, coords[1:])]
    # 단위 반경당 접선장 tan(IA/2)
    tangents = [
        math.tan(abs(math.remainder(b - a, math.tau)) / 2)
        for a, b in zip(azimuths, azimuths[1:])
    ]

    def reduce(i):
        radii[i] = max(radii[i] - decrement, min_radius)

    for _ in range(max_iterations):
        before = list(radii)
        tl = [r * t for r, t in zip(radii, tangents)]
        ok = True
        for i in range(n):
            if i < n - 1 and legs[i + 1] - tl[i] - tl[i + 1] < min_arc_to_arc_distance:
                reduce(i if radii[i] >= radii[i + 1] else i + 1)
            elif i == 0 and legs[0] - tl[0] < min_arc_to_arc_distance:
                reduce(0)
            elif i == n - 1 and legs[-1] - tl[-1] < 0:
                reduce(n - 1)
            else:
                continue
            ok = False
        if ok:
            return radii
        if radii == before:   # 이미 최소반경 → 더 반복해도 해소 불가
            break

    logger.debug("곡선 배치 불가")
    return None
