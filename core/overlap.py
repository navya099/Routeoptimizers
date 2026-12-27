# core/overlap.py
"""
종곡선과 완화곡선의 겹침 (건설기준 규정 제11조 5항).

종곡선은 직선이나 원곡선 구간에 둔다. 부득이하면 콘크리트도상에서만 완화곡선에 걸칠 수 있다.
완화곡선이 없는 큰 반경의 곡선은 직선과 원곡선의 경계에 걸쳐도 겹침으로 보지 않는다.
"""
from dataclasses import dataclass

import numpy as np


TOLERANCE = 0.5  # 이만큼 겹치는 것은 계산 오차로 본다 (m)
GRID = 20        # 변화점을 옮겨 볼 자리: 최소 간격을 이만큼 나눈다


@dataclass(frozen=True)
class Overlap:
    """완화곡선에 걸친 종곡선 하나."""
    station: float      # 기울기 변화점
    start: float        # 종곡선의 시작과 끝 측점
    end: float
    length: float       # 완화곡선과 겹치는 길이 (m)


def spiral_spans(curves) -> np.ndarray:
    """완화곡선의 (시작, 끝) 측점. 모양은 (n, 2)."""
    spans = [span for c in curves if c.spiral > 0
             for span in ((c.bc_sta - c.spiral, c.bc_sta), (c.ec_sta, c.ec_sta + c.spiral))]
    return np.array(spans, dtype=float).reshape(-1, 2)


def overlap_length(station, length, spans) -> np.ndarray:
    """측점 station 에 가운데를 둔 길이 length 의 종곡선이 완화곡선과 겹치는 길이."""
    station, half = np.asarray(station, float)[..., None], np.asarray(length, float)[..., None] / 2
    shared = np.minimum(station + half, spans[:, 1]) - np.maximum(station - half, spans[:, 0])
    return np.maximum(shared, 0.0).sum(axis=-1)


def place_vips(a: float, b: float, spacing: float, spans, room: float) -> np.ndarray:
    """
    a 와 b 사이의 기울기 변화점 (a, b 포함). 간격은 spacing 이상이다.

    고르게 나눈 자리가 완화곡선에서 room 보다 가까우면, 완화곡선을 피하면서 개수는 되도록 줄지 않게 옮긴다.
    """
    even = np.linspace(a, b, max(1, int((b - a) / spacing + 1e-9)) + 1)
    if len(even) < 3 or not len(spans) or not _crowding(even[1:-1], spans, room).any():
        return even
    x = np.append(np.arange(a, b - spacing + 1e-6, spacing / GRID), b)
    crowd = _crowding(x, spans, room)
    crowd[[0, -1]] = 0.0
    best, previous = np.full(len(x), np.inf), np.zeros(len(x), int)
    best[0] = 0.0
    for i in range(GRID, len(x)):
        # 간격은 spacing 의 1~2배. 간격이 늘어난 만큼 변화점이 줄어드는 것으로 본다
        first = int(np.searchsorted(x, x[i] - 2 * spacing - 1e-6))
        last = int(np.searchsorted(x, x[i] - spacing + 1e-6, side="right"))
        if first < last:
            cost = best[first:last] + (x[i] - x[first:last]) / spacing - 1
            k = int(cost.argmin())
            best[i], previous[i] = cost[k] + crowd[i], first + k
    if not np.isfinite(best[-1]):
        return even
    path = [len(x) - 1]
    while path[-1]:
        path.append(previous[path[-1]])
    return x[path[::-1]]


def _crowding(station, spans, room: float) -> np.ndarray:
    """완화곡선에서 room 이상 떨어지면 0, 완화곡선 위면 1."""
    away = np.maximum(spans[:, 0] - station[:, None], station[:, None] - spans[:, 1]).min(axis=1)
    return np.clip(1 - away / room, 0.0, 1.0)


def find_overlaps(vertical_curves, curves) -> list[Overlap]:
    spans = spiral_spans(curves)
    out = []
    for v in vertical_curves:
        length = float(overlap_length(v.station, v.length, spans))
        if length > TOLERANCE:
            out.append(Overlap(v.station, v.station - v.length / 2, v.station + v.length / 2, length))
    return out
