# core/waypoints.py
"""
지정 정거장을 지나는 평면.

지정 정거장마다 그 점을 지나는 직선 구간(다리)을 하나 둔다. 승강장이 직선에 놓이도록 앞뒤 IP 는
승강장 끝과 곡선의 접선 길이만큼 떨어져야 한다. 좌표는 모두 TM 이다.
"""
import math
import random

import numpy as np

PASS_TOLERANCE = 20.0      # 노선이 지정 위치에서 벗어나도 되는 거리 (m)


def guide_length(points) -> float:
    """시점, 지정 정거장, 종점을 차례로 잇는 길이."""
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def locate(points, vias) -> tuple[list[int], list[float], list[float]]:
    """
    꺾은선에서 지정점마다 가장 가까운 곳. 지정점의 순서를 지킨다.

    Returns:
        (변 번호, 변 위의 위치 0~1, 떨어진 거리)
    """
    p, v = np.asarray(points, float), np.asarray(vias, float).reshape(-1, 2)
    step = np.diff(p, axis=0)
    square = np.maximum((step ** 2).sum(axis=1), 1e-12)
    t = (((v[:, None] - p[:-1]) * step).sum(axis=2) / square).clip(0, 1)
    away = np.linalg.norm(v[:, None] - (p[:-1] + t[..., None] * step), axis=2)
    # 앞 지정점보다 뒤에 오는 변만 고를 수 있게 하면서 거리의 합을 최소로
    total, came = away[0], []
    for row in away[1:]:
        best = np.minimum.accumulate(total)
        came.append(np.maximum.accumulate(np.where(total <= best, np.arange(len(total)), 0)))
        total = best + row
    legs = [int(total.argmin())]
    for back in reversed(came):
        legs.append(int(back[legs[-1]]))
    legs.reverse()
    return (legs, [float(t[k, j]) for k, j in enumerate(legs)],
            [float(away[k, j]) for k, j in enumerate(legs)])


def via_stations(points, stations, vias) -> tuple[float, ...] | None:
    """지정점의 측점. 노선이 지정점을 순서대로 지나지 않으면 None."""
    if not len(vias):
        return ()
    legs, t, away = locate(points, vias)
    found = [stations[j] + u * (stations[j + 1] - stations[j]) for j, u in zip(legs, t)]
    if max(away) > PASS_TOLERANCE or min(np.diff(found), default=1.0) <= 0:
        return None
    return tuple(map(float, found))


def along_guide(stations, length: float, via_stas, guide) -> np.ndarray:
    """측점 → 진행도(0~1). 지정 정거장은 노선이 바뀌어도 늘 같은 진행도에 있다."""
    marks = np.cumsum([0.0, *(math.dist(a, b) for a, b in zip(guide, guide[1:]))])
    return np.interp(stations, [0.0, *via_stas, length], marks / marks[-1])


def plan_progress(ips, vias) -> np.ndarray:
    """IP 별 진행도."""
    stations = np.cumsum([0.0, *(math.dist(a, b) for a, b in zip(ips, ips[1:]))])
    legs, t, _ = locate(ips, vias)
    at = [stations[j] + u * (stations[j + 1] - stations[j]) for j, u in zip(legs, t)]
    at = np.maximum.accumulate(at) + np.arange(len(at)) * 1e-6
    return along_guide(stations, stations[-1], at, (ips[0], *vias, ips[-1]))


def straight_room(ips, vias, half: float) -> list[float]:
    """중간 IP 별로, 승강장(반길이 half)을 침범하지 않고 쓸 수 있는 접선 길이."""
    room = [math.inf] * len(ips)
    if len(vias):
        for j, v in zip(locate(ips, vias)[0], vias):
            for i in (j, j + 1):
                room[i] = min(room[i], math.dist(ips[i], v) - half)
    return room[1:-1]


def thread(ips, radii, vias, clearance: float, radius: float):
    """
    모든 지정점을 직선으로 지나도록 IP 를 옮기거나 더한다.

    양쪽 IP 를 모두 옮길 수 있으면 다리를 나란히 옮기고, 한쪽이 묶여 있으면 (시종점, 또는
    앞 지정점의 다리) 다른 쪽을 옮긴다. 둘 다 묶여 있으면 IP 를 하나 더한다.

    Args:
        clearance: 지정점과 IP 사이에 남길 최소 거리
        radius: 더한 IP 의 희망 반경
    Returns:
        (IP, 반경). 기하가 나쁘면 지정점을 지나지 못할 수 있으므로 받는 쪽에서 확인한다
    """
    kept = [i for i in range(1, len(ips) - 1)
            if all(math.dist(ips[i], v) >= clearance for v in vias)]
    nodes = [[np.asarray(p, float), r, fixed] for p, r, fixed in (
        (ips[0], None, True), *((ips[i], radii[i - 1], False) for i in kept),
        (ips[-1], None, True))]
    legs = locate([n[0] for n in nodes], vias)[0]
    added = 0
    for k, (leg, via) in enumerate(zip(legs, vias)):
        v = np.asarray(via, float)
        i = leg + added
        shared = k + 1 < len(vias) and legs[k + 1] == leg     # 다음 지정점도 같은 다리에 있다
        a, b = nodes[i], nodes[i + 1]
        axis = b[0] - a[0]
        axis = axis / max(math.hypot(*axis), 1e-9)
        side = _aside(a[0], axis, v)
        close = math.hypot(*side) <= PASS_TOLERANCE / 2
        if shared and not (close and math.hypot(*_aside(a[0], axis, vias[k + 1]))
                           <= PASS_TOLERANCE / 2):
            # 두 지정점 사이에 IP 를 더해 다리를 나눈다
            if not a[2]:
                a[0] = a[0] + side
            nodes.insert(i + 1, [_beyond(a[0], v, clearance, math.dist(v, vias[k + 1])),
                                 radius, True])
            added += 1
        elif close:
            b[2] = True
        elif a[2] and b[2]:
            if random.random() < 0.5:
                new = _beyond(a[0], v, clearance, math.dist(v, b[0]))
            else:
                new = _beyond(b[0], v, clearance, math.dist(v, a[0]))
            nodes.insert(i + 1, [new, radius, True])
            added += 1
        elif a[2]:
            b[0] = _onto_ray(a[0], v, b[0], clearance)
        elif b[2]:
            a[0] = _onto_ray(b[0], v, a[0], clearance)
        else:
            a[0], b[0] = a[0] + side, b[0] + side
        a[2] = True
        if not shared:
            b[2] = True
    return (tuple((float(n[0][0]), float(n[0][1])) for n in nodes),
            [n[1] for n in nodes[1:-1]])


def smooth_ips(guide) -> list[tuple[float, float]]:
    """
    지정점마다 앞뒤 지정점을 잇는 방향 언저리로 다리를 놓은 중간 IP.

    크게 꺾이거나 간격이 좁은 배치에서도 곡선을 나눠 가져 큰 반경이 들어가기 쉽다.
    """
    points = [np.asarray(p, float) for p in guide]
    out = []
    for before, via, after in zip(points, points[1:], points[2:]):
        arrive, leave = via - before, after - via
        lengths = [max(math.hypot(*w), 1e-9) for w in (arrive, leave)]
        # 짧은 쪽에 여유가 없으므로 다리의 방향을 짧은 쪽에 가깝게 둔다
        weight = min(max(lengths[1] / sum(lengths) + random.gauss(0, 0.15), 0.0), 1.0)
        a, b = (math.atan2(w[1], w[0]) for w in (arrive, leave))
        angle = a + (1 - weight) * math.remainder(b - a, math.tau)
        ahead = np.array([math.cos(angle), math.sin(angle)])
        for sign, length in zip((-1, 1), lengths):
            out.append(tuple(map(float, via + sign * random.uniform(0.2, 0.5) * length * ahead)))
    return out


def _aside(origin, axis, via) -> np.ndarray:
    """직선에서 지정점까지의 수직 벡터."""
    off = np.asarray(via, float) - origin
    return off - (off @ axis) * axis


def _beyond(origin, via, clearance, reach) -> np.ndarray:
    """origin 에서 지정점을 지나 더 나아간 점."""
    ahead = (via - origin) / max(math.dist(via, origin), 1e-9)
    return via + ahead * max(clearance, random.uniform(0.2, 0.6) * reach)


def _onto_ray(origin, via, point, clearance) -> np.ndarray:
    """origin 에서 지정점을 지나는 반직선 위로 옮긴 point."""
    ahead = (via - origin) / max(math.dist(via, origin), 1e-9)
    return via + ahead * max(clearance, float((point - via) @ ahead))
