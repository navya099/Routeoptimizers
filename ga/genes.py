# ga/genes.py
"""
유전자와 교차/변이 연산.

종단 VIP 의 위치는 측점이 아니라 '진행도'(시점→종점 축에 내린 위치, 0~1)로 둔다.
평면이 바뀌어 노선 길이가 달라져도 같은 장소를 가리키고, 평면과 종단을 같은
지점에서 잘라 교차할 수 있다.
"""
import math
import random
from dataclasses import dataclass

import numpy as np
from shapely import LineString

from core.linestringprocessor import LineStringProcessor
from core.curveadjuster import fit_curves, radius_ranges
from core.route_builder import drop_straight_ips, progress
from core.standards import Standard
from core.waypoints import PASS_TOLERANCE, locate, plan_progress, straight_room, thread

MAX_RADIUS = 20000.0
MAX_THREADS = 30             # 지정 정거장을 지나는 평면을 만들어 보는 횟수
VIPS_PER_CHANGE = 15         # 긴 노선은 VIP 이 개수마다 한 번씩 더 변이


@dataclass(frozen=True)
class Genes:
    ips: tuple[tuple[float, float], ...]      # BP, IP..., EP (TM)
    radii: tuple[float, ...]                  # 중간 IP 별 희망 반경
    vips: tuple[tuple[float, float], ...] | None = None   # (진행도, 계획고). 0 과 1 은 시종점. None 이면 평가할 때 최적화

    def __post_init__(self):
        if len(self.radii) != len(self.ips) - 2:
            raise ValueError(f"길이 불일치: 반경 {len(self.radii)}개, IP {len(self.ips) - 2}개")


def crossover(a: Genes, b: Genes, vias=()) -> Genes:
    """축 위의 한 지점에서 앞은 a, 뒤는 b 를 이어 붙인다. vias: 지정 정거장."""
    cut = random.random()
    start, end = a.ips[0], a.ips[-1]

    def split(genes, side):
        if len(genes.ips) == 2:
            return []
        p = (plan_progress(genes.ips, vias)[1:-1] if vias
             else progress(genes.ips[1:-1], start, end))
        return [(ip, r) for ip, r, u in zip(genes.ips[1:-1], genes.radii, p) if side(u)]

    mid = split(a, lambda u: u < cut) + split(b, lambda u: u >= cut)
    vips = None
    if a.vips is not None and b.vips is not None:
        vips = tuple([v for v in a.vips if v[0] < cut] + [v for v in b.vips if v[0] >= cut])
    return Genes((start, *(ip for ip, _ in mid), end), tuple(r for _, r in mid), vips)


def drop_sharp_ips(genes: Genes, limit: float = 60.0) -> Genes:
    """limit(도)보다 급하게 꺾이는 IP 를 제거한다."""
    radius_of = dict(zip(genes.ips[1:-1], genes.radii))
    lsp = LineStringProcessor(LineString(genes.ips))
    lsp.process_linestring(limit)
    ips = tuple(lsp.linestring.coords)
    return Genes(ips, tuple(radius_of[ip] for ip in ips[1:-1]), genes.vips)


def fit_plan(genes: Genes, standard: Standard, vias=()) -> Genes | None:
    """
    등급 기준의 곡선이 모두 들어갈 때까지 IP 를 빼고 반경을 조정한다.

    조금만 꺾여서, 곡선 최소 길이를 지키려면 MAX_RADIUS 를 넘겨야 하는 IP 도 뺀다.

    Args:
        vias: 지정 정거장 (TM). 승강장이 직선으로 이곳을 지나게 한다
    Returns:
        지정 정거장을 지나는 평면을 만들지 못하면 None
    """
    ips, radii = genes.ips, genes.radii
    half = standard.costs.station.platform_length / 2
    clearance = half + standard.spiral_length(standard.station_radius) + standard.min_element / 2
    tries = 0
    while True:
        if vias:
            tries += 1
            if tries > MAX_THREADS:
                return None
            ips, radii = thread(ips, radii, vias, clearance, 1.5 * standard.min_radius)
        coords, radii = drop_straight_ips(ips, radii)
        room = straight_room(coords, vias, half)
        flat = next((i for i, r in enumerate(radius_ranges(coords, standard, vias))
                     if r.lowest > MAX_RADIUS), None)
        fitted, blocking = ((None, flat) if flat is not None
                            else fit_curves(coords, radii, standard, vias))
        if fitted is not None and vias and max(locate(coords, vias)[2]) > PASS_TOLERANCE:
            return None
        if fitted is not None or blocking is None:
            return Genes(tuple(coords), tuple(fitted or radii), genes.vips)
        if flat is None and math.isfinite(room[blocking]) and random.random() < 0.5:
            # 지정 정거장 앞뒤의 곡선을 다리를 따라 더 멀리 옮겨 본다
            ips = _push_away(coords, blocking + 1, vias)
            continue
        ips = (*coords[:blocking + 1], *coords[blocking + 2:])
        radii = [*radii[:blocking], *radii[blocking + 1:]]


def _push_away(ips, i: int, vias):
    """지정 정거장의 다리 끝 IP 를 그 정거장에서 1.5배 멀리 옮긴다."""
    legs = locate(ips, vias)[0]
    x, y = next(v for j, v in zip(legs, vias) if i in (j, j + 1))
    out = list(ips)
    out[i] = (x + 1.5 * (ips[i][0] - x), y + 1.5 * (ips[i][1] - y))
    return tuple(out)


def mutate_plan(genes: Genes, rate: float, distance: float, min_radius: float) -> Genes:
    """IP 이동과 반경 변경. IP 를 옮기면 종단은 물려받지 않고 새로 최적화한다."""
    ips, radii, moved = list(genes.ips), list(genes.radii), False
    for i in range(1, len(ips) - 1):
        if random.random() < rate:
            moved = True
            x, y = ips[i]
            ips[i] = (x + random.uniform(-distance, distance),
                      y + random.uniform(-distance, distance))
        if random.random() < rate:
            radii[i - 1] = mutate_radius(radii[i - 1], min_radius)

    return Genes(tuple(ips), tuple(radii), None if moved else genes.vips)


def nudge_plan(genes: Genes, distance: float, min_radius: float) -> Genes:
    """한 곳만 조금 바꾼 평면: IP 이동(이웃한 둘을 함께 옮기기도 한다), 반경 변경, IP 추가나 제거."""
    ips, radii = list(genes.ips), list(genes.radii)
    n, kind = len(radii), random.random()
    if not n or kind < 0.12:
        k = random.randrange(n + 1)
        t = random.uniform(0.3, 0.7)
        a, b = ips[k], ips[k + 1]
        ips.insert(k + 1, tuple(p + t * (q - p) + random.gauss(0, distance) for p, q in zip(a, b)))
        radii.insert(k, max(radii[max(k - 1, 0):k + 1], default=2 * min_radius))
    elif kind < 0.24:
        k = random.randrange(n)
        del ips[k + 1], radii[k]
    elif kind < 0.42:
        k = random.randrange(n)
        radii[k] = mutate_radius(radii[k], min_radius)
    else:
        k = random.randrange(n)
        dx, dy = random.gauss(0, distance), random.gauss(0, distance)
        for i in range(k, min(k + 1 + (kind > 0.8), n)):
            ips[i + 1] = (ips[i + 1][0] + dx, ips[i + 1][1] + dy)
    return Genes(tuple(ips), tuple(radii))


def mutate_radius(radius: float, min_radius: float) -> float:
    r = radius * math.exp(random.uniform(-0.7, 0.7))
    return min(max(round(r, -2), min_radius), MAX_RADIUS)


def mutate_profile(genes: Genes, height: float) -> Genes:
    """
    연속한 VIP 몇 개를 함께 올리거나 내린다. 가끔 VIP 를 옮기거나 더하거나 뺀다.

    터널로 내려가려면 이웃 VIP 가 함께 움직여야 하므로 한 점씩 바꾸지 않는다.
    """
    if not genes.vips:
        return genes
    vips = [list(v) for v in genes.vips]
    for _ in range(1 + len(vips) // VIPS_PER_CHANGE):
        _change_vips(vips, height)
    vips.sort(key=lambda v: v[0])
    return Genes(genes.ips, genes.radii, tuple(map(tuple, vips)))


def _change_vips(vips: list[list[float]], height: float) -> None:
    kind = random.random()
    if kind < 0.7:
        vips.sort()
        i = random.randrange(len(vips))
        n = min(len(vips) - i, 1 + int(random.expovariate(1 / 4)))
        shift = random.uniform(-height, height)
        for v in vips[i:i + n]:
            v[1] += shift
    elif kind < 0.8:
        v = random.choice(vips)
        if 0 < v[0] < 1:     # 시종점 VIP 는 옮기거나 빼지 않는다
            v[0] = min(max(v[0] + random.uniform(-0.5, 0.5) / (len(vips) + 1), 1e-6), 1 - 1e-6)
    elif kind < 0.9:
        u = random.random()
        us, es = zip(*sorted(vips))
        vips.append([u, float(np.interp(u, us, es))])
    else:
        i = random.randrange(len(vips))
        if 0 < vips[i][0] < 1:
            vips.pop(i)
