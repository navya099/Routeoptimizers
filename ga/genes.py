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
from core.route_builder import progress

MIN_RADIUS, MAX_RADIUS = 600.0, 20000.0
VIPS_PER_CHANGE = 15         # 긴 노선은 VIP 이 개수마다 한 번씩 더 변이
FOLLOW_GROUND = math.nan     # VIP 계획고가 이 값이면 지반을 따른다


@dataclass(frozen=True)
class Genes:
    ips: tuple[tuple[float, float], ...]      # BP, IP..., EP (TM)
    radii: tuple[float, ...]                  # 중간 IP 별 희망 반경
    vips: tuple[tuple[float, float], ...] | None = None   # (진행도, 계획고). 0 과 1 은 시종점. None 이면 지반 추종

    def __post_init__(self):
        if len(self.radii) != len(self.ips) - 2:
            raise ValueError(f"길이 불일치: 반경 {len(self.radii)}개, IP {len(self.ips) - 2}개")


def crossover(a: Genes, b: Genes) -> Genes:
    """축 위의 한 지점에서 앞은 a, 뒤는 b 를 이어 붙인다."""
    cut = random.random()
    start, end = a.ips[0], a.ips[-1]

    def split(genes, side):
        if len(genes.ips) == 2:
            return []
        p = progress(genes.ips[1:-1], start, end)
        return [(ip, r) for ip, r, u in zip(genes.ips[1:-1], genes.radii, p) if side(u)]

    mid = split(a, lambda u: u < cut) + split(b, lambda u: u >= cut)
    vips = None
    if a.vips is not None and b.vips is not None:
        vips = tuple([v for v in a.vips if v[0] < cut] + [v for v in b.vips if v[0] >= cut])
    return Genes((start, *(ip for ip, _ in mid), end), tuple(r for _, r in mid), vips)


def drop_sharp_ips(genes: Genes) -> Genes:
    """급하게 꺾이는 IP 를 제거한다."""
    radius_of = dict(zip(genes.ips[1:-1], genes.radii))
    lsp = LineStringProcessor(LineString(genes.ips))
    lsp.process_linestring()
    ips = tuple(lsp.linestring.coords)
    return Genes(ips, tuple(radius_of[ip] for ip in ips[1:-1]), genes.vips)


def mutate_plan(genes: Genes, rate: float, distance: float) -> Genes:
    """IP 이동과 반경 변경. 옮긴 IP 근처의 종단은 절반 확률로 지반을 다시 따른다."""
    ips, radii, moved = list(genes.ips), list(genes.radii), []
    for i in range(1, len(ips) - 1):
        if random.random() < rate:
            moved.append(i)
            x, y = ips[i]
            ips[i] = (x + random.uniform(-distance, distance),
                      y + random.uniform(-distance, distance))
        if random.random() < rate:
            radii[i - 1] = mutate_radius(radii[i - 1])

    vips = genes.vips
    if vips is not None and moved and random.random() < 0.5:
        p = progress(ips, ips[0], ips[-1])
        spans = [(p[i - 1], p[i + 1]) for i in moved]
        vips = tuple((u, FOLLOW_GROUND if any(lo < u < hi for lo, hi in spans) else e)
                     for u, e in vips)
    return Genes(tuple(ips), tuple(radii), vips)


def mutate_radius(radius: float) -> float:
    r = radius * math.exp(random.uniform(-0.7, 0.7))
    return min(max(round(r, -2), MIN_RADIUS), MAX_RADIUS)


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
