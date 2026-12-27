# core/corridor.py
"""
최소비용 경로로 서로 다른 노선대(회랑)를 찾는다. GA 초기 후보의 평면으로 쓴다.

넓은 격자에서 칸마다 지상과 터널 두 층의 m 당 비용을 구하고, 두 층을 오가는 그래프의
최단경로를 찾는다. 찾은 회랑 주변의 비용을 올려 다시 찾으면 다음 대안이 나온다.
"""
import logging
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely import LineString

from core.evaluate import track_per_km
from core.profile_optimizer import height_table
from core.profilecreator import MIN_COVER
from core.sections import SiteSamples
from core.stops import structure_cost
from core.waypoints import guide_length
from xref.utils.coordinate_utils import convert_coordinates

logger = logging.getLogger(__name__)

MAX_CELLS = 60_000
MIN_CELL = 50.0
GRADE_LENGTH = 500.0       # 지형을 이 길이 정도로 고른 면을 선로 높이로 본다 (m)
TUNNEL_BELOW = 30.0        # 터널 층의 깊이 (m)
WATER_FACTOR = 1.5         # 하천을 따라가지 않도록 수면 위 비용에 곱한다
REUSE_FACTOR = 1.6         # 이미 찾은 회랑 주변 비용에 곱한다
REUSE_WIDTH = 2.0          # 그 주변의 폭 (separation 의 배수). 1 이면 경계에 붙은 비슷한 노선이 나온다
RAMP_COST = 20000.0        # 평지에서 지상 ↔ 터널을 오가는 비용: 개착 구간 약 350m (백만원)

_MOVES = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if math.gcd(dr, dc) == 1]


class CorridorFinder:
    def __init__(self, start, end, dem, site, costs, vias=()):
        """
        Args:
            start, end: TM 좌표
            site: gis.site.SiteMap 또는 None
            vias: 지정 정거장의 TM 좌표. 회랑은 이곳을 차례로 지난다
        """
        self.start, self.end = np.asarray(start, float), np.asarray(end, float)
        self.guide = [self.start, *(np.asarray(v, float) for v in vias), self.end]
        self.distance = guide_length(self.guide)
        west, south, east, north = study_area(*self.guide)
        area = (east - west) * (north - south)
        self.cell = max(MIN_CELL, math.ceil(math.sqrt(area / MAX_CELLS) / 10) * 10)
        self.x0, self.y0 = west, north
        self.shape = (int((north - south) // self.cell), int((east - west) // self.cell))

        row, col = np.indices(self.shape)
        self.centers = np.column_stack([
            west + (col.ravel() + 0.5) * self.cell, north - (row.ravel() + 0.5) * self.cell])
        ground = np.array(dem.get_elevations(
            convert_coordinates(list(map(tuple, self.centers)), 5186, 4326)))
        samples = (SiteSamples.empty(len(ground)) if site is None
                   else site.coarse(west, north, self.cell, self.shape,
                                    costs.building.assumed_coverage))
        self._price(ground, samples, costs)

    def _price(self, ground, samples, costs) -> None:
        """칸별 m 당 비용과 층 사이 이동 비용."""
        smooth = gaussian_filter(
            ground.reshape(self.shape), GRADE_LENGTH / self.cell, mode="nearest").ravel()
        track = track_per_km(costs) / 1000
        one = np.ones(len(ground))
        price = []
        for rail in (smooth + MIN_COVER, np.minimum(smooth, ground) - TUNNEL_BELOW):
            height = np.clip(rail - ground, -90, 60)
            table, _ = height_table(one, ground, samples, costs, height[:, None])
            price.append(table[:, 0])
        price[0] = price[0] * np.where(samples.water, WATER_FACTOR, 1.0)
        price[0] += samples.road * costs.crossing.tertiary / 20.0       # 도로 폭 약 20m 를 건너는 비용
        self.price = np.concatenate(price) + track
        # 산자락에서는 갱구가 저절로 생기므로 싸다
        relief = np.abs(smooth - ground)
        self.ramp = RAMP_COST * np.clip(1 - relief / 12.0, 0.1, 1.0)
        self.underground_station = float(
            structure_cost(-TUNNEL_BELOW, True, False, True, costs.station)
            - structure_cost(MIN_COVER, False, False, True, costs.station))

    def find(self, count: int) -> list[np.ndarray]:
        """서로 다른 회랑의 중심선(TM). 싼 순서."""
        n = len(self.centers)
        price = self.price.copy()
        marks = [self._cell_of(p) for p in self.guide]
        paths = []
        for _ in range(count):
            legs = [self._shortest(price, a, b) for a, b in zip(marks, marks[1:])]
            if any(cells is None for cells in legs):
                break
            paths.append(np.vstack([self.start, *(
                part for cells, end in zip(legs, self.guide[1:])
                for part in (self.centers[cells[1:-1]], end))]))
            price *= np.tile(self._reuse(sum(legs, [])), 2)
        logger.info("회랑 %d개 (격자 %.0fm, %d칸)", len(paths), self.cell, n)
        return paths

    def _cell_of(self, p) -> int:
        row = min(int((self.y0 - p[1]) // self.cell), self.shape[0] - 1)
        col = min(int((p[0] - self.x0) // self.cell), self.shape[1] - 1)
        return row * self.shape[1] + col

    def _reuse(self, cells) -> np.ndarray:
        """이미 쓴 회랑 주변의 비용 배율. 시종점과 지정 정거장 근처는 어차피 겹치므로 그대로 둔다."""
        free = np.ones(self.shape, bool)
        free.ravel()[cells] = False
        away = distance_transform_edt(free, sampling=self.cell).ravel()
        near = away < REUSE_WIDTH * separation(self.distance)
        for p in self.guide:
            near &= (np.hypot(*(self.centers - p).T)
                     > 0.1 * self.distance / (len(self.guide) - 1))
        return np.where(near, REUSE_FACTOR, 1.0)

    def _shortest(self, price, start, end) -> list[int] | None:
        rows, cols = self.shape
        n = rows * cols
        index = np.arange(n).reshape(self.shape)
        a, b, w = [], [], []
        for dr, dc in _MOVES:
            if (dr, dc) < (0, 0):
                continue            # 반대 방향은 무방향 그래프로 처리
            i = index[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)].ravel()
            j = i + dr * cols + dc
            step = math.hypot(dr, dc) * self.cell / 2
            for layer in (0, n):
                a.append(i + layer)
                b.append(j + layer)
                w.append((price[i + layer] + price[j + layer]) * step)
        a.append(np.arange(n))
        b.append(np.arange(n) + n)
        w.append(self.ramp)
        # 지하에서 시작하거나 끝나면 지하정거장 비용이 더 든다
        source, sink = 2 * n, 2 * n + 1
        a.append([source, source, sink, sink])
        b.append([start, start + n, end, end + n])
        w.append([1.0, 1.0 + self.underground_station] * 2)
        graph = csr_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))),
                           shape=(2 * n + 2, 2 * n + 2))
        cost, previous = dijkstra(graph, directed=False, indices=source,
                                  return_predecessors=True)
        if not np.isfinite(cost[sink]):
            return None
        path, node = [], previous[sink]
        while node != source:
            if not path or path[-1] != node % n:       # 같은 칸에서 층만 바꾼 것은 한 번
                path.append(int(node % n))
            node = previous[node]
        return path[::-1]


SNAP = 10.0


def study_area(*points) -> tuple[float, float, float, float]:
    """시점, 지정 정거장, 종점을 잇는 후보 노선이 벗어날 수 있는 폭만큼 여유를 둔 범위 (TM).

    현장 지도의 격자(10m)가 범위에 따라 어긋나 같은 자리의 판정이 달라지지 않게 10m 배수로 넓힌다.
    """
    pts = np.array(points, dtype=float)
    margin = max(3000.0, 0.35 * math.dist(points[0], points[-1]))
    low = np.floor((pts.min(axis=0) - margin) / SNAP) * SNAP
    high = np.ceil((pts.max(axis=0) + margin) / SNAP) * SNAP
    return (*low, *high)


def separation(distance: float) -> float:
    """시종점 거리에 따라, 이만큼 떨어져야 다른 노선대로 본다 (m)."""
    return max(300.0, 0.03 * distance)


def simplify(path, tolerance: float, min_leg: float = 700.0) -> tuple[tuple[float, float], ...]:
    """중심선을 곡선을 둘 수 있는 간격의 IP 로 줄인다."""
    points = list(LineString(path).simplify(tolerance).coords)
    kept = [points[0]]
    for p in points[1:-1]:
        if math.dist(p, kept[-1]) >= min_leg and math.dist(p, points[-1]) >= min_leg:
            kept.append(p)
    return (*kept, points[-1])
