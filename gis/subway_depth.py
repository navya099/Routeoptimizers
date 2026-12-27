# gis/subway_depth.py
"""서울 지하철의 역별 실측 심도 (data/subway_depth.csv)로 선로 높이를 추정한다."""
import csv
import logging
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

logger = logging.getLogger(__name__)

DATA = Path(__file__).parent.parent / "data" / "subway_depth.csv"
MATCH_DISTANCE = 500.0      # 역과 노선의 최대 거리 (m)
REACH = 1500.0              # 가장 가까운 역이 이보다 멀면 실측 자료를 쓰지 않는다 (m)
MAX_SPACING = 4000.0        # 이웃 역으로 볼 수 있는 최대 거리 (m)
# 심도 자료의 표기 → OSM 표기
_ALIASES = {
    "DMC": "디지털미디어시티", "을지3가": "을지로3가", "을지4가": "을지로4가",
    "미아삼거리": "미아사거리", "애오게": "애오개", "둔촌": "둔촌동",
    "동대문운동장": "동대문역사문화공원", "숭실대": "숭실대입구",
}
# 호선 이름이 따로 붙은 지선/연장선
_BRANCHES = {"성수지선": 2, "신정지선": 2, "마천지선": 5, "하남선": 5, "별내선": 8}


@lru_cache(maxsize=1)
def station_depths() -> dict[int, dict[str, float]]:
    """
    호선 → {역 이름: 선로기준 깊이 (m)}.

    도로면(G.L)에서 레일면(R.L)까지이며 지하는 +, 고가는 -. 승강장기준보다 1.1m 깊다.
    """
    out: dict[int, dict[str, float]] = defaultdict(dict)
    with open(DATA, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["line"])][normalize(row["name"])] = float(row["depth"])
    return dict(out)


def average_depths() -> dict[int, float]:
    """호선 → 지하역의 평균 깊이 (m)."""
    return {n: float(np.mean([d for d in stations.values() if d > 0]))
            for n, stations in station_depths().items()}


def normalize(name: str) -> str:
    """'서울역 (1호선)' → '서울'."""
    name = re.sub(r"[(（].*?[)）]", "", name).replace(" ", "")
    name = name.removesuffix("역")
    return _ALIASES.get(name, name)


def line_number(name: str) -> int | None:
    if name in _BRANCHES:
        return _BRANCHES[name]
    match = re.search(r"서울\s*지하철\s*(\d)호선", name)
    return int(match[1]) if match else None


class MeasuredLine:
    """
    한 호선의 역 위치와 지반고, 깊이.

    역 사이는 선로 높이를 보간한 값과 깊이를 보간한 값의 평균으로 본다. 역을 하나씩 빼고
    실측 레일면고와 비교한 평균 오차가 노선 평균 깊이 5.5m, 높이 보간 5.5m, 깊이 보간 4.9m,
    둘의 평균 3.9m 였다 (SRTM 지반고, 248개 역).
    """

    def __init__(self, xy: np.ndarray, ground: np.ndarray, depth: np.ndarray):
        self.xy, self.ground, self.depth = xy, ground, depth

    def elevation_at(self, points: np.ndarray, ground: np.ndarray) -> np.ndarray:
        """지반고가 ground 인 점에서의 선로 높이. 역이 멀면 nan."""
        d = np.linalg.norm(points[:, None] - self.xy[None], axis=2)
        near = d.argmin(axis=1)
        rows = np.arange(len(points))
        d1 = d[rows, near]
        # 이웃 역: 돌아가는 거리(두 역을 거치는 거리 - 두 역 사이 거리)가 가장 짧은 역
        between = np.linalg.norm(self.xy[:, None] - self.xy[None], axis=2)
        detour = d1[:, None] + d - between[near]
        detour[between[near] > MAX_SPACING] = np.inf
        detour[rows, near] = np.inf
        other = detour.argmin(axis=1)
        d2 = d[rows, other]
        paired = np.isfinite(detour[rows, other]) & (d2 <= between[near, other])
        t = np.where(paired, d1 / np.maximum(d1 + d2, 1e-9), 0.0)

        def interpolate(values):
            return values[near] * (1 - t) + values[other] * t

        z = (interpolate(self.ground - self.depth) + ground - interpolate(self.depth)) / 2
        return np.where(d1 <= REACH, z, np.nan)


def measured_lines(lines, stations, ground) -> dict[int, MeasuredLine]:
    """
    Args:
        lines: 호선 → 그 호선의 도형 배열 (지상 구간 포함)
        stations: OSM 역 Layer (점)
        ground: 좌표 배열 → 지반고
    """
    by_name = defaultdict(list)
    for i, name in enumerate(stations.names):
        by_name[normalize(name)].append(i)

    out = {}
    for number, geometries in lines.items():
        depths = station_depths().get(number, {})
        tree = shapely.STRtree(geometries)
        xy, depth = [], []
        for name, d in depths.items():
            points = stations.geometries[by_name.get(name, [])]
            if not len(points):
                continue
            (which, _), distance = tree.query_nearest(points, return_distance=True, all_matches=False)
            best = distance.argmin()
            if distance[best] <= MATCH_DISTANCE:
                xy.append(shapely.get_coordinates(points[which[best]])[0])
                depth.append(d)
        logger.info("%d호선: 심도 자료 %d개 역 중 %d개 연결", number, len(depths), len(xy))
        if xy:
            xy = np.array(xy)
            out[number] = MeasuredLine(xy, _smooth_ground(ground, xy), np.array(depth))
    return out


def _smooth_ground(ground, xy) -> np.ndarray:
    """건물 등으로 튀는 값을 피하려 주변 3 x 3 (30m 간격) 의 중앙값."""
    d = np.array([(x, y) for x in (-30, 0, 30) for y in (-30, 0, 30)], dtype=float)
    return np.median(ground((xy[:, None] + d).reshape(-1, 2)).reshape(-1, 9), axis=1)
