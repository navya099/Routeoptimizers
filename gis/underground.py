# gis/underground.py
"""
기존 지하시설(지하철, 철도/도로 터널)의 추정 높이.

OSM 에는 심도가 없으므로 노선별 평균 심도와 지반고로 추정한다 (layer 는 그리기 순서일
뿐 심도가 아니다). 산악 터널은 지표에서 같은
깊이로 내려가지 않으므로 양 갱구를 잇는 선보다 높지 않게 한다.
"""
import numpy as np
import shapely

from gis import osm
from xref.utils.coordinate_utils import convert_coordinates

STEP = 5.0        # 시설을 따라가는 표본 간격 (m)


class UndergroundMap:
    """격자 셀 → 그 자리 기존 지하시설의 최저/최고 높이. 시설이 있는 셀만 저장한다."""

    def __init__(self, layers: osm.OsmLayers, dem, depths, x0, y0, shape, cell):
        """
        Args:
            depths: costs.underground (rail_depth, road_depth, line_depth)
            x0, y0: 격자 왼쪽 위 모서리
        """
        self.shape = shape
        xy, elev = [np.empty((0, 2))], [np.empty(0)]
        for kind, default in ((osm.RAIL, depths.rail_depth), (osm.ROAD, depths.road_depth)):
            points, z = _facility_points(layers[kind], dem, default, depths.line_depth)
            xy.append(points)
            elev.append(z)
        xy, elev = np.concatenate(xy), np.concatenate(elev)

        # 시설 폭과 새 터널 폭을 고려해 이웃 셀까지 (중심 간 약 15m)
        d = np.arange(-1, 2)
        col = (np.floor((xy[:, 0] - x0) / cell).astype(int)[:, None] + np.tile(d, 3)).ravel()
        row = (np.floor((y0 - xy[:, 1]) / cell).astype(int)[:, None] + np.repeat(d, 3)).ravel()
        inside = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
        elev = np.repeat(elev, 9)[inside]
        self.cells, index = np.unique(row[inside] * shape[1] + col[inside], return_inverse=True)
        self.low = np.full(len(self.cells) + 1, np.inf)      # 마지막 칸은 '시설 없음'
        self.high = np.full(len(self.cells) + 1, -np.inf)
        np.minimum.at(self.low, index, elev)
        np.maximum.at(self.high, index, elev)

    def lookup(self, row, col) -> tuple[np.ndarray, np.ndarray]:
        """셀별 (최저, 최고) 높이. 시설이 없으면 (inf, -inf)."""
        cell = row * self.shape[1] + col
        i = np.searchsorted(self.cells, cell)
        found = i < len(self.cells)
        found[found] = self.cells[i[found]] == cell[found]
        i = np.where(found, i, len(self.cells))
        return self.low[i], self.high[i]


def _facility_points(layer, dem, default_depth, line_depth) -> tuple[np.ndarray, np.ndarray]:
    """지하 구간을 따라가는 점과 추정 높이."""
    index = np.flatnonzero(layer.underground)
    if not len(index):
        return np.empty((0, 2)), np.empty(0)
    ways = layer.geometries[index]

    points = shapely.segmentize(ways, STEP)
    xy, way = shapely.get_coordinates(points, return_index=True)
    depth = np.array([
        next((d for key, d in line_depth.items() if key in layer.names[i]), default_depth)
        for i in index])
    below_ground = _ground(dem, xy) - depth[way]

    # 이름이 같은 조각을 이어 갱구 사이를 한 줄로 만든다
    groups: dict[str, list] = {}
    for geometry, i in zip(ways, index):
        groups.setdefault(layer.names[i], []).append(geometry)
    chains = np.concatenate([
        shapely.get_parts(shapely.line_merge(shapely.multilinestrings(g)))
        for g in groups.values()])
    ends = np.stack([shapely.get_coordinates(shapely.get_point(chains, k)) for k in (0, -1)])
    portal = _ground(dem, ends.reshape(-1, 2)).reshape(2, -1)
    middle = shapely.line_interpolate_point(ways, 0.5, normalized=True)
    chain = shapely.STRtree(chains).nearest(middle)[way]
    t = shapely.line_locate_point(chains[chain], shapely.points(xy), normalized=True)
    between_portals = portal[0][chain] * (1 - t) + portal[1][chain] * t
    return xy, np.minimum(below_ground, between_portals)


def _ground(dem, xy) -> np.ndarray:
    return np.asarray(dem.get_elevations(convert_coordinates(xy.tolist(), 5186, 4326)), float)
