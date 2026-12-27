# gis/site.py
"""
GA 평가용 현장 지도.

수천 개 후보를 평가해야 하므로 면 데이터는 10m 격자로 바꿔 두고 배열 조회만 한다.
"""
import logging
import math

import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, uniform_filter

from core.corridor import study_area
from core.costs import load_costs
from core.sections import OFFSETS, SiteSamples
from gis import osm
from gis.crossings import crossing_points
from gis.underground import UndergroundMap
from xref.utils.coordinate_utils import convert_coordinates

logger = logging.getLogger(__name__)

CELL = 10.0
ROAD_HALF_WIDTH = 8.0
URBAN_WINDOW = 500.0        # 도시부 판정 범위 (m)
URBAN_SHARE = 0.25          # 그 안의 시가지/건물 비율이 이보다 높으면 도시부
SPARSE_COVERAGE = 0.05      # 건폐율이 이보다 낮은 시가지는 건물이 누락된 것으로 본다

_BUILDING, _ASSUMED, _WATER, _RESTRICTED, _ROAD, _URBAN = 1, 2, 4, 8, 16, 32


class SiteMap:
    def __init__(self, layers: osm.OsmLayers, bounds, dem, costs=None):
        """
        Args:
            bounds: 분석 범위 (min_x, min_y, max_x, max_y), EPSG:5186
            dem: 기존 지하시설의 높이 추정에 쓴다
        """
        self.layers = layers
        west, south, east, north = bounds
        self.x0, self.y0 = west, north
        self.shape = (math.ceil((north - south) / CELL), math.ceil((east - west) / CELL))

        roads = layers[osm.ROAD]
        surface = ~roads.underground
        water = layers[osm.WATER]
        self.grid = np.zeros(self.shape, np.uint8)
        for bit, geometries in (
            (_BUILDING, layers[osm.BUILDING].geometries),
            (_ASSUMED, _sparse_builtup(layers)),
            (_WATER, water.geometries[~water.underground]),
            (_RESTRICTED, layers[osm.PROTECTED].geometries),
            (_ROAD, shapely.buffer(roads.geometries[surface], ROAD_HALF_WIDTH, quad_segs=2)),
        ):
            if len(geometries):
                self.grid |= rasterize(
                    geometries, out_shape=self.shape, default_value=bit, dtype=np.uint8,
                    transform=from_origin(west, north, CELL, CELL))

        self._mark_urban(from_origin(west, north, CELL, CELL))
        self.bank = distance_transform_edt(
            self.grid & _WATER, sampling=CELL).astype(np.float32)

        self.underground = UndergroundMap(
            layers, dem, (costs or load_costs()).underground, west, north, self.shape, CELL)

    def _mark_urban(self, transform) -> None:
        """시가지나 건물이 밀집한 곳을 도시부로 표시한다."""
        dense = (self.grid & _BUILDING > 0).astype(np.float32)
        builtup = self.layers[osm.BUILTUP].geometries
        if len(builtup):
            rasterize(builtup, out=dense, transform=transform, default_value=1)
        share = uniform_filter(dense, size=round(URBAN_WINDOW / CELL), mode="nearest")
        self.grid[share > URBAN_SHARE] |= _URBAN

    @classmethod
    def around(cls, pbf, start, end, dem, vias=()) -> "SiteMap":
        """시종점과 지정 정거장 (위도, 경도) 주변. 후보 노선이 벗어날 수 있는 폭만큼 여유를 둔다."""
        return cls.within(pbf, study_area(
            *convert_coordinates([(p[1], p[0]) for p in (start, *vias, end)], 4326, 5186)), dem)

    @classmethod
    def within(cls, pbf, bounds, dem) -> "SiteMap":
        """bounds: 분석 범위 (min_x, min_y, max_x, max_y), EPSG:5186."""
        west, south, east, north = bounds
        corners = np.array(convert_coordinates(
            [(west, south), (west, north), (east, south), (east, north)], 5186, 4326))
        layers = osm.load_layers(pbf, (*corners.min(axis=0), *corners.max(axis=0)))
        return cls(layers, (west, south, east, north), dem)

    def sample(self, tm_coords, assumed_coverage: float) -> SiteSamples:
        """측점 사이 구간별 현장 조건."""
        xy = np.asarray(tm_coords, dtype=float)
        step = np.diff(xy, axis=0)
        length = np.hypot(*step.T)
        # 구간 안을 격자 크기 이하로 나눠 좁은 하천과 건물을 놓치지 않는다
        n_sub = max(1, math.ceil(length.max() / CELL))
        t = (np.arange(n_sub) + 0.5) / n_sub
        centers = xy[:-1, None, :] + step[:, None, :] * t[None, :, None]
        normal = np.column_stack([-step[:, 1], step[:, 0]]) / length[:, None]
        points = centers[:, :, None, :] + normal[:, None, None, :] * OFFSETS[None, None, :, None]

        col = np.floor((points[..., 0] - self.x0) / CELL).astype(int)
        row = np.floor((self.y0 - points[..., 1]) / CELL).astype(int)
        inside = (row >= 0) & (row < self.shape[0]) & (col >= 0) & (col < self.shape[1])
        row, col = row.clip(0, self.shape[0] - 1), col.clip(0, self.shape[1] - 1)
        flags = np.where(inside, self.grid[row, col], _RESTRICTED)
        middle = len(OFFSETS) // 2
        on_line = flags[:, :, middle]
        low, high = self.underground.lookup(row[:, :, middle], col[:, :, middle])
        building = np.where(flags & _BUILDING, 1.0,
                            np.where(flags & _ASSUMED, assumed_coverage, 0.0))
        return SiteSamples(
            water=(on_line & _WATER).any(axis=1),
            restricted=((on_line & _RESTRICTED) > 0).mean(axis=1),
            bank=self.bank[row[:, :, middle], col[:, :, middle]].max(axis=1),
            urban=((on_line & _URBAN) > 0).mean(axis=1) > 0.5,
            road=((on_line & _ROAD) > 0).mean(axis=1),
            existing_low=low.min(axis=1), existing_high=high.max(axis=1),
            building=building.mean(axis=1),
        )

    def coarse(self, x0, y0, cell, shape, assumed_coverage: float) -> SiteSamples:
        """왼쪽 위가 (x0, y0) 인 넓은 격자의 칸별 현장 조건. 비율은 칸 평균이다."""
        k = round(cell / CELL)
        top, left = round((self.y0 - y0) / CELL), round((x0 - self.x0) / CELL)
        rows, cols = shape
        fine = np.full((rows * k, cols * k), _RESTRICTED, np.uint8)
        part = self.grid[top:top + rows * k, left:left + cols * k]
        fine[:part.shape[0], :part.shape[1]] = part

        def share(bit):
            on = (fine & bit > 0).reshape(rows, k, cols, k)
            return on.mean(axis=(1, 3)).ravel()

        n = rows * cols
        building = share(_BUILDING) + share(_ASSUMED) * assumed_coverage
        low, high = np.full(n, np.inf), np.full(n, -np.inf)
        u = self.underground
        row, col = np.divmod(u.cells, self.shape[1])
        row, col = (row - top) // k, (col - left) // k
        inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        index = (row * cols + col)[inside]
        np.minimum.at(low, index, u.low[:-1][inside])
        np.maximum.at(high, index, u.high[:-1][inside])
        return SiteSamples(
            water=share(_WATER) > 0.3, restricted=share(_RESTRICTED), bank=np.zeros(n),
            urban=share(_URBAN) > 0.5, road=share(_ROAD),
            building=np.repeat(np.minimum(building, 1.0)[:, None], len(OFFSETS), axis=1),
            existing_low=low, existing_high=high)

    def crossings(self, tm_coords) -> list[tuple[float, str]]:
        """도로/철도/소하천 횡단 [(측점, 단가 이름)]."""
        return crossing_points(shapely.LineString(tm_coords), self.layers)


def _sparse_builtup(layers) -> np.ndarray:
    """건물이 거의 입력되지 않은 시가지."""
    areas = layers[osm.BUILTUP].geometries
    buildings = layers[osm.BUILDING].geometries
    if not len(areas) or not len(buildings):
        return areas
    centers = shapely.STRtree(shapely.centroid(buildings))
    which, hits = centers.query(areas, predicate="contains")
    covered = np.bincount(which, weights=shapely.area(buildings)[hits], minlength=len(areas))
    return areas[covered < SPARSE_COVERAGE * shapely.area(areas)]
