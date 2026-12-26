# xref/srtm30.py
"""SRTM 1arc DEM 표고 조회."""
import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio

import settings

logger = logging.getLogger(__name__)

_TILE_NAME = re.compile(r"^n(\d{2})_e(\d{3})_1arc_v3.*\.tif$", re.IGNORECASE)


class DemCoverageError(ValueError):
    """요청 범위를 덮는 DEM 타일이 없음."""


@lru_cache(maxsize=8)
def _load_tile(path: Path):
    """타일을 한 번만 읽어 메모리에 보관. (표고 배열, 좌표→픽셀 변환) 반환."""
    with rasterio.open(path) as ds:
        band = ds.read(1).astype(np.float32)
        if ds.nodata is not None:
            band[band == ds.nodata] = np.nan
        return band, ~ds.transform


class SrtmDEM30:
    """
    폴더 안의 타일을 필요할 때만 읽는 DEM.

    인스턴스 하나를 모든 후보 평가에 재사용한다.
    """
    def __init__(self, dem_folder=None):
        self.dem_folder = Path(dem_folder) if dem_folder else settings.dem_dir()
        self._tiles: dict[tuple[int, int], Path] | None = None

    @property
    def tiles(self) -> dict[tuple[int, int], Path]:
        """(위도, 경도) 남서 모서리 → 타일 경로."""
        if self._tiles is None:
            tiles = {}
            if self.dem_folder.is_dir():
                for f in sorted(self.dem_folder.iterdir()):
                    m = _TILE_NAME.match(f.name)
                    if m:
                        tiles.setdefault((int(m[1]), int(m[2])), f)
            self._tiles = tiles
        return self._tiles

    def get_elevations(self, coords) -> list[float]:
        """
        [(경도, 위도), ...] 의 표고 리스트.

        타일이 없는 지점은 바다로 보고 0, 결측 픽셀은 앞뒤 지점으로 보간한다.
        어느 지점도 타일에 걸리지 않으면 DemCoverageError.
        """
        pts = np.asarray(coords, dtype=float).reshape(-1, 2)
        elevations = np.zeros(len(pts))
        keys = np.floor(pts[:, ::-1]).astype(int)   # (위도, 경도)

        covered = False
        for lat, lon in np.unique(keys, axis=0).tolist():
            path = self.tiles.get((lat, lon))
            if path is None:
                logger.debug("DEM 타일 없음: n%02d_e%03d (표고 0 처리)", lat, lon)
                continue
            covered = True
            band, inverse = _load_tile(path)
            mask = (keys[:, 0] == lat) & (keys[:, 1] == lon)
            lons, lats = pts[mask, 0], pts[mask, 1]
            cols = inverse.a * lons + inverse.b * lats + inverse.c
            rows = inverse.d * lons + inverse.e * lats + inverse.f
            rows = np.clip(np.floor(rows).astype(int), 0, band.shape[0] - 1)
            cols = np.clip(np.floor(cols).astype(int), 0, band.shape[1] - 1)
            elevations[mask] = band[rows, cols]

        if not covered:
            raise DemCoverageError(
                f"노선 범위에 맞는 DEM 타일을 찾을 수 없습니다 (폴더: {self.dem_folder})"
            )

        missing = np.isnan(elevations)
        if missing.all():
            raise DemCoverageError("노선 전체가 DEM 결측 구간입니다")
        if missing.any():
            idx = np.arange(len(elevations))
            elevations[missing] = np.interp(idx[missing], idx[~missing], elevations[~missing])
        return elevations.tolist()

    def get_elevation(self, lon: float, lat: float) -> float:
        """단일 지점 표고."""
        return self.get_elevations([(lon, lat)])[0]
