# tests/test_srtm30.py
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from xref.srtm30 import DemCoverageError, SrtmDEM30

N = 101          # 1도 타일을 0.01도 간격으로 축소
NODATA = -32767


def _write_tile(folder, lat, lon, band):
    res = 1 / (N - 1)
    # SRTM 과 같이 픽셀 중심이 정수 도에 오도록 반 픽셀 확장
    transform = from_origin(lon - res / 2, lat + 1 + res / 2, res, res)
    with rasterio.open(
        folder / f"n{lat:02d}_e{lon:03d}_1arc_v3.tif", "w", driver="GTiff",
        height=N, width=N, count=1, dtype="int16", crs="EPSG:4326",
        transform=transform, nodata=NODATA,
    ) as ds:
        ds.write(band.astype("int16"), 1)


def test_reads_pixels_across_tiles(tmp_path):
    rows, cols = np.mgrid[0:N, 0:N]
    _write_tile(tmp_path, 37, 126, rows * 100 + cols)
    _write_tile(tmp_path, 37, 127, np.full((N, N), 7))
    dem = SrtmDEM30(tmp_path)
    # 위도 37.80 → 위에서 20번째 행, 경도 126.30 → 30번째 열
    assert dem.get_elevations([(126.30, 37.80), (127.5, 37.5)]) == [2030.0, 7.0]
    assert dem.get_elevation(126.30, 37.80) == 2030.0


def test_nodata_is_interpolated(tmp_path):
    band = np.full((N, N), 10)
    band[:, 50] = NODATA
    band[:, 51:] = 30
    _write_tile(tmp_path, 37, 126, band)
    got = SrtmDEM30(tmp_path).get_elevations([(126.4, 37.5), (126.5, 37.5), (126.6, 37.5)])
    assert got == [10.0, 20.0, 30.0]


def test_missing_tile_is_sea_level_but_no_coverage_raises(tmp_path):
    _write_tile(tmp_path, 37, 126, np.full((N, N), 10))
    dem = SrtmDEM30(tmp_path)
    assert dem.get_elevations([(126.5, 37.5), (125.5, 37.5)]) == [10.0, 0.0]
    with pytest.raises(DemCoverageError):
        dem.get_elevations([(125.5, 37.5)])


def test_missing_folder_raises(tmp_path):
    with pytest.raises(DemCoverageError):
        SrtmDEM30(tmp_path / "none").get_elevations([(126.5, 37.5)])
