# settings.py
"""외부 경로 설정. 환경변수로 덮어쓸 수 있다 (README 참고)."""
import os
import tempfile
from pathlib import Path


def _path(env: str, windows_default: str, fallback_name: str) -> Path:
    value = os.environ.get(env)
    if value:
        return Path(value)
    if os.name == "nt":
        return Path(windows_default)
    # Windows 드라이브 경로가 의미 없는 OS 에서는 임시 폴더 사용
    return Path(tempfile.gettempdir()) / "routeoptimizer" / fallback_name


def dem_dir() -> Path:
    """SRTM 1arc 타일(n37_e126_1arc_v3.tif) 폴더."""
    return _path("ROUTEOPT_DEM_DIR", r"D:\도면\DEM\stm30m", "dem")


def osm_pbf() -> Path | None:
    """OSM pbf 파일. 지정하지 않으면 현장 조건 없이 지형만으로 평가한다."""
    value = os.environ.get("ROUTEOPT_OSM_PBF")
    return Path(value) if value else None


def costs_file() -> Path:
    """사업비 단가표."""
    value = os.environ.get("ROUTEOPT_COSTS")
    return Path(value) if value else Path(__file__).parent / "costs.toml"


def standards_file() -> Path:
    """노선 등급별 선형 기준."""
    value = os.environ.get("ROUTEOPT_STANDARDS")
    return Path(value) if value else Path(__file__).parent / "standards.toml"


def bve_info_dir() -> Path:
    """curve_info.txt 등 중간 INFO 파일 출력 폴더."""
    return _path("ROUTEOPT_BVE_INFO_DIR", "C:/Temp", "bve_info")


def bve_route_dir() -> Path:
    """BVE 루트 구문 파일 출력 폴더."""
    return _path("ROUTEOPT_BVE_ROUTE_DIR", "D:/BVE/루트/Railway/Route/연습용루트", "bve_route")
