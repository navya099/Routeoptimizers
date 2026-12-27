# local/localentry.py
"""
로컬 파이프라인.

- compute: 순수 계산 (웹/로컬 공유)
- run_main_process: 로컬 전용 (계산 + 파일 출력 + BVE)

웹(api_routes) 은 compute 만 사용 → 부수효과 없음.
"""
import logging
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import settings
from core.bve.bve_process import BVEProcess
from core.corridor import study_area
from core.run import run_process, straight_legs
from core.sensitivity import analyze
from core.standards import load_standard
from ga.candidate import Candidate
from gis.crossings import analyze_route
from gis.osm import OsmUnavailableError
from gis.site import SiteMap
from gis.station_check import check_stations
from out.excel_report import export_excel_report
from out.comparison_report import export_comparison_report
from out.out_ga import feasible_top, format_top10
from visual.visualgraphic import visualize_routes_with_button
from xref.srtm30 import SrtmDEM30
from xref.utils.coordinate_utils import convert_coordinates

logger = logging.getLogger(__name__)


@dataclass
class ProcessResult:
    """GA 결과 컨테이너."""
    top: list[dict]
    raw: list[Candidate]
    sites: list[dict] = field(default_factory=list)    # 정거장 부지 점검 (gis.station_check)
    sensitivity: dict | None = None                    # 단가 민감도 (core.sensitivity)


# ------------------------------------------------------------------
# 순수 계산 (웹/로컬 공유)
# ------------------------------------------------------------------
def compute(start, end, n_candidates, n_generations, top_n, chain,
            line_class: str | None = None,
            station_count: int | None = None, platform_length: float | None = None,
            max_grade: float | None = None, vias=(), station_kinds=None) -> ProcessResult:
    """
    현장 지도 준비 + GA 실행 + 결과 포맷팅. 결과 파일은 만들지 않는다.

    Args:
        line_class: 노선 등급 (standards.toml). 모든 대안이 이 등급의 기준을 따른다
        station_count: 시종점을 포함한 정거장 수
        platform_length: 승강장 길이 (m)
        max_grade: 최급기울기 (‰)
        vias: 지정 정거장의 (위도, 경도). 모든 대안이 이 순서대로 지난다
        station_kinds: 시점, 지정 정거장, 종점의 형식 (지상/고가/지하). None 인 곳은 자동
    Raises:
        core.standards.OptionError: 설계 조건이 잘못되었을 때
    """
    standard = _standard(start, end, line_class, station_count, platform_length, max_grade, vias,
                         station_kinds)
    site = load_site(start, end, vias)
    results = run_process(start, end, n_candidates, n_generations, chain, site, standard, vias)
    top = format_top10(results, top_n)
    if site is not None:
        for entry, cand in zip(top, feasible_top(results, top_n), strict=True):
            entry["gis"] = analyze_route(cand.route, site.layers).to_dict()
    # 옮길 자리는 탐색 전 점검(check_sites)에서 보여 준다
    sites = [] if site is None else [c.to_dict() for c in check_stations(
        start, vias, end, site, SrtmDEM30(), standard.costs, suggest=False)]
    return ProcessResult(top=top, raw=results, sites=sites,
                         sensitivity=analyze(feasible_top(results, top_n), site))


def check_sites(start, end, line_class: str | None = None, station_count: int | None = None,
                platform_length: float | None = None, max_grade: float | None = None,
                vias=(), station_kinds=None) -> list[dict]:
    """
    탐색 전에 시점, 지정 정거장, 종점의 부지를 점검한다. 인자는 compute 와 같다.

    Raises:
        core.standards.OptionError: 설계 조건이 잘못되었을 때
        gis.osm.OsmUnavailableError: OSM 자료가 없을 때
    """
    standard = _standard(start, end, line_class, station_count, platform_length, max_grade, vias,
                         station_kinds)
    site = load_site(start, end, vias)
    if site is None:
        raise OsmUnavailableError("ROUTEOPT_OSM_PBF 를 지정해야 부지를 점검할 수 있습니다")
    return [c.to_dict() for c in check_stations(start, vias, end, site, SrtmDEM30(), standard.costs)]


def _standard(start, end, line_class, station_count, platform_length, max_grade, vias, kinds):
    """설계 조건을 반영한 등급 기준. max_grade 는 ‰."""
    if vias and station_count is None:
        station_count = len(vias) + 2
    return load_standard(
        line_class, station_count, platform_length,
        None if max_grade is None else max_grade / 1000, kinds).for_distance(
            *straight_legs(start, *vias, end))


def load_site(start, end, vias=()) -> SiteMap | None:
    """OSM 현장 지도. pbf 를 지정하지 않았으면 None."""
    pbf = settings.osm_pbf()
    if pbf is None:
        logger.warning("ROUTEOPT_OSM_PBF 미지정: 하천, 도로, 건물을 고려하지 않습니다")
        return None
    if not pbf.is_file():
        raise OsmUnavailableError(f"OSM pbf 파일이 없습니다: {pbf}")
    points = convert_coordinates([(p[1], p[0]) for p in (start, *vias, end)], 4326, 5186)
    return _site_within(pbf, pbf.stat().st_mtime_ns, study_area(*points),
                        settings.dem_dir(), settings.costs_file())


@lru_cache(maxsize=1)
def _site_within(pbf, _modified, bounds, dem_dir, _costs_file) -> SiteMap:
    """만드는 데 오래 걸리므로, 부지 점검에 쓴 지도를 같은 범위의 탐색에서 다시 쓴다."""
    return SiteMap.within(pbf, bounds, SrtmDEM30(dem_dir))


# ------------------------------------------------------------------
# 로컬 전용 부수효과
# ------------------------------------------------------------------
def export_excel(top: list[dict], path: Path, sites=(), sensitivity=None) -> None:
    """엑셀 리포트 출력."""
    path.parent.mkdir(parents=True, exist_ok=True)
    export_excel_report(top, str(path), sites, sensitivity)
    logger.info("엑셀 리포트: %s", path)


def export_visualization(top: list[dict], start, end, top_n: int, path: Path) -> None:
    """folium HTML 시각화."""
    path.parent.mkdir(parents=True, exist_ok=True)
    visualize_routes_with_button(
        top, start=start, end=end, top_n=top_n, map_file=str(path)
    )
    logger.info("시각화 HTML: %s", path)


def run_bve(raw_results: list[Candidate]) -> None:
    """최상위 노선을 BVE 로 변환 (노선이 없으면 생략)."""
    route = next((c.route for c in raw_results if c.route is not None), None)
    if route is None:
        logger.warning("BVE 생략: 결과 없음")
        return
    BVEProcess(route).run()


# ------------------------------------------------------------------
# 로컬 파이프라인 (기존 run_main_process 대체)
# ------------------------------------------------------------------
def run_main_process(start, end, n_candidates, n_generations, top_n, chain,
                     output_dir: Path | None = None, **options) -> list[dict]:
    """
    로컬 파이프라인: 계산 → 엑셀 → 시각화 → BVE.

    Args:
        options: 노선 등급, 설계 조건, 지정 정거장 (compute 참고)
        output_dir: 출력 디렉토리 (기본: OS 임시 디렉토리/mapviz)
    """
    result = compute(start, end, n_candidates, n_generations, top_n, chain, **options)

    if output_dir is None:
        output_dir = Path(tempfile.gettempdir()) / "mapviz"

    export_excel(result.top, output_dir / "top10_report.xlsx", result.sites,
                 result.sensitivity)
    export_visualization(
        result.top, start, end, top_n, output_dir / "candidate_routes.html"
    )
    if result.top:
        export_comparison_report(result.top, start, end, output_dir / "comparison_report.html",
                                 options.get("vias", ()), result.sites, result.sensitivity)
    run_bve(result.raw)

    return result.top
