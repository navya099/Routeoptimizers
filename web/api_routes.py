# web/api_routes.py
"""GA 계산 API. 순수 compute 만 호출 (부수효과 없음)."""
import logging
import math

from flask import Blueprint, jsonify, request

from local.localentry import compute
from core.standards import DEFAULT_CLASS, OptionError, class_names, load_standard
from gis.osm import OsmUnavailableError
from out.comparison_report import render_comparison_report
from xref.srtm30 import DemCoverageError

logger = logging.getLogger(__name__)
api = Blueprint("api", __name__)

# 자원 보호 상한
MAX_CANDIDATES = 200
MAX_GENERATIONS = 500
MAX_CHAIN = 100
MAX_VIAS = 20
MIN_CANDIDATES = 3
MIN_GENERATIONS = 1


def _error(msg: str, status: int = 400, code: str = "bad_request"):
    return jsonify(error=code, message=msg), status


def _parse_coord(value) -> tuple[float, float]:
    """[위도, 경도] → 실수 튜플. 잘못된 값이면 ValueError."""
    if not (isinstance(value, (list, tuple)) and len(value) == 2):
        raise ValueError("must be [lat, lon]")
    try:
        lat, lon = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        raise ValueError("must contain numbers") from None
    # NaN/inf 도 이 비교에서 걸러진다
    if not (math.fabs(lat) <= 90 and math.fabs(lon) <= 180):
        raise ValueError("is out of range")
    return lat, lon


@api.route("/classes")
def classes_route():
    """선택할 수 있는 노선 등급."""
    standards = [load_standard(name) for name in class_names()]
    return jsonify(default=DEFAULT_CLASS, classes=[
        {"name": s.name, "speed": s.speed, "min_radius": s.min_radius,
         "max_grade": s.max_grade * 1000, "station_count": s.costs.station.count,
         "platform_length": s.costs.station.platform_length} for s in standards])


def _parse_option(data, name: str, kind) -> float | None:
    """선택 입력. 비었으면 None(등급 기본값), 숫자가 아니면 ValueError."""
    value = data.get(name)
    if value is None or value == "":
        return None
    try:
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or kind(number) != number:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a number") from None
    return kind(number)


@api.route("/compute", methods=["POST"])
def compute_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _error("JSON body required")

    start = data.get("start")
    end = data.get("end")
    if start is None or end is None:
        return _error("'start' and 'end' are required")

    try:
        name = "start"
        start = _parse_coord(start)
        name = "end"
        end = _parse_coord(end)
    except ValueError as e:
        return _error(f"'{name}' {e}")
    if start == end:
        return _error("'start' and 'end' must differ")

    vias = data.get("vias") or []
    if not isinstance(vias, list) or len(vias) > MAX_VIAS:
        return _error(f"'vias' must be a list of up to {MAX_VIAS} [lat, lon]")
    try:
        vias = [_parse_coord(v) for v in vias]
    except ValueError as e:
        return _error(f"each of 'vias' {e}")

    line_class = data.get("line_class", DEFAULT_CLASS)
    if line_class not in class_names():
        return _error(f"'line_class' must be one of {', '.join(class_names())}")

    try:
        options = {
            "line_class": line_class,
            "vias": vias,
            "station_count": _parse_option(data, "station_count", int),
            "platform_length": _parse_option(data, "platform_length", float),
            "max_grade": _parse_option(data, "max_grade", float),
        }
    except ValueError as e:
        return _error(str(e))

    # 파라미터 (기본값 + 상한 클램프)
    try:
        n_candidates = int(data.get("n_candidates", 40))
        n_generations = int(data.get("n_generations", 30))
        top_n = int(data.get("top_n", 10))
        chain = int(data.get("chain", 25))
    except (TypeError, ValueError, OverflowError):
        return _error("numeric parameters required")

    n_candidates = max(MIN_CANDIDATES, min(n_candidates, MAX_CANDIDATES))
    n_generations = max(MIN_GENERATIONS, min(n_generations, MAX_GENERATIONS))
    chain = max(1, min(chain, MAX_CHAIN))
    top_n = max(1, min(top_n, n_candidates))

    logger.info(
        "compute %s start=%s end=%s n_candidates=%d n_generations=%d chain=%d",
        options, start, end, n_candidates, n_generations, chain,
    )

    try:
        result = compute(
            start=start, end=end,
            n_candidates=n_candidates,
            n_generations=n_generations,
            top_n=top_n,
            chain=chain,
            **options,
        )
    except OptionError as e:
        return _error(str(e), code="bad_option")
    except DemCoverageError:
        logger.exception("DEM 없음")   # 폴더 경로는 응답에 노출하지 않음
        return _error("노선 범위의 DEM 데이터가 없습니다", 422, "dem_unavailable")
    except OsmUnavailableError:
        logger.exception("OSM 없음")
        return _error("OSM pbf 파일을 읽을 수 없습니다", 422, "osm_unavailable")
    except Exception:
        logger.exception("compute 실패")
        return jsonify(error="internal_error"), 500

    report = render_comparison_report(result.top, start, end, vias) if result.top else None
    return jsonify(result=result.top, report=report)
