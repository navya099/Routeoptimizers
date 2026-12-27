# out/out_ga.py
"""
GA 최종 후보를 웹/엑셀/지도용 dict 로 변환.

반환 dict 는 json 직렬화 가능한 원시 타입만 포함한다.
"""
from core.route import Route
from core.stops import Stop
from ga.candidate import Candidate

EARTHWORK = "토공"


def _summarize_structures(route: Route) -> list[dict]:
    """측점별 구조물 요약."""
    out = []
    for sta in route.stations:
        s = route.alignment.structure_at(sta)
        out.append({
            "station": float(sta),
            "type": s.structure_type.value if s else EARTHWORK,
            "name": s.name if s else None,
            "length": float(s.length) if s else 0.0,
        })
    return out


def feasible_top(population: list[Candidate], top_n: int) -> list[Candidate]:
    """곡선을 배치하지 못한 후보를 뺀 상위 top_n 개."""
    return [c for c in population if c.route is not None][:top_n]


def format_top10(population: list[Candidate], top_n: int) -> list[dict]:
    """상위 top_n 개 후보를 변환."""
    return [_format(i, c) for i, c in enumerate(feasible_top(population, top_n))]


def _format_stop(route: Route, stop: Stop) -> dict:
    lon, lat = route.wgs_at(stop.station)
    return {"name": stop.name, "station": stop.station, "kind": stop.kind,
            "height": stop.height, "cost": round(stop.cost, 1), "lat": lat, "lon": lon}


def _format(index: int, cand: Candidate) -> dict:
    route, evaluation = cand.route, cand.evaluation
    alignment = route.alignment
    slopes = [grade for _, grade in route.grades]
    radii = route.radii
    return {
        "ID": index,
        "노선연장": float(alignment.length),
        "공사비": None if evaluation.cost is None else round(float(evaluation.cost), 1),
        "교량갯수": alignment.bridge_count,
        "터널갯수": alignment.tunnel_count,
        "곡선갯수": len(radii),
        "기울기갯수": len(slopes),
        "최급기울기": float(max(slopes, key=abs)) * 1000.0,
        "최소곡선반경": float(min(radii)) if radii else None,
        "fitness": float(evaluation.fitness),
        "사업비내역": {k: round(v, 1) for k, v in evaluation.breakdown.items()},
        "정거장목록": [_format_stop(route, stop) for stop in evaluation.stops],
        "조건위반": {k: round(v, 1) for k, v in evaluation.violations.items()},   # 연장 (m)
        "coords": [[float(lat), float(lon)] for lon, lat in route.wgs_coords],
        "fls": [[float(s), float(e)] for s, e in route.pvis],
        "grounds": [[float(s), float(e)] for s, e in zip(route.stations, route.ground_elevs)],
        "station_list": [float(s) for s in route.stations],
        "collections": _summarize_structures(route),
        "gis": None,   # OSM 분석 결과 (gis.crossings.RouteGis.to_dict)
    }
