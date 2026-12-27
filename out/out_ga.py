# out/out_ga.py
"""
GA 최종 후보를 웹/엑셀/지도용 dict 로 변환.

반환 dict 는 json 직렬화 가능한 원시 타입만 포함한다.
"""
import math

from core.evaluate import Violation, find_violations
from core.overlap import find_overlaps
from core.route import Route
from core.sections import BRIDGE, EARTH, TUNNEL
from core.stops import Stop
from ga.candidate import Candidate

EARTHWORK = "토공"
COMPLIANT, NEEDS_WORK = "조건 충족", "협의·보완 필요"
FOLLOW_UP = {      # 위반 종류 → 다음 단계에서 할 일
    "기존 지하시설 저촉": "시설 관리기관 협의, 실측 심도 확인 후 종단 조정",
    "하천 여유고 부족": "계획홍수위 확인, 하천관리청 협의 후 종단 조정",
    "하천 종단 통과": "하천관리청 협의 또는 횡단 위치 조정",
    "정거장 급기울기": "정거장 위치 또는 종단 조정",
    "깊은 정거장": "정거장 위치 또는 종단 조정, 피난·환기 계획 검토",
    "급곡선 승강장": "정거장 위치 또는 평면선형 조정",
    "지정 형식 불일치": "정거장 형식이나 위치 변경, 이웃 정거장과의 고저차 확인",
    "종곡선·완화곡선 겹침": "기울기 변화점 이동 또는 완화곡선 조정 (건설기준 규정 제11조 5항)",
    "긴 급기울기": "종단 완화 또는 열차 성능 검토 (건설기준 규정 제10조)",
    "밀집 시가지 지상 통과": "지하화 또는 시가지 우회 검토, 지자체와 주민 협의",
    "보호구역/범위 밖 지상 통과": "보호구역 관할기관 협의 또는 우회",
}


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
    return [_format(i, c) for i, c in enumerate(feasible_top(population, top_n), start=1)]


def _format_stop(route: Route, stop: Stop) -> dict:
    lon, lat = route.wgs_at(stop.station)
    return {"name": stop.name, "station": stop.station, "kind": stop.kind, "fixed": stop.fixed,
            "wanted": stop.wanted,
            "radius": None if math.isinf(stop.radius) else float(stop.radius),   # 승강장이 걸친 곡선
            "height": stop.height, "cost": round(stop.cost, 1), "lat": lat, "lon": lon}


def _format_violation(route: Route, v: Violation) -> dict:
    lon, lat = route.wgs_at((v.start + v.end) / 2)
    return {"kind": v.kind, "start": float(v.start), "end": float(v.end),
            "length": float(v.end - v.start), "detail": v.detail,
            "follow_up": FOLLOW_UP[v.kind], "lat": lat, "lon": lon}


def _format(index: int, cand: Candidate) -> dict:
    route, evaluation = cand.route, cand.evaluation
    alignment = route.alignment
    slopes = [grade for _, grade in route.grades]
    radii = route.radii
    overlaps = {o.station: round(o.length, 1)
                for o in find_overlaps(route.vertical_curves, route.curves)}
    violations = find_violations(route, evaluation.stops, route.standard.costs)
    lengths = {k: float(route.sections.length[route.sections.kind == k].sum())
               for k in (EARTH, BRIDGE, TUNNEL)}
    return {
        "ID": index,      # 대안 번호. 1 부터
        "등급": {"이름": route.standard.name, "설계속도": route.standard.speed,
                 "최소곡선반경": route.standard.min_radius,
                 "역앞뒤곡선반경": route.standard.station_radius,
                 "최급기울기": route.standard.max_grade * 1000,
                 "최소종곡선반경": route.standard.vertical_radius,
                 "정거장수": route.standard.costs.station.count,
                 "지정정거장수": len(route.vias),
                 "콘크리트도상": route.standard.slab,
                 "여객전용": route.standard.passenger_only,
                 "승강장길이": route.standard.costs.station.platform_length},
        "판정": NEEDS_WORK if evaluation.violations else COMPLIANT,
        "노선연장": float(alignment.length),
        "공사비": None if evaluation.cost is None else round(float(evaluation.cost), 1),
        "토공연장": lengths[EARTH],
        "교량연장": lengths[BRIDGE],
        "터널연장": lengths[TUNNEL],
        "교량갯수": alignment.bridge_count,
        "터널갯수": alignment.tunnel_count,
        "곡선갯수": len(radii),
        "기울기갯수": len(slopes),
        "최급기울기": float(max(slopes, key=abs)) * 1000.0,
        "최소곡선반경": float(min(radii)) if radii else None,
        "평면곡선": [{"start": c.bc_sta - c.spiral, "end": c.ec_sta + c.spiral,
                  "direction": "좌" if c.signed_radius < 0 else "우", "radius": c.radius,
                  "spiral": c.spiral, "cant": c.cant,
                  "speed": math.floor(route.standard.speed_at(c.radius) / 5 + 1e-9) * 5,
                  "deficiency": round(route.standard.deficiency(c.radius), 1)}
                 for c in route.curves],
        "완화곡선겹침수": len(overlaps),
        "종곡선": [{"station": v.station, "elevation": v.elevation,
                "grade_in": v.grade_in * 1000, "grade_out": v.grade_out * 1000,
                "length": v.length, "radius": v.radius,
                "spiral_overlap": overlaps.get(v.station, 0.0)} for v in route.vertical_curves],
        "fitness": float(evaluation.fitness),
        "이용객이동시간": round(evaluation.access_time, 1),     # 백만원. 공사비에 들어 있지 않다
        "사업비내역": {k: round(v, 1) for k, v in evaluation.breakdown.items()},
        "정거장목록": [_format_stop(route, stop) for stop in evaluation.stops],
        "조건위반": {k: round(v, 1) for k, v in evaluation.violations.items()},   # 연장 (m)
        "위반구간": [_format_violation(route, v) for v in violations],
        "coords": [[float(lat), float(lon)] for lon, lat in route.wgs_coords],
        "fls": [[float(s), float(e)] for s, e in zip(route.stations, route.design_elevs)],   # 종곡선 반영
        "grounds": [[float(s), float(e)] for s, e in zip(route.stations, route.ground_elevs)],
        "station_list": [float(s) for s in route.stations],
        "collections": _summarize_structures(route),
        "gis": None,   # OSM 분석 결과 (gis.crossings.RouteGis.to_dict)
    }
