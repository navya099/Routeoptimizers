# core/evaluate.py
"""
총사업비 평가.

적합도 = 100 x 기준 사업비 / (총사업비 + 벌점).
기준은 시점과 종점(지정 정거장이 있으면 그곳을 거쳐)을 잇는 일반부 직선 토공 노선이라 세대가 바뀌어도 점수를 비교할 수 있다.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from core.overlap import find_overlaps
from core.route import Route
from core.standards import LEGAL_GRADE, MIXED_GRADE, Standard, load_standard
from core.stops import Stop, access_time_price, excess_depth, kind_heights, place_stops, structure_cost
from core.waypoints import PASS_TOLERANCE
from core.sections import (
    BRIDGE, EARTH, TUNNEL,
    is_box, river_excess, runs, section_costs, section_shortfalls, shortfall_prices,
)

HARD_PENALTY = -1e6
TIGHT_PLATFORM, LONG_GRADE = "급곡선 승강장", "긴 급기울기"
WRONG_KIND = "지정 형식 불일치"
TOO_DEEP = "깊은 정거장"
SPIRAL_OVERLAP = "종곡선·완화곡선 겹침"
LONG_SPAN, STEEP_SPAN = 10000.0, 6000.0


@dataclass(frozen=True)
class Evaluation:
    fitness: float
    cost: float | None = None                                 # 총사업비 (백만원)
    breakdown: dict[str, float] = field(default_factory=dict)  # 항목별 사업비
    violations: dict[str, float] = field(default_factory=dict)  # 조건 위반 연장 (m)
    constraints_ok: bool = True
    stops: tuple[Stop, ...] = ()
    access_time: float = 0.0        # 이용객이 승강장을 오르내리는 시간의 가치 (백만원). 총사업비 밖


@dataclass(frozen=True)
class Violation:
    """조건을 어긴 한 구간."""
    kind: str
    start: float    # 측점 (m)
    end: float
    detail: str     # 부족한 정도


def find_violations(route: Route, stops, costs) -> list[Violation]:
    """조건 위반의 위치와 정도. 측점 순."""
    s, sta = route.sections, route.stations
    shortfalls = section_shortfalls(s, costs)
    gap = np.abs(s.existing_gap())
    out = []
    for kind, amount in shortfalls.items():
        for on, i, j in runs(amount > 0):
            if not on:
                continue
            if kind == "하천 여유고 부족":
                detail = f"최대 {amount[i:j].max():.1f} m 부족"
            elif kind == "기존 지하시설 저촉":
                detail = f"추정 높이차 {gap[i:j].min():.1f} m (기준 {costs.underground.clearance:.0f} m)"
            else:
                detail = "지상 통과"
            out.append(Violation(kind, sta[i], sta[j], detail))
    for i, j, excess in river_excess(s.site.water & (s.kind == BRIDGE), s.length, s.site, costs):
        if excess > 0:
            out.append(Violation("하천 종단 통과", sta[i], sta[j], f"한도 {excess:.0f} m 초과"))
    half, limit = costs.station.platform_length / 2, costs.station.max_grade
    for stop in stops:
        if stop.excess_grade > 0:
            out.append(Violation(
                "정거장 급기울기", stop.station - half, stop.station + half,
                f"{stop.name} {(limit + stop.excess_grade) * 1000:.1f}‰ (한도 {limit * 1000:.0f}‰)"))
        if excess_depth(stop.height, costs.station) > 0:
            out.append(Violation(
                TOO_DEEP, stop.station - half, stop.station + half,
                f"{stop.name} 깊이 {-stop.height:.0f} m (한도 {costs.station.max_depth:.0f} m)"))
        if stop.radius < costs.station.min_curve_radius:
            out.append(Violation(
                TIGHT_PLATFORM, stop.station - half, stop.station + half,
                f"{stop.name} R {stop.radius:.0f} m (기준 {costs.station.min_curve_radius:.0f} m)"))
        if stop.mismatch > 0:
            low, high = kind_heights(stop.wanted, costs.station)
            need = f"{low:.0f} m 이상" if math.isinf(high) else (
                f"{high:.0f} m 이하" if math.isinf(low) else f"{low:.0f}~{high:.0f} m")
            out.append(Violation(
                WRONG_KIND, stop.station - half, stop.station + half,
                f"{stop.name} {stop.wanted} 지정, 계획고-지반고 {stop.height:.1f} m ({need} 필요)"))
    if not route.standard.slab:
        out += [Violation(SPIRAL_OVERLAP, o.start, o.end, f"변화점 {o.station:,.0f} m, {o.length:.0f} m 겹침")
                for o in find_overlaps(route.vertical_curves, route.curves)]
    if route.standard.passenger_only:
        out += [Violation(LONG_GRADE, a, b, detail)
                for a, b, _, detail in long_grades(sta, route.design_elevs)]
    return sorted(out, key=lambda v: v.start)


def long_grades(stations, design) -> list[tuple[float, float, float, str]]:
    """
    여객전용선의 긴 급기울기 (건설기준 규정 제10조 1항 단서).

    연속 10km 의 평균기울기가 25 permil 을 넘거나, 35 permil 구간이 연속 6km 를 넘는 곳.
    Returns:
        [(시작 측점, 끝 측점, 한도를 넘는 고저차 m, 설명)]
    """
    s, z = np.asarray(stations, float), np.asarray(design, float)
    out = []
    begin = s[s <= s[-1] - LONG_SPAN]
    if len(begin):
        climb = np.abs(np.interp(begin + LONG_SPAN, s, z) - np.interp(begin, s, z))
        over = climb - LONG_SPAN * MIXED_GRADE
        for on, i, j in runs(over > 1e-6):
            if on:
                out.append((float(begin[i]), float(begin[j - 1] + LONG_SPAN), float(over[i:j].max()),
                            f"10 km 평균 {climb[i:j].max() / LONG_SPAN * 1000:.1f}‰ (한도 25‰)"))
    slope = np.diff(z) / np.diff(s)
    for sign in (1, -1):
        for on, i, j in runs(sign * slope >= LEGAL_GRADE - 5e-4):
            length = s[j] - s[i]
            if on and length > STEEP_SPAN:
                out.append((float(s[i]), float(s[j]), float((length - STEEP_SPAN) * LEGAL_GRADE),
                            f"35‰ 구간 {length / 1000:.1f} km (한도 6 km)"))
    return out


def track_per_km(costs) -> float:
    return sum(vars(costs.track).values())


class Evaluator:
    def __init__(self, standard: Standard | None = None, costs=None):
        self.standard = standard or load_standard()
        self.costs = costs or self.standard.costs

    def evaluate(self, route: Route | None) -> Evaluation:
        """route 가 None 이면 곡선을 배치할 수 없는 후보."""
        if route is None or self._violates_limits(route):
            return Evaluation(HARD_PENALTY, constraints_ok=False)

        stops = place_stops(route.stations, route.sections, self.costs, route.curves,
                            route.via_stations)
        breakdown = self.breakdown(route, stops)
        cost = sum(breakdown.values())
        penalty, violations = self._violations(route, stops)
        access = float(sum(access_time_price(stop.height, self.costs.station) for stop in stops))
        fitness = 100.0 * self._baseline(route) / (cost + penalty + access)
        return Evaluation(float(fitness), float(cost), breakdown, violations, stops=tuple(stops),
                          access_time=access)

    def _violates_limits(self, route: Route) -> bool:
        # 곡선이 없는 직선 노선은 위반이 아니다
        if any(self.standard.is_slow(c.radius) and not self._slow_allowed(route, c)
               for c in route.curves):
            return True
        limits = self.standard.grade_limits([s for s, _ in route.pvis], route.curves)
        return any(abs(g) > limit + 1e-6 for (_, g), limit in zip(route.grades, limits))

    def _slow_allowed(self, route: Route, curve) -> bool:
        """급곡선이 정거장에 서는 열차가 충분히 느린 거리 안에 있는가."""
        start, end = curve.bc_sta - curve.spiral, curve.ec_sta + curve.spiral
        away = min(max(end - s, s - start) for s in (0.0, *route.via_stations, route.alignment.length))
        return (curve.radius >= self.standard.station_radius - 1e-6
                and away <= self.standard.slow_reach(curve.radius) + PASS_TOLERANCE)

    def _baseline(self, route: Route) -> float:
        km = route.direct_distance / 1000
        station = self.costs.station
        return (km * (self.costs.per_km.earthwork[0] + track_per_km(self.costs))
                + float(structure_cost(5.0, False, False, False, station)) * station.count
                + 2 * station.terminal_building)

    def breakdown(self, route: Route, stops) -> dict[str, float]:
        """항목별 사업비 (백만원)."""
        c, s = self.costs, route.sections
        parts = {k: float(v.sum()) for k, v in section_costs(s, c).items()}
        natm = (s.kind == TUNNEL) & ~is_box(s.height, c)
        shafts = sum(
            s.length[i:j].sum() // c.tunnel.ventilation_spacing for on, i, j in runs(natm) if on)
        return {
            "토공": parts["토공"],
            "교량": parts["교량"],
            "터널": parts["터널"] + float(shafts * c.tunnel.ventilation),
            "궤도/시스템": route.alignment.length * track_per_km(c) / 1000,
            "정거장": float(sum(stop.cost for stop in stops)),
            "건물보상": parts["건물보상"] + sum(stop.compensation for stop in stops),
            "입체교차": float(sum(
                getattr(c.crossing, cls) for sta, cls in route.crossings
                if route.section_kind_at(sta) == EARTH)),
            "도로이설": parts["도로이설"],
        }

    def _violations(self, route: Route, stops) -> tuple[float, dict[str, float]]:
        c, s = self.costs, route.sections
        shortfalls = section_shortfalls(s, c)
        prices = shortfall_prices(c)
        along = sum(excess for *_, excess in river_excess(
            s.site.water & (s.kind == BRIDGE), s.length, s.site, c))
        steep = sum(stop.excess_grade for stop in stops)
        tight = sum(stop.radius < c.station.min_curve_radius for stop in stops)
        wrong = [stop.mismatch for stop in stops if stop.mismatch > 0]
        deep = [d for d in (float(excess_depth(stop.height, c.station)) for stop in stops) if d > 0]
        overlap = sum(o.length for o in find_overlaps(route.vertical_curves, route.curves))
        climbs = (long_grades(route.stations, route.design_elevs)
                  if self.standard.passenger_only else [])

        penalty = (sum((v * s.length).sum() * prices[k] for k, v in shortfalls.items())
                   + along * c.constraint.along_river_penalty
                   + steep * 1000 * c.station.grade_penalty
                   + sum(deep) * c.station.depth_penalty
                   + tight * c.station.curve_penalty
                   + sum(1 + m / 10 for m in wrong) * c.station.kind_penalty
                   + sum(over for *_, over, _ in climbs) * c.constraint.long_grade_penalty
                   + overlap * self.standard.spiral_overlap_price(c))
        violations = {k: float(s.length[v > 0].sum()) for k, v in shortfalls.items()}
        restricted = "보호구역/범위 밖 지상 통과"
        violations[restricted] = float((shortfalls[restricted] * s.length).sum())
        violations["하천 종단 통과"] = float(along)
        violations["정거장 급기울기"] = float(
            sum(stop.excess_grade > 0 for stop in stops) * c.station.platform_length)
        violations[TOO_DEEP] = float(len(deep) * c.station.platform_length)
        violations[TIGHT_PLATFORM] = float(tight * c.station.platform_length)
        violations[WRONG_KIND] = float(len(wrong) * c.station.platform_length)
        violations[SPIRAL_OVERLAP] = 0.0 if self.standard.slab else float(overlap)
        violations[LONG_GRADE] = float(sum(b - a for a, b, *_ in climbs))
        return float(penalty), {k: v for k, v in violations.items() if v > 0}
