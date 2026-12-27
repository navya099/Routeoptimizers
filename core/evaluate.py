# core/evaluate.py
"""
총사업비 평가.

적합도 = 100 x 기준 사업비 / (총사업비 + 벌점).
기준은 시점과 종점을 잇는 일반부 직선 토공 노선이라 세대가 바뀌어도 점수를 비교할 수 있다.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from core.route import Route
from core.standards import Standard, load_standard
from core.stops import Stop, place_stops, structure_cost
from core.sections import (
    BRIDGE, EARTH, TUNNEL,
    is_box, river_excess, runs, section_costs, section_shortfalls, shortfall_prices,
)

HARD_PENALTY = -1e6


@dataclass(frozen=True)
class Evaluation:
    fitness: float
    cost: float | None = None                                 # 총사업비 (백만원)
    breakdown: dict[str, float] = field(default_factory=dict)  # 항목별 사업비
    violations: dict[str, float] = field(default_factory=dict)  # 조건 위반 연장 (m)
    constraints_ok: bool = True
    stops: tuple[Stop, ...] = ()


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
    return sorted(out, key=lambda v: v.start)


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

        stops = place_stops(route.stations, route.sections, self.costs)
        breakdown = self._breakdown(route, stops)
        cost = sum(breakdown.values())
        penalty, violations = self._violations(route, stops)
        fitness = 100.0 * self._baseline(route) / (cost + penalty)
        return Evaluation(float(fitness), float(cost), breakdown, violations, stops=tuple(stops))

    def _violates_limits(self, route: Route) -> bool:
        # 곡선이 없는 직선 노선은 위반이 아니다
        if min(route.radii, default=math.inf) < self.standard.min_radius - 1e-6:
            return True
        return max(abs(g) for _, g in route.grades) > self.standard.max_grade + 1e-6

    def _baseline(self, route: Route) -> float:
        km = math.dist(route.tm_coords[0], route.tm_coords[-1]) / 1000
        station = self.costs.station
        return (km * (self.costs.per_km.earthwork[0] + track_per_km(self.costs))
                + float(structure_cost(5.0, False, False, False, station)) * station.count
                + 2 * station.terminal_building)

    def _breakdown(self, route: Route, stops) -> dict[str, float]:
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

        penalty = (sum((v * s.length).sum() * prices[k] for k, v in shortfalls.items())
                   + along * c.constraint.along_river_penalty
                   + steep * 1000 * c.station.grade_penalty)
        violations = {k: float(s.length[v > 0].sum()) for k, v in shortfalls.items()}
        restricted = "보호구역/범위 밖 지상 통과"
        violations[restricted] = float((shortfalls[restricted] * s.length).sum())
        violations["하천 종단 통과"] = float(along)
        violations["정거장 급기울기"] = float(
            sum(stop.excess_grade > 0 for stop in stops) * c.station.platform_length)
        return float(penalty), {k: v for k, v in violations.items() if v > 0}
