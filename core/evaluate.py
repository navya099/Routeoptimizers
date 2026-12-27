# core/evaluate.py
"""
총사업비 평가.

적합도 = 100 x 기준 사업비 / (총사업비 + 벌점).
기준은 시점과 종점을 잇는 일반부 직선 토공 노선이라 세대가 바뀌어도 점수를 비교할 수 있다.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from core.costs import load_costs
from core.route import Route
from core.stops import Stop, place_stops
from core.sections import (
    BRIDGE, BRIDGE_HALF_WIDTH, EARTH, TUNNEL,
    bridge_cost, building_cost, earthwork_cost, earthwork_half_width, is_box, runs,
    tunnel_compensation, tunnel_cost,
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


class Evaluator:
    def __init__(self, min_radius=600, max_grade=0.035, costs=None):
        self.min_radius = min_radius
        self.max_grade = max_grade
        self.costs = costs or load_costs()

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
        if min(route.radii, default=math.inf) < self.min_radius:
            return True
        return route.alignment.max_abs_grade > self.max_grade + 1e-6

    def _track_per_km(self) -> float:
        return sum(vars(self.costs.track).values())

    def _baseline(self, route: Route) -> float:
        km = math.dist(route.tm_coords[0], route.tm_coords[-1]) / 1000
        station = self.costs.station
        return (km * (self.costs.per_km.earthwork[0] + self._track_per_km())
                + station.count * (station.surface[0] + station.surface_building))

    def _breakdown(self, route: Route, stops) -> dict[str, float]:
        c, s = self.costs, route.sections
        earth, bridge, tunnel = (s.kind == k for k in (EARTH, BRIDGE, TUNNEL))
        box = tunnel & is_box(s.height, c)

        half_width = np.where(earth, earthwork_half_width(s.height, c), BRIDGE_HALF_WIDTH)
        compensation = np.where(
            tunnel, tunnel_compensation(s.length, s.height, s.site, c),
            building_cost(s.length, half_width, s.site, c))
        ventilation = sum(
            s.length[i:j].sum() // c.tunnel.ventilation_spacing
            for on, i, j in runs(tunnel & ~box) if on) * c.tunnel.ventilation

        return {k: float(v) for k, v in {
            "토공": earthwork_cost(s.length, s.height, s.site.urban, c)[earth].sum(),
            "교량": bridge_cost(s.length, s.site, c)[bridge].sum(),
            "터널": tunnel_cost(s.length, s.height, s.site.urban, c)[tunnel].sum() + ventilation,
            "궤도/시스템": route.alignment.length * self._track_per_km() / 1000,
            "정거장": sum(stop.cost for stop in stops),
            "건물보상": compensation.sum() + sum(stop.compensation for stop in stops),
            "입체교차": sum(
                getattr(c.crossing, cls) for sta, cls in route.crossings
                if route.section_kind_at(sta) == EARTH),
            "도로이설": (s.length * s.site.road)[earth | box].sum() * c.road.relocation_per_m,
        }.items()}

    def _violations(self, route: Route, stops) -> tuple[float, dict[str, float]]:
        c, s = self.costs.constraint, route.sections
        required = np.where(s.kind == TUNNEL, c.water_cover, c.water_clearance)
        actual = np.where(s.kind == TUNNEL, -s.height, s.height)
        shortage = np.where(s.site.water, np.maximum(required - actual, 0.0), 0.0)
        restricted = s.length * s.site.restricted * (s.kind != TUNNEL)

        along = sum(
            max(0.0, s.length[i:j].sum()
                - max(c.free_water_length, c.max_skew_ratio * 2 * s.site.bank[i:j].max()))
            for on, i, j in runs(s.site.water & (s.kind == BRIDGE)) if on)

        # 기존 지하시설과 높이차가 모자란 구간
        u, gap = self.costs.underground, np.abs(s.existing_gap())
        clash = np.where(s.height < -u.free_depth, np.maximum(1 - gap / u.clearance, 0.0), 0.0)
        steep = sum(stop.excess_grade for stop in stops)

        penalty = ((shortage * s.length).sum() * c.water_penalty
                   + restricted.sum() * c.restricted_penalty
                   + along * c.along_river_penalty
                   + (clash * s.length).sum() * u.penalty
                   + steep * 1000 * self.costs.station.grade_penalty)
        violations = {
            "하천 여유고 부족": float(s.length[shortage > 0].sum()),
            "하천 종단 통과": float(along),
            "기존 지하시설 저촉": float(s.length[clash > 0].sum()),
            "정거장 급기울기": float(
                sum(stop.excess_grade > 0 for stop in stops) * self.costs.station.platform_length),
            "보호구역/범위 밖 지상 통과": float(restricted.sum()),
        }
        return float(penalty), {k: v for k, v in violations.items() if v > 0}
