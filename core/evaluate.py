# core/evaluate.py
import math
from dataclasses import dataclass

from core.construction_cost_calculator import ConstructionCostCalculator
from core.route import Route

HARD_PENALTY = -1e6


@dataclass(frozen=True)
class Evaluation:
    fitness: float
    score: float
    cost: float | None
    constraints_ok: bool = True


class Evaluator:
    def __init__(self, min_radius=600, max_grade=0.035,
                 quality_weight=0.7, cost_weight=0.3,
                 cost_log_scale=10.0):
        self.min_radius = min_radius
        self.max_grade = max_grade
        self.quality_weight = quality_weight
        self.cost_weight = cost_weight
        self.cost_log_scale = cost_log_scale

    def evaluate(self, route: Route | None) -> Evaluation:
        """route 가 None 이면 곡선을 배치할 수 없는 후보."""
        if route is None or self._violates_limits(route):
            return Evaluation(HARD_PENALTY, HARD_PENALTY, None, constraints_ok=False)

        alignment = route.alignment
        total_km = alignment.length * 0.001
        bridge_km = alignment.total_bridge_length * 0.001
        tunnel_km = alignment.total_tunnel_length * 0.001
        earth_km = max(total_km - bridge_km - tunnel_km, 0.0)
        cost = ConstructionCostCalculator().calculate_total(
            earth_km, bridge_km, tunnel_km, total_km
        )

        score = 0.4 * self._evaluate_plan(route) + 0.6 * self._evaluate_profile(route)

        # min_cover 위반 소프트 감점
        if route.min_cover_violation > 0:
            score *= max(0.0, 1.0 - route.min_cover_violation / 200.0)

        return Evaluation(self._evaluate_total_fitness(score, cost), score, cost)

    def _violates_limits(self, route: Route) -> bool:
        # 곡선이 없는 직선 노선은 위반이 아니다
        if min(route.radii, default=math.inf) < self.min_radius:
            return True
        return route.alignment.max_abs_grade > self.max_grade + 1e-6

    def _evaluate_plan(self, route: Route) -> float:
        if not route.radii:
            return 100.0   # 직선은 평면 선형으로는 최상
        ratio = min(route.radii) / self.min_radius
        if ratio >= 1.5:
            return 100.0
        return 70.0 + 30.0 * (ratio - 1.0) / 0.5

    def _evaluate_profile(self, route: Route) -> float:
        ratio = min(route.alignment.max_abs_grade / self.max_grade, 1.0)
        if ratio <= 0.8:
            return 100.0
        return 100.0 - 40.0 * (ratio - 0.8) / 0.2

    def _evaluate_total_fitness(self, score, cost) -> float:
        if score <= 0:
            return HARD_PENALTY
        if cost is None or cost <= 0:
            return float(score)
        score_norm = score / 100.0
        cost_norm = min(math.log10(cost + 1.0) / self.cost_log_scale, 1.0)
        fitness = (
            self.quality_weight * score_norm
            + self.cost_weight * (1.0 - cost_norm)
        )
        return float(fitness * 100.0)
