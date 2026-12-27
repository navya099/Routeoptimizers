# ga/diversity.py
"""서로 다른 대안 고르기."""
import numpy as np
import shapely

from core.corridor import separation

SAMPLES = 60
MIN_DIFFERENT = 0.25      # 길이의 이만큼이 separation 이상 떨어져 있으면 다른 대안
MIN_SCORE = 0.7           # 최고 점수의 이 비율에 못 미치면 대안으로 보지 않는다


def differs(route, other) -> bool:
    """두 노선이 서로 다른 노선대를 지나는지."""
    a, b = shapely.LineString(route.tm_coords), shapely.LineString(other.tm_coords)
    limit = separation(route.direct_distance)
    points = shapely.line_interpolate_point(a, np.linspace(0, 1, SAMPLES), normalized=True)
    return float((shapely.distance(points, b) > limit).mean()) >= MIN_DIFFERENT


def group(ranked, limit: int) -> list[list]:
    """
    점수 순 후보를 노선대별로 묶는다. 각 묶음의 첫 후보가 그 노선대의 최선이다.

    Args:
        limit: 묶음의 최대 개수. 넘치거나 점수가 크게 낮은 후보는 버린다
    """
    groups: list[list] = []
    for c in ranked:
        if c.route is None or (groups and c.fitness < MIN_SCORE * groups[0][0].fitness):
            continue
        home = next((g for g in groups if not differs(c.route, g[0].route)), None)
        if home is not None:
            home.append(c)
        elif len(groups) < limit:
            groups.append([c])
    return groups


def distinct(ranked) -> list:
    """노선대별 최선의 후보만, 점수 순."""
    return [g[0] for g in group(ranked, len(ranked))]


def select_alternatives(candidates) -> list:
    """
    조건을 모두 지키는 대안, 이어서 위반이 있는 대안. 각각 점수 순이다.

    가장 싼 무위반안보다 비싼 위반안은 고를 이유가 없으므로 뺀다. 무위반안이 없으면
    위반이 가장 짧은 안을 맨 앞에 둔다. 점수 순으로만 두면 크게 위반하는 싼 안에 가려진다.
    """
    ranked = sorted((c for c in candidates if c.route is not None and c.evaluation.constraints_ok),
                    key=lambda c: c.fitness, reverse=True)
    clean = distinct([c for c in ranked if not c.evaluation.violations])
    flagged = distinct([c for c in ranked if c.evaluation.violations])
    if not clean and flagged:
        least = min(ranked, key=lambda c: (sum(c.evaluation.violations.values()), c.evaluation.cost))
        return [least] + [f for f in flagged if f is not least]
    limit = min((c.evaluation.cost for c in clean), default=float("inf"))
    return clean + [f for f in flagged if f.evaluation.cost < limit]
