# ga/candidate.py
from dataclasses import dataclass

from shapely import LineString

from core.evaluate import Evaluation
from core.route import Route


@dataclass
class Candidate:
    """
    GA 개체. 유전되는 것은 IP 배열뿐이고 route, evaluation 은 평가 결과다.

    route 와 evaluation 은 불변이므로 엘리트가 같은 객체를 공유해도 안전하다.
    """
    ip: LineString
    angles: list[float]                    # 중간 IP 별 교각 (도)
    route: Route | None = None             # 곡선 배치가 불가능하면 평가 후에도 None
    evaluation: Evaluation | None = None   # 평가 전에는 None

    @property
    def fitness(self) -> float | None:
        return self.evaluation.fitness if self.evaluation else None
