# ga/candidate.py
from dataclasses import dataclass

from core.evaluate import Evaluation
from core.route import Route
from ga.genes import Genes


@dataclass
class Candidate:
    """
    GA 개체. genes 만 유전되고 route, evaluation 은 평가 결과다.

    모두 불변이므로 엘리트가 같은 객체를 공유해도 안전하다.
    """
    genes: Genes
    route: Route | None = None             # 곡선 배치가 불가능하면 평가 후에도 None
    evaluation: Evaluation | None = None   # 평가 전에는 None

    @property
    def fitness(self) -> float | None:
        return self.evaluation.fitness if self.evaluation else None
