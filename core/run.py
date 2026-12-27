import math

from core.standards import load_standard
from ga.diversity import select_alternatives
from ga.ga import GeneticAlgorithm
from xref.utils.coordinate_utils import convert_coordinates

STRICT_SHARE = 0.4      # 전체 세대 가운데 조건 우선 탐색에 쓰는 비율


def straight_distance(start, end) -> float:
    """(위도, 경도) 두 점 사이의 거리 (m)."""
    return math.dist(*convert_coordinates([(p[1], p[0]) for p in (start, end)], 4326, 5186))


def run_process(start, end, n_candidates, n_generations, chain, site=None, standard=None):
    """
    서로 다른 노선대의 대안. 조건을 모두 지키는 안이 먼저, 위반이 있는 안이 뒤에 온다.

    모든 대안은 standard 한 등급의 기준으로 만든다.
    앞 세대는 사업비 위주로, 뒤 세대는 조건 준수를 우선해 탐색한다.
    """
    standard = (standard or load_standard()).for_distance(straight_distance(start, end))
    strict = max(1, round(n_generations * STRICT_SHARE))
    ga = GeneticAlgorithm(start, end, n_candidates, max(1, n_generations - strict), chain,
                          site=site, standard=standard)
    economical = list(ga.evolve())
    compliant = list(ga.enforce_conditions(strict))
    return select_alternatives(economical + compliant)
