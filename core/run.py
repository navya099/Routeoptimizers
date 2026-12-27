import math

from core.evaluate import WRONG_KIND
from core.standards import load_standard
from ga.diversity import select_alternatives
from ga.ga import GeneticAlgorithm
from xref.utils.coordinate_utils import convert_coordinates

REFINE_SHARE = 0.5      # 전체 탐색량(후보 수 x 세대 수) 가운데 마지막 다듬기에 쓰는 비율
STRICT_SHARE = 1 / 3    # 다듬기를 뺀 세대 가운데 조건 우선 탐색에 쓰는 비율


def straight_legs(*points) -> list[float]:
    """차례로 놓인 (위도, 경도) 점 사이의 거리 (m)."""
    tm = convert_coordinates([(p[1], p[0]) for p in points], 4326, 5186)
    return [math.dist(a, b) for a, b in zip(tm, tm[1:])]


def run_process(start, end, n_candidates, n_generations, chain, site=None, standard=None, vias=()):
    """
    서로 다른 노선대의 대안. 조건을 모두 지키는 안이 먼저, 위반이 있는 안이 뒤에 온다.

    모든 대안은 standard 한 등급의 기준으로 만들고, 지정 정거장 vias(위도, 경도)를 차례로 지난다.
    앞 세대는 사업비 위주로, 뒤 세대는 조건 준수를 우선해 탐색하고, 끝으로 가장 나은 안을 다듬는다.
    같은 조건을 다시 돌려도 비슷한 답이 나오게 하는 것은 다듬기다.
    """
    standard = (standard or load_standard()).for_distance(*straight_legs(start, *vias, end))
    refining = int(REFINE_SHARE * n_generations)
    strict = max(1, round(STRICT_SHARE * (n_generations - refining)))
    ga = GeneticAlgorithm(start, end, n_candidates, max(1, n_generations - refining - strict), chain,
                          site=site, standard=standard, vias=vias)
    economical = list(ga.evolve())
    compliant = list(ga.enforce_conditions(strict, n_tries=refining * n_candidates))
    found = economical + compliant
    # 고른 정거장 형식을 지킨 안이 있으면 지키지 못한 안은 뺀다
    kept = [c for c in found if c.route is not None and WRONG_KIND not in c.evaluation.violations]
    return select_alternatives(kept or found)
