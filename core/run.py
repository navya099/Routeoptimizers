from ga.diversity import distinct
from ga.ga import GeneticAlgorithm


def run_process(start, end, n_candidates, n_generations, chain, site=None):
    """GA 를 돌려 서로 다른 노선대의 대안을 점수 순으로 돌려준다."""
    ga = GeneticAlgorithm(start, end, n_candidates, n_generations, chain, site=site)
    population = ga.evolve()
    # 곡선을 배치하지 못한 후보뿐이면 고를 대안이 없다
    return distinct(population)
