# tests/test_ga.py
import copy
import unittest

import numpy as np

from core.costs import load_costs
from ga.ga import GeneticAlgorithm
from core.evaluate import Evaluation, HARD_PENALTY
from ga.candidate import Candidate
from ga.genes import Genes
from tests.fakes import FakeDem

import logging
logging.basicConfig(level=logging.WARNING)


def expensive_surface():
    costs = copy.deepcopy(load_costs())
    costs.per_km.earthwork = costs.per_km.bridge = [200000, 200000]
    return costs


class TestGeneticAlgorithm(unittest.TestCase):
    # WGS84 (lat, lon) — 서울시청 → 수서역
    START = (37.5665, 126.9780)
    END = (37.4870, 127.1000)

    def test_seed_reproducibility(self):
        """같은 seed → 같은 population."""
        ga1 = GeneticAlgorithm(self.START, self.END,
                               n_candidates=5, n_generations=2, chain=40, dem=FakeDem())
        pop1 = ga1.evolve(seed=42)

        ga2 = GeneticAlgorithm(self.START, self.END,
                               n_candidates=5, n_generations=2, chain=40, dem=FakeDem())
        pop2 = ga2.evolve(seed=42)

        self.assertEqual(len(pop1), len(pop2))
        f1 = [c.fitness for c in pop1]
        f2 = [c.fitness for c in pop2]
        np.testing.assert_allclose(f1, f2, rtol=1e-9)

    def test_population_size_maintained(self):
        import logging
        logging.basicConfig(level=logging.WARNING)

        ga = GeneticAlgorithm(self.START, self.END,
                              n_candidates=3, n_generations=1, chain=40, dem=FakeDem())

        # 초기화 + 평가
        ga.initialize_population()
        for c in ga.population:
            ga.evaluate_candidate(c)

        pop = ga.evolve(seed=1)
        self.assertEqual(len(pop), 3)

    def test_selection_handles_hard_penalty(self):
        """전부 하드 페널티여도 selection 이 실패하지 않음."""
        ga = GeneticAlgorithm(self.START, self.END,
                              n_candidates=4, n_generations=1, chain=40, dem=FakeDem())
        ga.initialize_population()
        for c in ga.population:
            c.evaluation = Evaluation(HARD_PENALTY, constraints_ok=False)
        elites, parents = ga.selection()
        self.assertGreaterEqual(len(elites), 2)
        self.assertGreaterEqual(len(parents), 2)

    def test_selection_prefers_fitter_parents(self):
        import random
        random.seed(0)
        ga = GeneticAlgorithm(self.START, self.END, n_candidates=20, dem=FakeDem())
        ga.population = [
            Candidate(Genes(((0, 0), (1, 1)), ()), None, Evaluation(float(i)))
            for i in range(20)
        ]
        means = [np.mean([p.fitness for p in ga.selection()[1]]) for _ in range(50)]
        self.assertGreater(np.mean(means), 12)   # 균등 추첨이면 9.5

    def test_profile_is_inherited(self):
        """평가하면 실제 종단이 유전자에 남고, 다시 만들면 같은 노선이 된다."""
        ga = GeneticAlgorithm(self.START, self.END, n_candidates=1, chain=40, dem=FakeDem())
        ga.initialize_population()
        cand = ga.population[0]
        self.assertIsNone(cand.genes.vips)
        ga.evaluate_candidate(cand)
        self.assertEqual(len(cand.genes.vips), len(cand.route.pvis))
        self.assertEqual((cand.genes.vips[0][0], cand.genes.vips[-1][0]), (0, 1))
        again = Candidate(cand.genes)
        ga.evaluate_candidate(again)
        np.testing.assert_allclose(again.route.design_elevs, cand.route.design_elevs, atol=1e-6)
        self.assertEqual(again.route.radii, cand.route.radii)
        self.assertAlmostEqual(again.fitness, cand.fitness)

    def test_search_goes_underground_to_save_cost(self):
        """지상이 비싸면 종단 유전자만으로 터널을 찾아낸다."""
        ga = GeneticAlgorithm(self.START, self.END, n_candidates=20, n_generations=15,
                              chain=50, dem=FakeDem())
        ga.evl.costs = ga.builder.costs = expensive_surface()
        first = max(self._evaluated(ga), key=lambda c: c.fitness)
        best = ga.evolve(seed=0)[0]
        self.assertLess(best.evaluation.cost, first.evaluation.cost)
        self.assertGreater(best.route.alignment.total_tunnel_length,
                           best.route.alignment.length / 2)

    @staticmethod
    def _evaluated(ga):
        ga.initialize_population()
        for c in ga.population:
            ga.evaluate_candidate(c)
        return ga.population

    def test_no_all_hard_penalty_after_init(self):
        """초기화 후 모든 후보가 하드 페널티인 경우 없음 (경고 로그 확인)."""
        ga = GeneticAlgorithm(self.START, self.END,
                              n_candidates=3, n_generations=0, chain=40, dem=FakeDem())
        ga.initialize_population()
        for c in ga.population:
            ga.evaluate_candidate(c)
        n_valid = sum(1 for c in ga.population if c.fitness > HARD_PENALTY / 2)
        self.assertGreater(n_valid, 0, "초기 후보 중 유효한 것이 있어야 함")


if __name__ == "__main__":
    unittest.main()
