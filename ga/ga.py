# ga/ga.py
import logging
import math
import random
from dataclasses import replace

import numpy as np

from core.corridor import CorridorFinder, simplify
from core.curveadjuster import turns
from core.costs import with_strict_penalties
from core.evaluate import Evaluator, HARD_PENALTY
from core.plan_creator import PlanCreator
from core.route_builder import RouteBuilder
from core.standards import OptionError, Standard, load_standard
from core.waypoints import smooth_ips
from ga.candidate import Candidate
from ga.diversity import group
from ga.genes import Genes, crossover, drop_sharp_ips, fit_plan, mutate_plan, mutate_profile, nudge_plan
from xref.utils.coordinate_utils import convert_coordinates

MAX_CORRIDORS = 5
SMOOTH_SHARE = 0.3           # 무작위 후보 가운데, 지정 정거장을 부드럽게 잇는 후보의 비율
MAX_TRIES = 10                # 지정 정거장을 지나는 평면이 나올 때까지 다시 만드는 횟수
CORRIDOR_SHARE = 0.3          # 초기 후보 가운데 회랑을 따르는 비율
STRICT_FACTOR = 20.0          # 조건 우선 탐색에서 벌점에 곱하는 값
REFINED = 3                   # 마지막에 다듬는 노선대의 수
RACE_SHARE = 0.3              # 다듬기 가운데, 노선대를 번갈아 다듬어 겨루게 하는 비율
REFINE_REACH = 0.6            # 다듬기에서 IP 를 옮기는 폭 (mutation_distance 에 대한 비율). 끝에는 1/10 로 준다
SLACK = 0.01                  # 다듬기에서 받아들이는 적합도 손해의 비율. 끝에는 0 이 된다
CORRIDOR_RADIUS = 2000.0      # 회랑 후보의 희망 반경 (m). 이웃 곡선과 겹치면 줄어든다

logger = logging.getLogger(__name__)


class GeneticAlgorithm:
    def __init__(self, start, end, n_candidates=30, n_generations=20, chain=40,
                 elite_ratio=0.2, mutation_rate=0.3, dem=None, site=None,
                 mutation_distance=500.0, mutation_height=40.0, tournament_size=3,
                 standard: Standard | None = None, vias=()):
        self.start = start
        self.end = end
        self.n_candidates = n_candidates
        self.n_generations = n_generations
        self.elite_ratio = elite_ratio
        self.mutation_rate = mutation_rate
        self.mutation_distance = mutation_distance   # IP 최대 이동량 (m)
        self.mutation_height = mutation_height       # 계획고 최대 변화량 (m)
        self.tournament_size = tournament_size

        self.standard = standard or load_standard()
        # 시점, 지정 정거장, 종점 (위도, 경도)
        self.guide = (start, *vias, end)
        tm = convert_coordinates([(p[1], p[0]) for p in self.guide], 4326, 5186)
        self.guide_tm = tuple((float(x), float(y)) for x, y in tm)
        self.vias = self.guide_tm[1:-1]
        # 지정 정거장에서 크게 꺾이는 노선은 급한 IP 도 필요하다
        self.sharpest = min(120.0, 60.0 + math.degrees(max(turns(self.guide_tm), default=0.0)))
        self.builder = RouteBuilder(dem, chain, site, standard=self.standard, vias=self.vias)
        self.evl = Evaluator(self.standard)
        self.ac = PlanCreator()
        self.population: list[Candidate] = []

    def initialize_population(self):
        """최소비용 회랑을 따르는 후보와 무작위 후보. 종단은 평가할 때 최적화된다."""
        self.population = [Candidate(g) for g in self._corridor_genes(round(self.n_candidates * CORRIDOR_SHARE))]
        failed = 0
        while len(self.population) < self.n_candidates:
            genes = self._random_genes()
            if genes is not None:
                self.population.append(Candidate(genes))
            elif self.population:
                self.population.append(Candidate(random.choice(self.population).genes))
            else:
                failed += 1
                if failed >= MAX_TRIES:
                    raise OptionError(
                        f"지정한 정거장을 {self.standard.name} 최소곡선반경 "
                        f"{self.standard.min_radius:,.0f} m (역 앞뒤 {self.standard.station_radius:,.0f} m) 로 이을 수 없습니다. 정거장 위치를 옮기거나 "
                        "줄이거나, 설계속도가 낮은 등급을 고르세요")

    def _random_genes(self) -> Genes | None:
        """구간(시점, 지정 정거장, 종점 사이)마다 무작위로 만든 IP 를 이은 유전자. 지정 정거장을 지나지 못하면 None."""
        for attempt in range(MAX_TRIES):
            if self.vias and (attempt or random.random() < SMOOTH_SHARE):
                middle = smooth_ips(self.guide_tm)
                radius = random.uniform(1.0, 3.0) * self.standard.min_radius
                fitted = self._fit(Genes((self.guide_tm[0], *middle, self.guide_tm[-1]),
                                         (radius,) * len(middle)))
                if fitted is not None:
                    return fitted
            ips, radii = [self.guide_tm[0]], []
            for a, b in zip(self.guide, self.guide[1:]):
                line, angles = self.ac.generate_ip_linestring(a, b)
                ips += line.coords[1:-1]
                radii += self.ac.calculate_radius_list(angles)
            genes = Genes((*ips, self.guide_tm[-1]), tuple(radii))
            fitted = self._fit(genes)
            if fitted is not None:
                return fitted
        return None

    def _fit(self, genes: Genes) -> Genes | None:
        if self.vias:
            genes = drop_sharp_ips(genes, self.sharpest)
        return fit_plan(genes, self.standard, self.vias)

    def _corridor_genes(self, count: int) -> list[Genes]:
        """회랑마다 IP 를 성기게/촘촘하게 둔 유전자. 회랑의 순위대로 섞어 count 개."""
        if count < 1:
            return []
        finder = CorridorFinder(self.guide_tm[0], self.guide_tm[-1], self.builder.dem,
                                self.builder.site, self.builder.costs, self.vias)
        paths = finder.find(min(MAX_CORRIDORS, count))
        radius = max(CORRIDOR_RADIUS, 1.5 * self.standard.min_radius)
        min_leg = max(700.0, 0.5 * self.standard.min_radius)
        out = []
        for tolerance in (0.015, 0.008, 0.03):
            for path in paths:
                ips = simplify(path, tolerance * finder.distance, min_leg)
                genes = fit_plan(
                    drop_sharp_ips(Genes(ips, (radius,) * (len(ips) - 2)), self.sharpest),
                    self.standard, self.vias)
                if genes is not None and genes not in out:
                    out.append(genes)
        return out[:count]

    def evaluate_candidate(self, candidate: Candidate) -> None:
        genes = candidate.genes
        route = self.builder.build(genes.ips, genes.radii, genes.vips)
        candidate.route = route
        candidate.evaluation = self.evl.evaluate(route)
        if route is not None:
            candidate.genes = self._repaired(genes, route)

    def _repaired(self, genes: Genes, route) -> Genes:
        """실제로 만들어진 종단과 반경을 유전자에 되돌려, 다음 변이가 거기서 출발하게 한다."""
        axis = self.builder.progress(route.tm_coords, route.stations, route.via_stations)
        (_, first), *middle, (_, last) = route.pvis
        vips = ((0.0, first),
                *((float(np.interp(sta, route.stations, axis)), elev) for sta, elev in middle),
                (1.0, last))
        # 꺾이지 않는 IP 가 빠졌으면 반경의 대응을 알 수 없으므로 그대로 둔다
        radii = tuple(route.radii) if len(route.radii) == len(genes.radii) else genes.radii
        return Genes(genes.ips, radii, vips)

    def selection(self):
        evaluated = [c for c in self.population if c.fitness is not None]
        if not evaluated:
            raise RuntimeError("selection 전에 평가된 개체가 없습니다")

        sorted_pop = sorted(evaluated, key=lambda c: c.fitness, reverse=True)
        valid = [c for c in sorted_pop if c.fitness > HARD_PENALTY / 2]
        if not valid:
            valid = sorted_pop[:max(2, len(sorted_pop) // 10)]
            logger.warning("유효 후보 없음 — 상위 %d개로 진행", len(valid))

        n_elite = max(2, int(self.elite_ratio * len(valid)))
        # 노선대별 최선을 먼저 살려 한 노선대로 쏠리지 않게 한다
        groups = group(valid, n_elite)
        kept = {id(g[0]) for g in groups}
        others = [c for c in valid if id(c) not in kept]
        elites = [g[0] for g in groups] + others[:n_elite - len(groups)]
        parents = []
        while len(parents) < max(2, len(self.population)):
            # 절반은 전체에서, 절반은 한 노선대 안에서 짝을 고른다
            pool = random.choice(groups) if groups and random.random() < 0.5 else valid
            parents += [self._tournament(pool), self._tournament(pool)]
        return elites, parents

    def _tournament(self, candidates: list[Candidate]) -> Candidate:
        """무작위 k 개 중 최고 적합도 개체."""
        k = min(self.tournament_size, len(candidates))
        return max(random.sample(candidates, k), key=lambda c: c.fitness)

    def crossover_and_mutate(self, parents):
        return [Candidate(self._breed(p1.genes, p2.genes))
                for p1, p2 in zip(parents[::2], parents[1::2])]

    def _breed(self, a: Genes, b: Genes) -> Genes:
        for _ in range(MAX_TRIES):
            genes = self._offspring(a, b)
            if genes is not None:
                return genes
        return a        # 지정 정거장을 지나는 자손을 만들지 못했다

    def _offspring(self, a: Genes, b: Genes) -> Genes | None:
        genes = crossover(a, b, self.vias)
        # 평면과 종단을 늘 함께 바꾸면 좋은 쪽까지 망가지므로 하나 또는 둘 다
        kind = random.choice(("plan", "profile", "both"))
        if kind != "profile":
            genes = mutate_plan(genes, self.mutation_rate, self.mutation_distance,
                                self.standard.min_radius)
        if kind != "plan":
            genes = mutate_profile(genes, self.mutation_height)
        return fit_plan(drop_sharp_ips(genes, self.sharpest), self.standard, self.vias)

    def evolve(self, seed: int | None = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.initialize_population()
        return self._run(self.n_generations)

    def enforce_conditions(self, n_generations: int, n_tries: int = 0):
        """
        지금 개체군에서 이어서, 조건 위반이 없는 노선을 우선해 탐색하고 n_tries 번 다듬는다.

        끝나면 원래 벌점으로 다시 평가한다. 위반이 없는 후보의 점수는 벌점과 무관하다.
        """
        usual = self.builder.costs, self.builder.height_step
        strict = with_strict_penalties(usual[0], STRICT_FACTOR)
        self._use(strict, 1.0)
        # 지금 평면에 종단만 새로 맞춘 후보를 더해 시작한다
        leaders = [c for g in group(self.population, len(self.population)) for c in g[:2]]
        redone = [Candidate(replace(c.genes, vips=None)) for c in leaders]
        self.population = (redone + self.population)[:self.n_candidates]
        self._run(n_generations)
        self.refine(n_tries)
        self._use(*usual)
        self.population.sort(key=lambda c: c.fitness, reverse=True)
        return self.population

    def refine(self, n_tries: int):
        """
        가장 나은 노선대들을 한 곳씩 조금 바꿔 보며 다듬는다.

        세대를 거듭한 탐색은 좋은 노선대를 찾지만 IP 를 크게 흔들어 마지막 다듬기를 못한다.
        앞쪽에서는 노선대를 번갈아 다듬어 겨루게 하고, 그 뒤로는 가장 나은 하나만 다듬는다.
        작은 골에 갇히지 않게 조금 나쁜 변화도 받아들이되, 갈수록 엄격해진다.
        """
        now = [g[0] for g in group(self.population, REFINED)]
        best = list(now)
        for k in range(n_tries):
            left = 1 - k / n_tries
            if k >= RACE_SHARE * n_tries:
                i = max(range(len(best)), key=lambda j: best[j].fitness)
            else:
                i = k % len(best)
            genes = self._nudged(now[i].genes, self.mutation_distance * REFINE_REACH * 0.1 ** (1 - left))
            if genes is None:
                continue
            trial = Candidate(genes)
            self.evaluate_candidate(trial)
            if trial.fitness > now[i].fitness * (1 - SLACK * left * random.random()):
                now[i] = trial
            if trial.fitness > best[i].fitness:
                best[i] = trial
        found = [c for c in best if not any(c is old for old in self.population)]
        self.population = sorted(found + self.population, key=lambda c: c.fitness,
                                 reverse=True)[:len(self.population)]

    def _nudged(self, genes: Genes, distance: float) -> Genes | None:
        """평면을 한 곳 바꾼 유전자. 종단은 새로 최적화한다."""
        for _ in range(MAX_TRIES):
            changed = fit_plan(
                drop_sharp_ips(nudge_plan(genes, distance, self.standard.min_radius), self.sharpest),
                self.standard, self.vias)
            if changed is not None and (changed.ips, changed.radii) != (genes.ips, genes.radii):
                return changed
        return None

    def _use(self, costs, height_step) -> None:
        """단가를 바꾸고 이미 만든 노선을 다시 평가한다."""
        self.builder.costs = self.evl.costs = costs
        self.builder.height_step = height_step
        self.population = [
            c if c.evaluation is None else replace(c, evaluation=self.evl.evaluate(c.route))
            for c in self.population]

    def _run(self, n_generations: int):
        for gen in range(n_generations):
            logger.info("Generation %d/%d", gen + 1, n_generations)
            for cand in self.population:
                if cand.fitness is None:
                    self.evaluate_candidate(cand)
            elites, parents = self.selection()
            children = self.crossover_and_mutate(parents)
            next_pop = elites + children
            guard = 0
            while len(next_pop) < self.n_candidates and guard < 1000:
                guard += 1
                extra = random.choices(parents, k=2)
                next_pop.extend(self.crossover_and_mutate(extra))
            self.population = next_pop[:self.n_candidates]

        for cand in self.population:
            if cand.fitness is None:
                self.evaluate_candidate(cand)

        self.population.sort(
            key=lambda c: c.fitness if c.fitness is not None else HARD_PENALTY,
            reverse=True,
        )
        return self.population
