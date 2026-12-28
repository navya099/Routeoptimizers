"""대안 선정, 위반 위치, 비교 보고서."""
import re
from html.parser import HTMLParser
from unittest.mock import patch

import numpy as np
import pytest

from core.costs import load_costs, with_strict_penalties
from core.evaluate import Evaluation, Evaluator, find_violations
from core.route_builder import RouteBuilder
from core.run import run_process
from core.sections import SiteSamples
from ga.candidate import Candidate
from ga.diversity import select_alternatives
from ga.ga import GeneticAlgorithm
from out.comparison_report import render_comparison_report
from out.excel_report import comparison_table
from out.out_ga import COMPLIANT, NEEDS_WORK, format_top10
from tests.fakes import FakeDem

START, END = (37.5665, 126.9780), (37.4870, 127.1000)


class FakeRoute:
    def __init__(self, bulge):
        self.tm_coords = [(0.0, 0.0), (6000.0, float(bulge)), (12000.0, 0.0)]
        self.direct_distance = 12000.0


def candidate(fitness, bulge, violations=None):
    return Candidate(None, FakeRoute(bulge), Evaluation(fitness, 5000 / fitness, {}, violations or {}))


def test_compliant_alternatives_come_first():
    bad = {"기존 지하시설 저촉": 50.0}
    ranked = [candidate(60, 0, bad), candidate(58, 3000, bad), candidate(55, 0),
              candidate(54, 3000), candidate(53, -3000), candidate(52, -3000, bad)]
    chosen = select_alternatives(ranked)
    # 무위반 3개, 이어서 더 싼 위반안 2개. 무위반보다 비싼 위반안(52)은 뺀다
    assert [c.fitness for c in chosen] == [55, 54, 53, 60, 58]
    assert [bool(c.evaluation.violations) for c in chosen] == [False] * 3 + [True] * 2


def test_least_violation_leads_when_nothing_complies():
    ranked = [candidate(60, 0, {"밀집 시가지 지상 통과": 900.0}),
              candidate(58, 3000, {"밀집 시가지 지상 통과": 500.0}),
              candidate(50, 0, {"기존 지하시설 저촉": 75.0})]
    assert [c.fitness for c in select_alternatives(ranked)] == [50, 60, 58]


def test_conclusion_does_not_claim_cheapest_when_riders_decide():
    """이동시간 때문에 더 비싼 안이 앞에 오면 가장 싸다고 쓰지 않는다."""
    from out.comparison_report import _conclusion
    entry = {"판정": COMPLIANT, "노선연장": 1e4, "터널연장": 0.0, "교량연장": 0.0, "위반구간": []}
    first, second = {**entry, "ID": 1, "공사비": 900.0}, {**entry, "ID": 2, "공사비": 800.0}
    assert "이동시간을 합쳐" in _conclusion([first, second])
    assert "사업비가 가장 적다" in _conclusion([second, first])


def test_strict_penalties_do_not_touch_original():
    costs = load_costs()
    strict = with_strict_penalties(costs, 20)
    assert strict.underground.penalty == 20 * costs.underground.penalty
    assert strict.per_km.tunnel == costs.per_km.tunnel


class RiverSite:
    """노선 중간 1km 가 하천이고 그 뒤에 기존 지하철이 있는 현장."""
    def sample(self, tm_coords, coverage):
        n = len(tm_coords) - 1
        s = SiteSamples.empty(n)
        s.water[100:140] = True
        s.bank[100:140] = 5.0
        s.existing_low[200:204] = s.existing_high[200:204] = 30.0
        return s

    def crossings(self, tm_coords):
        return []

    def coarse(self, x0, y0, cell, shape, coverage):
        return SiteSamples.empty(shape[0] * shape[1])


class Level:
    def get_elevations(self, coords):
        return [50.0] * len(coords)


def flat_route(height):
    builder = RouteBuilder(Level(), 25, RiverSite())
    return builder.build(((200000, 550000), (210000, 550000)), (),
                         [(u, 50.0 + height) for u in (0, .25, .5, .75, 1)])


def test_find_violations_matches_evaluation():
    for height in (2.0, -14.0):
        route = flat_route(height)
        e = Evaluator().evaluate(route)
        found = find_violations(route, e.stops, load_costs())
        for kind in ("하천 여유고 부족", "기존 지하시설 저촉"):
            total = sum(v.end - v.start for v in found if v.kind == kind)
            assert total == pytest.approx(e.violations.get(kind, 0.0))
    kinds = {v.kind: v for v in found}
    assert (kinds["기존 지하시설 저촉"].start, kinds["기존 지하시설 저촉"].end) == (5000, 5100)
    assert "6.0 m" in kinds["기존 지하시설 저촉"].detail       # 36 - 30
    river = find_violations(flat_route(2.0), (), load_costs())
    assert "3.0 m 부족" in river[0].detail and river[1].kind == "하천 종단 통과"


def test_strict_search_finds_compliant_route_and_restores_costs():
    ga = GeneticAlgorithm(START, END, 10, 2, 50, dem=FakeDem())
    costs = ga.builder.costs
    ga.evolve(seed=0)
    result = ga.enforce_conditions(1)
    assert ga.builder.costs is ga.evl.costs is costs and len(result) == 10
    for c in result:
        if c.route is not None:
            assert c.fitness == pytest.approx(ga.evl.evaluate(c.route).fitness)


def test_refine_never_loses_the_best():
    """다듬기는 조금 나쁜 변화도 거치지만, 가장 나은 안을 잃지 않고 개체 수도 그대로다."""
    ga = GeneticAlgorithm(START, END, 6, 1, 50, dem=FakeDem())
    ga.evolve(seed=0)
    before = max(c.fitness for c in ga.population)
    ga.refine(0)
    assert len({id(c) for c in ga.population}) == 6
    ga.refine(40)
    assert len(ga.population) == 6 and ga.population[0].fitness > before


@pytest.fixture(scope="module")
def entries():
    good = flat_route(6.0)
    bad = flat_route(2.0)
    evaluator = Evaluator()
    return format_top10([Candidate(None, r, evaluator.evaluate(r)) for r in (good, bad)], 10)


def test_entries(entries):
    assert [e["ID"] for e in entries] == [1, 2]
    assert entries[1]["판정"] == NEEDS_WORK and entries[1]["위반구간"]
    e = entries[0]
    assert e["토공연장"] + e["교량연장"] + e["터널연장"] == pytest.approx(e["노선연장"])


def test_comparison_table(entries):
    table = comparison_table(entries)
    assert list(table.columns) == ["대안 1", "대안 2"]
    assert table.loc["대안 1 대비 (억원)", "대안 1"] == 0


class Balanced(HTMLParser):
    VOID = {"meta", "br"}

    def __init__(self):
        super().__init__()
        self.stack = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag


def test_report_is_wellformed_and_self_contained(entries):
    clean = {**entries[0], "판정": COMPLIANT, "위반구간": []}
    text = render_comparison_report([clean, entries[1]], START, END)
    parser = Balanced()
    parser.feed(text)
    assert not parser.stack
    assert not re.search(r"(src|href)=", text) and "nan" not in text.lower()
    assert "대안 1 ·" in text and "계획홍수위 확인" in text


def test_report_without_compliant_route(entries):
    assert "모두 지키는 대안을 찾지 못했다" in render_comparison_report([entries[1]], START, END)


def test_run_process_orders_compliant_first():
    with patch("core.route_builder.SrtmDEM30", FakeDem):
        top = run_process(START, END, 10, 3, 50)
    flags = [bool(c.evaluation.violations) for c in top]
    assert top and flags == sorted(flags)
    assert np.isfinite([c.evaluation.cost for c in top]).all()
