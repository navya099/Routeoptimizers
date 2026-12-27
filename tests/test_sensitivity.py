"""단가 민감도."""
import dataclasses
import json

import numpy as np
import pytest

from core.costs import load_costs
from core.evaluate import Evaluator
from core.route_builder import RouteBuilder
from core.sections import SiteSamples
from core.sensitivity import FACTORS, SPREAD, _shares, _switch, analyze, cost_with, percent_text, scaled
from ga.candidate import Candidate
from out.comparison_report import render_comparison_report
from out.excel_report import _sensitivity_sheet
from out.out_ga import format_top10
from tests.fakes import FakeDem

COSTS = load_costs()
START, END = (37.5665, 126.9780), (37.4870, 127.1000)


class Town:
    """앞쪽은 건물이 많고, 그 가운데 절반은 건폐율을 가정한 시가지인 현장."""
    crossings = staticmethod(lambda tm: [(3000.0, "primary"), (6000.0, "rail")])

    def sample(self, tm_coords, coverage):
        s = SiteSamples.empty(len(tm_coords) - 1)
        s.building[:60] = 0.4
        s.building[60:120] = coverage
        s.road[100:130] = 1.0
        s.urban[:120] = True
        return s


@pytest.fixture(scope="module")
def candidates():
    out = []
    for bulge in (0, 1500, 3000):
        builder = RouteBuilder(FakeDem(), 50, site=Town())
        route = builder.build([(200000, 550000), (206000, 550000 + bulge), (212000, 550000)], [2000.0])
        out.append(Candidate(None, route, dataclasses.replace(Evaluator().evaluate(route), violations={})))
    return out


def by_name(name):
    return next(f for f in FACTORS if f.name == name)


def test_every_factor_names_existing_items():
    for f in FACTORS:
        before = json.dumps({k: vars(v) for k, v in vars(COSTS).items()})
        assert vars(scaled(COSTS, f, 2.0)) != vars(COSTS)
        assert json.dumps({k: vars(v) for k, v in vars(COSTS).items()}) == before      # 원본은 그대로
    assert scaled(COSTS, by_name("터널 공사비"), 2).per_km.tunnel == [2 * v for v in COSTS.per_km.tunnel]


def test_unchanged_prices_give_the_same_cost(candidates):
    for c in candidates:
        assert cost_with(c, COSTS, Town()) == pytest.approx(c.evaluation.cost, abs=1e-6)


def test_linear_factors_match_the_breakdown(candidates):
    for name, item in (("건물 보상 단가", "건물보상"), ("궤도·시스템 공사비", "궤도/시스템"),
                       ("입체교차 단가", "입체교차"), ("도로 이설 단가", "도로이설")):
        for c in candidates:
            change = cost_with(c, scaled(COSTS, by_name(name), 1.3)) - c.evaluation.cost
            assert change == pytest.approx(0.3 * c.evaluation.breakdown[item], abs=1e-6)


def test_assumed_coverage_needs_the_site(candidates):
    costs = scaled(COSTS, by_name("시가지 가정 건폐율"), 1.3)
    c = candidates[0]
    assert cost_with(c, costs, None) == pytest.approx(c.evaluation.cost)
    assert cost_with(c, costs, Town()) > c.evaluation.cost


def test_switch_and_shares():
    ratios = np.array([1.0, 1.1, 1.2, 1.3])
    totals = np.array([[100, 110, 300], [105, 110, 300], [115, 110, 300], [125, 110, 90]], float)
    assert _switch(ratios, totals, 0, [1, 4, 7]) == {"ratio": 1.15, "leader": 4}
    assert _switch(ratios[:2], totals[:2], 0, [1, 4, 7]) is None
    ratios = np.linspace(0.7, 1.3, 13)
    rising = np.column_stack([(ratios - 1) * 100, np.zeros(13)])
    assert _shares(ratios, np.array([100.0, 115.0]), [rising])[0] == pytest.approx(0.75, abs=0.02)
    assert _shares(ratios, np.array([100.0]), []).tolist() == [1.0]
    assert [percent_text(v) for v in (0, 0.004, 0.5, 0.996, 1)] == ["0%", "1% 미만", "50%", "99% 이상", "100%"]


def test_analysis(candidates):
    s = analyze(candidates, Town())
    json.dumps(s)
    cost = [c.evaluation.cost for c in candidates]
    assert s["compared"] == [1, 2, 3] and s["leader"] == 1 + int(np.argmin(cost))
    assert sum(s["shares"].values()) == pytest.approx(1, abs=0.01)
    for f in s["factors"]:
        for side, ratio in (("low", 1 - SPREAD), ("high", 1 + SPREAD)):
            new = [cost_with(c, scaled(COSTS, by_name(f["name"]), ratio), Town()) for c in candidates]
            assert f[f"{side}_leader"] == 1 + int(np.argmin(new))
            assert f[side][1] == pytest.approx(new[0] - cost[0], abs=0.1)
            if f[f"{side}_leader"] != s["leader"]:
                assert f["switches"]


def test_only_compliant_alternatives_are_compared(candidates):
    bad = dataclasses.replace(candidates[0], evaluation=dataclasses.replace(
        candidates[0].evaluation, violations={"하천 여유고 부족": 10.0}))
    assert analyze([candidates[1], bad])["compared"] == [1]
    alone = analyze([bad])
    assert alone["all_flagged"] and "하나뿐" in alone["summary"][-1]
    assert analyze([]) is None


def test_report_and_excel(candidates):
    s = analyze(candidates, Town())
    text = render_comparison_report(format_top10(candidates, 9), START, END, sensitivity=s)
    assert "단가 민감도</h2>" in text and "nan" not in text.lower()
    assert "단가 민감도</h2>" not in render_comparison_report(format_top10(candidates, 9), START, END)
    single = analyze(candidates[:1], Town())
    assert "바뀌는 지점" not in render_comparison_report(
        format_top10(candidates[:1], 9), START, END, sensitivity=single)
    sheet = _sensitivity_sheet(s)
    assert len(sheet) == len(s["factors"]) and "대안 3 (+30%, 억원)" in sheet.columns
