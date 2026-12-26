# tests/test_out_ga.py
import json

import pytest
from shapely import LineString

from core.evaluate import Evaluation, HARD_PENALTY
from core.route_builder import RouteBuilder
from ga.candidate import Candidate
from out.excel_report import export_excel_report
from out.out_ga import format_top10


class ValleyDem:
    """중간에 깊은 골짜기가 있어 교량이 생기는 지형."""
    def get_elevations(self, coords):
        n = len(coords)
        return [100.0 if abs(i - n / 2) > 8 else 40.0 for i in range(n)]


def _candidate(ips=((200000, 550000), (205000, 550000), (210000, 552000)), radii=(4000.0,)):
    route = RouteBuilder(ValleyDem(), 50).build(ips, radii)
    evaluation = Evaluation(75.5, 80.0, 1234.567) if route else Evaluation(
        HARD_PENALTY, HARD_PENALTY, None, False)
    return Candidate(LineString(ips), [], route, evaluation)


def test_values_and_json():
    cand = _candidate()
    [top] = format_top10([cand], 10)
    json.dumps(top, allow_nan=False)
    alignment = cand.route.alignment
    assert top["노선연장"] == alignment.length
    assert top["공사비"] == 1234.6
    assert top["곡선갯수"] == 1 and top["최소곡선반경"] == 4000.0
    assert top["교량갯수"] == alignment.bridge_count >= 1
    assert len(top["coords"]) == len(top["station_list"]) == len(top["collections"])
    lat, lon = top["coords"][0]
    assert 30 < lat < 45 and 120 < lon < 135
    assert {c["type"] for c in top["collections"]} == {"교량", "토공"}


def test_steepest_grade_keeps_sign():
    cand = _candidate()
    [top] = format_top10([cand], 10)
    grades = [g * 1000 for _, g in cand.route.grades]
    assert abs(top["최급기울기"]) == pytest.approx(max(map(abs, grades)))
    assert top["최급기울기"] in grades


def test_straight_route():
    [top] = format_top10([_candidate(((200000, 550000), (205000, 550000)), ())], 10)
    assert top["곡선갯수"] == 0 and top["최소곡선반경"] is None


def test_infeasible_candidates_are_excluded():
    bad = _candidate(((0, 0), (5000, 0), (5050, 50)), (5000.0,))
    assert format_top10([bad], 10) == []
    assert [t["ID"] for t in format_top10([bad, _candidate(), _candidate()], 1)] == [0]


def test_excel_report(tmp_path):
    path = tmp_path / "r.xlsx"
    export_excel_report(format_top10([_candidate()], 10), str(path))
    assert path.exists()
