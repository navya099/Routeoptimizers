# tests/test_out_ga.py
import json

import pandas as pd
import pytest

from core.evaluate import Evaluation, HARD_PENALTY
from core.route_builder import RouteBuilder
from core.stops import Stop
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
    evaluation = Evaluation(
        75.5, 1234.567, {"토공": 1234.567}, {"하천 여유고 부족": 30.0},
        stops=(Stop("시점", 100.0, "지하", -20.0, 150000.0, 0.0, 0.0),)) if route else Evaluation(
        HARD_PENALTY, constraints_ok=False)
    return Candidate(None, route, evaluation)


def test_values_and_json():
    cand = _candidate()
    [top] = format_top10([cand], 10)
    json.dumps(top, allow_nan=False)
    alignment = cand.route.alignment
    assert top["노선연장"] == alignment.length
    assert top["공사비"] == 1234.6
    [stop] = top["정거장목록"]
    assert (stop["name"], stop["kind"], stop["cost"]) == ("시점", "지하", 150000.0)
    assert [stop["lat"], stop["lon"]] == pytest.approx(top["coords"][2])
    assert top["곡선갯수"] == 1 and top["최소곡선반경"] == 4000.0
    assert top["교량갯수"] == alignment.bridge_count >= 1
    assert len(top["coords"]) == len(top["station_list"]) == len(top["collections"])
    lat, lon = top["coords"][0]
    assert 30 < lat < 45 and 120 < lon < 135
    assert {c["type"] for c in top["collections"]} >= {"교량", "토공"}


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
    assert [t["ID"] for t in format_top10([bad, _candidate(), _candidate()], 1)] == [1]


def test_excel_report_with_gis(tmp_path):
    [plain, analyzed] = format_top10([_candidate(), _candidate()], 10)
    analyzed["gis"] = {
        "crossings": [{"kind": "도로", "cls": "primary", "name": "국도", "station": 123.44,
                       "length": 0.0, "structure": "토공", "height": 1.0, "lat": 37.0, "lon": 127.0}],
        "encroachments": [], "building_count": 3, "building_area": 10.0,
        "building_count_tunnel": 0}
    path = tmp_path / "r.xlsx"
    export_excel_report([plain, analyzed], str(path))
    sheets = pd.read_excel(path, sheet_name=None)
    assert list(sheets) == ["대안비교", "협의·보완", "평면곡선", "종곡선", "노선", "사업비(백만원)", "정거장", "횡단", "통과구간"]
    assert sheets["횡단"].loc[0, ["ID", "이름", "측점"]].tolist() == [2, "국도", 123.4]
    assert sheets["노선"]["저촉건물"].tolist()[1] == 3


def test_excel_report(tmp_path):
    path = tmp_path / "r.xlsx"
    export_excel_report(format_top10([_candidate()], 10), str(path))
    assert path.exists()
