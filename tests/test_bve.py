# tests/test_bve.py
"""GA 결과 → BVE 파일 출력 통합 테스트."""
import random

import pytest
from shapely import LineString

from core.bve.bve_process import BVEProcess
from core.linestringprocessor import LineStringProcessor
from ga.ga import GeneticAlgorithm
from tests.fakes import FakeDem

CHAIN = 50


@pytest.fixture
def exported(tmp_path):
    """좌향 → 우향 곡선 하나씩 있는 노선을 출력."""
    random.seed(0)
    ip = LineString([(200000, 550000), (205000, 550000), (210000, 552000), (216000, 552000)])
    ga = GeneticAlgorithm((37.5, 127.0), (37.6, 127.1), chain=CHAIN, dem=FakeDem())
    cand = {"plan": ip, "ia": LineStringProcessor(ip).compute_angles_only()}
    ga.evaluate_candidate(cand)
    BVEProcess(cand, info_dir=tmp_path / "info", route_dir=tmp_path / "route").run()
    return cand, tmp_path / "info", tmp_path / "route"


def test_curve_sign_follows_bve_convention(exported):
    """BVE: 좌향 음수, 우향 양수."""
    cand, info, route = exported
    lines = (route / "평면선형.txt").read_text(encoding="utf-8").splitlines()
    radii = [float(line.split(".curve ")[1].split(";")[0]) for line in lines]
    left, right = cand["radius_list"]
    assert radii == [-left, 0, right, 0]

    rows = (info / "curve_info.txt").read_text(encoding="utf-8").splitlines()
    assert {float(r.split(",")[1]) for r in rows} == {-left, 0, right}


def test_terrain_uses_actual_stations(exported):
    """chain 이 25m 가 아니어도 지형 측점이 노선과 맞는다."""
    cand, info, route = exported
    stations = cand["plan_full"]["station_list"]
    for path in (info / "height_info.txt", route / "height.txt"):
        got = [float(r.split(",")[0]) for r in path.read_text(encoding="utf-8").splitlines()]
        assert got == pytest.approx(stations)
    assert stations[1] == CHAIN


def test_all_files_are_utf8(exported):
    _, _, route = exported
    assert (route / "사면.txt").read_text(encoding="utf-8").startswith(",;좌측사면")
    assert (route / "테스트.csv").exists()
