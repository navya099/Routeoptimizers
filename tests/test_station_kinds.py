"""정거장 형식(지상/고가/지하) 지정."""
import random
from itertools import product

import numpy as np
import pytest

from core.evaluate import WRONG_KIND
from core.run import run_process
from core.sections import BRIDGE, EARTH, TUNNEL, SiteSamples, build_sections
from core.standards import OptionError, load_standard
from core.stops import held_kinds, kind_shortfall, place_stops
from out.out_ga import FOLLOW_UP, format_top10
from tests.fakes import FakeDem

START, VIA, END = (37.5665, 126.9780), (37.53, 127.09), (37.49, 127.20)
SECTION = {"지상": EARTH, "고가": BRIDGE, "지하": TUNNEL}


def station(*kinds, **options):
    return load_standard("도시철도", len(kinds), kinds=kinds, **options).costs.station


@pytest.fixture(autouse=True)
def fake_dem(monkeypatch):
    monkeypatch.setattr("core.route_builder.SrtmDEM30", FakeDem)
    random.seed(0)


def test_kind_shortfall():
    s = station("지하", "지하")
    heights = [-30, -12, -9, 0, 11, 12, 20]
    assert kind_shortfall("지하", heights, False, s) == pytest.approx([0, 0, 3, 12, 23, 24, 32])
    assert kind_shortfall("지상", heights, False, s) == pytest.approx([22, 4, 1, 0, 0, 0, 8])
    assert kind_shortfall("고가", heights, False, s) == pytest.approx([42, 24, 21, 12, 1, 0, 0])
    assert kind_shortfall("지상", 0, True, s) > 0          # 수면 위
    assert not kind_shortfall(None, heights, True, s).any()


@pytest.mark.parametrize("kinds", [k for k in product(SECTION, repeat=3) if len(set(k)) != 2]
                         + [("지하", None, None), (None, "고가", None)])
def test_alternatives_keep_the_chosen_kinds(kinds):
    standard = load_standard("도시철도", 3, kinds=kinds)
    top = run_process(START, END, 8, 2, 50, standard=standard, vias=[VIA])
    assert top
    half = standard.costs.station.platform_length / 2
    for c, entry in zip(top, format_top10(top, 99)):
        assert WRONG_KIND not in entry["조건위반"]
        middle = (np.array(c.route.stations[1:]) + c.route.stations[:-1]) / 2
        for stop, wanted in zip(entry["정거장목록"], kinds):
            assert stop["wanted"] == wanted
            if wanted:
                assert stop["kind"] == wanted
                on = np.abs(middle - stop["station"]) <= half - 50
                assert (c.route.sections.kind[on] == SECTION[wanted]).all()


def test_short_elevated_platform_stays_on_a_bridge():
    """최소 교량 길이보다 짧은 승강장도 교량으로 둔다."""
    s = np.arange(0, 2001, 25.0)
    costs = load_standard("도시철도", 3, 50, kinds=(None, "고가", None)).costs
    design = np.interp(s, [0, 900, 950, 1050, 1100, 2000], [5, 5, 12.5, 12.5, 5, 5])
    ground, site = np.zeros(len(s)), SiteSamples.empty(len(s) - 1)
    held = held_kinds(s, design, ground, site, costs.station, (1000.0,))
    plain, kept = (build_sections(s, design, ground, site, costs, h) for h in (None, held))
    assert not (plain.kind == BRIDGE).any() and (kept.kind == BRIDGE).sum() == 4
    assert place_stops(s, kept, costs, fixed=(1000.0,))[1].kind == "고가"


def test_impossible_kind_is_reported():
    """강 위를 지상으로 정하면 불일치로 남는다."""
    s = np.arange(0, 2001, 25.0)
    site = SiteSamples.empty(len(s) - 1)
    site.water[:] = True
    costs = load_standard("도시철도", 2, kinds=("지상", None)).costs
    ground = np.zeros(len(s))
    held = held_kinds(s, ground + 6, ground, site, costs.station)
    stops = place_stops(s, build_sections(s, ground + 6, ground, site, costs, held), costs)
    assert stops[0].mismatch > 0 and stops[0].kind == "고가"
    assert stops[1].mismatch == 0 and stops[1].wanted is None
    assert WRONG_KIND in FOLLOW_UP


def test_invalid_kinds():
    with pytest.raises(OptionError, match="형식"):
        load_standard("도시철도", kinds=("공중", None))
    with pytest.raises(OptionError, match="3개"):
        load_standard("도시철도", 3, kinds=("지하", "지하")).for_distance(9000, 9000)
    base = load_standard("도시철도")
    assert load_standard("도시철도", kinds=(None, None)) is base and base.costs.station.kinds == ()
