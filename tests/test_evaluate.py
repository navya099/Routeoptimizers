# tests/test_evaluate.py
import pytest
from myalignment.alignment import Alignment
from myalignment.profile import Profile, ProfileType
from myalignment.structure.structurecollection import StructureCollection
from myalignment.structure.tunnel import Tunnel

from core.evaluate import Evaluator, HARD_PENALTY
from core.route import Route


def make_route(radius=3000.0, grade=0.01, min_cover_violation=0.0, structures=()):
    coords = [(0, 0), (5000, 0), (10000, 1000)] if radius else [(0, 0), (10000, 0)]
    plan = Alignment.from_pi_coords(coords, radii=[None, radius, None] if radius else None)
    fg = Profile.from_pvis([(0, 10), (plan.length, 10 + grade * plan.length)],
                           profile_type=ProfileType.FG)
    alignment = Alignment(entities=plan.entities, profiles=(fg,),
                          structures=StructureCollection(tuple(structures)))
    return Route(alignment, [], [], [], [], [], min_cover_violation)


@pytest.mark.parametrize("route", [
    None,                        # 곡선 배치 불가
    make_route(radius=500.0),
    make_route(grade=0.04),
    make_route(grade=-0.04),
])
def test_hard_penalty(route):
    r = Evaluator(min_radius=600, max_grade=0.035).evaluate(route)
    assert r.fitness == HARD_PENALTY
    assert r.cost is None
    assert not r.constraints_ok


def test_straight_route_is_valid():
    r = Evaluator().evaluate(make_route(radius=None))
    assert r.constraints_ok and r.fitness > 0


def test_fitness_responds_to_score():
    ev = Evaluator(min_radius=600, max_grade=0.035)
    good = ev.evaluate(make_route(radius=5000.0, grade=0.005))
    bad = ev.evaluate(make_route(radius=700.0, grade=0.034))
    assert good.fitness > bad.fitness


def test_min_cover_violation_reduces_score():
    ev = Evaluator()
    clean = ev.evaluate(make_route())
    violated = ev.evaluate(make_route(min_cover_violation=100.0))
    assert violated.score == pytest.approx(clean.score / 2)
    assert violated.fitness < clean.fitness


def test_structures_raise_cost():
    ev = Evaluator()
    tunnel = Tunnel.create("T", 1000.0, 3000.0)
    earth, with_tunnel = ev.evaluate(make_route()), ev.evaluate(make_route(structures=[tunnel]))
    assert with_tunnel.cost - earth.cost == pytest.approx(2 * (15784 - 8620))
