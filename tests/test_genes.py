# tests/test_genes.py
import random

import pytest

from core.route_builder import progress
from ga.genes import (
    MAX_RADIUS, Genes, crossover, drop_sharp_ips, mutate_plan, mutate_profile, nudge_plan,
)

A = Genes(((0, 0), (1000, 50), (2000, -50), (3000, 20), (10000, 0)), (1100., 1200., 1300.),
          ((0.2, 1.0), (0.4, 1.0), (0.6, 1.0), (0.8, 1.0)))
B = Genes(((0, 0), (6000, 90), (8000, -90), (10000, 0)), (2600., 2800.),
          ((0.3, 2.0), (0.7, 2.0)))


@pytest.fixture(autouse=True)
def seed():
    random.seed(0)


def test_length_mismatch():
    with pytest.raises(ValueError):
        Genes(((0, 0), (1, 1), (2, 0)), ())


def test_progress():
    assert progress([(0, 0), (5, 7), (10, 0)], (0, 0), (10, 0)).tolist() == [0, 0.5, 1]


@pytest.mark.parametrize("p1, p2", [(A, B), (B, A)])
def test_crossover(p1, p2):
    """되돌아가지 않고, 반경은 자기 IP 를 따라가며, 평면과 종단이 같은 곳에서 갈린다."""
    radius_of = {**dict(zip(A.ips[1:-1], A.radii)), **dict(zip(B.ips[1:-1], B.radii))}
    tag = p1.vips[0][1]
    for _ in range(100):
        child = crossover(p1, p2)
        xs = [x for x, _ in child.ips]
        assert xs == sorted(xs) and (xs[0], xs[-1]) == (0, 10000)
        assert child.radii == tuple(radius_of[ip] for ip in child.ips[1:-1])
        us = [u for u, _ in child.vips]
        assert us == sorted(us)
        first = [x / 10000 for (x, _) in child.ips[1:-1] if (x, _) in p1.ips]
        second = [x / 10000 for (x, _) in child.ips[1:-1] if (x, _) in p2.ips]
        head = first + [u for u, e in child.vips if e == tag]
        tail = second + [u for u, e in child.vips if e != tag]
        assert max(head, default=0) < min(tail, default=1)


def test_mutate_plan():
    child = mutate_plan(A, rate=1.0, distance=500, min_radius=600.0)
    assert (child.ips[0], child.ips[-1]) == (A.ips[0], A.ips[-1])
    for before, after in zip(A.ips[1:-1], child.ips[1:-1]):
        assert before != after
        assert max(abs(before[0] - after[0]), abs(before[1] - after[1])) <= 500
    assert child.radii != A.radii
    assert mutate_plan(A, rate=0.0, distance=500, min_radius=600.0) == A


def test_moved_ip_reoptimizes_profile():
    assert mutate_plan(A, 1.0, 500, 600.0).vips is None
    assert mutate_plan(A, 0.0, 500, 600.0).vips == A.vips


def test_radius_stays_in_range():
    genes = Genes(((0, 0), (1000, 50), (2000, 0)), (600.0,))
    seen = set()
    for _ in range(300):
        genes = mutate_plan(genes, 1.0, 1, 600.0)
        seen.add(genes.radii[0])
    assert min(seen) >= 600.0 and max(seen) <= MAX_RADIUS and len(seen) > 50


def test_mutate_profile():
    counts = set()
    for _ in range(200):
        child = mutate_profile(A, height=40)
        assert (child.ips, child.radii) == (A.ips, A.radii)
        us = [u for u, _ in child.vips]
        assert us == sorted(us)
        assert all(abs(e - 1.0) <= 40 for _, e in child.vips)
        counts.add(len(us))
    assert counts == {3, 4, 5}


def test_terminal_vips_never_move_or_vanish():
    genes = Genes(A.ips, A.radii, ((0.0, 5.0), (0.5, 5.0), (1.0, 5.0)))
    heights = set()
    for _ in range(300):
        genes = mutate_profile(genes, 10)
        us = [u for u, _ in genes.vips]
        assert us[0] == 0 and us[-1] == 1 and all(0 < u < 1 for u in us[1:-1])
        heights.add(genes.vips[0][1])
    assert len(heights) > 10


def test_mutate_profile_without_vips():
    for vips in (None, ()):
        genes = Genes(A.ips, A.radii, vips)
        assert mutate_profile(genes, 40) == genes


def test_drop_sharp_ips_keeps_radii_aligned():
    genes = Genes(((0, 0), (1000, 0), (900, 800), (2000, 100), (3000, 0)), (1., 2., 3.))
    kept = drop_sharp_ips(genes)
    assert len(kept.ips) < len(genes.ips)
    assert kept.radii == tuple(genes.radii[genes.ips.index(ip) - 1] for ip in kept.ips[1:-1])


def test_nudge_changes_one_place():
    """시종점은 두고 한 곳만 바꾼다. IP 가 없는 직선에서는 IP 를 만든다."""
    for _ in range(100):
        child = nudge_plan(A, 100.0, 1100.0)
        assert (child.ips[0], child.ips[-1]) == (A.ips[0], A.ips[-1]) and child.vips is None
        assert abs(len(child.radii) - len(A.radii)) <= 1
        assert len(set(A.ips) - set(child.ips)) <= 2
    assert len(nudge_plan(Genes(((0, 0), (9, 0)), ()), 1.0, 1100.0).radii) == 1
