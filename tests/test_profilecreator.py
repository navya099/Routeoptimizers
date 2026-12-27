# tests/test_profilecreator.py
import numpy as np
import pytest

from core.profilecreator import MIN_COVER, create_profile, ground_vip_stations, limit_grade

STATIONS = np.arange(0, 10001, 50.0)
FLAT = np.full(len(STATIONS), 100.0)


def grades(s, e):
    return np.diff(e) / np.diff(s)


def test_follows_gentle_ground():
    ground = 100 + 10 * np.sin(STATIONS / 2000)
    s, e = create_profile(STATIONS, ground, ground_vip_stations(10000))
    assert len(s) == 11
    np.testing.assert_allclose(e, np.interp(s, STATIONS, ground) + MIN_COVER)


def test_given_elevations_are_kept_and_nan_follows_ground():
    s, e = create_profile(STATIONS, FLAT, [3000, 5000, 7000], [80.0, np.nan, 120.0])
    assert s.tolist() == [0, 3000, 5000, 7000, 10000]
    assert e.tolist() == [105, 80, 105, 120, 105]


@pytest.mark.parametrize("max_grade", [0.025, 0.035])
def test_grade_limit_keeps_ends(max_grade):
    rng = np.random.default_rng(0)
    for _ in range(50):
        s, e = create_profile(
            STATIONS, FLAT, rng.uniform(0, 10000, 12), rng.uniform(-300, 500, 12), max_grade)
        assert np.abs(grades(s, e)).max() <= max_grade
        assert e[0] == pytest.approx(105) and e[-1] == pytest.approx(105)


def test_terminals_are_level():
    s, e = create_profile(STATIONS, FLAT, [700, 3000, 9000], [60.0, 60.0, 160.0],
                          terminal_grade=0.008)
    assert s.tolist() == [0, 500, 3000, 9000, 9500, 10000]
    g = np.abs(grades(s, e))
    assert max(g[0], g[-1]) <= 0.008 and g.max() <= 0.035
    assert e[0] == pytest.approx(105) and e[-1] == pytest.approx(105)
    # 다시 고쳐도 그대로다 (유전자에 되돌려도 흔들리지 않음)
    s2, e2 = create_profile(STATIONS, FLAT, s[1:-1], e[1:-1], end_elevations=(e[0], e[-1]),
                            terminal_grade=0.008)
    np.testing.assert_allclose((s2, e2), (s, e))


def test_valid_profile_is_unchanged():
    s, e = np.array([0, 1000, 2000.0]), np.array([0, 30, 10.0])
    np.testing.assert_allclose(limit_grade(s, e, 0.035), e)


def test_ends_too_steep_still_obeys_grade():
    """시종점 고저차가 너무 크면 끝 높이를 포기하고 기울기를 지킨다."""
    s, e = create_profile([0, 1000], [100, 200], [])
    assert np.abs(grades(s, e)).max() <= 0.035


def test_close_vips_are_dropped():
    s, _ = create_profile(STATIONS, FLAT, [100, 2000, 2100, 4000, 9900])
    assert s.tolist() == [0, 2000, 4000, 10000]


def test_too_few_stations():
    with pytest.raises(ValueError):
        create_profile([0], [100], [])
