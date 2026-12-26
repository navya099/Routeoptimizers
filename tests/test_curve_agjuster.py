# tests/test_curve_agjuster.py
import unittest

from shapely import LineString

from core.curveadjuster import CurveAdjuster
from core.linestringprocessor import LineStringProcessor


class TestCurveAdjuster(unittest.TestCase):
    def _make(self, coords):
        ls = LineString(coords)
        lsp = LineStringProcessor(ls)
        lsp.process_linestring()
        angles = lsp.angles
        radius_list = [3000.0] * len(angles)
        return CurveAdjuster(lsp.linestring, angles, radius_list)

    def test_length_mismatch_raises(self):
        ls = LineString([(0, 0), (1000, 100), (2000, 0)])
        ca = CurveAdjuster(ls, [30.0], [])
        with self.assertRaises(ValueError):
            ca.main_loop()

    def test_main_loop_returns_bool(self):
        """2km 경로도 100m 기준에서는 수렴."""
        ca = self._make([(0, 0), (1000, 100), (2000, 0)])
        ok = ca.main_loop()   # 기본 100m
        self.assertIsInstance(ok, bool)
        self.assertTrue(ok, "100m 기준에서는 수렴해야 함")
        self.assertTrue(ca.converged)

    def test_radius_updated_after_loop(self):
        ca = self._make([(0, 0), (1000, 100), (2000, 0)])
        original = list(ca.radius_list)
        ca.main_loop()
        self.assertEqual(len(ca.radius_list), len(original))

    def test_min_arc_distance_2000m_fails_short(self):
        """2000m 기준은 짧은 경로에서 수렴 실패 (실무 기준과 대비)."""
        ca = self._make([(0, 0), (1000, 100), (2000, 0)])
        ok = ca.main_loop(min_arc_to_arc_distance=2000, max_iterations=20)
        self.assertFalse(ok)

    def _adjuster(self, coords, radii):
        lsp = LineStringProcessor(LineString(coords))
        return CurveAdjuster(lsp.linestring, lsp.compute_angles_only(), radii)

    def test_station_counts_ip_without_curve(self):
        """교각 0 인 IP 를 지나도 측점이 누적된다."""
        ca = self._adjuster([(0, 0), (3000, 0), (6000, 0), (9000, 1000)], [3000.0, 4000.0])
        self.assertTrue(ca.main_loop())
        self.assertEqual(len(ca.segments), 1)
        seg = ca.segments[0]
        self.assertAlmostEqual(seg.bc_sta + seg.tl, 6000)
        self.assertEqual(seg.radius, 4000.0)

    def test_station_matches_geometry(self):
        """측점 = 직선 + 호 길이 누적."""
        ca = self._adjuster(
            [(0, 0), (4000, 0), (8000, 2000), (12000, 1000)], [3000.0, 4000.0])
        self.assertTrue(ca.main_loop())
        a, b = ca.segments
        self.assertAlmostEqual(b.bc_sta, a.ec_sta + a.ec_coord.distance(b.bc_coord), places=6)

    def test_curve_past_end_point_is_reduced(self):
        """마지막 곡선의 접선장이 종점을 넘으면 반경을 줄인다."""
        ca = self._adjuster([(0, 0), (5000, 0), (5300, 150)], [5000.0])
        self.assertTrue(ca.main_loop())
        self.assertLessEqual(ca.segments[0].tl, LineString([(5000, 0), (5300, 150)]).length)

    def test_infeasible_stops_without_convergence(self):
        ca = self._adjuster([(0, 0), (5000, 0), (5050, 50)], [5000.0])
        self.assertFalse(ca.main_loop())
        self.assertEqual(ca.radius_list, [600])

    def test_overlap_shrinks_only_overlapping_pair(self):
        """겹치지 않은 앞 곡선의 반경은 그대로."""
        ca = self._adjuster(
            [(0, 0), (20000, 0), (40000, 4000), (43000, 2000), (60000, 2000)],
            [10000.0, 6000.0, 6000.0])
        self.assertTrue(ca.main_loop())
        self.assertEqual(ca.radius_list[0], 10000.0)
        self.assertLess(min(ca.radius_list[1:]), 6000.0)


if __name__ == "__main__":
    unittest.main()
