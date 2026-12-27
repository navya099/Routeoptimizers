# tests/test_localentry.py
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shapely import LineString

from ga.candidate import Candidate
from gis.osm import OsmUnavailableError
from local.localentry import ProcessResult, compute, load_site


class TestCompute(unittest.TestCase):
    @patch("local.localentry.load_site", return_value=None)
    @patch("local.localentry.run_process")
    @patch("local.localentry.format_top10")
    def test_compute_returns_process_result(self, mock_format, mock_run, _):
        """compute 가 ProcessResult 반환, 파일 I/O 없음."""
        raw = [Candidate(LineString(), [])]
        mock_run.return_value = raw
        mock_format.return_value = [{"ID": 0, "fitness": 75.0}]

        result = compute(
            start=(37.5, 127.0), end=(37.6, 127.1),
            n_candidates=3, n_generations=1, top_n=10, chain=40,
        )

        self.assertIsInstance(result, ProcessResult)
        self.assertEqual(result.top, [{"ID": 0, "fitness": 75.0}])
        self.assertEqual(result.raw, raw)
        mock_run.assert_called_once()
        mock_format.assert_called_once()


class TestLoadSite(unittest.TestCase):
    def test_without_pbf(self):
        with patch("local.localentry.settings.osm_pbf", return_value=None):
            self.assertIsNone(load_site((37.5, 127.0), (37.6, 127.1)))

    def test_missing_pbf_is_an_error(self):
        """지정한 파일이 없으면 조용히 지형만으로 평가하지 않는다."""
        with patch("local.localentry.settings.osm_pbf", return_value=Path("none.pbf")):
            with self.assertRaises(OsmUnavailableError):
                load_site((37.5, 127.0), (37.6, 127.1))


class TestOutputs(unittest.TestCase):
    @patch("local.localentry.export_excel_report")
    def test_export_excel_creates_dir(self, mock_export):
        """export_excel 이 디렉토리 생성 후 호출."""
        from local.localentry import export_excel

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "report.xlsx"
            export_excel([{"ID": 0}], path)
            self.assertTrue(path.parent.exists())
            mock_export.assert_called_once()

    @patch("local.localentry.visualize_routes_with_button")
    def test_export_visualization(self, mock_vis):
        """export_visualization 호출 검증."""
        from local.localentry import export_visualization

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.html"
            export_visualization(
                [{"ID": 0}], start=(37.5, 127.0), end=(37.6, 127.1),
                top_n=1, path=path,
            )
            mock_vis.assert_called_once()

    @patch("local.localentry.BVEProcess")
    def test_run_bve_empty(self, mock_bve):
        """빈 결과 → BVE 생략."""
        from local.localentry import run_bve

        run_bve([])
        mock_bve.assert_not_called()

    @patch("local.localentry.BVEProcess")
    def test_run_bve_with_results(self, mock_bve):
        """결과 있으면 BVE 호출."""
        from local.localentry import run_bve

        infeasible = Candidate(LineString(), [])
        best = Candidate(LineString(), [], route="route")
        run_bve([infeasible, best])
        mock_bve.assert_called_once_with("route")


if __name__ == "__main__":
    unittest.main()
