# tests/test_api_routes.py
import unittest
from unittest.mock import patch

from flask import Flask

from web.api_routes import api
from xref.srtm30 import DemCoverageError


class TestApiRoutes(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(api, url_prefix="/api")
        self.client = app.test_client()

    def test_missing_body(self):
        r = self.client.post("/api/compute", json=None)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()["error"], "bad_request")

    def test_missing_start_end(self):
        r = self.client.post("/api/compute", json={"start": [37.5, 127.0]})
        self.assertEqual(r.status_code, 400)
        self.assertIn("end", r.get_json()["message"])

    def test_invalid_coord(self):
        r = self.client.post("/api/compute", json={
            "start": "invalid", "end": [37.6, 127.1],
        })
        self.assertEqual(r.status_code, 400)

    def test_rejects_nan_out_of_range_and_same_point(self):
        ok = [37.6, 127.1]
        for start in (["nan", 127.0], [None, 1], [137.5, 127.0], [37.5], ok):
            with self.subTest(start=start), patch("web.api_routes.compute") as m:
                r = self.client.post("/api/compute", json={"start": start, "end": ok})
                self.assertEqual(r.status_code, 400)
                m.assert_not_called()

    def test_numeric_strings_are_converted(self):
        with patch("web.api_routes.compute") as m:
            m.return_value.top = []
            m.return_value.sensitivity = None
            self.client.post("/api/compute", json={"start": ["37.5", "127"], "end": [37.6, 127.1]})
            self.assertEqual(m.call_args.kwargs["start"], (37.5, 127.0))

    def test_dem_missing_is_reported(self):
        with patch("web.api_routes.compute", side_effect=DemCoverageError("D:/secret")):
            r = self.client.post("/api/compute", json={"start": [37.5, 127.0], "end": [37.6, 127.1]})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.get_json()["error"], "dem_unavailable")
        self.assertNotIn("secret", r.get_json()["message"])

    def test_invalid_numeric(self):
        r = self.client.post("/api/compute", json={
            "start": [37.5, 127.0], "end": [37.6, 127.1],
            "n_candidates": "abc",
        })
        self.assertEqual(r.status_code, 400)

    def test_clamps_parameters(self):
        """상한 초과 → 클램프."""
        with patch("web.api_routes.compute") as mock_compute:
            mock_compute.return_value.top = []
            mock_compute.return_value.sensitivity = None
            r = self.client.post("/api/compute", json={
                "start": [37.5, 127.0], "end": [37.6, 127.1],
                "n_candidates": 99999,
            })
            self.assertEqual(r.status_code, 200)
            call = mock_compute.call_args.kwargs
            self.assertLessEqual(call["n_candidates"], 200)

    def test_success(self):
        with (patch("web.api_routes.compute") as mock_compute,
              patch("web.api_routes.render_comparison_report", return_value="<html>")):
            mock_compute.return_value.top = [{"ID": 0, "fitness": 75.0}]
            mock_compute.return_value.sensitivity = None
            r = self.client.post("/api/compute", json={
                "start": [37.5, 127.0], "end": [37.6, 127.1],
            })
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.get_json()["result"], [{"ID": 0, "fitness": 75.0}])
            self.assertEqual(r.get_json()["report"], "<html>")

    def test_line_class(self):
        body = {"start": [37.5, 127.0], "end": [37.6, 127.1]}
        with (patch("web.api_routes.compute") as mock_compute,
              patch("web.api_routes.render_comparison_report", return_value="")):
            mock_compute.return_value.top = []
            mock_compute.return_value.sensitivity = None
            r = self.client.post("/api/compute", json={**body, "line_class": "고속철도"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(mock_compute.call_args.kwargs["line_class"], "고속철도")
            for wrong in ("자기부상", None, ["고속철도"]):
                r = self.client.post("/api/compute", json={**body, "line_class": wrong})
                self.assertEqual(r.status_code, 400)
        classes = self.client.get("/api/classes").get_json()["classes"]
        self.assertEqual({c["name"]: c["speed"] for c in classes},
                         {"일반철도": 150, "도시철도": 100, "준고속철도": 250, "고속철도": 350})

    def test_design_options(self):
        body = {"start": [37.5, 127.0], "end": [37.6, 127.1]}
        with (patch("web.api_routes.compute") as mock_compute,
              patch("web.api_routes.render_comparison_report", return_value="")):
            mock_compute.return_value.top = []
            mock_compute.return_value.sensitivity = None
            self.client.post("/api/compute", json={
                **body, "station_count": 4, "platform_length": "250", "max_grade": ""})
            sent = mock_compute.call_args.kwargs
            self.assertEqual((sent["station_count"], sent["platform_length"], sent["max_grade"]),
                             (4, 250.0, None))
            for wrong in ({"station_count": 2.5}, {"max_grade": "급함"},
                          {"platform_length": True}, {"max_grade": "nan"}):
                r = self.client.post("/api/compute", json={**body, **wrong})
                self.assertEqual(r.status_code, 400, wrong)
        r = self.client.post("/api/compute", json={**body, "max_grade": 40})
        self.assertEqual(r.status_code, 400)
        self.assertIn("최급기울기", r.get_json()["message"])

    def test_vias(self):
        body = {"start": [37.5, 127.0], "end": [37.6, 127.1]}
        with (patch("web.api_routes.compute") as mock_compute,
              patch("web.api_routes.render_comparison_report", return_value="")):
            mock_compute.return_value.top = []
            mock_compute.return_value.sensitivity = None
            self.client.post("/api/compute", json={**body, "vias": [[37.55, 127.05]]})
            self.assertEqual(mock_compute.call_args.kwargs["vias"], [(37.55, 127.05)])
            for wrong in ("37.5", [37.5, 127], [["a", 1]], [[37.5, 127.0]] * 21, {"a": 1}):
                r = self.client.post("/api/compute", json={**body, "vias": wrong})
                self.assertEqual(r.status_code, 400, wrong)

    def test_station_kinds(self):
        body = {"start": [37.5, 127.0], "end": [37.6, 127.1], "vias": [[37.55, 127.05]]}
        with patch("web.api_routes.check_sites", return_value=[]) as mock_check:
            for kinds in (["지하"], ["지하", "공중", None], "지하", [["지하"], None, None], [1, None, None]):
                r = self.client.post("/api/check-stations", json={**body, "station_kinds": kinds})
                self.assertEqual(r.status_code, 400, kinds)
            r = self.client.post("/api/check-stations",
                                 json={**body, "station_kinds": ["지하", None, "고가"]})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(mock_check.call_args.kwargs["station_kinds"], ["지하", None, "고가"])

    def test_check_stations(self):
        body = {"start": [37.5, 127.0], "end": [37.6, 127.1], "vias": [[37.55, 127.05]]}
        with patch("web.api_routes.check_sites", return_value=[{"name": "시점"}]) as mock_check:
            r = self.client.post("/api/check-stations", json=body)
            self.assertEqual(r.get_json(), {"sites": [{"name": "시점"}]})
            self.assertEqual(mock_check.call_args.kwargs["vias"], [(37.55, 127.05)])
            self.assertEqual(self.client.post("/api/check-stations", json={}).status_code, 400)
        with patch("local.localentry.settings.osm_pbf", return_value=None):
            r = self.client.post("/api/check-stations", json=body)
            self.assertEqual((r.status_code, r.get_json()["error"]), (422, "osm_unavailable"))

    def test_compute_exception(self):
        with patch("web.api_routes.compute", side_effect=RuntimeError("boom")):
            r = self.client.post("/api/compute", json={
                "start": [37.5, 127.0], "end": [37.6, 127.1],
            })
            self.assertEqual(r.status_code, 500)
            self.assertEqual(r.get_json()["error"], "internal_error")


if __name__ == "__main__":
    unittest.main()
