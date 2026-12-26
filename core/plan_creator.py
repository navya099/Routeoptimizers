# core/plan_creator.py
from shapely import LineString, Point

from core.linestringprocessor import LineStringProcessor
from core.randomlinestringcreator import RandomLineStringCreator
from core.util import adjust_radius_by_angle
from xref.utils.coordinate_utils import convert_coordinates


class PlanCreator:
    """평면선형의 재료(IP 배열과 반경)를 무작위로 생성."""

    def generate_ip_linestring(self, start, end) -> tuple[LineString, list[float]]:
        """
        Args:
            start, end: (위도, 경도)
        Returns:
            IP 배열(TM)과 중간 IP 별 교각(도)
        """
        start_tm = convert_coordinates((start[1], start[0]), 4326, 5186)
        end_tm = convert_coordinates((end[1], end[0]), 4326, 5186)

        rlc = RandomLineStringCreator()
        rlc.generate_random_linestring(Point(start_tm), Point(end_tm))

        lsp = LineStringProcessor(rlc.linestring)
        lsp.process_linestring()
        return lsp.linestring, lsp.angles

    def calculate_radius_list(self, angles, min_radius=3100, max_radius=20000) -> list[float]:
        """교각(도) 별 무작위 반경."""
        return [adjust_radius_by_angle(angle, min_radius, max_radius) for angle in angles]
