from dataclasses import dataclass

from shapely.geometry import Point

from xref.utils.curvedirection import CurveDirection


@dataclass
class CurveSegment:
    bc_coord: Point
    ec_coord: Point
    center_coord: Point
    direction: CurveDirection
    bc_sta: float
    ec_sta: float
    cl: float
    tl: float
    radius: float
    ip_index: int = 0   # radius_list/angles 에서의 위치

    @property
    def signed_radius(self) -> float:
        """BVE 규약 반경: 우향 +, 좌향 -."""
        return -self.radius if self.direction == CurveDirection.LEFT else self.radius
