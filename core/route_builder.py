# core/route_builder.py
"""IP 와 반경 → Route."""
import logging
import math

from myalignment.alignment import Alignment
from myalignment.exception.alignment_error import AlignmentError
from myalignment.profile import Profile, ProfileType

from core.costs import load_costs
from core.curveadjuster import adjust_radii
from core.profilecreator import ProfileCreator
from core.route import Route
from core.sections import SiteSamples, build_sections, to_structures
from xref.srtm30 import SrtmDEM30
from xref.utils.coordinate_utils import convert_coordinates

logger = logging.getLogger(__name__)

MIN_VIP_DISTANCE = 1000


class RouteBuilder:
    def __init__(self, dem=None, chain: float = 25, site=None, costs=None):
        """
        Args:
            site: gis.site.SiteMap. None 이면 지형만 고려한다.
        """
        # get_elevations(coords) 를 가진 객체면 무엇이든 주입 가능
        self.dem = dem if dem is not None else SrtmDEM30()
        self.chain = chain
        self.site = site
        self.costs = costs or load_costs()

    def build(self, ip_coords, radii) -> Route | None:
        """
        Args:
            ip_coords: BP, IP..., EP 의 TM 좌표
            radii: 중간 IP 별 희망 반경 (겹치면 줄어든다)
        Returns:
            곡선을 배치할 수 없는 IP 배열이면 None
        """
        alignment = self.build_alignment(ip_coords, radii)
        if alignment is None:
            return None

        stations = sample_stations(alignment.length, self.chain)
        points = [alignment.point_at(s) for s in stations]
        tm_coords = [(p.x, p.y) for p in points]
        wgs_coords = convert_coordinates(tm_coords, 5186, 4326)
        ground = self.dem.get_elevations(wgs_coords)

        pc = ProfileCreator(list(zip(stations, ground)), min_cover=5.0, max_grade=0.035)
        pc.generate_longitudinal(
            num_points=max(1, int(stations[-1] / MIN_VIP_DISTANCE)),
            min_distance=MIN_VIP_DISTANCE, chain=self.chain,
        )
        if self.site is None:
            samples, crossings = SiteSamples.empty(len(stations) - 1), []
        else:
            samples = self.site.sample(tm_coords, self.costs.building.assumed_coverage)
            crossings = self.site.crossings(tm_coords)
        sections = build_sections(stations, pc.els, ground, samples, self.costs)

        alignment = Alignment(
            name=alignment.name,
            entities=alignment.entities,
            profiles=(
                Profile.from_points(pc.gl, name="EG", profile_type=ProfileType.EG),
                Profile.from_pvis(pc.profile, name="FG", profile_type=ProfileType.FG),
            ),
            structures=to_structures(stations, sections.kind),
        )
        return Route(
            alignment=alignment, stations=stations,
            tm_coords=tm_coords, wgs_coords=wgs_coords,
            ground_elevs=ground, design_elevs=pc.els,
            sections=sections, crossings=crossings,
        )

    @staticmethod
    def build_alignment(ip_coords, radii) -> Alignment | None:
        """평면선형만 생성. 곡선 배치가 불가능하면 None."""
        coords, radii = drop_straight_ips(ip_coords, radii)
        adjusted = adjust_radii(coords, radii)
        if adjusted is None:
            return None
        try:
            return Alignment.from_pi_coords(coords, radii=[None, *adjusted, None])
        except AlignmentError as e:
            logger.debug("선형 생성 실패: %s", e)
            return None


def drop_straight_ips(ip_coords, radii, tol: float = 1e-6):
    """중복점과 꺾이지 않는 IP 를 제거. 곡선을 둘 수 없는 IP 이기 때문."""
    if len(radii) != len(ip_coords) - 2:
        raise ValueError(f"길이 불일치: 반경 {len(radii)}개, 중간 IP {len(ip_coords) - 2}개")

    kept, kept_radii = [tuple(ip_coords[0])], []
    end = tuple(ip_coords[-1])
    for i, radius in enumerate(radii, start=1):
        ip = tuple(ip_coords[i])
        # 중복점을 건너뛴 다음 정점 (연속 중복 대비)
        following = next((tuple(p) for p in ip_coords[i + 1:] if math.dist(p, ip) > tol), None)
        if following is None or math.dist(kept[-1], ip) <= tol:
            continue
        turn = math.remainder(_azimuth(ip, following) - _azimuth(kept[-1], ip), math.tau)
        if abs(turn) > tol:
            kept.append(ip)
            kept_radii.append(radius)
    return [*kept, end], kept_radii


def sample_stations(length: float, interval: float) -> list[float]:
    """0, interval, 2*interval, ..., length."""
    stations = [i * interval for i in range(int(length // interval) + 1)]
    if length - stations[-1] > 1e-6:
        stations.append(length)
    return stations


def _azimuth(a, b) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])
