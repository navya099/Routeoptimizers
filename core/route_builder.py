# core/route_builder.py
"""IP 와 반경 → Route."""
import logging
import math

import numpy as np
from myalignment.alignment import Alignment
from myalignment.exception.alignment_error import AlignmentError
from myalignment.profile import Profile, ProfileType

from core.costs import load_costs
from core.curveadjuster import adjust_radii
from core.profilecreator import create_profile, ground_vip_stations
from core.profile_optimizer import optimize_profile
from core.route import Route
from core.sections import SiteSamples, build_sections, to_structures
from xref.srtm30 import SrtmDEM30
from xref.utils.coordinate_utils import convert_coordinates

logger = logging.getLogger(__name__)


MAX_TERMINAL_HEIGHT = 15.0    # 시종점 최대 높이 (m)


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
        self.height_step = 2.0      # 종단 최적화의 높이 간격 (optimize_profile)

    def build(self, ip_coords, radii, vips=None) -> Route | None:
        """
        Args:
            ip_coords: BP, IP..., EP 의 TM 좌표
            radii: 중간 IP 별 희망 반경 (겹치면 줄어든다)
            vips: (진행도, 계획고) 목록. 진행도 0 과 1 은 시종점.
                생략하면 사업비가 가장 적은 종단을 찾는다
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

        if self.site is None:
            samples, crossings = SiteSamples.empty(len(stations) - 1), []
        else:
            samples = self.site.sample(tm_coords, self.costs.building.assumed_coverage)
            crossings = self.site.crossings(tm_coords)

        if vips is None:
            found = optimize_profile(stations, ground, samples, crossings, self.costs,
                                     max_terminal_height=MAX_TERMINAL_HEIGHT,
                                     height_step=self.height_step)
            vip_stations, vip_elevs = found or (ground_vip_stations(stations[-1]), None)
            ends = (vip_elevs[0], vip_elevs[-1]) if found else (np.nan, np.nan)
        else:
            # 노선이 잠시 되돌아가는 곳에서도 진행도가 줄지 않게 한다
            along = np.maximum.accumulate(progress(tm_coords, ip_coords[0], ip_coords[-1]))
            where, vip_elevs = np.array(vips, dtype=float).reshape(-1, 2).T
            vip_stations = np.interp(where, along, stations)
            ends = self._terminal_elevations(where, vip_elevs, ground)
        vip_stations, vip_elevs = create_profile(
            stations, ground, vip_stations, vip_elevs, end_elevations=ends,
            terminal_grade=self.costs.station.max_grade)
        design = np.interp(stations, vip_stations, vip_elevs).tolist()
        sections = build_sections(stations, design, ground, samples, self.costs)

        alignment = Alignment(
            name=alignment.name,
            entities=alignment.entities,
            # 지반 종단은 점이 많아 평가마다 만들지 않는다 (Route.alignment_with_ground)
            profiles=(
                Profile.from_pvis(list(zip(vip_stations.tolist(), vip_elevs.tolist())), name="FG", profile_type=ProfileType.FG),
            ),
            structures=to_structures(stations, sections.kind),
        )
        return Route(
            alignment=alignment, stations=stations,
            tm_coords=tm_coords, wgs_coords=wgs_coords,
            ground_elevs=ground, design_elevs=design,
            sections=sections, crossings=crossings,
        )

    def _terminal_elevations(self, where, elevations, ground) -> tuple[float, float]:
        """시종점 계획고 (진행도 0 과 1 의 VIP). 정하지 않았으면 nan."""
        c = self.costs.station
        ends = []
        for at_end, g in ((where <= 0, ground[0]), (where >= 1, ground[-1])):
            if not c.underground_terminals or not at_end.any():
                ends.append(np.nan)
            else:
                ends.append(float(np.clip(
                    elevations[at_end][0], g - c.max_terminal_depth, g + MAX_TERMINAL_HEIGHT)))
        return tuple(ends)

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


def progress(points, start, end) -> np.ndarray:
    """시점→종점 축 위의 위치. 시점 0, 종점 1."""
    p, a = np.asarray(points, dtype=float), np.asarray(start, dtype=float)
    axis = np.asarray(end, dtype=float) - a
    return (p - a) @ axis / (axis @ axis)


def sample_stations(length: float, interval: float) -> list[float]:
    """0, interval, 2*interval, ..., length."""
    stations = [i * interval for i in range(int(length // interval) + 1)]
    if length - stations[-1] > 1e-6:
        stations.append(length)
    return stations


def _azimuth(a, b) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])
