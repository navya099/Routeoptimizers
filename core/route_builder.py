# core/route_builder.py
"""IP 와 반경 → Route."""
import logging
import math
from dataclasses import replace

import numpy as np
from myalignment.alignment import Alignment
from myalignment.cant.curve import CantCriticalStation, CantCurve
from myalignment.enum.spiraltype import SpiralType
from myalignment.exception.alignment_error import AlignmentError
from myalignment.profile import Profile, ProfileType
from myalignment.rail.rail_alignment import RailAlignment
from myalignment.utils import CurveDirection

from core.curveadjuster import fit_curves
from core.profilecreator import create_profile, ground_vip_stations, level_blocks
from core.profile_optimizer import optimize_profile
from core.route import Route, find_curves
from core.sections import SiteSamples, build_sections, to_structures
from core.standards import Standard, load_standard
from core.stops import held_kinds, terminal_grounds, terminal_heights, terminal_kinds
from core.waypoints import along_guide, via_stations
from xref.srtm30 import SrtmDEM30
from xref.utils.coordinate_utils import convert_coordinates

logger = logging.getLogger(__name__)


class RouteBuilder:
    def __init__(self, dem=None, chain: float = 25, site=None, costs=None,
                 standard: Standard | None = None, vias=()):
        """
        Args:
            site: gis.site.SiteMap. None 이면 지형만 고려한다.
            standard: 노선 등급 기준. 생략하면 기본 등급
            costs: 생략하면 등급의 단가
            vias: 지정 정거장의 TM 좌표. 지나는 순서대로
        """
        # get_elevations(coords) 를 가진 객체면 무엇이든 주입 가능
        self.dem = dem if dem is not None else SrtmDEM30()
        self.chain = chain
        self.site = site
        self.standard = standard or load_standard()
        self.costs = costs or self.standard.costs
        self.vias = tuple(map(tuple, vias))
        self.height_step = 2.0      # 종단 최적화의 높이 간격 (optimize_profile)

    def build(self, ip_coords, radii, vips=None) -> Route | None:
        """
        Args:
            ip_coords: BP, IP..., EP 의 TM 좌표
            radii: 중간 IP 별 희망 반경 (겹치면 줄어든다)
            vips: (진행도, 계획고) 목록. 진행도 0 과 1 은 시종점.
                생략하면 사업비가 가장 적은 종단을 찾는다
        Returns:
            곡선이나 종곡선을 배치할 수 없거나 지정 정거장을 지나지 못하면 None
        """
        alignment = self.build_alignment(ip_coords, radii, self.standard, self.vias)
        if alignment is None:
            return None

        stations = sample_stations(alignment.length, self.chain)
        points = [alignment.point_at(s) for s in stations]
        tm_coords = [(p.x, p.y) for p in points]
        fixed = via_stations(tm_coords, stations, self.vias)
        if fixed is None or (fixed and level_blocks(
                stations[-1], self.standard.vip_spacing, fixed) is None):
            return None
        wgs_coords = convert_coordinates(tm_coords, 5186, 4326)
        ground = self.dem.get_elevations(wgs_coords)

        if self.site is None:
            samples, crossings = SiteSamples.empty(len(stations) - 1), []
        else:
            samples = self.site.sample(tm_coords, self.costs.building.assumed_coverage)
            crossings = self.site.crossings(tm_coords)

        curves = find_curves(alignment, self.standard)
        if vips is None:
            found = optimize_profile(stations, ground, samples, crossings, self.costs, self.standard,
                                     height_step=self.height_step, curves=curves,
                                     fixed=fixed)
            vip_stations, vip_elevs = found or (
                ground_vip_stations(stations[-1], self.standard.vip_spacing), None)
            ends = (vip_elevs[0], vip_elevs[-1]) if found else (np.nan, np.nan)
        else:
            # 노선이 잠시 되돌아가는 곳에서도 진행도가 줄지 않게 한다
            along = np.maximum.accumulate(self.progress(tm_coords, stations, fixed))
            where, vip_elevs = np.array(vips, dtype=float).reshape(-1, 2).T
            vip_stations = np.interp(where, along, stations)
            ends = self._terminal_elevations(where, vip_elevs, stations, ground)
        vip_stations, vip_elevs = create_profile(
            stations, ground, vip_stations, vip_elevs, end_elevations=ends,
            max_grade=lambda s: self.standard.grade_limits(s, curves),
            terminal_grade=self.costs.station.max_grade,
            spacing=self.standard.vip_spacing, max_break=self.standard.max_break,
            fixed=fixed)
        profile = self._vertical_curves(vip_stations, vip_elevs)
        if profile is None:
            return None
        design = [profile.elevation_at(s) for s in stations]
        sections = build_sections(
            stations, design, ground, samples, self.costs,
            held_kinds(stations, design, ground, samples, self.costs.station, fixed))

        alignment = replace(
            alignment,
            # 지반 종단은 점이 많아 평가마다 만들지 않는다 (Route.alignment_with_ground)
            profiles=(profile,),
            structures=to_structures(stations, sections.kind),
        )
        return Route(
            alignment=alignment, stations=stations,
            tm_coords=tm_coords, wgs_coords=wgs_coords,
            ground_elevs=ground, design_elevs=design,
            sections=sections, crossings=crossings, standard=self.standard,
            vias=self.vias, via_stations=fixed,
        )

    def progress(self, tm_coords, stations, fixed) -> np.ndarray:
        """측점별 진행도. 지정 정거장이 있으면 그 사이의 연장 비율로 정한다."""
        if not fixed:
            return progress(tm_coords, tm_coords[0], tm_coords[-1])
        return along_guide(stations, stations[-1], fixed, (tm_coords[0], *self.vias, tm_coords[-1]))

    def _vertical_curves(self, stations, elevations) -> Profile | None:
        """VIP 에 종곡선을 넣은 계획 종단. 종곡선이 겹치면 None."""
        grades = np.diff(elevations) / np.diff(stations)
        lengths = [0.0, *(self.standard.vertical_length(b) for b in np.diff(grades)), 0.0]
        rows = [(float(s), float(z), length or None)
                for s, z, length in zip(stations, elevations, lengths)]
        try:
            return Profile.from_pvis(rows, name="FG", profile_type=ProfileType.FG)
        except ValueError as e:
            logger.debug("종곡선 배치 실패: %s", e)
            return None

    def _terminal_elevations(self, where, elevations, stations, ground) -> tuple[float, float]:
        """시종점 계획고 (진행도 0 과 1 의 VIP). 정하지 않았으면 nan."""
        c = self.costs.station
        ends = []
        for at_end, g, kind in zip((where <= 0, where >= 1), terminal_grounds(stations, ground, c),
                                   terminal_kinds(c)):
            low, high = terminal_heights(c, kind)
            if low == high or not at_end.any():
                ends.append(np.nan)
            else:
                ends.append(float(np.clip(
                    elevations[at_end][0], g + low, g + high)))
        return tuple(ends)

    @staticmethod
    def build_alignment(ip_coords, radii, standard: Standard, vias=()) -> RailAlignment | None:
        """완화곡선과 캔트를 갖춘 평면선형. 곡선 배치가 불가능하면 None."""
        coords, radii = drop_straight_ips(ip_coords, radii)
        adjusted, _ = fit_curves(coords, radii, standard, vias)
        if adjusted is None:
            return None
        try:
            plan = Alignment.from_pi_coords(
                coords, radii=[None, *adjusted, None],
                entry_lengths=[0.0, *(standard.spiral_length(r) for r in adjusted), 0.0],
                spiral_type=SpiralType.CubicParabola)      # 건설기준 규정 제8조 5항
        except AlignmentError as e:
            logger.debug("선형 생성 실패: %s", e)
            return None
        return RailAlignment(
            name=plan.name, entities=plan.entities, design_speed=standard.speed,
            route_type=standard.name,
            cant_curves=tuple(_cant_curve(c) for c in find_curves(plan, standard)))


def _cant_curve(curve) -> CantCurve:
    """완화곡선에서 체감하는 캔트. 바깥쪽 레일을 올린다."""
    right_minus_left = curve.cant / 1000 * (1 if curve.direction == CurveDirection.LEFT else -1)
    start, end = curve.bc_sta - curve.spiral, curve.ec_sta + curve.spiral
    points = [(start, 0.0), (curve.bc_sta, right_minus_left),
              (curve.ec_sta, right_minus_left), (end, 0.0)]
    if not curve.spiral:
        points = points[1:3]
    return CantCurve(start_station=start, end_station=end, critical_stations=tuple(
        CantCriticalStation(station=s, cant_value=v, is_full_cant=v != 0) for s, v in points))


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
