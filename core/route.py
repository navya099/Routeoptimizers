# core/route.py
"""노선 하나. 기하는 MyAlignment 의 Alignment 가 전담한다."""
import math
from bisect import bisect_right
from dataclasses import dataclass, field, replace

import numpy as np
from myalignment.alignment import Alignment
from myalignment.enitity.arc_entity import ArcEntity
from myalignment.enitity.spiral_entity import SpiralEntity
from myalignment.profile import Profile, ProfileType
from myalignment.profile.profile_symmetric_parabola import ProfileSymmetricParabola
from myalignment.utils import CurveDirection

from core.sections import Sections
from core.standards import Standard, load_standard
from core.waypoints import guide_length


@dataclass(frozen=True)
class Curve:
    """원곡선 제원."""
    bc_sta: float
    ec_sta: float
    radius: float
    direction: CurveDirection
    cant: float = 0.0       # 설정캔트 (mm)
    spiral: float = 0.0     # 양쪽 완화곡선 길이 (m)

    @property
    def signed_radius(self) -> float:
        """BVE 규약 반경: 우향 +, 좌향 -."""
        return -self.radius if self.direction == CurveDirection.LEFT else self.radius


@dataclass(frozen=True)
class VerticalCurve:
    """종곡선 제원."""
    station: float          # 변화점 측점
    elevation: float        # 변화점 계획고 (접선 교점)
    grade_in: float
    grade_out: float
    length: float
    radius: float


def find_curves(alignment: Alignment, standard: Standard) -> list[Curve]:
    entities = list(alignment)
    out = []
    for i, e in enumerate(entities):
        if isinstance(e, ArcEntity):
            before = entities[i - 1] if i else None
            spiral = before.length if isinstance(before, SpiralEntity) else 0.0
            radius = e.geometry.radius
            out.append(Curve(e.start_station, e.end_station, radius, e.geometry.direction,
                             standard.cant(radius), spiral))
    return out


@dataclass(frozen=True)
class Route:
    """
    Alignment(평면, FG 종단, 구조물)와 chain 간격 표본.

    stations, tm_coords, wgs_coords, ground_elevs, design_elevs 는
    같은 인덱스가 같은 지점을 가리킨다.
    """
    alignment: Alignment
    stations: list[float]
    tm_coords: list[tuple[float, float]]
    wgs_coords: list[tuple[float, float]]   # (경도, 위도)
    ground_elevs: list[float]
    design_elevs: list[float]
    sections: Sections
    crossings: list[tuple[float, str]] = field(default_factory=list)   # (측점, 단가 이름)
    standard: Standard = field(default_factory=load_standard)
    vias: tuple[tuple[float, float], ...] = ()       # 지정 정거장 (TM)
    via_stations: tuple[float, ...] = ()             # 그 측점

    @property
    def direct_distance(self) -> float:
        """시점, 지정 정거장, 종점을 잇는 직선거리 (m)."""
        return guide_length([self.tm_coords[0], *self.vias, self.tm_coords[-1]])

    def alignment_with_ground(self) -> Alignment:
        """지반 종단(EG)까지 갖춘 alignment. 외부로 내보낼 때 쓴다."""
        ground = Profile.from_points(list(zip(self.stations, self.ground_elevs)),
                                     name="EG", profile_type=ProfileType.EG)
        return replace(self.alignment, profiles=(ground, *self.alignment.profiles))

    def wgs_at(self, station: float) -> tuple[float, float]:
        """측점의 (경도, 위도)."""
        lon, lat = (float(np.interp(station, self.stations, v)) for v in zip(*self.wgs_coords))
        return lon, lat

    def section_index(self, station: float) -> int:
        """측점이 속한 구간."""
        i = bisect_right(self.stations, station) - 1
        return min(max(i, 0), len(self.sections.kind) - 1)

    def section_kind_at(self, station: float) -> int:
        return int(self.sections.kind[self.section_index(station)])

    @property
    def curves(self) -> list[Curve]:
        return find_curves(self.alignment, self.standard)

    @property
    def radii(self) -> list[float]:
        return [c.radius for c in self.curves]

    @property
    def pvis(self) -> list[tuple[float, float]]:
        """계획고 변화점 (측점, 표고). 종곡선이 있으면 접선의 교점."""
        entities = list(self.alignment.fg_profile.entities)
        points = [(entities[0].start_station, entities[0].start_elevation)]
        for i, e in enumerate(entities):
            if isinstance(e, ProfileSymmetricParabola):
                points.append((e.pvi_station, e.pvi_elevation))
            elif i and not isinstance(entities[i - 1], ProfileSymmetricParabola):
                points.append((e.start_station, e.start_elevation))
        return [*points, (entities[-1].end_station, entities[-1].end_elevation)]

    @property
    def grades(self) -> list[tuple[float, float]]:
        """변화점 사이의 (시작 측점, 기울기)."""
        pvis = self.pvis
        return [(a[0], (b[1] - a[1]) / (b[0] - a[0])) for a, b in zip(pvis, pvis[1:])]

    @property
    def vertical_curves(self) -> list[VerticalCurve]:
        out = []
        for e in self.alignment.fg_profile.entities:
            if isinstance(e, ProfileSymmetricParabola):
                a, b = e.grade_at(e.start_station), e.grade_at(e.end_station)
                out.append(VerticalCurve(e.pvi_station, e.pvi_elevation, a, b, e.length,
                                         e.length / abs(b - a)))
        return out

    def curve_pieces(self, interval: float = 25.0) -> list[Curve]:
        """완화곡선을 interval 마다 반경과 캔트가 계단식으로 바뀌는 원곡선으로 나눈 목록 (BVE 용)."""
        out = []
        for c in self.curves:
            n = math.ceil(c.spiral / interval - 1e-9)
            step = c.spiral / n if n else 0.0
            share = [(k + 0.5) / n for k in range(n)]
            entry = [replace(c, bc_sta=c.bc_sta - c.spiral + k * step,
                             ec_sta=c.bc_sta - c.spiral + (k + 1) * step,
                             radius=c.radius / f, cant=c.cant * f, spiral=0.0)
                     for k, f in enumerate(share)]
            exit_ = [replace(c, bc_sta=c.ec_sta + k * step, ec_sta=c.ec_sta + (k + 1) * step,
                             radius=c.radius / f, cant=c.cant * f, spiral=0.0)
                     for k, f in enumerate(reversed(share))]
            out += [*entry, replace(c, spiral=0.0), *exit_]
        return out

    def grade_pieces(self, interval: float = 25.0) -> list[tuple[float, float]]:
        """종곡선을 interval 마다 바뀌는 기울기로 나눈 (시작 측점, 기울기) 목록 (BVE 용)."""
        out = []
        for e in self.alignment.fg_profile.entities:
            curved = isinstance(e, ProfileSymmetricParabola)
            n = math.ceil(e.length / interval - 1e-9) if curved else 1
            step = e.length / n
            out += [(e.start_station + k * step, e.grade_at(e.start_station + (k + 0.5) * step))
                    for k in range(n)]
        return out
