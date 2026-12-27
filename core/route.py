# core/route.py
"""노선 하나. 기하는 MyAlignment 의 Alignment 가 전담한다."""
from bisect import bisect_right
from dataclasses import dataclass, field, replace

import numpy as np
from myalignment.alignment import Alignment
from myalignment.enitity.arc_entity import ArcEntity
from myalignment.profile import Profile, ProfileType
from myalignment.utils import CurveDirection

from core.sections import Sections


@dataclass(frozen=True)
class Curve:
    """원곡선 제원."""
    bc_sta: float
    ec_sta: float
    radius: float
    direction: CurveDirection

    @property
    def signed_radius(self) -> float:
        """BVE 규약 반경: 우향 +, 좌향 -."""
        return -self.radius if self.direction == CurveDirection.LEFT else self.radius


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
        return [
            Curve(e.start_station, e.end_station, e.geometry.radius, e.geometry.direction)
            for e in self.alignment if isinstance(e, ArcEntity)
        ]

    @property
    def radii(self) -> list[float]:
        return [c.radius for c in self.curves]

    @property
    def pvis(self) -> list[tuple[float, float]]:
        """계획고 변화점 (측점, 표고)."""
        entities = self.alignment.fg_profile.entities
        points = [(e.start_station, e.start_elevation) for e in entities]
        return points + [(entities[-1].end_station, entities[-1].end_elevation)]

    @property
    def grades(self) -> list[tuple[float, float]]:
        """구간별 (시작 측점, 기울기)."""
        return [(e.start_station, e.grade) for e in self.alignment.fg_profile.entities]
