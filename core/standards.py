# core/standards.py
"""노선 등급별 선형 기준 (standards.toml)."""
import copy
import math
import tomllib
from dataclasses import dataclass, replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

import settings
from core.costs import load_costs

DEFAULT_CLASS = "도시철도"
CANT_STEP = 10.0          # 설정캔트의 단위 (mm)
MIN_VERTICAL_LENGTH = 20.0      # 종곡선 최소 길이 (m). 제11조 4항
MIXED_GRADE = 0.025       # 여객화물혼용선의 최급기울기. 제10조 1항
SLOW_CANT = 110.0         # 역 앞뒤 급곡선의 설정캔트 한도 (mm). 서 있는 열차도 초과캔트를 넘지 않는다. 제7조 2항
LEGAL_GRADE = 0.035       # 여객전용선과 전기동차전용선의 최급기울기
STATION_KINDS = ("지상", "고가", "지하")
MIN_GRADE_LEVELS = 3      # 종단 탐색에서 최급기울기를 나눌 최소 단계 수


class OptionError(ValueError):
    """사용자가 고른 등급이나 설계 조건이 잘못되었다."""


@dataclass(frozen=True)
class Standard:
    """한 등급의 선형 기준. 항목 설명은 standards.toml."""
    name: str
    speed: float
    min_radius: float
    station_radius: float
    station_accel: float
    max_cant: float
    max_deficiency: float
    spiral_factor: float
    spiral_below: float
    min_element: float
    max_grade: float
    deficiency_factor: float
    vertical_radius: float
    min_break: float
    vip_spacing: float
    costs: SimpleNamespace
    emu_only: bool = False
    slab: bool = False

    def is_slow(self, radius: float) -> bool:
        """역 앞뒤에서만 쓸 수 있는, 최소곡선반경보다 급한 곡선인가."""
        return radius < self.min_radius - 1e-6

    def speed_at(self, radius: float) -> float:
        """곡선의 설계속도 (km/h). 급곡선은 캔트 한도에서 정해지는 제한속도."""
        if not self.is_slow(radius):
            return self.speed
        return min(self.speed, math.sqrt(radius * (SLOW_CANT + self.max_deficiency) / 11.8))

    def slow_reach(self, radius: float) -> float:
        """
        반경이 radius 인 급곡선을 둘 수 있는, 정거장에서의 거리 (m).

        정거장에 서는 열차가 이 거리 안에서는 어차피 곡선의 제한속도보다 느리다.
        """
        return (self.speed_at(radius) / 3.6) ** 2 / (2 * self.station_accel)

    def element_length(self, radius: float) -> float:
        """직선과 원곡선의 최소 길이 (m). 급곡선은 제한속도에 맞춘다 (제9조)."""
        return max(0.5 * self.speed_at(radius), 20.0) if self.is_slow(radius) else self.min_element

    def cant(self, radius: float) -> float:
        """
        설정캔트 (mm).

        균형캔트를 최대 설정캔트와 최대 부족캔트의 비로 나눈다. 최소곡선반경 이상이면
        둘 다 한도를 넘지 않는다.
        """
        if self.is_slow(radius):
            return SLOW_CANT
        balance = 11.8 * self.speed ** 2 / radius
        share = balance * self.max_cant / (self.max_cant + self.max_deficiency)
        return min(math.ceil(share / CANT_STEP - 1e-9) * CANT_STEP, self.max_cant)

    def deficiency(self, radius: float) -> float:
        """부족캔트 (mm). 설정캔트를 올림해 큰 반경에서는 음수(초과캔트)일 수 있다."""
        return 11.8 * self.speed_at(radius) ** 2 / radius - self.cant(radius)

    def spiral_length(self, radius: float) -> float:
        """완화곡선 길이 (m). 필요 없으면 0."""
        if radius >= self.spiral_below:
            return 0.0
        by_cant, by_deficiency = self.spiral_factor, self.deficiency_factor
        if self.is_slow(radius):
            speed = self.speed_at(radius)
            by_cant, by_deficiency = max(7.31 * speed / 1000, 0.6), 6.18 * speed / 1000
        length = max(by_cant * self.cant(radius), by_deficiency * abs(self.deficiency(radius)))
        return math.ceil(length / 5 - 1e-9) * 5.0

    def vertical_length(self, grade_break: float) -> float:
        """종곡선 길이 (m). 필요 없으면 0."""
        return float(self.vertical_lengths(grade_break))

    def vertical_lengths(self, grade_breaks) -> np.ndarray:
        change = np.abs(grade_breaks)
        return np.where(change < self.min_break - 1e-9, 0.0,
                        np.maximum(self.vertical_radius * change, MIN_VERTICAL_LENGTH))

    def spiral_overlap_price(self, costs) -> float:
        """종곡선이 완화곡선에 겹치는 길이 1m 당 벌점. 콘크리트도상은 허용되는 예외라 되도록 피하게만 한다."""
        c = costs.constraint
        return c.spiral_exception if self.slab else c.spiral_penalty

    def max_break(self, spacing):
        """변화점 간격이 spacing 일 때, 사이에 필요한 직선 길이를 남기는 기울기 변화 한도."""
        return (spacing - self._straight_grade) / self.vertical_radius

    @property
    def _straight_grade(self) -> float:
        """이웃 종곡선 사이에 남길 길이: 승강장, 그리고 같은 기울기의 최소 길이 (제10조 4항)."""
        return max(self.costs.station.platform_length, 1.5 * self.speed / 3.6)

    @property
    def level_step(self) -> float:
        """종단 탐색의 계획고 간격 (m). 완만한 노선일수록 촘촘하다."""
        climb = self.max_grade * self.vip_spacing
        return next((s for s in (4.0, 2.0, 1.0) if climb / s >= MIN_GRADE_LEVELS), 0.5)

    @property
    def passenger_only(self) -> bool:
        """긴 급기울기의 제한을 받는 여객전용선인가."""
        return not self.emu_only and self.max_grade > MIXED_GRADE + 1e-9

    def grade_limits(self, stations, curves) -> np.ndarray:
        """변화점 사이마다의 최급기울기. 곡선이 있으면 환산기울기 700/R permil 을 뺀다 (제10조 2항)."""
        limits = np.full(len(stations) - 1, self.max_grade)
        for c in curves:
            touches = ((np.asarray(stations[:-1]) < c.ec_sta + c.spiral)
                       & (np.asarray(stations[1:]) > c.bc_sta - c.spiral))
            limits[touches] = np.minimum(limits[touches], self.max_grade - 0.7 / c.radius)
        return limits

    def for_distance(self, *legs: float) -> "Standard":
        """
        정거장을 모두 둘 수 있게 종단 변화점 간격을 맞춘 기준.

        Args:
            legs: 시점, 지정 정거장, 종점 사이의 직선거리. 지정 정거장이 없으면 하나
        Raises:
            OptionError: 정거장 수가 지정한 것보다 적거나 정거장 사이가 너무 짧을 때
        """
        extra = self.costs.station.count - len(legs) - 1
        if extra < 0:
            raise OptionError(f"정거장 수는 시종점과 지정한 정거장을 합한 "
                              f"{len(legs) + 1}개 이상이어야 합니다")
        if len(self.costs.station.kinds) not in (0, len(legs) + 1):
            raise OptionError(f"정거장 형식은 시점, 지정한 정거장, 종점 순으로 {len(legs) + 1}개여야 합니다")
        if self.costs.station.count == 2:
            return self
        between = min(leg / (n + 1) for leg, n in zip(legs, spread(legs, extra)))
        shortest = 2.5 * (self._straight_grade + 0.02 * self.vertical_radius)    # 기울기 변화 20 permil 의 종곡선
        if len(legs) > 1 and min(legs) < shortest:
            raise OptionError(
                f"지정한 정거장이 이웃 정거장이나 시종점에서 {min(legs):,.0f} m 떨어져 너무 가깝습니다. "
                f"{self.name}는 {shortest:,.0f} m 이상이어야 합니다")
        if between < shortest:
            most = 1 + sum(max(1, int(leg // shortest)) for leg in legs)
            raise OptionError(
                f"정거장 간격이 너무 짧습니다. {self.name}는 이 구간에 정거장을 "
                f"{most}개까지 둘 수 있습니다 (시종점 포함)")
        return replace(self, vip_spacing=min(self.vip_spacing, between / 2.5))


def spread(legs, extra: int) -> list[int]:
    """자동으로 둘 정거장 extra 개를, 간격이 가장 긴 구간부터 나눠 준 구간별 개수."""
    counts = [0] * len(legs)
    for _ in range(max(extra, 0)):
        k = max(range(len(legs)), key=lambda i: legs[i] / (counts[i] + 1))
        counts[k] += 1
    return counts


def class_names() -> list[str]:
    return list(_tables())


def load_standard(name: str | None = None, station_count: int | None = None,
                  platform_length: float | None = None,
                  max_grade: float | None = None, kinds=None) -> Standard:
    """
    등급의 기준과 단가. 생략한 값은 등급의 기본값.

    Args:
        name: 생략하면 DEFAULT_CLASS
        station_count: 시종점을 포함한 정거장 수
        platform_length: 승강장 길이 (m)
        max_grade: 최급기울기 (소수 비율)
        kinds: 시점, 지정 정거장, 종점의 형식 (지상/고가/지하). None 인 곳은 자동
    Raises:
        OptionError: 등급이 없거나 값이 허용 범위를 벗어날 때
    """
    base = _load(name or DEFAULT_CLASS, settings.costs_file())
    kinds = tuple(k or None for k in kinds or ())
    if (station_count, platform_length, max_grade) == (None, None, None) and not any(kinds):
        return base
    costs = copy.deepcopy(base.costs)
    spacing = base.vip_spacing
    if station_count is not None:
        costs.station.count = int(_within("정거장 수", station_count, 2, 100, "개"))
    if platform_length is not None:
        length = float(_within("승강장 길이", platform_length, 50, 600, "m"))
        spacing += max(0.0, length - costs.station.platform_length)
        costs.station.platform_length = length
    if any(kinds):
        if not set(kinds) <= {None, *STATION_KINDS}:
            raise OptionError(f"정거장 형식은 {', '.join(STATION_KINDS)} 중 하나여야 합니다")
        costs.station.kinds = kinds
    if max_grade is not None:
        _within("최급기울기", round(max_grade * 1000, 6), 5, LEGAL_GRADE * 1000, "‰")
    return replace(base, costs=costs, vip_spacing=spacing,
                   max_grade=base.max_grade if max_grade is None else float(max_grade))


def _within(label: str, value, low, high, unit: str):
    if not low <= value <= high:
        raise OptionError(f"{label}는 {low:g}~{high:g}{unit} 사이여야 합니다")
    return value


@lru_cache(maxsize=1)
def _tables() -> dict:
    with open(settings.standards_file(), "rb") as f:
        return tomllib.load(f)


@lru_cache(maxsize=8)
def _load(name: str, costs_file) -> Standard:
    tables = _tables()
    if name not in tables:
        raise OptionError(f"노선 등급은 {', '.join(tables)} 중 하나여야 합니다: {name}")
    values = dict(tables[name])
    costs = copy.deepcopy(load_costs(costs_file))
    for table, items in values.pop("costs", {}).items():
        for key, value in items.items():
            if not hasattr(getattr(costs, table), key):
                raise ValueError(f"costs.toml 에 없는 항목: {table}.{key}")
            setattr(getattr(costs, table), key, value)
    return Standard(name=name, costs=costs, **values)
