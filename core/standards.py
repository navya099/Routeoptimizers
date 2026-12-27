# core/standards.py
"""노선 등급별 선형 기준 (standards.toml)."""
import copy
import math
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import settings
from core.costs import load_costs

DEFAULT_CLASS = "도시철도"
CANT_STEP = 10.0          # 설정캔트의 단위 (mm)
MIN_BREAK = 0.001         # 기울기 변화가 이보다 작으면 종곡선을 두지 않는다


@dataclass(frozen=True)
class Standard:
    """한 등급의 선형 기준. 항목 설명은 standards.toml."""
    name: str
    speed: float
    min_radius: float
    max_cant: float
    max_deficiency: float
    spiral_factor: float
    spiral_below: float
    min_element: float
    max_grade: float
    vertical_radius: float
    vip_spacing: float
    level_step: float
    costs: SimpleNamespace

    def cant(self, radius: float) -> float:
        """
        설정캔트 (mm).

        균형캔트를 최대 설정캔트와 최대 부족캔트의 비로 나눈다. 최소곡선반경 이상이면
        둘 다 한도를 넘지 않는다.
        """
        balance = 11.8 * self.speed ** 2 / radius
        share = balance * self.max_cant / (self.max_cant + self.max_deficiency)
        return min(math.ceil(share / CANT_STEP - 1e-9) * CANT_STEP, self.max_cant)

    def deficiency(self, radius: float) -> float:
        """부족캔트 (mm). 설정캔트를 올림해 큰 반경에서는 음수(초과캔트)일 수 있다."""
        return 11.8 * self.speed ** 2 / radius - self.cant(radius)

    def spiral_length(self, radius: float) -> float:
        """완화곡선 길이 (m). 필요 없으면 0."""
        if radius >= self.spiral_below:
            return 0.0
        return math.ceil(self.spiral_factor * self.cant(radius) / 5 - 1e-9) * 5.0

    def vertical_length(self, grade_break: float) -> float:
        """종곡선 길이 (m). 필요 없으면 0."""
        change = abs(grade_break)
        return self.vertical_radius * change if change > MIN_BREAK else 0.0

    def max_break(self, spacing):
        """변화점 간격이 spacing 일 때, 그 사이에 승강장이 들어갈 직선을 남기는 기울기 변화 한도."""
        return (spacing - self.costs.station.platform_length) / self.vertical_radius


def class_names() -> list[str]:
    return list(_tables())


def load_standard(name: str | None = None) -> Standard:
    """등급 이름의 기준과 단가. 생략하면 DEFAULT_CLASS."""
    return _load(name or DEFAULT_CLASS, settings.costs_file())


@lru_cache(maxsize=1)
def _tables() -> dict:
    with open(settings.standards_file(), "rb") as f:
        return tomllib.load(f)


@lru_cache(maxsize=8)
def _load(name: str, costs_file) -> Standard:
    tables = _tables()
    if name not in tables:
        raise ValueError(f"노선 등급은 {', '.join(tables)} 중 하나여야 합니다: {name}")
    values = dict(tables[name])
    costs = copy.deepcopy(load_costs(costs_file))
    for table, items in values.pop("costs", {}).items():
        for key, value in items.items():
            if not hasattr(getattr(costs, table), key):
                raise ValueError(f"costs.toml 에 없는 항목: {table}.{key}")
            setattr(getattr(costs, table), key, value)
    return Standard(name=name, costs=costs, **values)
