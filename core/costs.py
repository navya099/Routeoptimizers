# core/costs.py
"""사업비 단가 (costs.toml)."""
import copy
import tomllib
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import settings


def load_costs(path: Path | None = None) -> SimpleNamespace:
    """단가표. 예: costs.per_km.bridge"""
    return _load(Path(path or settings.costs_file()))


@lru_cache(maxsize=4)
def _load(path: Path) -> SimpleNamespace:
    with open(path, "rb") as f:
        tables = tomllib.load(f)
    return SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in tables.items()})


def with_strict_penalties(costs, factor: float):
    """조건 위반 벌점만 factor 배로 올린 단가."""
    strict = copy.deepcopy(costs)
    for table, names in ((strict.underground, ["penalty"]),
                         (strict.station, ["grade_penalty", "curve_penalty"]),
                         (strict.constraint, [
                             "water_penalty", "along_river_penalty", "restricted_penalty",
                             "long_grade_penalty"])):
        for name in names:
            setattr(table, name, getattr(table, name) * factor)
    return strict
