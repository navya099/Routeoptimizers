# core/costs.py
"""사업비 단가 (costs.toml)."""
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
