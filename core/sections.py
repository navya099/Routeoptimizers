# core/sections.py
"""측점 사이 구간별 현장 조건과 노선 형식(토공/교량/터널)."""
from dataclasses import dataclass
from itertools import groupby

import numpy as np
from myalignment.structure.bridge import Bridge
from myalignment.structure.structurecollection import StructureCollection
from myalignment.structure.tunnel import Tunnel

EARTH, BRIDGE, TUNNEL = 0, 1, 2

BRIDGE_HEIGHT = 12.0         # 이보다 높은 쌓기는 교량
TUNNEL_DEPTH = 12.0          # 이보다 깊은 깎기는 터널 검토
MIN_STRUCTURE_LENGTH = 125.0
BRIDGE_HALF_WIDTH = 8.0
CELL = 10.0                  # 횡방향 표본 간격 (m)
OFFSETS = np.arange(-40.0, 41.0, CELL)


@dataclass(frozen=True)
class SiteSamples:
    """
    구간별 현장 조건. 첫 축의 길이는 (측점 수 - 1).

    building 은 (구간, OFFSETS) 별 건물 면적 비율, 나머지는 구간별 값.
    """
    water: np.ndarray        # bool
    restricted: np.ndarray   # 0~1. 보호구역, 군사시설, 분석 범위 밖
    bank: np.ndarray         # 수면 위 구간 중심에서 가장 가까운 물가까지 거리 (m)
    urban: np.ndarray        # bool. 도시부 단가를 적용할 구간
    road: np.ndarray         # 0~1. 기존 도로 위
    building: np.ndarray
    existing_low: np.ndarray    # 기존 지하시설 추정 높이의 최저/최고. 없으면 inf, -inf
    existing_high: np.ndarray

    @classmethod
    def empty(cls, n: int) -> "SiteSamples":
        return cls(
            water=np.zeros(n, bool), restricted=np.zeros(n), bank=np.zeros(n), road=np.zeros(n),
            urban=np.zeros(n, bool),
            building=np.zeros((n, len(OFFSETS))),
            existing_low=np.full(n, np.inf), existing_high=np.full(n, -np.inf))


@dataclass(frozen=True)
class Sections:
    length: np.ndarray
    height: np.ndarray       # 구간 평균 (계획고 - 지반고)
    kind: np.ndarray         # EARTH / BRIDGE / TUNNEL
    site: SiteSamples
    design: np.ndarray       # 측점별 계획고 (구간 수 + 1)

    def existing_gap(self) -> np.ndarray:
        """구간별 (계획고 - 가장 가까운 기존 지하시설 높이). 시설이 없으면 inf."""
        middle = (self.design[:-1] + self.design[1:]) / 2
        a, b = middle - self.site.existing_low, middle - self.site.existing_high
        gap = np.where(np.abs(a) <= np.abs(b), a, b)
        return np.where(np.isinf(gap), np.inf, gap)


def per_metre(price, urban) -> np.ndarray:
    """[일반부, 도시부] km 당 단가 → 구간별 m 당 단가."""
    return np.asarray(price, dtype=float)[np.asarray(urban, dtype=int)] / 1000


def earthwork_cost(length, height, urban, costs) -> np.ndarray:
    """깎기/쌓기 높이를 반영한 토공비."""
    e = costs.earthwork

    def area(h):
        return e.base_width * h + e.side_slope * h * h

    volume = np.maximum(area(np.abs(height)) - area(e.free_height), 0.0)
    per_m3 = np.where(height < 0, e.cut_per_m3, e.fill_per_m3)
    return length * (per_metre(costs.per_km.earthwork, urban) + volume * per_m3)


def is_box(height, costs) -> np.ndarray:
    """터널로 지날 때 NATM 대신 개착 BOX 가 되는 얕은 구간."""
    return -height < costs.tunnel.natm_min_depth


def tunnel_cost(length, height, urban, costs) -> np.ndarray:
    t = costs.tunnel
    box = np.asarray(t.box, dtype=float)[np.searchsorted(t.box_depths, -height)] / 1000
    return length * np.where(is_box(height, costs), box, per_metre(costs.per_km.tunnel, urban))


def bridge_cost(length, site: SiteSamples, costs) -> np.ndarray:
    return length * np.where(site.water, per_metre(costs.per_km.bridge_on_water, site.urban),
                             per_metre(costs.per_km.bridge, site.urban))


def building_cost(length, half_width, site: SiteSamples, costs) -> np.ndarray:
    """중심에서 half_width 안에 드는 건물의 보상비."""
    half_width = np.broadcast_to(half_width, length.shape)[:, None]
    left = np.clip(OFFSETS - CELL / 2, -half_width, half_width)
    right = np.clip(OFFSETS + CELL / 2, -half_width, half_width)
    return length * (site.building * (right - left)).sum(axis=1) * costs.building.per_m2


def earthwork_half_width(height, costs) -> np.ndarray:
    e = costs.earthwork
    return e.base_width / 2 + e.side_slope * np.abs(height)


def tunnel_compensation(length, height, site: SiteSamples, costs) -> np.ndarray:
    """개착 구간은 지상을 비워야 하고, NATM 구간은 지하 사용분만 보상한다."""
    return (building_cost(length, BRIDGE_HALF_WIDTH, site, costs)
            * np.where(is_box(height, costs), 1.0, costs.building.tunnel_ratio))


def build_sections(stations, design, ground, site: SiteSamples, costs) -> Sections:
    """
    - 수면 위는 반드시 교량(또는 하저터널)
    - 높은 쌓기는 교량
    - 깊은 깎기는 보상비까지 따져 터널이 토공보다 쌀 때 터널
    """
    length = np.diff(stations)
    dz = np.subtract(design, ground)
    height = (dz[:-1] + dz[1:]) / 2

    open_cut = (earthwork_cost(length, height, site.urban, costs)
                + building_cost(length, earthwork_half_width(height, costs), site, costs))
    tunnel = (tunnel_cost(length, height, site.urban, costs)
              + tunnel_compensation(length, height, site, costs))
    deep = height <= -TUNNEL_DEPTH

    kind = np.full(len(length), EARTH)
    kind[height >= BRIDGE_HEIGHT] = BRIDGE
    kind[deep & (tunnel < open_cut)] = TUNNEL
    under_river = height <= -costs.constraint.water_cover / 2
    kind[site.water] = np.where(under_river, TUNNEL, BRIDGE)[site.water]

    # 터널 사이에 짧게 낀 깎기는 이어서 터널로
    pieces = runs(kind)
    for (before, *_), (k, i, j), (after, *_) in zip(pieces, pieces[1:], pieces[2:]):
        if (k == EARTH and before == after == TUNNEL and deep[i:j].all()
                and length[i:j].sum() < MIN_STRUCTURE_LENGTH):
            kind[i:j] = TUNNEL
    for k, i, j in runs(kind):
        if (k != EARTH and not site.water[i:j].any()
                and length[i:j].sum() < MIN_STRUCTURE_LENGTH):
            kind[i:j] = EARTH
    return Sections(length, height, kind, site, np.asarray(design, dtype=float))


def to_structures(stations, kind) -> StructureCollection:
    """연속 구간을 MyAlignment 구조물로 묶는다."""
    structures = []
    counts = {BRIDGE: 0, TUNNEL: 0}
    for k, i, j in runs(kind):
        if k == EARTH:
            continue
        counts[k] += 1
        cls = Bridge if k == BRIDGE else Tunnel
        structures.append(cls.create(
            f"{cls.__name__}_{counts[k]}", float(stations[i]), float(stations[j])))
    return StructureCollection(tuple(structures))


def runs(kind) -> list[tuple[int, int, int]]:
    """같은 값이 이어지는 [(값, 시작, 끝+1)]."""
    out, i = [], 0
    for k, group in groupby(kind.tolist()):
        n = len(list(group))
        out.append((k, i, i + n))
        i += n
    return out
