# core/sections.py
"""측점 사이 구간별 현장 조건과 노선 형식(토공/교량/터널)."""
from functools import cached_property
from dataclasses import dataclass, fields
from itertools import groupby

import numpy as np
from myalignment.structure.bridge import Bridge
from myalignment.structure.structurecollection import StructureCollection
from myalignment.structure.tunnel import Tunnel

EARTH, BRIDGE, TUNNEL = 0, 1, 2
DENSE_SURFACE = "밀집 시가지 지상 통과"

BRIDGE_HEIGHT = 12.0         # 이보다 높은 쌓기는 교량
TUNNEL_DEPTH = 12.0          # 이보다 깊은 깎기는 터널 검토
MIN_STRUCTURE_LENGTH = 125.0
BRIDGE_HALF_WIDTH = 8.0
TOLERANCE = 0.1              # 여유고와 이격이 이만큼 모자란 것은 위반으로 보지 않는다 (m)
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
    dense: np.ndarray        # bool. 지상으로 새 노선을 내기 어려운 밀집 시가지
    road: np.ndarray         # 0~1. 기존 도로 위
    building: np.ndarray
    existing_low: np.ndarray    # 기존 지하시설 추정 높이의 최저/최고. 없으면 inf, -inf
    existing_high: np.ndarray
    building_row: np.ndarray | None = None   # 구간별 building 의 행. None 이면 같은 순서 (repeat)

    @classmethod
    def empty(cls, n: int) -> "SiteSamples":
        return cls(
            water=np.zeros(n, bool), restricted=np.zeros(n), bank=np.zeros(n), road=np.zeros(n),
            urban=np.zeros(n, bool), dense=np.zeros(n, bool),
            building=np.zeros((n, len(OFFSETS))),
            existing_low=np.full(n, np.inf), existing_high=np.full(n, -np.inf))

    def take(self, index) -> "SiteSamples":
        """index 번째 구간들만."""
        return SiteSamples(**{f.name: getattr(self, f.name)[index] for f in fields(self)
                              if f.name != "building_row"})

    def repeat(self, times: int) -> "SiteSamples":
        """구간마다 times 번 되풀이. 큰 building 은 베끼지 않고 행 번호로 가리킨다."""
        index = np.repeat(np.arange(len(self.water)), times)
        return SiteSamples(**{
            f.name: self.building if f.name == "building" else index
            if f.name == "building_row" else getattr(self, f.name)[index] for f in fields(self)})

    @cached_property
    def building_width(self) -> tuple[np.ndarray, np.ndarray]:
        """(중심에서의 칸별 건물 비율의 좌우 합, 그 안쪽까지 쌓은 건물 폭 m). building 의 행별."""
        middle = len(OFFSETS) // 2
        folded = self.building[:, middle:] + self.building[:, middle::-1]
        inner = np.cumsum(folded, axis=1) * CELL
        inner -= folded[:, :1] * CELL / 2             # 가운데 칸은 두 번 더해졌다
        return folded, inner


@dataclass(frozen=True)
class Sections:
    length: np.ndarray
    height: np.ndarray       # 구간 평균 (계획고 - 지반고)
    elevation: np.ndarray    # 구간 평균 계획고
    kind: np.ndarray         # EARTH / BRIDGE / TUNNEL
    site: SiteSamples
    design: np.ndarray | None = None    # 측점별 계획고 (구간 수 + 1)

    def existing_gap(self) -> np.ndarray:
        """구간별 (계획고 - 가장 가까운 기존 지하시설 높이). 시설이 없으면 inf."""
        a = self.elevation - self.site.existing_low
        b = self.elevation - self.site.existing_high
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
    # 좌우 대칭으로 접으면 폭에 대한 조각별 1차식이 된다: 안쪽 k 칸은 전부, 다음 칸은 일부
    folded, inner = site.building_width
    row = site.building_row if site.building_row is not None else np.arange(len(length))
    if np.ndim(half_width) == 0:                      # 폭이 같으면 행마다 한 번만 센다
        every = np.arange(len(folded))
        return length * _width_within(folded, inner, every, np.full(len(folded), float(half_width))
                                      )[row] * costs.building.per_m2
    return length * _width_within(folded, inner, row, half_width) * costs.building.per_m2


def _width_within(folded, inner, row, half_width) -> np.ndarray:
    """중심에서 half_width 안에 드는 건물의 폭 (m)."""
    k = np.clip(((half_width + CELL / 2) // CELL).astype(int), 0, folded.shape[1] - 1)
    partial = np.minimum(half_width - (k * CELL - CELL / 2), CELL)
    first = k == 0
    return np.where(first, folded[row, 0] * half_width,
                    inner[row, k - 1] + folded[row, k] * partial)


def earthwork_half_width(height, costs) -> np.ndarray:
    e = costs.earthwork
    return e.base_width / 2 + e.side_slope * np.abs(height)


def tunnel_compensation(length, height, site: SiteSamples, costs) -> np.ndarray:
    """개착 구간은 지상을 비워야 하고, NATM 구간은 지하 사용분만 보상한다."""
    return (building_cost(length, BRIDGE_HALF_WIDTH, site, costs)
            * np.where(is_box(height, costs), 1.0, costs.building.tunnel_ratio))


def classify(length, height, site: SiteSamples, costs) -> np.ndarray:
    """
    구간별 형식.

    - 수면 위는 반드시 교량(또는 하저터널)
    - 높은 쌓기는 교량
    - 밀집 시가지의 깊은 깎기는 덮어서 터널
    - 깊은 깎기는 보상비까지 따져 터널이 토공보다 쌀 때 터널
    """
    open_cut = (earthwork_cost(length, height, site.urban, costs)
                + building_cost(length, earthwork_half_width(height, costs), site, costs))
    tunnel = (tunnel_cost(length, height, site.urban, costs)
              + tunnel_compensation(length, height, site, costs))
    kind = np.full(len(length), EARTH)
    kind[height >= BRIDGE_HEIGHT] = BRIDGE
    kind[(height <= -TUNNEL_DEPTH) & ((tunnel < open_cut) | site.dense)] = TUNNEL
    under_river = height <= -costs.constraint.water_cover / 2
    kind[site.water] = np.where(under_river, TUNNEL, BRIDGE)[site.water]
    return kind


def section_costs(s, costs) -> dict[str, np.ndarray]:
    """구간별 공사비와 보상비 (환기구, 입체교차 제외)."""
    earth, bridge, tunnel = (s.kind == k for k in (EARTH, BRIDGE, TUNNEL))
    half_width = np.where(earth, earthwork_half_width(s.height, costs), BRIDGE_HALF_WIDTH)
    on_surface = earth | (tunnel & is_box(s.height, costs))
    return {
        "토공": earthwork_cost(s.length, s.height, s.site.urban, costs) * earth,
        "교량": bridge_cost(s.length, s.site, costs) * bridge,
        "터널": tunnel_cost(s.length, s.height, s.site.urban, costs) * tunnel,
        "건물보상": np.where(
            tunnel, tunnel_compensation(s.length, s.height, s.site, costs),
            building_cost(s.length, half_width, s.site, costs)),
        "도로이설": s.length * s.site.road * on_surface * costs.road.relocation_per_m,
    }


def section_shortfalls(s, costs) -> dict[str, np.ndarray]:
    """구간별 조건 위반 정도. 하천은 부족 높이(m), 나머지는 0~1."""
    c, u = costs.constraint, costs.underground
    tunnel = s.kind == TUNNEL
    room = np.where(tunnel, -s.height - c.water_cover, s.height - c.water_clearance)
    # 도시철도 고가는 기존 도로 위로 지날 수 있다
    over_road = bool(c.viaduct_over_road) & (s.kind == BRIDGE) & (s.site.road > 0.5)
    gap = np.abs(s.existing_gap())
    near = np.where(gap < u.clearance - TOLERANCE, 1 - gap / u.clearance, 0.0)
    return {
        "하천 여유고 부족": np.where(s.site.water & (room < -TOLERANCE), -room, 0.0),
        "기존 지하시설 저촉": np.where(s.height < -u.free_depth, near, 0.0),
        "보호구역/범위 밖 지상 통과": s.site.restricted * ~tunnel,
        DENSE_SURFACE: (s.site.dense & ~tunnel & ~s.site.water & ~over_road).astype(float),
    }


def shortfall_prices(costs) -> dict[str, float]:
    """위반 정도 1, 길이 1m 당 벌점."""
    return {
        "하천 여유고 부족": costs.constraint.water_penalty,
        "기존 지하시설 저촉": costs.underground.penalty,
        "보호구역/범위 밖 지상 통과": costs.constraint.restricted_penalty,
        DENSE_SURFACE: costs.constraint.dense_penalty,
    }


def river_excess(on_river, length, site: SiteSamples, costs) -> list[tuple[int, int, float]]:
    """하천을 따라가는 구간 [(시작, 끝+1, 한도를 넘는 길이)]."""
    c = costs.constraint
    out = []
    for on, i, j in runs(on_river):
        if on:
            allowed = max(c.free_water_length, c.max_skew_ratio * 2 * site.bank[i:j].max())
            out.append((i, j, max(0.0, float(length[i:j].sum() - allowed))))
    return out


def build_sections(stations, design, ground, site: SiteSamples, costs, held=None) -> Sections:
    """
    짧은 구조물을 정리한 구간별 형식.

    Args:
        held: 형식을 고른 정거장의 구간별 형식 (core.stops.held_kinds). 정하지 않은 구간은 -1
    """
    length = np.diff(stations)
    dz = np.subtract(design, ground)
    height = (dz[:-1] + dz[1:]) / 2

    kind = classify(length, height, site, costs)
    chosen = np.zeros(len(kind), bool) if held is None else held >= 0
    if held is not None:
        kind = np.where(chosen, held, kind)
    deep = height <= -TUNNEL_DEPTH

    # 터널 사이에 짧게 낀 깎기는 이어서 터널로
    pieces = runs(kind)
    for (before, *_), (k, i, j), (after, *_) in zip(pieces, pieces[1:], pieces[2:]):
        if (k == EARTH and not chosen[i:j].any() and before == after == TUNNEL and deep[i:j].all()
                and length[i:j].sum() < MIN_STRUCTURE_LENGTH):
            kind[i:j] = TUNNEL
    for k, i, j in runs(kind):
        if (k != EARTH and not site.water[i:j].any() and not chosen[i:j].any()
                and length[i:j].sum() < MIN_STRUCTURE_LENGTH):
            kind[i:j] = EARTH
    design = np.asarray(design, dtype=float)
    return Sections(length, height, (design[:-1] + design[1:]) / 2, kind, site, design)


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
