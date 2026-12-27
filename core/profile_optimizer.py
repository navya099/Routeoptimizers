# core/profile_optimizer.py
"""
평면이 정해졌을 때 비용이 가장 적은 종단을 동적계획법으로 찾는다.

VIP 를 약 500m 간격, 계획고를 LEVEL_STEP 간격으로 두고 (사업비 + 벌점)이 최소인 조합을
고른다. 구간 비용은 최종 평가와 같은 식을 쓰되, 이웃 구간에 걸친 규칙(짧은 구조물 정리)은
무시하고 환기구는 길이에 비례한 값으로 본다.
"""
import numpy as np

from core.profilecreator import MIN_COVER, MIN_VIP_DISTANCE
from core.sections import (
    BRIDGE, EARTH, TUNNEL, Sections,
    classify, is_box, river_excess, section_costs, section_shortfalls, shortfall_prices,
)
from core.stops import station_costs, stop_windows

LEVEL_STEP = 4.0              # 계획고 간격 (m). 500m 에 한 단계가 승강장 한도인 8 permil
HEIGHT_RANGE = (-90.0, 60.0)  # 비용을 미리 계산해 두는 (계획고 - 지반고)
CLIMB_PRICE = 5.0             # 비용이 같으면 오르내림이 적은 종단을 고르게 한다 (백만원/m)


def optimize_profile(stations, ground, site, crossings, costs, max_grade=0.035,
                     max_terminal_height=15.0, height_step=2.0) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Args:
        site: 구간별 SiteSamples
        crossings: [(측점, 단가 이름)]
        height_step: 비용표의 높이 간격 (m). 작을수록 여유고와 이격을 정확히 지킨다
    Returns:
        (VIP 측점, 계획고). 조건을 만족하는 종단이 없거나 노선이 너무 짧으면 None
    """
    stations, ground = np.asarray(stations, float), np.asarray(ground, float)
    c = costs.station
    if stations[-1] < 4 * MIN_VIP_DISTANCE:
        return None
    vips = _vip_stations(stations[-1])
    levels = np.arange(np.floor((ground.min() - c.max_terminal_depth) / LEVEL_STEP),
                       np.ceil((ground.max() + 40.0) / LEVEL_STEP) + 1) * LEVEL_STEP
    heights = np.arange(HEIGHT_RANGE[0], HEIGHT_RANGE[1] + height_step / 2, height_step)
    table = _interval_table(stations, ground, site, crossings, costs, heights)

    steps = int(max_grade * np.diff(vips).max() / LEVEL_STEP + 1e-9)
    shift = np.arange(-steps, steps + 1)
    rise = shift * LEVEL_STEP
    n_levels = len(levels)
    before = np.arange(n_levels)[:, None] - shift       # 도착 높이, 변화량 → 출발 높이
    outside = (before < 0) | (before >= n_levels)
    before = before.clip(0, n_levels - 1)

    middle = (stations[:-1] + stations[1:]) / 2
    segment = np.searchsorted(vips, middle, side="right") - 1
    mid_ground = (ground[:-1] + ground[1:]) / 2
    spacing = np.diff(vips)
    windows = stop_windows(stations[-1], c)
    stop_at = [_stop_table(*pair, levels, rise, stations, mid_ground, site, costs)
               for pair in zip(vips, vips[1:])]

    best = np.where(_terminal_ok(levels, ground[0], c, max_terminal_height), 0.0, np.inf)
    # 두 줄: 지금 창에서 정거장을 [아직 두지 않음, 두었음]
    best = np.stack([best, np.full(n_levels, np.inf)])
    history = []
    last = len(vips) - 2
    for i in range(last + 1):
        inside = np.flatnonzero(segment == i)
        t = (middle[inside] - vips[i]) / spacing[i]
        z = levels[:, None, None] - rise[None, :, None] * (1 - t)       # 도착 높이 기준
        row = np.rint((z - mid_ground[inside] - heights[0]) / height_step).astype(int)
        cost = table[inside, row.clip(0, len(heights) - 1)].sum(axis=2)
        cost = cost + np.abs(rise) * CLIMB_PRICE
        grade = np.abs(rise) / spacing[i]
        cost[:, grade > max_grade] = np.inf
        cost[outside] = np.inf
        level = grade <= c.max_grade + 1e-9
        if i in (0, last):                                 # 시종점 정거장
            cost = np.where(level, cost + stop_at[i], np.inf)

        center = (vips[i] + vips[i + 1]) / 2
        window = next((w for w in windows if w[0] <= center <= w[1]), None)
        skip = best[0][before] + cost
        done = best[1][before] + cost
        place = np.full_like(cost, np.inf)
        if window is not None and i not in (0, last):
            place = np.where(level, skip + stop_at[i], np.inf)
        options = np.concatenate([done, place], axis=1)
        pick = np.stack([skip.argmin(axis=1), options.argmin(axis=1)])
        rows = np.arange(n_levels)
        best = np.stack([skip[rows, pick[0]], options[rows, pick[1]]])

        following = (vips[i + 1] + vips[min(i + 2, len(vips) - 1)]) / 2
        closing = window is not None and following > window[1]
        history.append((pick, closing))
        if closing:       # 창을 나가면 정거장을 둔 경우만 남기고 다음 창을 준비
            best = np.stack([best[1], np.full(n_levels, np.inf)])

    total = np.where(_terminal_ok(levels, ground[-1], c, max_terminal_height), best[0], np.inf)
    at = int(total.argmin())
    if not np.isfinite(total[at]):
        return None
    path, placed = [at], 0
    for pick, closing in reversed(history):
        if closing:
            placed = 1
        choice = int(pick[placed, at])
        if placed and choice >= len(shift):
            placed, choice = 0, choice - len(shift)
        at -= int(shift[choice])
        path.append(at)
    return vips, levels[path[::-1]]


def _vip_stations(length: float) -> np.ndarray:
    """create_profile 이 그대로 받아들이는 VIP 배치: 양 끝 500m 는 정거장 구간."""
    inner = length - 2 * MIN_VIP_DISTANCE
    n = max(1, int(inner // MIN_VIP_DISTANCE))
    return np.concatenate([
        [0.0], np.linspace(MIN_VIP_DISTANCE, length - MIN_VIP_DISTANCE, n + 1), [length]])


def _terminal_ok(levels, ground, station, max_height) -> np.ndarray:
    if not station.underground_terminals:
        return np.abs(levels - ground - MIN_COVER) <= LEVEL_STEP / 2 + 1e-9
    return (levels >= ground - station.max_terminal_depth) & (levels <= ground + max_height)


def height_table(length, ground, site, costs, heights) -> tuple[np.ndarray, np.ndarray]:
    """
    (구간, 지반에서의 높이) 별 (사업비 + 벌점, 형식). 환기구는 길이에 비례한다고 본다.

    Args:
        heights: 모든 구간에 공통인 높이들, 또는 (구간, m) 별 높이
    """
    n = len(length)
    height = np.broadcast_to(heights, (n, np.shape(heights)[-1]))
    m = height.shape[1]
    index, height = np.repeat(np.arange(n), m), height.ravel()
    samples, length = site.take(index), np.asarray(length)[index]
    s = Sections(length, height, np.asarray(ground)[index] + height,
                 classify(length, height, samples, costs), samples)
    total = sum(section_costs(s, costs).values())
    prices = shortfall_prices(costs)
    for name, amount in section_shortfalls(s, costs).items():
        total = total + amount * length * prices[name]
    natm = (s.kind == TUNNEL) & ~is_box(height, costs)
    total = total + natm * length * costs.tunnel.ventilation / costs.tunnel.ventilation_spacing
    return total.reshape(n, m), s.kind.reshape(n, m)


def _interval_table(stations, ground, site, crossings, costs, heights) -> np.ndarray:
    length = np.diff(stations)
    table, kind = height_table(length, (ground[:-1] + ground[1:]) / 2, site, costs, heights)
    for sta, name in crossings:
        i = min(int(np.searchsorted(stations, sta, side="right")) - 1, len(length) - 1)
        table[i] += (kind[i] == EARTH) * getattr(costs.crossing, name)
    for i, j, excess in river_excess(site.water, length, site, costs):
        share = excess / length[i:j].sum() * length[i:j, None]
        table[i:j] += (kind[i:j] == BRIDGE) * share * costs.constraint.along_river_penalty
    return table


def _stop_table(a, b, levels, rise, stations, ground, site, costs) -> np.ndarray:
    """VIP a~b 가운데(시종점은 노선 끝)에 정거장을 둘 때의 비용 (도착 높이, 변화량)."""
    half = costs.station.platform_length / 2
    center = half if a == 0 else b - half if b == stations[-1] else (a + b) / 2
    middle = (stations[:-1] + stations[1:]) / 2
    on = np.flatnonzero(np.abs(middle - center) <= half)
    z = levels[:, None] - rise * (b - center) / (b - a)
    return station_costs(z - ground[on].mean(), np.diff(stations)[on], site.take(on), costs)
