# core/profile_optimizer.py
"""
평면이 정해졌을 때 비용이 가장 적은 종단을 동적계획법으로 찾는다.

VIP 간격과 계획고 간격을 등급 기준(vip_spacing, level_step)으로 두고 (사업비 + 벌점)이 최소인 조합을
고른다. 구간 비용은 최종 평가와 같은 식을 쓰되, 이웃 구간에 걸친 규칙(짧은 구조물 정리)은
무시하고 환기구는 길이에 비례한 값으로 본다. 종곡선은 들어갈 자리만 확보하고, 접선과의
높이차(보통 수십 cm, 고속철도는 최대 4m 안팎)는 무시한다.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d

from core.overlap import overlap_length, place_vips, spiral_spans
from core.profilecreator import level_blocks
from core.sections import (
    BRIDGE, EARTH, TUNNEL, Sections,
    classify, is_box, river_excess, section_costs, section_shortfalls, shortfall_prices,
)
from core.standards import Standard
from core.stops import (
    chosen_stops, curve_dislike, kind_shortfall, platform_radius, station_costs, stop_windows,
    terminal_grounds, terminal_heights, terminal_kinds,
)

HEIGHT_RANGE = (-90.0, 60.0)  # 비용을 미리 계산해 두는 (계획고 - 지반고)
USUAL_BREAK = 0.02            # 완화곡선에서 띄울 거리를 정할 때 가정하는 기울기 변화
WRONG_KIND = 1e7              # 고른 정거장 형식이 되지 않는 높이를 피하게 하는 벌점
KIND_MARGIN = 0.5             # 형식별 높이 범위에 두는 여유 (m). 측점과 종곡선 오차
CLIMB_PRICE = 5.0             # 비용이 같으면 오르내림이 적은 종단을 고르게 한다 (백만원/m)


def optimize_profile(stations, ground, site, crossings, costs, standard: Standard,
                     height_step=2.0, curves=(), fixed=()) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Args:
        site: 구간별 SiteSamples
        crossings: [(측점, 단가 이름)]
        curves: core.route.Curve 목록. 곡선에서는 기울기를 줄이고 승강장을 피한다
        fixed: 지정 정거장의 측점. 그 자리에 승강장이 들어갈 완만한 구간을 둔다
        height_step: 비용표의 높이 간격 (m). 작을수록 여유고와 이격을 정확히 지킨다
    Returns:
        (VIP 측점, 계획고). 조건을 만족하는 종단이 없거나 노선이 너무 짧으면 None
    """
    stations, ground = np.asarray(stations, float), np.asarray(ground, float)
    c = costs.station
    spacing, level_step, max_grade = standard.vip_spacing, standard.level_step, standard.max_grade
    if stations[-1] < 4 * spacing:
        return None
    spans = spiral_spans(curves)
    room = standard.vertical_length(USUAL_BREAK) / 2
    vips = _vip_stations(stations[-1], spacing, fixed, spans, room)
    if vips is None:
        return None
    levels = np.arange(np.floor((ground.min() - c.max_depth) / level_step),
                       np.ceil((ground.max() + 40.0) / level_step) + 1) * level_step
    heights = np.arange(HEIGHT_RANGE[0], HEIGHT_RANGE[1] + height_step / 2, height_step)
    table = _interval_table(stations, ground, site, crossings, costs, heights)

    gaps = np.diff(vips)
    steps = int(max_grade * gaps.max() / level_step + 1e-9)
    shift = np.arange(-steps, steps + 1)
    rise = shift * level_step
    limits = standard.grade_limits(vips, curves)
    n_levels = len(levels)
    before = np.arange(n_levels)[:, None] - shift       # 도착 높이, 변화량 → 출발 높이
    outside = (before < 0) | (before >= n_levels)
    before = before.clip(0, n_levels - 1)

    middle = (stations[:-1] + stations[1:]) / 2
    segment = np.searchsorted(vips, middle, side="right") - 1
    mid_ground = (ground[:-1] + ground[1:]) / 2
    windows = stop_windows(stations[-1], c, fixed)
    chosen = chosen_stops(stations[-1], c, fixed)
    stop_at = [_stop_table(*pair, levels, rise, stations, mid_ground, site, costs, curves, chosen)
               for pair in zip(vips, vips[1:])]

    # best[p, z, j]: 높이 z 에 기울기 j 로 도착하는 최소 비용.
    # p 는 지금 창에서 정거장을 [아직 두지 않음, 두었음]
    n_shifts = len(shift)
    first, final = terminal_kinds(c)
    first_ground, final_ground = terminal_grounds(stations, ground, c)
    best = np.full((2, n_levels, n_shifts), np.inf)
    best[0] = np.where(_terminal_ok(levels, first_ground, c, first), 0.0, np.inf)[:, None]
    history = []
    last = len(vips) - 2
    columns = np.arange(n_shifts)
    for i in range(last + 1):
        inside = np.flatnonzero(segment == i)
        t = (middle[inside] - vips[i]) / gaps[i]
        z = levels[:, None, None] - rise[None, :, None] * (1 - t)       # 도착 높이 기준
        row = np.rint((z - mid_ground[inside] - heights[0]) / height_step).astype(int)
        cost = table[inside, row.clip(0, len(heights) - 1)].sum(axis=2)
        cost = cost + np.abs(rise) * CLIMB_PRICE
        grade = np.abs(rise) / gaps[i]
        cost[:, grade > limits[i] + 1e-9] = np.inf
        cost[outside] = np.inf
        level = grade <= c.max_grade + 1e-9
        if i in (0, last):                                 # 시종점 정거장
            cost = np.where(level, cost + stop_at[i], np.inf)

        # 앞 구간의 기울기 가운데 종곡선을 둘 수 있는 것만 이어진다
        if i == 0:
            from_shift = np.zeros((2, n_levels, n_shifts), int)
            reached = best
        else:
            change = np.abs(rise[None, :] / gaps[i] - rise[:, None] / gaps[i - 1])
            fits = change <= standard.max_break(min(gaps[i - 1], gaps[i])) + 1e-9
            overlap = overlap_length(vips[i], standard.vertical_lengths(change), spans)
            linked = np.where(fits, best[..., None] + overlap * standard.spiral_overlap_price(costs),
                              np.inf)       # (p, 높이, 앞 기울기, 기울기)
            from_shift = linked.argmin(axis=2)
            reached = np.take_along_axis(linked, from_shift[:, :, None], axis=2)[:, :, 0]

        center = (vips[i] + vips[i + 1]) / 2
        window = next((w for w in windows if w[0] - 1e-6 <= center <= w[1] + 1e-6), None)
        skip = reached[0][before, columns] + cost
        done = reached[1][before, columns] + cost
        place = np.full_like(cost, np.inf)
        if window is not None and i not in (0, last):
            place = np.where(level, skip + stop_at[i], np.inf)
        placed_here = place < done
        best = np.stack([skip, np.where(placed_here, place, done)])

        following = (vips[i + 1] + vips[min(i + 2, len(vips) - 1)]) / 2
        closing = window is not None and following > window[1] + 1e-6
        history.append((from_shift, placed_here, closing))
        if closing:       # 창을 나가면 정거장을 둔 경우만 남기고 다음 창을 준비
            best = np.stack([best[1], np.full_like(cost, np.inf)])

    ok = _terminal_ok(levels, final_ground, c, final)
    total = np.where(ok[:, None], best[0], np.inf)
    at, j = np.unravel_index(int(total.argmin()), total.shape)
    if not np.isfinite(total[at, j]):
        return None
    path, placed = [at], 0
    for from_shift, placed_here, closing in reversed(history):
        if closing:
            placed = 1
        if placed and placed_here[at, j]:
            placed = 0
        at = at - shift[j]
        j = from_shift[placed, at, j]
        path.append(at)
    return vips, levels[path[::-1]]


def _vip_stations(length: float, spacing: float, fixed, spans, room: float) -> np.ndarray | None:
    """
    create_profile 이 그대로 받아들이는 VIP 배치.

    사이의 변화점은 고르게 두되 완화곡선(spans)에서 room 만큼 띄운다.
    양 끝 한 간격과, 지정 정거장을 가운데 둔 한 간격은 정거장 구간이다. 자리가 없으면 None.
    """
    blocks = level_blocks(length, spacing, fixed)
    if blocks is None:
        return None
    out = [blocks[0][0]]
    for (_, a), (b, _) in zip(blocks, blocks[1:]):
        out += place_vips(a, b, spacing, spans, room).tolist()
    return np.array([*out, blocks[-1][1]])


def _terminal_ok(levels, ground, station, kind) -> np.ndarray:
    low, high = terminal_heights(station, kind)
    if low == high:
        step = levels[1] - levels[0]
        return np.abs(levels - ground - low) <= step / 2 + 1e-9
    return (levels >= ground + low) & (levels <= ground + high)


def height_table(length, ground, site, costs, heights, guard=0) -> tuple[np.ndarray, np.ndarray]:
    """
    (구간, 지반에서의 높이) 별 (사업비 + 벌점, 형식). 환기구는 길이에 비례한다고 본다.

    Args:
        heights: 모든 구간에 공통인 높이들, 또는 (구간, m) 별 높이
        guard: 위아래로 이만큼의 칸까지 본 가장 큰 벌점을 매긴다. 높이를 칸에 맞추고 종곡선을 넣으면서
            생기는 오차 때문에, 한도에 딱 붙인 종단이 몇십 cm 모자라게 되는 것을 막는다
    """
    n = len(length)
    height = np.broadcast_to(heights, (n, np.shape(heights)[-1]))
    m = height.shape[1]
    index, height = np.repeat(np.arange(n), m), height.ravel()
    samples, length = site.repeat(m), np.asarray(length)[index]
    s = Sections(length, height, np.asarray(ground)[index] + height,
                 classify(length, height, samples, costs), samples)
    total = sum(section_costs(s, costs).values())
    prices = shortfall_prices(costs)
    penalty = sum(amount * prices[name] for name, amount in section_shortfalls(s, costs).items())
    if guard:
        penalty = maximum_filter1d(penalty.reshape(n, m), 2 * guard + 1, axis=1, mode="nearest").ravel()
    total = total + penalty * length
    natm = (s.kind == TUNNEL) & ~is_box(height, costs)
    total = total + natm * length * costs.tunnel.ventilation / costs.tunnel.ventilation_spacing
    return total.reshape(n, m), s.kind.reshape(n, m)


def _interval_table(stations, ground, site, crossings, costs, heights) -> np.ndarray:
    length = np.diff(stations)
    table, kind = height_table(length, (ground[:-1] + ground[1:]) / 2, site, costs, heights,
                               guard=1)
    for sta, name in crossings:
        i = min(int(np.searchsorted(stations, sta, side="right")) - 1, len(length) - 1)
        table[i] += (kind[i] == EARTH) * getattr(costs.crossing, name)
    for i, j, excess in river_excess(site.water, length, site, costs):
        share = excess / length[i:j].sum() * length[i:j, None]
        table[i:j] += (kind[i:j] == BRIDGE) * share * costs.constraint.along_river_penalty
    return table


def _stop_table(a, b, levels, rise, stations, ground, site, costs, curves,
                chosen=()) -> np.ndarray:
    """VIP a~b 가운데(시종점은 노선 끝)에 정거장을 둘 때의 비용 (도착 높이, 변화량)."""
    half = costs.station.platform_length / 2
    center = half if a == 0 else b - half if b == stations[-1] else (a + b) / 2
    middle = (stations[:-1] + stations[1:]) / 2
    on = np.flatnonzero(np.abs(middle - center) <= half)
    z = levels[:, None] - rise * (b - center) / (b - a)
    height = z - ground[on].mean()
    kind = next((k for at, k in chosen if abs(at - center) < 1e-6), None)
    short = kind_shortfall(kind, height, site.water[on].any(), costs.station, KIND_MARGIN)
    return (station_costs(height, np.diff(stations)[on], site.take(on), costs)
            + (short > 0) * WRONG_KIND + short * WRONG_KIND / 100
            + curve_dislike(platform_radius(center - half, center + half, curves), costs.station))
