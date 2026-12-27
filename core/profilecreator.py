# core/profilecreator.py
"""종단 계획고 생성."""
import numpy as np

MIN_COVER = 5.0          # 지반을 따라갈 때 계획고 - 지반고 (m)
AUTO_VIP_DISTANCE = 1000.0
MIN_VIP_DISTANCE = 500.0


def ground_vip_stations(length: float, spacing: float = 0.0) -> np.ndarray:
    """지반을 따라가는 기본 종단의 VIP 측점. 간격은 AUTO_VIP_DISTANCE 와 spacing 이상."""
    return np.linspace(0.0, length, max(1, int(length // max(AUTO_VIP_DISTANCE, spacing))) + 1)


def create_profile(stations, ground, vip_stations, vip_elevations=None,
                   max_grade=0.035, end_elevations=(np.nan, np.nan),
                   terminal_grade: float | None = None, spacing: float = MIN_VIP_DISTANCE,
                   max_break=None, fixed=()) -> tuple[np.ndarray, np.ndarray]:
    """
    희망 VIP 를 시공 가능한 종단으로 고친다.

    - 시종점 높이를 유지
    - spacing 보다 가까운 VIP 는 제거
    - 모든 구간의 기울기를 max_grade 이내로 제한
    - 종곡선이 들어가도록 기울기 변화를 max_break 이내로 제한

    Args:
        stations, ground: 측점별 지반고. 첫 측점과 끝 측점이 시종점
        vip_elevations: nan 이면 지반 + MIN_COVER. 생략하면 모두 nan
        end_elevations: 시점, 종점 계획고. nan 이면 지반 + MIN_COVER
        max_grade: 값 하나, 또는 VIP 측점 → 구간별 값
        max_break: VIP 간격 → 기울기 변화 한도. 생략하면 제한하지 않는다
        terminal_grade: 시종점에서 첫 VIP 까지와 지정 정거장의 기울기 한도 (승강장). 짧은 노선은 무시
        fixed: 지정 정거장의 측점. 앞뒤 spacing / 2 를 한 기울기로 둔다
    Returns:
        (VIP 측점, VIP 계획고)
    """
    if len(stations) < 2:
        raise ValueError("측점이 2개 이상 필요합니다")
    start, end = float(stations[0]), float(stations[-1])
    s = np.asarray(vip_stations, dtype=float)
    e = np.full(len(s), np.nan) if vip_elevations is None else np.asarray(vip_elevations, float)

    order = np.argsort(s, kind="stable")
    s = np.concatenate([[start], s[order], [end]])
    e = np.concatenate([[end_elevations[0]], e[order], [end_elevations[1]]])
    e = np.where(np.isnan(e), np.interp(s, stations, ground) + MIN_COVER, e)

    blocks = (level_blocks(end - start, spacing, np.asarray(fixed) - start)
              if terminal_grade is not None else None)
    level_ends = blocks is not None
    if level_ends:
        blocks = [(start + a, start + b) for a, b in blocks]
    else:
        blocks = [(start, start), (end, end)]
    out = []
    for (first, a), (b, _) in zip(blocks, blocks[1:]):
        out += [first, a] if a > first else [a]
        # 정거장 구간 사이의 자유로운 VIP
        for sta in s:
            if sta - out[-1] >= spacing and b - sta >= spacing:
                out.append(float(sta))
    first, last = blocks[-1]
    out += [first, last] if last > first else [last]
    ends = e[[0, -1]]
    s, e = np.array(out), np.interp(out, s, e)
    e[[0, -1]] = ends          # 시종점에 겹친 VIP 가 있어도 정한 높이를 쓴다

    grades = max_grade(s) if callable(max_grade) else np.full(len(s) - 1, max_grade)
    if level_ends:
        level = np.searchsorted(s, [a for a, _ in blocks])
        grades[level] = np.minimum(terminal_grade, grades[level])
    e = limit_grade(s, e, grades)
    if max_break is not None and len(s) > 2:
        gaps = np.diff(s)
        e = limit_breaks(s, e, grades, max_break(np.minimum(gaps[:-1], gaps[1:])))
    return s, e


def level_blocks(length: float, spacing: float, fixed=()) -> list[tuple[float, float]] | None:
    """승강장이 놓이는 구간들: 양 끝 한 간격, 지정 정거장을 가운데 둔 한 간격. 자리가 없으면 None."""
    if length < 4 * spacing:
        return None
    blocks = [(0.0, spacing), *((f - spacing / 2, f + spacing / 2) for f in fixed),
              (length - spacing, length)]
    if any(b[0] - a[1] < spacing - 1e-6 for a, b in zip(blocks, blocks[1:])):
        return None
    return blocks


def limit_breaks(stations, elevations, max_grade, limits, rounds: int = 200) -> np.ndarray:
    """
    기울기 변화도 limits 이내로 고친 계획고.

    한도를 넘는 VIP 를 이웃을 잇는 선 쪽으로 옮기고 기울기를 다시 제한하기를 되풀이한다.
    끝내 만족하지 못할 수 있으므로 받는 쪽에서 확인해야 한다.
    """
    e = np.array(elevations, dtype=float)
    gaps = np.diff(stations)
    pull = 1 / gaps[:-1] + 1 / gaps[1:]          # 높이 1m 당 기울기 변화
    room = limits / pull * (1 - 1e-6)
    for _ in range(rounds):
        if (np.abs(np.diff(np.diff(e) / gaps)) <= limits + 1e-9).all():
            break
        for i in range(1, len(e) - 1):
            line = (e[i - 1] * gaps[i] + e[i + 1] * gaps[i - 1]) / (gaps[i - 1] + gaps[i])
            e[i] = min(max(e[i], line - room[i - 1]), line + room[i - 1])
        e = limit_grade(stations, e, max_grade)
    return e


def limit_grade(stations, elevations, max_grade) -> np.ndarray:
    """
    기울기를 max_grade 이내로 고친 계획고.

    max_grade 는 값 하나 또는 VIP 구간별 값이다.
    두 끝을 잇는 것이 가능하면 두 끝의 높이는 바뀌지 않는다.
    """
    rise = np.diff(stations) * max_grade * (1.0 - 1e-6)     # 경계 여유
    climb = np.concatenate([[0.0], np.cumsum(rise)])
    reach = np.abs(climb[:, None] - climb[None, :])     # 두 VIP 사이에 가능한 최대 고저차
    e = np.array(elevations, dtype=float)
    if abs(e[-1] - e[0]) <= reach[0, -1]:
        # 두 끝에서 닿을 수 있는 높이로 제한
        e = np.clip(e, np.maximum(e[0] - reach[0], e[-1] - reach[-1]),
                    np.minimum(e[0] + reach[0], e[-1] + reach[-1]))
    # 기울기 제한을 만족하는 가장 낮은 상계와 가장 높은 하계의 평균
    return ((e + reach).min(axis=1) + (e - reach).max(axis=1)) / 2
