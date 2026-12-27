# core/profilecreator.py
"""종단 계획고 생성."""
import numpy as np

MIN_COVER = 5.0          # 지반을 따라갈 때 계획고 - 지반고 (m)
AUTO_VIP_DISTANCE = 1000.0
MIN_VIP_DISTANCE = 500.0


def ground_vip_stations(length: float) -> np.ndarray:
    """지반을 따라가는 기본 종단의 VIP 측점. 간격은 AUTO_VIP_DISTANCE 이상."""
    return np.linspace(0.0, length, max(1, int(length // AUTO_VIP_DISTANCE)) + 1)


def create_profile(stations, ground, vip_stations, vip_elevations=None,
                   max_grade: float = 0.035, end_elevations=(np.nan, np.nan),
                   terminal_grade: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    희망 VIP 를 시공 가능한 종단으로 고친다.

    - 시종점 높이를 유지
    - MIN_VIP_DISTANCE 보다 가까운 VIP 는 제거
    - 모든 구간의 기울기를 max_grade 이내로 제한

    Args:
        stations, ground: 측점별 지반고. 첫 측점과 끝 측점이 시종점
        vip_elevations: nan 이면 지반 + MIN_COVER. 생략하면 모두 nan
        end_elevations: 시점, 종점 계획고. nan 이면 지반 + MIN_COVER
        terminal_grade: 시종점에서 첫 VIP 까지의 기울기 한도 (승강장). 짧은 노선은 무시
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

    head, tail = [(start, e[0])], [(end, e[-1])]
    level_ends = terminal_grade is not None and end - start >= 4 * MIN_VIP_DISTANCE
    if level_ends:
        a, b = start + MIN_VIP_DISTANCE, end - MIN_VIP_DISTANCE
        head.append((a, np.interp(a, s, e)))
        tail.insert(0, (b, np.interp(b, s, e)))
    for sta, elev in zip(s, e):
        if sta - head[-1][0] >= MIN_VIP_DISTANCE and tail[0][0] - sta >= MIN_VIP_DISTANCE:
            head.append((sta, elev))
    s, e = np.array(head + tail).T

    grades = np.full(len(s) - 1, max_grade)
    if level_ends:
        grades[[0, -1]] = min(terminal_grade, max_grade)
    return s, limit_grade(s, e, grades)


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
