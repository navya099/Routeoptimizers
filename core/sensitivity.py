# core/sensitivity.py
"""
단가 민감도. 이미 찾은 대안의 선형, 구조물, 정거장 위치를 그대로 두고 단가만 바꿔 사업비를 다시 계산한다.

여유고나 이격처럼 노선이 지켜야 할 조건은 바꾸지 않는다. 그런 값이 바뀌면 다시 탐색해야 한다.
"""
import copy
from dataclasses import dataclass, replace

import numpy as np

from core.evaluate import Evaluator
from core.stops import reprice_stops

SPREAD = 0.3            # 단가를 위아래로 바꾸는 비율
STEPS = 6               # 한쪽 방향을 나눠 재는 횟수. 문턱처럼 작용하는 값이 있어 양 끝만 재지 않는다
SAMPLES = 5000          # 임시값을 한꺼번에 바꿔 보는 횟수
COVERAGE = "building.assumed_coverage"


@dataclass(frozen=True)
class Factor:
    name: str
    items: tuple[str, ...]      # costs.toml 의 "표.항목". 항목이 * 면 표 전체
    provisional: bool = False   # 근거 자료가 없는 [임시] 값
    case: bool = False          # 실제 사업 사례 한 건에서 구한 값
    boundary: bool = False      # 공법이 갈리는 경계. 탐색이 종단을 여기에 맞추므로 노선을 고정하면 영향이 과장된다


FACTORS = (
    Factor("건물 보상 단가", ("building.per_m2",), True),
    Factor("시가지 가정 건폐율", (COVERAGE,), True),
    Factor("정거장 부지 폭", ("station.half_width",), True),
    Factor("지하역사 면적", ("station.underground_area",), case=True),
    Factor("NATM 최소 깊이", ("tunnel.natm_min_depth",), case=True, boundary=True),
    Factor("환기구 간격", ("tunnel.ventilation_spacing",), True),
    Factor("토공 기준 높이", ("earthwork.free_height",), True),
    Factor("입체교차 단가", ("crossing.*",), True),
    Factor("도로 이설 단가", ("road.relocation_per_m",), True),
    Factor("터널 공사비", ("per_km.tunnel", "tunnel.box", "tunnel.ventilation")),
    Factor("교량 공사비", ("per_km.bridge", "per_km.bridge_on_water")),
    Factor("토공 공사비", ("per_km.earthwork", "earthwork.cut_per_m3", "earthwork.fill_per_m3")),
    Factor("정거장 공사비", tuple(f"station.{k}" for k in (
        "surface", "elevated", "underground", "underground_short", "surface_building", "elevated_building",
        "underground_building_per_m2", "terminal_building", "communication", "cavern", "cavern_access",
        "cavern_building"))),
    Factor("궤도·시스템 공사비", ("track.*",)),
)


def scaled(costs, factor: Factor, ratio: float):
    """factor 의 값만 ratio 배로 바꾼 단가."""
    out = copy.deepcopy(costs)
    for item in factor.items:
        table_name, key = item.split(".")
        table = getattr(out, table_name)
        for k in (vars(table) if key == "*" else (key,)):
            value = getattr(table, k)
            setattr(table, k, [v * ratio for v in value] if isinstance(value, list) else value * ratio)
    return out


def cost_with(candidate, costs, site=None) -> float:
    """선형과 정거장 위치를 그대로 둔 채 단가 costs 로 계산한 총사업비 (백만원)."""
    route = candidate.route
    coverage = costs.building.assumed_coverage
    if site is not None and coverage != route.standard.costs.building.assumed_coverage:
        building = site.sample(route.tm_coords, coverage).building
        route = replace(route, sections=replace(
            route.sections, site=replace(route.sections.site, building=building)))
    stops = reprice_stops(route.stations, route.sections, costs, candidate.evaluation.stops)
    return sum(Evaluator(route.standard, costs).breakdown(route, stops).values())


def analyze(candidates, site=None) -> dict | None:
    """
    Args:
        candidates: 보고할 대안. 번호는 1 부터 이 순서다
        site: gis.site.SiteMap. 없으면 가정 건폐율의 영향은 보지 않는다
    Returns:
        json 직렬화 가능한 dict. 대안이 없으면 None
            compared: 비교한 대안 번호. 조건을 지키는 안, 없으면 전체
            leader: 지금 단가로 가장 싼 대안
            factors: 항목별 {name, provisional, source, boundary, low, high, low_leader, high_leader, switches}.
                low, high 는 SPREAD 만큼 낮추고 높일 때 대안 번호별 사업비 변화(백만원).
                어느 대안에도 1억원 넘게 영향을 주지 않는 항목은 뺀다.
                switches 는 1위가 바뀌는 지점 [{ratio, leader}]
            shares: 임시값(경계값 제외)이 모두 제각각 달라질 때 대안별로 1위가 되는 비율
            summary: 결론 문장들
    """
    numbered = [(i, c) for i, c in enumerate(candidates, start=1)]
    compared = [(i, c) for i, c in numbered if not c.evaluation.violations] or numbered
    if not compared:
        return None
    ids = [i for i, _ in compared]
    base = np.array([c.evaluation.cost for _, c in compared])
    leader = int(base.argmin())

    ratios = 1 + SPREAD * np.arange(-STEPS, STEPS + 1) / STEPS
    factors, changes = [], []
    for f in FACTORS:
        # 배율 x 대안
        change = np.array([[cost_with(c, scaled(c.route.standard.costs, f, ratio), site)
                            for _, c in compared] for ratio in ratios]) - base
        if np.abs(change).max() < 100.0:
            continue
        changes.append((f, change))
        factors.append({
            "name": f.name, "provisional": f.provisional,
            "source": "임시" if f.provisional else "사례" if f.case else "지침", "boundary": f.boundary,
            "low": dict(zip(ids, change[0].round(1).tolist())),
            "high": dict(zip(ids, change[-1].round(1).tolist())),
            "low_leader": ids[int((base + change[0]).argmin())],
            "high_leader": ids[int((base + change[-1]).argmin())],
            "switches": [s for s in (
                _switch(ratios[STEPS::-1], base + change[STEPS::-1], leader, ids),
                _switch(ratios[STEPS:], base + change[STEPS:], leader, ids)) if s],
        })
    order = sorted(range(len(factors)), key=lambda k: -np.abs(changes[k][1][[0, -1], leader]).max())
    shares = _shares(ratios, base, [c for f, c in changes if f.provisional and not f.boundary])
    out = {
        "spread": SPREAD, "compared": ids, "all_flagged": bool(compared[0][1].evaluation.violations),
        "leader": ids[leader], "factors": [factors[k] for k in order],
        "shares": dict(zip(ids, shares.round(3).tolist())),
    }
    return {**out, "summary": _summary(out)}


def _switch(ratios, totals, leader, ids) -> dict | None:
    """단가를 1 배에서 한쪽으로 바꾸는 동안 처음으로 1위가 바뀌는 지점. 잰 지점 사이는 직선으로 본다."""
    ahead = totals - totals[:, [leader]]           # 음수면 leader 보다 싸다
    for k in range(1, len(ratios)):
        if (ahead[k] < 0).any():
            with np.errstate(divide="ignore", invalid="ignore"):
                at = np.where(ahead[k] < 0, ahead[k - 1] / (ahead[k - 1] - ahead[k]), np.inf)
            j = int(at.argmin())
            return {"ratio": round(float(ratios[k - 1] + (ratios[k] - ratios[k - 1]) * at[j]), 2),
                    "leader": ids[j]}
    return None


def _shares(ratios, base, changes) -> np.ndarray:
    """항목마다 ±SPREAD 안에서 고르게, 서로 관계없이 달라질 때 대안별로 가장 싼 비율."""
    if len(base) == 1:
        return np.ones(1)
    drawn = np.random.default_rng(0).uniform(ratios[0], ratios[-1], (SAMPLES, len(changes)))
    total = np.tile(base, (SAMPLES, 1))
    for k, change in enumerate(changes):
        for j in range(len(base)):
            total[:, j] += np.interp(drawn[:, k], ratios, change[:, j])
    return np.bincount(total.argmin(axis=1), minlength=len(base)) / SAMPLES


def percent_text(share: float) -> str:
    """0 이나 전부로 오해하지 않게 적은 비율."""
    if 0 < share < 0.01:
        return "1% 미만"
    return "99% 이상" if 0.99 < share < 1 else f"{share:.0%}"


def _summary(s) -> list[str]:
    percent, first = f"±{s['spread']:.0%}", s["leader"]
    provisional = [f for f in s["factors"] if f["provisional"] and not f["boundary"]]
    out = []
    if s["all_flagged"]:
        out.append("조건을 모두 지키는 대안이 없어 위반이 있는 대안끼리 비교했다.")
    if provisional:
        top = provisional[0]
        size = max(abs(top["low"][first]), abs(top["high"][first])) / 100
        out.append(f"대안 {first}의 사업비를 가장 크게 바꾸는 임시값은 '{top['name']}'(으)로, "
                   f"{percent} 바꾸면 최대 {size:,.0f}억원 달라진다.")
    for f in s["factors"]:
        rise = max(f["low"][first], f["high"][first]) / 100
        if f["boundary"] and rise >= 1:
            out.append(f"'{f['name']}'은(는) 이 노선 그대로면 최대 {rise:,.0f}억원까지 늘지만, 노선을 다시 찾으면 "
                       "훨씬 줄어들 수 있어 따로 본다. 값이 정해지면 다시 탐색해야 한다.")
    if len(s["compared"]) == 1:
        return [*out, "비교할 대안이 하나뿐이라 순위 변화는 보지 않았다."]
    turns = [f"{f['name']} 약 {w['ratio']:.2f}배(대안 {w['leader']})" for f in provisional for w in f["switches"]]
    if turns:
        out.append(f"임시값을 하나씩 {percent} 바꾸면 다음 지점부터 가장 싼 대안이 바뀐다: {', '.join(turns)}.")
    elif provisional:
        out.append(f"임시값을 하나씩 {percent} 바꿔도 가장 싼 대안은 그대로다.")
    if provisional:
        out.append(f"임시값이 모두 {percent} 안에서 제각각 달라질 때 대안 {first}의 1위 유지 비율은 "
                   f"{percent_text(s['shares'][first])}이다.")
    return out
