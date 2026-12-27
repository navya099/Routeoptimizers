# out/comparison_report.py
"""대안 비교 보고서. 외부 파일 없이 열리고 인쇄할 수 있는 HTML 하나로 만든다."""
import html
import logging
import math
from pathlib import Path

from core.sensitivity import percent_text
from out.excel_report import comparison_table
from gis.station_check import GOOD, form_text
from out.out_ga import COMPLIANT

logger = logging.getLogger(__name__)

# 그래프에서 묶어 보여줄 항목. 색은 이 순서로 고정된다
COST_GROUPS = {
    "터널": ["터널"], "교량": ["교량"], "토공": ["토공"], "정거장": ["정거장"],
    "궤도/시스템": ["궤도/시스템"], "보상·교차·이설": ["건물보상", "입체교차", "도로이설"],
}
_STYLE = (Path(__file__).parent / "comparison_report.css").read_text(encoding="utf-8")
_SCRIPT = (Path(__file__).parent / "comparison_report.js").read_text(encoding="utf-8")


def export_comparison_report(entries, start, end, path: Path, vias=(), sites=(),
                             sensitivity=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_comparison_report(entries, start, end, vias, sites, sensitivity),
                    encoding="utf-8")
    logger.info("대안 비교 보고서: %s", path)


def render_comparison_report(entries, start, end, vias=(), sites=(), sensitivity=None) -> str:
    """
    Args:
        entries: format_top10 출력. 조건을 지키는 안이 먼저
        start, end: (위도, 경도)
        vias: 지정 정거장의 (위도, 경도)
        sites: 정거장 부지 점검 (gis.station_check). 없으면 그 절을 뺀다
        sensitivity: 단가 민감도 (core.sensitivity.analyze). 없으면 그 절을 뺀다
    """
    point = "{0[0]:.5f}, {0[1]:.5f}".format
    through = "".join(f" · 지정 {k} {point(v)}" for k, v in enumerate(vias, start=1))
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>노선 대안 비교 보고서</title><style>{_STYLE}</style></head>
<body><main>
<h1>노선 대안 비교 보고서</h1>
<p class="sub">시점 {point(start)}{through} · 종점 {point(end)} (위도, 경도)</p>
{_standard(entries[0]["등급"])}
{_conclusion(entries)}
<h2>대안 비교</h2>{_table(entries)}
{_sites(sites)}
<h2>사업비 구성</h2>{_cost_chart(entries)}
{_sensitivity(sensitivity)}
<h2>대안별 평면과 종단</h2>{"".join(_card(e, entries) for e in entries)}
<h2>협의·보완이 필요한 구간</h2>{_violations(entries)}
<h2>전제와 한계</h2>{_NOTES}
</main><div id="tip" role="status" hidden></div><script>{_SCRIPT}</script></body></html>"""


_NOTES = """<ul>
<li>공사비는 KDI 예비타당성조사 세부지침(2021)의 2019년 표준공사비이며 VAT, 시설부대경비, 예비비, 차량기지는 빠져 있다.</li>
<li>건물 보상 단가는 가정값이다. 공시지가를 반영하면 순위가 바뀔 수 있다. "단가 민감도" 절을 함께 본다.</li>
<li>기존 지하시설의 높이는 역별 실측 심도를 보간하거나 평균 심도로 추정한 값이다.</li>
<li>하천 여유고는 계획홍수위가 아니라 지형 자료(SRTM)의 수면 높이를 기준으로 한다.</li>
<li>선형 기준은 「철도의 건설기준에 관한 규정」(국토교통부고시 제2025-244호)을 따른다. 종곡선은 완화곡선을 피해 두며, 부득이하게 겹치는 것은 콘크리트도상에서만 허용한다(제11조 5항). 자갈도상인 일반철도는 겹치면 위반으로 표시한다. 터널과 교량 단가는 200km/h 를 넘는 단면의 자료가 없어 모든 등급에 같은 값을 쓰므로, 준고속철도와 고속철도 사업비는 실제보다 적을 수 있다.</li>
<li>지도 데이터 © OpenStreetMap contributors</li></ul>"""


def _eok(million) -> str:
    return f"{million / 100:,.0f}억원"


def _number(value, digits: int) -> str:
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _status(entry) -> str:
    ok = entry["판정"] == COMPLIANT
    return f'<span class="status {"ok" if ok else "warn"}">{"✓" if ok else "⚠"} {entry["판정"]}</span>'


def _standard(c) -> str:
    designated = f' (위치 지정 {c["지정정거장수"]}개)' if c["지정정거장수"] else ""
    slow = (f' (역 앞뒤는 속도에 따라 {c["역앞뒤곡선반경"]:,.0f} m 까지)'
            if c["역앞뒤곡선반경"] < c["최소곡선반경"] else "")
    return (f'<p class="sub"><b>{c["이름"]} {c["설계속도"]} km/h</b> 기준으로만 탐색: '
            f'최소곡선반경 {c["최소곡선반경"]:,.0f} m{slow}, 최급기울기 {c["최급기울기"]:g}‰, '
            f'최소종곡선반경 {c["최소종곡선반경"]:,.0f} m, 정거장 {c["정거장수"]}개{designated}, 승강장 {c["승강장길이"]:.0f} m'
            f'{". 25‰를 넘으므로 여객전용선으로 본다" if c["여객전용"] else ""}</p>')


def _conclusion(entries) -> str:
    clean = [e for e in entries if e["판정"] == COMPLIANT]
    flagged = [e for e in entries if e["판정"] != COMPLIANT]
    if not clean:
        return ('<section class="lead"><p><b>조건을 모두 지키는 대안을 찾지 못했다.</b> '
                '모든 대안에 협의나 보완이 필요하며, 위반 구간이 가장 짧은 안을 맨 앞에 두었다. 세대 수를 늘려 다시 탐색하거나 '
                '시종점 조정을 검토한다.</p></section>')
    best = clean[0]
    cheapest = best["공사비"] <= min(e["공사비"] for e in clean)
    reason = "사업비가 가장 적다" if cheapest else "사업비와 이용객 이동시간을 합쳐 가장 유리하다"
    text = (f'<p class="hero">대안 {best["ID"]} · {_eok(best["공사비"])}</p>'
            f'<p>설정한 조건을 모두 지키는 {len(clean)}개 안 가운데 {reason}. '
            f'연장 {best["노선연장"] / 1000:.1f} km, 터널 {best["터널연장"] / 1000:.1f} km, '
            f'교량 {best["교량연장"] / 1000:.1f} km.</p>')
    cheaper = min(flagged, key=lambda e: e["공사비"], default=None)
    if cheaper and cheaper["공사비"] < best["공사비"]:
        text += (f'<p>대안 {cheaper["ID"]}은 {_eok(best["공사비"] - cheaper["공사비"])} 더 싸지만 '
                 f'{len(cheaper["위반구간"])}개 구간에서 협의·보완이 필요하다.</p>')
    return f'<section class="lead">{text}</section>'


def _table(entries) -> str:
    table = comparison_table(entries)
    head = "".join(f"<th>{c}</th>" for c in table.columns)
    rows = []
    for name, row in table.iterrows():
        if name == "판정":
            cells = "".join(f"<td>{_status(e)}</td>" for e in entries)
        else:
            cells = "".join(
                f"<td>{html.escape(_number(v, 2 if 'km' in name else 1))}</td>" for v in row)
        child = ' class="child"' if name.startswith("  ") else ""
        rows.append(f"<tr{child}><th>{html.escape(name.strip())}</th>{cells}</tr>")
    return (f'<div class="scroll"><table><thead><tr><th></th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _cost_chart(entries) -> str:
    """대안별 누적 가로 막대."""
    left, width, row = 80, 720, 34
    most = max(e["공사비"] for e in entries)
    parts = []
    for n, e in enumerate(entries):
        y, x = n * row + 6, float(left)
        parts.append(f'<text x="0" y="{y + 15}">대안 {e["ID"]}</text>')
        shown = [(i, name, sum(e["사업비내역"].get(k, 0) for k in keys))
                 for i, (name, keys) in enumerate(COST_GROUPS.items(), start=1)]
        shown = [s for s in shown if s[2] > 0]
        for i, name, value in shown:
            w = value / most * width
            tip = f'대안 {e["ID"]} {name}: {_eok(value)} ({value / e["공사비"]:.0%})'
            parts.append(_bar(x, y, max(w - 2, 0.5), i, tip, rounded=name == shown[-1][1]))
            x += w
        parts.append(f'<text class="num" x="{x + 6:.1f}" y="{y + 15}">{_eok(e["공사비"])}</text>')
    legend = "".join(f'<span><i class="s{i}"></i>{name}</span>'
                     for i, name in enumerate(COST_GROUPS, start=1))
    height = len(entries) * row + 4
    return (f'<div class="legend">{legend}</div><div class="scroll">'
            f'<svg viewBox="0 0 {left + width + 90} {height}" class="wide" role="img" '
            f'aria-label="대안별 사업비 구성">{"".join(parts)}</svg></div>')


def _sensitivity(s) -> str:
    if not s or not s["factors"]:
        return ""
    percent = f'{s["spread"]:.0%}'
    shares = ""
    if len(s["compared"]) > 1:
        shares = ('<h3>임시값이 한꺼번에 달라질 때 가장 싼 대안</h3><div class="scroll"><table class="list"><thead><tr>'
                  + "".join(f"<th>대안 {i}</th>" for i in s["compared"]) + "</tr></thead><tbody><tr>"
                  + "".join(f'<td class="num">{percent_text(s["shares"][i])}</td>' for i in s["compared"])
                  + "</tr></tbody></table></div>")
    return (f'<h2>단가 민감도</h2><section class="lead">{"".join(f"<p>{t}</p>" for t in s["summary"])}</section>'
            f'<h3 class="gap">대안 {s["leader"]}의 사업비 변화</h3>{_tornado(s)}'
            f'{_sensitivity_table(s, percent) if len(s["compared"]) > 1 else ""}{shares}'
            '<p class="sub">찾은 대안의 선형과 정거장 위치를 그대로 두고 단가만 바꾼 결과다. 단가가 다르면 탐색에서 '
            '다른 노선이 나올 수 있다. NATM 최소 깊이는 이보다 얕은 터널을 비싼 개착 공법으로 보는 경계다. 탐색이 '
            '터널 깊이를 이 값에 맞추므로 노선을 고정한 계산은 영향이 과장된다. 그래서 그래프와 1위 비율에서 뺐다. '
            '토공 기준 높이는 '
            '이 높이까지 추가 토공비가 없다고 보는 값이다. 하천 여유고와 기존 시설 이격 같은 설계 조건의 임시값은 바꾸지 않았다. '
            f'±{percent}는 모든 항목에 똑같이 준 가정이며 실제 오차 범위가 아니다. '
            '한꺼번에 바꿀 때는 항목마다 이 범위에서 고르게, 서로 관계없이 달라진다고 보았다.</p>')


def _tornado(s) -> str:
    """항목별 가로 막대. 가운데가 지금 단가다."""
    percent, first = f'{s["spread"]:.0%}', s["leader"]
    center, reach, row = 470, 230, 28
    shown = [f for f in s["factors"]
             if not f["boundary"] and max(abs(f["low"][first]), abs(f["high"][first])) >= 100]
    most = max((abs(f[side][first]) for f in shown for side in ("low", "high")), default=1.0)
    parts = []
    for n, f in enumerate(shown):
        y = n * row + 6
        mark = " (임시)" if f["provisional"] else ""
        parts.append(f'<text x="0" y="{y + 14}">{f["name"]}{mark}</text>')
        ends = {False: 0.0, True: 0.0}       # 왼쪽, 오른쪽에서 가장 먼 막대
        for side, sign, slot in (("low", "-", 1), ("high", "+", 2)):
            value = f[side][first]
            w = abs(value) / most * reach
            if w >= 0.5:
                tip = html.escape(f'{f["name"]} {sign}{percent}: {_signed(value)}')
                x = center + 1 if value > 0 else center - 1 - w
                parts.append(f'<rect class="s{slot}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="18" '
                             f'rx="2" data-tip="{tip}"/>')
            if abs(value) >= abs(ends[value > 0]):
                ends[value > 0] = value
        for right, value in ends.items():
            if abs(value) >= 50:
                x = center + (1 if right else -1) * (abs(value) / most * reach + 7)
                parts.append(f'<text class="tick" x="{x:.1f}" y="{y + 13}" '
                             f'text-anchor="{"start" if right else "end"}">{_signed(value)}</text>')
    height = len(shown) * row + 6
    parts.append(f'<line class="grid" x1="{center}" x2="{center}" y1="0" y2="{height}"/>')
    return (f'<div class="legend"><span><i class="s1"></i>{percent} 낮출 때</span>'
            f'<span><i class="s2"></i>{percent} 높일 때</span></div><div class="scroll">'
            f'<svg viewBox="0 0 {center + reach + 90} {height}" class="wide" role="img" '
            f'aria-label="단가를 바꿀 때 대안 {first}의 사업비 변화">{"".join(parts)}</svg></div>')


def _sensitivity_table(s, percent) -> str:
    def cell(leader):
        text = f"대안 {leader}"
        return f'<td class="num">{text if leader == s["leader"] else f"<b>⚠ {text}</b>"}</td>'
    rows = "".join(
        f'<tr><td>{f["name"]}</td><td>{f["source"]}{" (경계값)" if f["boundary"] else ""}</td>'
        f'{cell(f["low_leader"])}{cell(f["high_leader"])}<td>'
        + (", ".join(f'약 {w["ratio"]:.2f}배부터 대안 {w["leader"]}' for w in f["switches"]) or "-") + "</td></tr>"
        for f in s["factors"])
    return ('<h3 class="gap">가장 싼 대안이 바뀌는 지점</h3><div class="scroll"><table class="list"><thead><tr><th>항목</th>'
            f'<th>근거</th><th>{percent} 낮출 때 1위</th><th>{percent} 높일 때 1위</th><th>바뀌는 지점</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def _signed(million) -> str:
    return f"{million / 100:+,.0f}억원"


def _bar(x, y, w, slot, tip, rounded) -> str:
    h, r = 20, min(4, w) if rounded else 0
    path = (f"M{x:.1f},{y}h{w - r:.1f}q{r},0 {r},{r}v{h - 2 * r}q0,{r} {-r},{r}h{-(w - r):.1f}z")
    return f'<path class="s{slot}" d="{path}" data-tip="{html.escape(tip)}"/>'


def _card(entry, entries) -> str:
    return (f'<section class="card"><h3>대안 {entry["ID"]} · {_eok(entry["공사비"])} {_status(entry)}</h3>'
            f'<div class="pair">{_plan(entry, entries)}{_profile(entry)}</div></section>')


def _plan(entry, entries) -> str:
    """이 대안은 진하게, 나머지는 회색으로 겹친 평면도."""
    size, pad = 260, 16
    points = [p for e in entries for p in e["coords"]]
    lats, lons = zip(*points)
    shrink = math.cos(math.radians(sum(lats) / len(lats)))
    w, h = (max(lons) - min(lons)) * shrink, max(lats) - min(lats)
    scale = (size - 2 * pad) / max(w, h, 1e-9)
    dx, dy = (size - w * scale) / 2, (size - h * scale) / 2

    def xy(lat, lon):
        return ((lon - min(lons)) * shrink * scale + dx, (max(lats) - lat) * scale + dy)

    def line(e, cls):
        d = " ".join("{:.1f},{:.1f}".format(*xy(*p)) for p in _thin(e["coords"], 150))
        return f'<polyline class="{cls}" points="{d}"/>'

    others = "".join(line(e, "other") for e in entries if e is not entry)
    marks = "".join('<circle class="warnmark" cx="{:.1f}" cy="{:.1f}" r="4" data-tip="{}"/>'.format(
        *xy(v["lat"], v["lon"]), html.escape(f'{v["kind"]}: {v["detail"]}')) for v in entry["위반구간"])
    stops = "".join('<circle class="stop" cx="{:.1f}" cy="{:.1f}" r="5" data-tip="{}"/>'.format(
        *xy(s["lat"], s["lon"]), html.escape(f'{s["name"]} 정거장 ({s["kind"]}{", 지정" if s["fixed"] or s["wanted"] else ""})'))
        for s in entry["정거장목록"])
    return (f'<figure><svg viewBox="0 0 {size} {size}" class="plan" role="img" '
            f'aria-label="대안 {entry["ID"]} 평면">{others}{line(entry, "main")}{stops}{marks}</svg>'
            f'<figcaption>평면 (북쪽이 위). 회색은 다른 대안, ○ 정거장'
            f'{", ● 협의·보완 구간" if marks else ""}</figcaption></figure>')


def _profile(entry) -> str:
    """지반과 계획고. 터널과 교량 구간은 아래 띠로 표시한다."""
    left, top, w, h = 44, 8, 520, 170
    ground, design = _thin(entry["grounds"], 260), _thin(entry["fls"], 260)
    length = entry["노선연장"]
    elevations = [z for _, z in ground] + [z for _, z in design]
    step = _nice_step(max(elevations) - min(elevations))
    low = math.floor(min(elevations) / step) * step
    high = math.ceil(max(elevations) / step) * step

    def x(sta):
        return left + sta / length * w

    def y(z):
        return top + (high - z) / max(high - low, 1e-9) * h

    grid = "".join(
        f'<line class="grid" x1="{left}" x2="{left + w}" y1="{y(z):.1f}" y2="{y(z):.1f}"/>'
        f'<text class="tick" x="{left - 6}" y="{y(z) + 4:.1f}" text-anchor="end">{z:,.0f}</text>'
        for z in range(int(low), int(high) + 1, int(step)))
    base = top + h
    ground_line = " ".join(f"{x(s):.1f},{y(z):.1f}" for s, z in ground)
    design_line = " ".join(f"{x(s):.1f},{y(z):.1f}" for s, z in design)
    band = "".join(
        f'<rect class="{cls}" x="{x(a):.1f}" y="{base + 5}" width="{max((b - a) / length * w - 2, 1):.1f}" '
        f'height="8" rx="2" data-tip="{name} {a:,.0f}~{b:,.0f} m"/>'
        for name, a, b, cls in _structures(entry))
    marks = "".join(
        f'<rect class="warnmark" x="{x(v["start"]):.1f}" y="{base + 17}" '
        f'width="{max(v["length"] / length * w, 4):.1f}" height="6" rx="2" '
        f'data-tip="{html.escape(v["kind"])} {v["start"]:,.0f}~{v["end"]:,.0f} m: {html.escape(v["detail"])}"/>'
        for v in entry["위반구간"])
    km = max(1, math.ceil(length / 1000 / 8))
    ticks = "".join(f'<text class="tick" x="{x(k * 1000):.1f}" y="{base + 38}" text-anchor="middle">{k}</text>'
                    for k in range(0, int(length // 1000) + 1, km))
    return (f'<figure class="grow"><svg viewBox="0 0 {left + w + 10} {base + 44}" class="profile" '
            f'data-left="{left}" data-width="{w}" data-length="{length:.1f}" '
            f'data-ground="{_pairs(ground)}" data-design="{_pairs(design)}" role="img" '
            f'aria-label="대안 {entry["ID"]} 종단">{grid}'
            f'<polygon class="ground" points="{left},{base} {ground_line} {left + w},{base}"/>'
            f'<polyline class="groundline" points="{ground_line}"/>'
            f'<polyline class="main" points="{design_line}"/>{band}{marks}{ticks}'
            f'<line class="cross" y1="{top}" y2="{base}" visibility="hidden"/></svg>'
            f'<figcaption>종단 (표고 m, 거리 km). <i class="s1"></i>계획고 <i class="groundkey"></i>지반 '
            f'<i class="tunnel"></i>터널 <i class="bridge"></i>교량'
            f'{" <i class=warnkey></i>협의·보완" if marks else ""}</figcaption></figure>')


def _structures(entry):
    """[(이름, 시작, 끝, css 클래스)] 터널과 교량."""
    css = {"터널": "tunnel", "교량": "bridge"}
    run = None
    for sta, kind in [*zip(entry["station_list"], (c["type"] for c in entry["collections"])),
                      (entry["노선연장"], None)]:
        if run and run[0] != kind:
            yield run[0], run[1], sta, css[run[0]]
            run = None
        if run is None and kind in css:
            run = (kind, sta)


def _sites(sites) -> str:
    if not sites:
        return ""
    rows = "".join(
        f'<tr><td class="num">{s["name"]}</td>'
        f'<td><span class="status {"ok" if s["verdict"] == GOOD else "warn"}">'
        f'{"✓" if s["verdict"] == GOOD else "⚠"} {s["verdict"]}</span></td>'
        f'<td>{html.escape(". ".join(s["notes"])) or "-"}</td>'
        + "".join(
            f'<td class="num">{f"<b>{form_text(f)} (지정)</b>" if f["kind"] == s["wanted"] else form_text(f)}</td>'
            for f in s["forms"]) + "</tr>"
        for s in sites)
    return ('<h2>정거장 부지 점검</h2><div class="scroll"><table class="list"><thead><tr><th class="num">정거장</th>'
            '<th>판정</th><th>내용</th><th colspan="3">형식별 공사비 + 건물 보상비</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div><p class="sub">노선 방향을 정하기 전에 승강장을 12가지 방향으로 '
            '놓아 본 결과다. 하천·호수, 보호구역, 건물, 기존 지하시설만 보며 공원, 도로, 용도지역은 보지 않는다. '
            '금액은 가장 유리한 방향의 값이고 시종점 추가 비용은 뺐다.</p>')


def _violations(entries) -> str:
    rows = [
        f'<tr><td>대안 {e["ID"]}</td><td>{html.escape(v["kind"])}</td>'
        f'<td class="num">{v["start"]:,.0f} ~ {v["end"]:,.0f}</td><td>{html.escape(v["detail"])}</td>'
        f'<td>{html.escape(v["follow_up"])}</td><td class="num">{v["lat"]:.5f}, {v["lon"]:.5f}</td></tr>'
        for e in entries for v in e["위반구간"]]
    if not rows:
        return "<p>없음</p>"
    return ('<div class="scroll"><table class="list"><thead><tr><th>대안</th><th>종류</th>'
            '<th>측점 (m)</th><th>정도</th><th>조치</th><th>위치 (위도, 경도)</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _thin(points, count: int):
    step = max(1, len(points) // count)
    out = points[::step]
    return out if out[-1] == points[-1] else [*out, points[-1]]


def _pairs(points) -> str:
    return " ".join(f"{s:.0f},{z:.1f}" for s, z in points)


def _nice_step(span: float) -> int:
    return next((s for s in (10, 20, 50, 100, 200, 500) if span / s <= 6), 1000)
