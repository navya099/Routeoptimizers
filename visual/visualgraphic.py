# visual/visualgraphic.py
"""
GA 결과를 folium 지도로 시각화 (로컬 전용).

- alignments: format_top10 출력 (dict 기반)
- collections: list[dict] (station 별 구조 요약)
- map_file: 생성될 HTML 파일 경로 (로컬 전용)
"""
import html
import json
import logging
from pathlib import Path

import folium

logger = logging.getLogger(__name__)

_COLORS = ["red", "blue", "green", "orange", "purple", "darkred", "cadetblue"]
_CROSSING_COLORS = {"하천/호수": "deepskyblue", "하천": "deepskyblue", "도로": "gold", "철도": "dimgray",
                    "지하도로": "orange", "지하철도": "purple"}
_PROFILE_JS = Path(__file__).parent / "script" / "profile.js"


def visualize_routes_with_button(alignments, start, end, top_n=5, map_file="map.html"):
    if not alignments:
        logger.warning("시각화할 후보가 없습니다")
        return

    center = [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2]
    m = folium.Map(location=center, zoom_start=7)

    # 결과 HTML 이 어디에 저장되든 동작하도록 스크립트를 본문에 포함
    profile_js = _PROFILE_JS.read_text(encoding="utf-8")
    chart_div = f"""
    <canvas id="profile_canvas" style="width:100%; height:300px;"></canvas>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script>{{% raw %}}{profile_js}{{% endraw %}}</script>
    """
    m.get_root().html.add_child(folium.Element(chart_div))

    for idx, alignment in enumerate(alignments[:top_n]):
        base_color = _COLORS[idx % len(_COLORS)]

        plan_json = json.dumps(alignment.get("fls"))
        ground_json = json.dumps(alignment.get("grounds"))

        popup_html = f"""
        <b>대안 {alignment.get('ID')}</b> {alignment.get('판정', '')}<br>
        Length: {_fmt_km(alignment.get('노선연장'))} km<br>
        Cost: {_fmt_eok(alignment.get('공사비'))} <br>
        {_violation_summary(alignment.get('조건위반'))}
        Bridge Count: {alignment.get('교량갯수', 0)}<br>
        Tunnel Count: {alignment.get('터널갯수', 0)}<br>
        {_gis_summary(alignment.get('gis'))}
        <button onclick='showProfile({plan_json}, {ground_json})'>View Profile</button>
        """

        route_group = folium.FeatureGroup(name=f"대안 {alignment.get('ID')} {alignment.get('판정', '')}")

        coords = alignment.get("coords", [])
        stations = alignment.get("station_list", [])
        structures = alignment.get("collections", [])   # list[dict]

        def type_at(i: int):
            return structures[i].get("type") if 0 <= i < len(structures) else None

        def structure_at(i: int) -> dict:
            if 0 <= i < len(structures):
                return structures[i]
            return {"name": None, "length": 0.0}

        if not coords:
            route_group.add_to(m)
            continue

        segment = []
        current_type = type_at(0)

        for i, coord in enumerate(coords):
            segment.append(coord)
            next_type = type_at(i + 1) if i < len(stations) - 1 else None
            structure = structure_at(i)

            if i == len(coords) - 1 or next_type != current_type:
                if current_type == "교량":
                    seg_color, seg_weight = "pink", 12
                    seg_popup = (
                        f"노선번호:{alignment.get('ID')}<br> "
                        f"{structure.get('name')},L={structure.get('length')}m"
                    )
                elif current_type == "터널":
                    seg_color, seg_weight = "yellow", 12
                    seg_popup = (
                        f"노선번호:{alignment.get('ID')}<br> "
                        f"{structure.get('name')},L={structure.get('length')}m"
                    )
                else:
                    seg_color, seg_weight = base_color, 6
                    seg_popup = popup_html

                folium.PolyLine(
                    locations=segment,
                    color=seg_color,
                    weight=seg_weight,
                    opacity=1,
                    popup=seg_popup,
                ).add_to(route_group)

                segment = []
                current_type = next_type

        # CircleMarker
        for i, coord in enumerate(coords):
            if i % 8 == 0:
                sta = stations[i] if i < len(stations) else i
                stype = type_at(i)
                point_popup = folium.Popup(
                    f"노선번호:{alignment.get('ID')}, STA: {sta}<br>Structure: {stype}",
                    max_width=200,
                )
                folium.CircleMarker(
                    location=coord,
                    radius=3,
                    color=base_color,
                    fill=True,
                    fill_opacity=0.8,
                    popup=point_popup,
                ).add_to(route_group)

        _add_crossings(route_group, alignment.get("gis"))
        _add_stops(route_group, alignment.get("정거장목록"))
        route_group.add_to(m)

    folium.Marker(location=start, popup="Start",
                  icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(location=end, popup="End",
                  icon=folium.Icon(color="red")).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    m.save(map_file)
    logger.info("지도 시각화 파일(%s) 생성", map_file)


def _fmt_eok(cost) -> str:
    """백만원 → 억원."""
    return "-" if cost is None else f"{cost / 100:,.0f} 억원"


def _violation_summary(violations) -> str:
    return "".join(f"⚠ {k}: {v:.0f} m<br>" for k, v in (violations or {}).items())


def _gis_summary(gis) -> str:
    if not gis:
        return ""
    return (f"횡단: {len(gis['crossings'])}<br>"
            f"저촉 건물: {gis['building_count']} ({gis['building_area']:.0f} m²)<br>")


def _add_crossings(group, gis) -> None:
    """횡단 지점 표시."""
    for c in (gis or {}).get("crossings", []):
        label = html.escape(c["name"] or c["cls"])
        folium.CircleMarker(
            location=[c["lat"], c["lon"]], radius=6, color="black", weight=1,
            fill=True, fill_color=_CROSSING_COLORS.get(c["kind"], "gray"), fill_opacity=1,
            popup=folium.Popup(
                f"{c['kind']} {label}<br>STA {c['station']:.0f} m, 폭 {c['length']:.0f} m<br>"
                f"{c['structure']}, 계획고-지반고 {c['height']:.1f} m{_gap_text(c)}", max_width=250),
        ).add_to(group)


def _gap_text(crossing) -> str:
    gap = crossing.get("gap")
    return "" if gap is None else f"<br>기존 시설보다 {abs(gap):.1f} m {'위' if gap > 0 else '아래'} (추정)"


def _add_stops(group, stops) -> None:
    """정거장 표시."""
    for s in stops or []:
        folium.CircleMarker(
            location=[s["lat"], s["lon"]], radius=10, color="black", weight=3,
            fill=True, fill_color="white", fill_opacity=1,
            popup=folium.Popup(
                f"정거장 {s['name']} ({s['kind']}{', 위치 지정' if s.get('fixed') else ''}{', 형식 지정' if s.get('wanted') else ''})<br>STA {s['station']:.0f} m<br>"
                f"계획고-지반고 {s['height']:.1f} m<br>{_fmt_eok(s['cost'])}", max_width=250),
        ).add_to(group)


def _fmt_km(meters) -> str:
    return "-" if meters is None else f"{meters / 1000:.2f}"


def _fmt(v, fmt: str) -> str:
    if v is None:
        return "-"
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return str(v)
