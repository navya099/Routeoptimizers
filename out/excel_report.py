import pandas as pd

def export_excel_report(top10, save_file, sites=(), sensitivity=None):
    # 엑셀로 저장할 때 필요한 키만 선택
    excel_keys = [
        "ID",
        "판정",
        "노선연장",
        "공사비",
        "교량갯수",
        "터널갯수",
        "곡선갯수",
        "기울기갯수",
        "최급기울기",
        "최소곡선반경"
    ]

    # top10은 그대로 두고, 엑셀용 데이터만 새로 만듦
    excel_data = [{k: entry[k] for k in excel_keys} for entry in top10]

    for row, entry in zip(excel_data, top10):
        row["공사비(백만원)"] = row.pop("공사비")
        row["조건위반"] = ", ".join(f"{k} {v:.0f}m" for k, v in entry["조건위반"].items())

    # OSM 분석을 했으면 요약 열과 상세 시트를 추가
    analyzed = [e for e in top10 if e.get("gis")]
    for row, entry in zip(excel_data, top10):
        gis = entry.get("gis")
        if gis:
            row["횡단갯수"] = len(gis["crossings"])
            row["저촉건물"] = gis["building_count"]
            row["저촉건물면적"] = round(gis["building_area"], 1)
            row["터널위건물"] = gis["building_count_tunnel"]

    with pd.ExcelWriter(save_file) as writer:
        comparison_table(top10).to_excel(writer, sheet_name="대안비교")
        _violation_sheet(top10).to_excel(writer, sheet_name="협의·보완", index=False)
        _geometry_sheet(top10, "평면곡선", PLAN_COLUMNS).to_excel(
            writer, sheet_name="평면곡선", index=False)
        _geometry_sheet(top10, "종곡선", VERTICAL_COLUMNS).to_excel(
            writer, sheet_name="종곡선", index=False)
        pd.DataFrame(excel_data).to_excel(writer, sheet_name="노선", index=False)
        pd.DataFrame([
            {"ID": e["ID"], **e["사업비내역"], "총사업비": e["공사비"]} for e in top10
        ]).to_excel(writer, sheet_name="사업비(백만원)", index=False)
        _stop_sheet(top10).to_excel(writer, sheet_name="정거장", index=False)
        if sites:
            _site_sheet(sites).to_excel(writer, sheet_name="부지점검", index=False)
        if sensitivity:
            _sensitivity_sheet(sensitivity).to_excel(writer, sheet_name="단가민감도", index=False)
        if analyzed:
            _crossing_sheet(analyzed).to_excel(writer, sheet_name="횡단", index=False)
            _encroachment_sheet(analyzed).to_excel(writer, sheet_name="통과구간", index=False)
    print("Excel 저장 완료 GA!")


def comparison_table(entries) -> pd.DataFrame:
    """대안을 열로 놓은 비교표. 금액은 억원, 길이는 km."""
    base = entries[0]["공사비"] if entries else None
    columns = {}
    for e in entries:
        gis = e.get("gis")
        columns[f"대안 {e['ID']}"] = {
            "등급": f"{e['등급']['이름']} {e['등급']['설계속도']}km/h",
            "판정": e["판정"],
            "총사업비 (억원)": round(e["공사비"] / 100),
            **{f"  {k} (억원)": round(v / 100) for k, v in e["사업비내역"].items()},
            "대안 1 대비 (억원)": round((e["공사비"] - base) / 100),
            "이용객 이동시간 (억원, 사업비 별도)": round(e["이용객이동시간"] / 100),
            "노선연장 (km)": round(e["노선연장"] / 1000, 2),
            "  토공 (km)": round(e["토공연장"] / 1000, 2),
            "  교량 (km)": round(e["교량연장"] / 1000, 2),
            "  터널 (km)": round(e["터널연장"] / 1000, 2),
            "정거장 형식": " / ".join(s["kind"] for s in e["정거장목록"]),
            "최소곡선반경 (m)": "-" if e["최소곡선반경"] is None else round(e["최소곡선반경"]),
            "최급기울기 (‰)": round(abs(e["최급기울기"]), 1),
            "완화곡선에 걸친 종곡선 (개소)": e["완화곡선겹침수"],
            "시설 횡단 (개소)": len(gis["crossings"]) if gis else "-",
            "저촉 건물 (동)": gis["building_count"] if gis else "-",
            "협의·보완 구간 (개소)": len(e["위반구간"]),
        }
    return pd.DataFrame(columns)


def _geometry_sheet(entries, key: str, columns: dict) -> pd.DataFrame:
    """노선별 곡선 제원."""
    rows = [{"ID": e["ID"], **row} for e in entries for row in e[key]]
    return pd.DataFrame(rows, columns=["ID", *columns]).rename(columns=columns).round(2)


PLAN_COLUMNS = {"start": "시작측점", "end": "끝측점", "direction": "방향", "radius": "반경(m)",
                "spiral": "완화곡선(m)", "speed": "곡선속도(km/h)", "cant": "설정캔트(mm)", "deficiency": "부족캔트(mm)"}
VERTICAL_COLUMNS = {"station": "변화점측점", "elevation": "변화점계획고(m)", "grade_in": "앞기울기(‰)",
                    "grade_out": "뒤기울기(‰)", "length": "종곡선길이(m)", "radius": "종곡선반경(m)",
                    "spiral_overlap": "완화곡선 겹침(m)"}


def _violation_sheet(entries) -> pd.DataFrame:
    columns = {"kind": "종류", "start": "시작측점", "end": "끝측점", "length": "연장",
               "detail": "정도", "follow_up": "조치", "lat": "위도", "lon": "경도"}
    rows = [{"ID": e["ID"], **v} for e in entries for v in e["위반구간"]]
    return pd.DataFrame(rows, columns=["ID", *columns]).rename(columns=columns).round(
        {"시작측점": 0, "끝측점": 0, "연장": 0, "위도": 6, "경도": 6})


def _stop_sheet(entries) -> pd.DataFrame:
    columns = {"name": "이름", "station": "측점", "kind": "형식", "fixed": "위치 지정", "wanted": "형식 지정", "height": "계획고-지반고", "radius": "곡선반경",
               "cost": "공사비(백만원)", "lat": "위도", "lon": "경도"}
    rows = [{"ID": e["ID"], **s, "fixed": "지정" if s["fixed"] or s["name"] in ("시점", "종점") else "자동",
             "wanted": s["wanted"] or "자동"}
            for e in entries for s in e["정거장목록"]]
    return pd.DataFrame(rows, columns=["ID", *columns]).rename(columns=columns).round(
        {"측점": 1, "계획고-지반고": 1, "위도": 6, "경도": 6})


def _site_sheet(sites) -> pd.DataFrame:
    return pd.DataFrame([{
        "정거장": s["name"], "형식 지정": s["wanted"] or "자동", "판정": s["verdict"], "내용": ", ".join(s["notes"]) or "-",
        **{f'{f["kind"]} (억원)': round(f["cost"] / 100) if f["free"] else "불가" for f in s["forms"]},
        "위도": round(s["lat"], 6), "경도": round(s["lon"], 6)} for s in sites])


def _sensitivity_sheet(s) -> pd.DataFrame:
    """항목별로 단가를 낮추고 높일 때 대안마다의 사업비 변화 (억원)."""
    percent = f'{s["spread"]:.0%}'
    return pd.DataFrame([{
        "항목": f["name"], "근거": f["source"] + ("(경계값)" if f["boundary"] else ""),
        **{f"대안 {i} ({sign}{percent}, 억원)": round(f[side][i] / 100, 1)
           for i in s["compared"] for sign, side in (("-", "low"), ("+", "high"))},
        f"-{percent} 때 1위": f'대안 {f["low_leader"]}', f"+{percent} 때 1위": f'대안 {f["high_leader"]}',
        "1위가 바뀌는 배율": ", ".join(f'{w["ratio"]:.2f}' for w in f["switches"]) or "-"}
        for f in s["factors"]])


def _crossing_sheet(entries) -> pd.DataFrame:
    columns = {
        "kind": "종류", "cls": "등급", "name": "이름", "station": "측점",
        "length": "횡단폭", "structure": "노선형식", "height": "계획고-지반고",
        "gap": "기존지하시설과 높이차", "lat": "위도", "lon": "경도",
    }
    rows = [{"ID": e["ID"], **c} for e in entries for c in e["gis"]["crossings"]]
    return pd.DataFrame(rows, columns=["ID", *columns]).rename(columns=columns).round(
        {"측점": 1, "횡단폭": 1, "계획고-지반고": 1, "기존지하시설과 높이차": 1, "위도": 6, "경도": 6})


def _encroachment_sheet(entries) -> pd.DataFrame:
    columns = {"kind": "종류", "cls": "등급", "name": "이름",
               "start": "시작측점", "end": "끝측점", "length": "연장"}
    rows = [{"ID": e["ID"], **c} for e in entries for c in e["gis"]["encroachments"]]
    return pd.DataFrame(rows, columns=["ID", *columns]).rename(columns=columns).round(1)
