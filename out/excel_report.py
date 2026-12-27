import pandas as pd

def export_excel_report(top10, save_file):
    # 엑셀로 저장할 때 필요한 키만 선택
    excel_keys = [
        "ID",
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
        pd.DataFrame(excel_data).to_excel(writer, sheet_name="노선", index=False)
        pd.DataFrame([
            {"ID": e["ID"], **e["사업비내역"], "총사업비": e["공사비"]} for e in top10
        ]).to_excel(writer, sheet_name="사업비(백만원)", index=False)
        _stop_sheet(top10).to_excel(writer, sheet_name="정거장", index=False)
        if analyzed:
            _crossing_sheet(analyzed).to_excel(writer, sheet_name="횡단", index=False)
            _encroachment_sheet(analyzed).to_excel(writer, sheet_name="통과구간", index=False)
    print("Excel 저장 완료 GA!")


def _stop_sheet(entries) -> pd.DataFrame:
    columns = {"name": "이름", "station": "측점", "kind": "형식", "height": "계획고-지반고",
               "cost": "공사비(백만원)", "lat": "위도", "lon": "경도"}
    rows = [{"ID": e["ID"], **s} for e in entries for s in e["정거장목록"]]
    return pd.DataFrame(rows, columns=["ID", *columns]).rename(columns=columns).round(
        {"측점": 1, "계획고-지반고": 1, "위도": 6, "경도": 6})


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
