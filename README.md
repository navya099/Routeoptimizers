# Routeoptimizers

시점과 종점 사이의 철도 노선 후보를 유전 알고리즘으로 탐색하고, 엑셀/지도/BVE 파일로 출력한다.

`navya099/test` 저장소의 `optimserouteexplorer/` 를 커밋 이력과 함께 분리한 저장소다.
`legacy/` 는 정식 폴더가 생기기 전의 단일 파일 버전이다.

## 설치

```
pip install -r requirements-dev.txt
```

## 실행

```
python main_local.py   # 지도 GUI (엑셀, 지도 HTML, BVE 출력)
python main_web.py     # http://127.0.0.1:5000
python -m pytest       # 테스트 (DEM 파일 불필요)
```

실행에는 SRTM 1arc 타일(`n37_e126_1arc_v3.tif` 형식)이 필요하다.

## 환경변수

| 이름 | 용도 | Windows 기본값 |
|---|---|---|
| `ROUTEOPT_DEM_DIR` | SRTM 타일 폴더 | `D:\도면\DEM\stm30m` |
| `ROUTEOPT_OSM_PBF` | OSM pbf 파일 (없으면 지형만으로 평가) | 없음 |
| `ROUTEOPT_COSTS` | 사업비 단가표 | 저장소의 `costs.toml` |
| `ROUTEOPT_BVE_INFO_DIR` | `curve_info.txt` 등 중간 파일 | `C:/Temp` |
| `ROUTEOPT_BVE_ROUTE_DIR` | BVE 루트 구문 파일 | `D:/BVE/루트/Railway/Route/연습용루트` |
| `WEB_HOST`, `WEB_PORT`, `WEB_DEBUG`, `CORS_ORIGINS` | 웹 서버 | `127.0.0.1`, `5000`, `0`, localhost |

Windows 가 아니면 폴더 기본값은 임시 폴더 아래 `routeoptimizer/` 다.

## OSM 분석

[Geofabrik](https://download.geofabrik.de/asia/south-korea.html) 의 pbf 경로를 `ROUTEOPT_OSM_PBF` 에 지정하면
하천, 도로, 철도, 건물, 보호구역을 평가에 반영하고 상위 노선의 횡단/저촉 목록을 엑셀과 지도에 표시한다.
pbf 추출은 처음 한 번만 하고 임시 폴더에 캐시한다.

지도 데이터 © OpenStreetMap contributors (ODbL).

## 평가식

적합도 = 100 x (시종점 직선 토공 노선의 사업비) / (총사업비 + 벌점). 클수록 좋고, 총사업비가 줄면 오른다.

- 총사업비: 토공(높이 반영), 교량, 터널, 궤도/시스템, 정거장, 건물보상, 입체교차, 도로이설
- 벌점: 기존 지하시설 저촉, 정거장 급기울기, 하천 여유고 부족, 하천을 따라가는 교량, 보호구역/군사시설 지상 통과, 분석 범위 이탈
- 최소 곡선반경과 최급기울기를 어기면 탈락

정거장은 시종점과 그 사이 중간 정거장(`[station] count`)이다. 중간 정거장은 등간격 위치 주변에서 공사비와
기울기 조건이 가장 유리한 곳에 두며(`core/stops.py`), 형식(지상/고가/지하)과 깊이로 공사비를 정한다.

기존 지하철과 터널의 높이는 OSM 에 없다. 서울 지하철 1~9호선은 역별 실측 심도(`data/subway_depth.csv`,
서울교통공사 역사심도정보 1~8호선 2024-11-04, 9호선 2·3단계 2026-01-31)의 선로기준(도로면~레일면, 고가는 음수)
값을 역 사이에서 보간하고(SRTM 기준 평균 오차 약 4m, `gis/subway_depth.py`),
자료가 없는 노선(9호선 1단계, 분당선, GTX, 도로터널 등)은 평균 심도로 **추정**한다(`gis/underground.py`).
역 사이는 실제 종단과 다를 수 있으므로 저촉 여부는 참고용이다.

단가와 조건은 `costs.toml` 에 있다. 공사비는 KDI 「예비타당성조사 수행을 위한 세부지침 도로·철도부문 연구」(2021. 5.)의
2019년 가격(VAT 제외)이며 항목마다 표 번호를 적었다. 시가지가 밀집한 곳은 도시부 단가를, 계획고가 20m 보다 얕은
터널은 개착 BOX 단가를 쓴다. 시설부대경비, 예비비, 차량기지는 포함하지 않는다.
**`[임시]` 표시 값(건물 보상 단가 등)은 근거 자료가 없는 가정이므로 실제 값으로 바꿔야 한다.**

## 탐색

1. **초기 후보**: 비용 격자에서 지상/터널 두 층을 오가는 최소비용 경로로 노선대를 몇 개 찾아 초기 후보의 일부로 넣고,
   나머지는 무작위로 만든다(`core/corridor.py`).
2. **종단 최적화**: 새 평면마다 사업비 + 벌점이 최소인 종단을 동적계획법으로 구한다(`core/profile_optimizer.py`).
   VIP 약 500m, 계획고 4m 간격이며 비용식은 최종 평가와 같다.
3. **진화**: 평면(IP, 반경)과 종단을 교차/변이한다. 노선대별 최선을 엘리트로 남겨 한 노선대로 쏠리지 않게 한다(`ga/ga.py`).
4. **조건 우선 탐색**: 세대의 뒤 40% 는 벌점을 20배로 올려 조건을 모두 지키는 노선을 찾는다(`core/run.py`).
5. **대안 선정**: 길이의 25% 이상이 (시종점 거리의 3%, 최소 300m) 넘게 떨어져야 다른 대안으로 본다(`ga/diversity.py`).
   점수가 1위의 70% 에 못 미치는 대안은 빼므로, 결과가 요청한 개수보다 적을 수 있다.
   조건을 모두 지키는 안을 앞에 두고, 위반이 있는 안은 가장 싼 무위반안보다 쌀 때만 "협의·보완 필요"로 뒤에 둔다.

난수를 쓰므로 실행할 때마다 결과가 조금씩 다르다.

## 출력

- `comparison_report.html`: 대안 비교 보고서. 비교표, 사업비 구성, 대안별 평면/종단, 협의·보완 구간. 브라우저에서 PDF 로 인쇄할 수 있다.
- `top10_report.xlsx`: 대안비교, 협의·보완, 사업비, 정거장, 횡단 시트
- `candidate_routes.html`: 지도

웹에서는 계산이 끝나면 요약표와 "대안 비교 보고서 열기" 버튼이 나온다. 점선이 협의·보완이 필요한 안이다.

## 유전자

- 평면: IP 좌표와 IP 별 곡선반경 (600~20000m)
- 종단: VIP 의 위치와 계획고. 위치는 측점이 아니라 시종점 축 위의 진행도(0~1)로 저장한다

시종점 높이도 유전자다(`underground_terminals = false` 면 지상 고정). 시종점 승강장은 8‰ 이내, 종단은 기울기 35‰ 이내와 VIP 간격 500m 이상을 지키도록 보정한 뒤
유전자에 되돌린다. 구현은 `ga/genes.py`.

## 구조

노선의 평면, 종단, 구조물은 [MyAlignment](https://github.com/navya099/MyAlignment) 의 `Alignment` 로 표현한다.
`requirements.txt` 에 커밋이 고정돼 있으므로 라이브러리를 갱신하려면 해시를 바꾼다. 설치에는 Git 이 필요하다.

- `ga/` 유전 알고리즘
- `core/` 노선 생성(`route_builder.py`)과 평가, `core/bve/` BVE 변환
- `gis/` OSM pbf 추출과 횡단/저촉 분석
- `out/`, `visual/` 엑셀, 지도, GUI 출력
- `web/` Flask API 와 화면
- `xref/` 공용 모듈 (DEM, 좌표 변환)
