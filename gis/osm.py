# gis/osm.py
"""
OSM pbf 에서 노선 주변의 하천, 도로, 철도, 건물, 토지이용을 읽는다.

국가 단위 pbf 는 훑는 데 몇 분이 걸리므로 결과를 범위별로 캐시한다.
"""
import logging
import math
import os
import pickle
import tempfile
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import osmium
import pyproj
import shapely

logger = logging.getLogger(__name__)

CACHE_VERSION = 5
CACHE_GRID = 0.1    # 도. 캐시 범위를 이 격자에 맞춰 넓혀 시종점을 조금 옮겨도 재사용

# 레이어 이름
WATER = "water"            # 하천/호수 수면 (면)
RIVER = "river"            # 하천 중심선
ROAD = "road"
STREET = "street"          # 생활도로. 시가지 판정에만 쓴다
RAIL = "rail"
BUILDING = "building"
BUILTUP = "builtup"        # 주거/상업/공업 용지
STATION = "station"        # 철도역 (점)
PROTECTED = "protected"    # 보호구역, 군사시설

ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary")
STREET_CLASSES = ("residential", "living_street")
RAIL_CLASSES = ("rail", "subway", "light_rail")
RIVER_CLASSES = ("river", "stream", "canal")
BUILTUP_CLASSES = ("residential", "commercial", "industrial", "retail")

_KEYS = ("natural", "waterway", "highway", "railway", "building", "landuse", "boundary", "leisure")


class OsmUnavailableError(FileNotFoundError):
    """지정한 pbf 파일이 없다."""


def classify_line(tags) -> tuple[str, str] | None:
    """선형 객체 → (레이어, 등급)."""
    highway = tags.get("highway", "").removesuffix("_link")
    if highway in ROAD_CLASSES:
        return ROAD, highway
    if highway in STREET_CLASSES:
        return STREET, highway
    if tags.get("railway") in RAIL_CLASSES:
        return RAIL, tags["railway"]
    if tags.get("waterway") in RIVER_CLASSES:
        return RIVER, tags["waterway"]
    return None


def classify_node(tags) -> tuple[str, str] | None:
    """점 객체 → (레이어, 등급)."""
    if tags.get("railway") in ("station", "halt", "stop") and tags.get("name"):
        return STATION, tags["railway"]
    return None


def classify_area(tags) -> tuple[str, str] | None:
    """면 객체 → (레이어, 등급)."""
    if tags.get("building", "no") != "no":
        return BUILDING, tags["building"]
    if tags.get("natural") == "water":
        return WATER, tags.get("water", "water")
    if tags.get("waterway") == "riverbank":
        return WATER, "river"
    landuse = tags.get("landuse")
    if landuse in ("reservoir", "basin"):
        return WATER, landuse
    if landuse == "military":
        return PROTECTED, landuse
    if landuse in BUILTUP_CLASSES:
        return BUILTUP, landuse
    if tags.get("boundary") in ("national_park", "protected_area"):
        return PROTECTED, tags["boundary"]
    if tags.get("leisure") == "nature_reserve":
        return PROTECTED, "nature_reserve"
    return None


def is_underground(tags) -> bool:
    # 건물 밑 통로와 피암터널은 지상 시설이다
    return tags.get("tunnel", "no") not in (
        "no", "building_passage", "avalanche_protector", "covered")


@dataclass
class Layer:
    """같은 인덱스가 같은 객체를 가리키는 도형/속성 묶음. 좌표는 EPSG:5186 (m)."""
    geometries: np.ndarray
    classes: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    underground: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def __len__(self):
        return len(self.geometries)

    @cached_property
    def tree(self) -> shapely.STRtree:
        return shapely.STRtree(self.geometries)

    def intersecting(self, geometry) -> np.ndarray:
        """geometry 와 만나는 객체의 인덱스."""
        return np.sort(self.tree.query(geometry, predicate="intersects"))


class OsmLayers(dict):
    """레이어 이름 → Layer. 없는 레이어는 빈 Layer."""
    def __missing__(self, key):
        return Layer(np.array([], dtype=object))


def load_layers(pbf: Path, bounds, cache_dir: Path | None = None) -> OsmLayers:
    """
    Args:
        bounds: (min_lon, min_lat, max_lon, max_lat)
    """
    pbf = Path(pbf)
    if not pbf.is_file():
        raise OsmUnavailableError(f"OSM pbf 파일이 없습니다: {pbf}")
    cache_dir = cache_dir or Path(tempfile.gettempdir()) / "routeoptimizer" / "osm_cache"
    stat = pbf.stat()
    return _load_cached(
        pbf.resolve(), stat.st_size, stat.st_mtime_ns, _snap(bounds), Path(cache_dir)
    )


def _snap(bounds) -> tuple[float, float, float, float]:
    west, south, east, north = bounds
    g = CACHE_GRID
    return (
        round(math.floor(west / g) * g, 6), round(math.floor(south / g) * g, 6),
        round(math.ceil(east / g) * g, 6), round(math.ceil(north / g) * g, 6),
    )


@lru_cache(maxsize=2)
def _load_cached(pbf: Path, size: int, mtime: int, bounds, cache_dir: Path) -> OsmLayers:
    prefix = f"{pbf.stem}_{size}_{mtime}_v{CACHE_VERSION}_"
    cache = _find_cache(cache_dir, prefix, bounds)
    if cache is not None:
        try:
            with open(cache, "rb") as f:
                return _decode(pickle.load(f))
        except Exception:
            logger.warning("OSM 캐시를 읽지 못해 다시 만듭니다: %s", cache)

    logger.info("OSM 추출 중 (처음 한 번만 오래 걸립니다): %s %s", pbf.name, bounds)
    raw = _extract(pbf, bounds)
    cache = cache_dir / f"{prefix}{'_'.join(f'{v:.1f}' for v in bounds)}.pkl"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(raw, f)
    os.replace(tmp, cache)
    return _decode(raw)


def _find_cache(cache_dir: Path, prefix: str, bounds) -> Path | None:
    """bounds 를 포함하는 캐시 중 가장 작은 것."""
    if not cache_dir.is_dir():
        return None
    found = []
    for path in cache_dir.iterdir():
        if path.name.startswith(prefix) and path.suffix == ".pkl":
            w, s, e, n = map(float, path.stem[len(prefix):].split("_"))
            if w <= bounds[0] and s <= bounds[1] and e >= bounds[2] and n >= bounds[3]:
                found.append((path.stat().st_size, path))
    return min(found)[1] if found else None


def _extract(pbf: Path, bounds) -> dict[str, list[tuple]]:
    """레이어 → [(wkb, 등급, 이름, 지하 여부)]. 좌표는 경위도."""
    keys = osmium.filter.KeyFilter(*_KEYS)
    fp = osmium.FileProcessor(str(pbf)).with_areas(keys).with_filter(keys)
    wkb = osmium.geom.WKBFactory()
    out: dict[str, list[tuple]] = {}
    broken = 0
    for obj in fp:
        try:
            if obj.is_node():
                kind = classify_node(obj.tags)
                if kind is None or not _overlaps((obj.lon, obj.lat) * 2, bounds):
                    continue
                geometry = wkb.create_point(obj)
            elif obj.is_way():
                kind = classify_line(obj.tags)
                if kind is None or not _overlaps(_way_bounds(obj), bounds):
                    continue
                geometry = wkb.create_linestring(obj)
            elif obj.is_area():
                kind = classify_area(obj.tags)
                if kind is None or not _overlaps(_area_bounds(obj), bounds):
                    continue
                geometry = wkb.create_multipolygon(obj)
            else:
                continue
        except (RuntimeError, osmium.InvalidLocationError):
            broken += 1     # 좌표가 빠진 객체 (잘라낸 pbf 의 경계 등)
            continue
        layer, cls = kind
        out.setdefault(layer, []).append(
            (geometry, cls, obj.tags.get("name", ""), is_underground(obj.tags))
        )
    if broken:
        logger.warning("도형을 만들 수 없는 OSM 객체 %d개를 건너뛰었습니다", broken)
    return out


def _way_bounds(way):
    lons = [n.lon for n in way.nodes if n.location.valid()]
    lats = [n.lat for n in way.nodes if n.location.valid()]
    return _minmax(lons, lats)


def _area_bounds(area):
    lons, lats = [], []
    for ring in area.outer_rings():
        for n in ring:
            lons.append(n.lon)
            lats.append(n.lat)
    return _minmax(lons, lats)


def _minmax(lons, lats):
    return (min(lons), min(lats), max(lons), max(lats)) if lons else None


def _overlaps(a, b) -> bool:
    return a is not None and a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def _decode(raw: dict[str, list[tuple]]) -> OsmLayers:
    transform = pyproj.Transformer.from_crs(4326, 5186, always_xy=True).transform
    layers = OsmLayers()
    for name, rows in raw.items():
        geoms = shapely.from_wkb([r[0] for r in rows])
        xy = shapely.get_coordinates(geoms)
        geoms = shapely.set_coordinates(geoms, np.column_stack(transform(xy[:, 0], xy[:, 1])))
        invalid = ~shapely.is_valid(geoms)
        geoms[invalid] = shapely.make_valid(geoms[invalid])
        layers[name] = Layer(
            geoms, [r[1] for r in rows], [r[2] for r in rows],
            np.array([r[3] for r in rows], dtype=bool)
        )
    return layers
