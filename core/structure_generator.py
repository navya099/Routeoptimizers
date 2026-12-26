# core/structure_generator.py
"""계획고와 지반고 차이로 교량/터널 구간을 판정한다."""
from itertools import groupby

from myalignment.structure.bridge import Bridge
from myalignment.structure.structurecollection import StructureCollection
from myalignment.structure.tunnel import Tunnel


def detect_structures(stations, height_diffs, *, bridge_threshold: float = 12,
                      tunnel_threshold: float = -12, min_length: int = 6,
                      tunnel_min: float = -40) -> StructureCollection:
    """
    Args:
        height_diffs: 측점별 (계획고 - 지반고)
        min_length: 구조물로 인정할 최소 연속 측점 수
        tunnel_min: 터널은 구간 안에 이보다 깊은 지점이 있어야 한다
    """
    def kind(dz):
        if dz >= bridge_threshold:
            return Bridge
        if dz <= tunnel_threshold:
            return Tunnel
        return None

    structures = []
    counts = {Bridge: 0, Tunnel: 0}
    for cls, group in groupby(zip(stations, height_diffs), key=lambda p: kind(p[1])):
        group = list(group)
        if cls is None or len(group) < min_length:
            continue
        if cls is Tunnel and min(dz for _, dz in group) > tunnel_min:
            continue
        counts[cls] += 1
        structures.append(
            cls.create(f"{cls.__name__}_{counts[cls]}", float(group[0][0]), float(group[-1][0]))
        )
    return StructureCollection(tuple(structures))
