# core/linestringprocessor.py
"""
LineString 처리: 각도 계산, 급각 정점 조정.

설계 원칙:
- angles 길이는 항상 len(coords) - 2 (NaN 허용)
- 중복점(norm=0) 은 NaN 으로 표시 → 정점 유지
- _adjust_linestring 은 angles 와 정점을 1:1 매칭
"""
import logging

import numpy as np
from shapely.geometry import LineString

logger = logging.getLogger(__name__)


class LineStringProcessor:
    def __init__(self, linestring: LineString):
        self.linestring = linestring
        self.angles: list[float] = []

    # ------------------------------------------------------------------
    def process_linestring(self, tolerance: float = 60):
        """
        각도 계산 → 급각 정점 제거를 급각이 없을 때까지 반복.

        정점을 제거하면 이웃 정점의 각도가 바뀌어 새 급각이 생길 수 있다.
        """
        while True:
            self._calculate_angles()
            n_before = len(self.linestring.coords)
            self._adjust_linestring(tolerance)
            if len(self.linestring.coords) == n_before:
                return

    def compute_angles_only(self) -> list[float]:
        """각도만 계산 (정점 조정 없음). GA crossover 후 사용."""
        self._calculate_angles()
        return self.angles

    # ------------------------------------------------------------------
    def _calculate_angles(self):
        """
        각 중간 정점의 내부 각도 계산.
        angles 길이 = len(coords) - 2. 중복점은 NaN.
        """
        coords = np.asarray(self.linestring.coords, dtype=float)
        if len(coords) < 3:
            self.angles = []
            return

        vectors_prev = coords[1:-1] - coords[:-2]
        vectors_next = coords[2:] - coords[1:-1]
        norms_prev = np.linalg.norm(vectors_prev, axis=1)
        norms_next = np.linalg.norm(vectors_next, axis=1)

        angles_full = np.full(len(coords) - 2, np.nan, dtype=float)
        valid = (norms_prev > 0) & (norms_next > 0)

        if valid.any():
            dot = np.einsum('ij,ij->i', vectors_prev[valid], vectors_next[valid])
            denom = norms_prev[valid] * norms_next[valid]
            cos = np.clip(dot / denom, -1.0, 1.0)
            angles_full[valid] = np.degrees(np.arccos(cos))

        self.angles = angles_full.tolist()

    def _adjust_linestring(self, tolerance: float = 60):
        """각도가 tolerance 초과인 중간 정점 제거. NaN 은 유지."""
        coords = list(self.linestring.coords)
        if len(coords) <= 2:
            return

        new_points = [coords[0]]
        for i in range(1, len(coords) - 1):
            a = self.angles[i - 1]
            if a is None or np.isnan(a) or a <= tolerance:
                new_points.append(coords[i])
        new_points.append(coords[-1])
        self.linestring = LineString(new_points)
