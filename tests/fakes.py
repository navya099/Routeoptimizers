# tests/fakes.py
"""DEM 파일 없이 GA 를 돌리기 위한 가짜 지형."""
import math


class FakeDem:
    """완만한 구릉 지형."""
    def get_elevations(self, coords):
        return [
            60.0 + 30.0 * math.sin(lon * 90) * math.cos(lat * 110)
            for lon, lat in coords
        ]
