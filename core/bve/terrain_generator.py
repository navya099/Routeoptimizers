import numpy as np
from core.bve.heightblock import HeightBlock

class TerrainGerator:
    @staticmethod
    def create_terrain(stations: list[float], elevlist: np.ndarray) -> list[HeightBlock]:
        return [HeightBlock(sta=pos, height=elev) for pos, elev in zip(stations, elevlist)]
