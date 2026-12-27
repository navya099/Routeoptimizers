import numpy as np
from pathlib import Path

import settings
from core.bve.base_text import create_base_txt
from core.bve.bve_block_exporter import BVEBlcokExporter
from core.bve.bve_info_saver import BVEInfoSaver
from core.bve.height_syntax_maker import TerrainSyntaxMaker
from core.bve.structure_saver import StructureSaver
from core.bve.structure_syntax_maker import BVEStructureSyntaxMaker
from core.bve.terrain_generator import TerrainGerator
from core.route import Route
from core.util import Vector3
from out.bve_export import BVEExporter


class BVEProcess:
    def __init__(self, route: Route, info_dir=None, route_dir=None):
        self.route = route
        self.info_dir = Path(info_dir) if info_dir else settings.bve_info_dir()
        self.route_dir = Path(route_dir) if route_dir else settings.bve_route_dir()

    def run(self):
        self.info_dir.mkdir(parents=True, exist_ok=True)
        self.route_dir.mkdir(parents=True, exist_ok=True)
        print('-----INFO파일 저장중-----')
        self.save_infos()
        print('-----INFO파일 저장완료-----')
        print('-----BVE구문파일 저장중-----')
        self.create_bve_syntax()
        print('-----BVE구문파일 저장완료-----')
        print('-----모든 작업 완료-----')

    def height_diffs(self) -> np.ndarray:
        """측점별 (계획고 - 지반고)."""
        return np.subtract(self.route.design_elevs, self.route.ground_elevs)

    def save_infos(self):
        route = self.route
        length = route.alignment.length

        curve_blocks = BVEBlcokExporter.export_curve_info(route.curve_pieces(), 0.0, length)
        pitch_blocks = BVEBlcokExporter.export_pitch_info(route.grade_pieces(), 0.0, length)
        BVEInfoSaver.save_curve_info(self.info_dir / 'curve_info.txt', curve_blocks)
        BVEInfoSaver.save_pitch_info(self.info_dir / 'pitch_info.txt', pitch_blocks)

        height_blocks = TerrainGerator.create_terrain(route.stations, self.height_diffs())
        BVEInfoSaver.save_height_info(self.info_dir / 'height_info.txt', height_blocks)

        vec_list = [Vector3(x=x, y=y, z=0.0) for x, y in route.tm_coords]
        BVEInfoSaver.save_cooridnate_info(self.info_dir / 'bve_coordinates.txt', vec_list)

        StructureSaver.save_to_excel(route.alignment.structures, self.info_dir / '구조물.xlsx')

    def create_bve_syntax(self):
        route = self.route
        BVEExporter.export_plan(self.route_dir / '평면선형.txt', route)
        BVEExporter.export_profile(self.route_dir / '종단선형.txt', route)

        structure_text = BVEStructureSyntaxMaker.create_structure_syntax(route.alignment.structures)
        BVEExporter.export(self.route_dir / '구조물.txt', structure_text)

        terrain_text = TerrainSyntaxMaker.run(route.stations, self.height_diffs())
        BVEExporter.export_terrain(self.route_dir, terrain_text)

        base = create_base_txt()
        base.insert(2, f'.elevation {route.design_elevs[0]}')

        length = route.alignment.length
        base.append(f'{length},.sta END POINT;')
        base.append(f'{length + 100},.STOP 0;')
        BVEExporter.export(self.route_dir / "테스트.csv", base)
