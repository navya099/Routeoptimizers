import os

class BVEExporter:
    @staticmethod
    def export_plan(filepath, route):
        with open(filepath, 'w', encoding='utf-8') as f:
            for curve in route.curves:
                f.write(f'{curve.bc_sta:.2f},.curve {curve.signed_radius};0;\n')
                f.write(f'{curve.ec_sta:.2f},.curve 0;0;\n')

    @staticmethod
    def export_profile(filepath, route):
        with open(filepath, 'w', encoding='utf-8') as f:
            for s, p in route.grades:
                f.write(f'{s},.pitch {p * 1000:.2f};\n')

    @staticmethod
    def export(filepath, data):
        with open(filepath, 'w', encoding='utf-8') as f:
            if isinstance(data, (list, tuple)):
                for item in data:
                    f.write(str(item) + "\n")
            else:
                f.write(str(data))

    @staticmethod
    def export_terrain(folder, data):
        height_path = os.path.join(folder, 'height.txt')
        ground_path = os.path.join(folder, 'ground.txt')
        nori_path = os.path.join(folder, '사면.txt')

        #데이터 분리
        heights = [h for h, _, _ in data]
        grounds = [g for _, g, _ in data]
        noris = [n for _, _, n in data]
        BVEExporter.export(height_path, heights)
        BVEExporter.export(ground_path, grounds)
        BVEExporter.export_nori(nori_path, noris)

    @staticmethod
    def export_nori(filepath, data):

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(',;좌측사면\n')
            for l,_ in data:
                f.write(f'{l}\n')
            f.write(',;우측사면\n')
            for _, r in data:
                f.write(f'{r}\n')
