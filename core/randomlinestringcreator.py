from shapely.geometry import Point, LineString
import random
import math

from xref.utils.math_utils import calculate_bearing


class RandomLineStringCreator:
    """
    랜덤 LineString객체 생성 클래스
    Attributes:
        linestring: LineString
    """
    def __init__(self):
        self.linestring = None

    def generate_random_linestring(self, start: Point, end: Point, num_max_point: int= 100,
                                   min_distance: float= 3000, max_distance: float =5000,min_end_distance: float=2000):
        """
        랜덤 LineString객체 생성 메소드
        Arguments:
            start: 시작 점 Point
            end: 끝점 Point
            num_max_point: 생성할 점 갯수
            min_distance: 점 사이의 최소 거리
            max_distance: 점 사이의 최대 거리
            min_end_distance: 끝점과 마지막점의 최소거리
        """
        if start.distance(end) <= 0:
            raise ValueError("시작점과 끝점이 같습니다")

        points = [start]
        # 이미 끝점에 충분히 가까우면 중간점을 둘 수 없으므로 직선으로 연결
        while points[-1].distance(end) > min_end_distance:
            if len(points) >= num_max_point:#최댓수를 넘으면 종료
                break
            new_point = self._generate_random_point_near(points[-1], end, min_distance, max_distance)
            points.append(new_point)
        points.append(end)

        self.linestring = LineString(points)

    def _generate_random_point_near(self, point: Point, end: Point,
                                    min_distance: float,
                                    max_distance: float
                                    ):
        """
        private  메소드
        기준점에서 랜덤 점 생성 메소드
        Arguments:
            point: 기준 점 Point
            end: 끝점 Point
            min_distance: 점 사이의 최소 거리
            max_distance: 점 사이의 최대 거리
        Returns:
            Point
        """
        #끝점 각도 계산

        angle_to_end = calculate_bearing(point, end)
        while True:


            angle = random.uniform(angle_to_end - math.radians(30), angle_to_end + math.radians(30))
            distance = random.uniform(min_distance, max_distance)
            x = point.x + distance * math.cos(angle)
            y = point.y + distance * math.sin(angle)

            new_point = Point(x, y)

            # Check if the new point is in the direction of the end point
            if new_point.distance(end) < point.distance(end):
                return new_point
