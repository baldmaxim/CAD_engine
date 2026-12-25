"""Индекс отрезков участка кровли (v1.35): соседей ищет дерево, а не перебор всех отрезков листа.

Каждый запрос возвращает номера по возрастанию и отдаёт заведомо не меньше нужного: точные условия
проверяет вызывающий, поэтому результат тот же, что при полном переборе.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import _parts

Vec = npt.NDArray[np.float64]
Index = npt.NDArray[np.intp]

# Длина куска линии в одном запросе, мм.
PIECE_MM = 1000.0


def _angle(v: Vec) -> float:
    return math.degrees(math.atan2(float(v[1]), float(v[0]))) % 360


def _turn(a: float, b: float, period: float = 360.0) -> float:
    """Наименьший угол между направлениями с заданным периодом."""
    d = abs(a - b) % period
    return min(d, period - d)


def _dist(a: Vec, b: Vec) -> float:
    return math.dist(a, b)


def _far(geom: BaseGeometry, point: Vec) -> float:
    return float(geom.distance(Point(point)))


def _near(points: Vec, at: Vec, limit: float) -> bool:
    return bool((np.hypot(points[:, 0] - at[0], points[:, 1] - at[1]) <= limit).any())


class StrokeIndex:
    """Отрезки `ends` (n × 2 × 2) и отверстия участка."""

    def __init__(self, ends: Vec, holes: BaseGeometry) -> None:
        self.lines = shapely.linestrings(ends)
        self._tree = shapely.STRtree(self.lines)
        self._points = shapely.STRtree(shapely.points(ends.reshape(-1, 2)))
        flat = ends.reshape(-1, 2)
        self.size = float(np.hypot(*np.ptp(flat, axis=0))) if len(flat) else 0.0
        self._holes = np.array(_parts(holes), dtype=object)
        bounds = shapely.bounds(self._holes).reshape(-1, 4)
        self._widths = np.hypot(bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1])

    def ahead(
        self, start: Vec, cur: Vec, unit: Vec, gap: float, offset: float, growth: float
    ) -> Index:
        """Отрезки на линии `start` — `cur` и её продолжении.

        Разрыв до отрезка без отверстий — не больше `gap`; отклонение конца от линии — не больше
        `offset` плюс доля `growth` расстояния за `cur`. Ищется ближний к `start` конец отрезка: он
        лежит на линии или в пределах разрыва за ней.
        """
        reach = gap + offset
        if len(self._holes):
            beyond = LineString([cur, cur + unit * self.size])
            pad = offset + growth * self.size
            reach += float(self._widths[shapely.dwithin(self._holes, beyond, pad)].sum())
        # длинная косая линия — короткими кусками: дерево сравнивает рамки
        end = cur + unit * reach
        count = max(1, math.ceil(math.hypot(*(end - start)) / PIECE_MM))
        path = start + (end - start) * np.linspace(0.0, 1.0, count + 1)[:, None]
        pieces = shapely.linestrings(np.stack([path[:-1], path[1:]], axis=1))
        return self._ends_near(pieces, offset + growth * reach)

    def starting(self, at: Vec, radius: float) -> Index:
        """Отрезки, у которых хотя бы один конец около точки."""
        return self._ends_near([Point(at)], radius)

    def _ends_near(self, geoms: Sequence[BaseGeometry], limit: float) -> Index:
        found = self._points.query(geoms, predicate="dwithin", distance=limit * 1.001)[1]
        return np.unique(found // 2)

    def touching(self, at: Vec, limit: float) -> Index:
        return np.sort(self._tree.query(Point(at), predicate="dwithin", distance=limit))

    def covered(self, area: Polygon) -> Index:
        """Отрезки, целиком лежащие в области."""
        return np.sort(self._tree.query(area, predicate="covers"))
