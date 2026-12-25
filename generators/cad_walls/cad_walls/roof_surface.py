"""Поверхность участка кровли (v1.35): куски плоскостей, объём над низшей точкой, воронки."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import _inter, _parts

Vec = tuple[float, float]

# Обрезки деления поверхности меньше этого отбрасываются, мм².
MIN_PIECE_MM2 = 100.0
# В воронке сходится не меньше скатов.
MIN_DRAIN_FACETS = 3
# Отверстие с диагональю до стольких радиусов поиска — воронка, а не шахта.
SMALL_HOLE = 4
# Скаты у воронки-отверстия ищутся от его середины в стольких радиусах поиска.
PIT_REACH = 2.5


@dataclass(frozen=True)
class Plane:
    """Плоскость ската `key`: z = gx·x + gy·y + c, мм."""

    key: int
    gx: float
    gy: float
    c: float

    def at(self, x: float, y: float) -> float:
        return self.gx * x + self.gy * y + self.c

    @property
    def slope(self) -> float:
        return math.hypot(self.gx, self.gy)


@dataclass(frozen=True)
class Piece:
    """Кусок поверхности на одной плоскости."""

    poly: Polygon
    plane: Plane


@dataclass(frozen=True)
class Drain:
    at: Vec
    plane: int


def above(poly: Polygon, a: Plane, b: Plane) -> list[Polygon]:
    """Часть `poly`, где плоскость `a` не ниже `b`."""
    gx, gy, c = a.gx - b.gx, a.gy - b.gy, a.c - b.c
    xy = [(float(x), float(y)) for x, y in poly.exterior.coords[:-1]]
    side = [gx * x + gy * y + c for x, y in xy]
    if min(side) >= 0:
        return [poly]
    if max(side) <= 0:
        return []
    size = math.hypot(gx, gy)
    ux, uy = gx / size, gy / size
    x0, y0, x1, y1 = poly.bounds
    reach = 2 * math.hypot(x1 - x0, y1 - y0) + 1.0
    # ближайшая к середине точка границы полуплоскости
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    shift = (gx * mx + gy * my + c) / size
    px, py = mx - ux * shift, my - uy * shift
    half = Polygon(
        [
            (px - uy * reach, py + ux * reach),
            (px + uy * reach, py - ux * reach),
            (px + uy * reach + ux * 2 * reach, py - ux * reach + uy * 2 * reach),
            (px - uy * reach + ux * 2 * reach, py + ux * reach + uy * 2 * reach),
        ]
    )
    return [q for q in _parts(_inter(poly, half)) if q.area > MIN_PIECE_MM2]


def highest(poly: Polygon, planes: Sequence[Plane]) -> list[Piece]:
    """Деление `poly` по верхней из плоскостей (чаша: скаты поднимаются от воронки)."""
    out: list[Piece] = []
    for n, plane in enumerate(planes):
        parts = [poly]
        for m, other in enumerate(planes):
            same = (plane.gx, plane.gy, plane.c) == (other.gx, other.gy, other.c)
            if m == n or (same and m > n):
                continue
            if same:
                parts = []
            parts = [q for part in parts for q in above(part, plane, other)]
        out += [Piece(q, plane) for q in parts]
    return out


def lowest(first: Sequence[Piece], second: Sequence[Piece]) -> list[Piece]:
    """Нижняя из двух поверхностей: между чашами — водораздел."""
    out: list[Piece] = []
    for a in first:
        for b in second:
            for common in _parts(_inter(a.poly, b.poly)):
                if common.area <= MIN_PIECE_MM2:
                    continue
                out += [Piece(q, a.plane) for q in above(common, b.plane, a.plane)]
                out += [Piece(q, b.plane) for q in above(common, a.plane, b.plane)]
    return out


def walls(area: Polygon, reach: float) -> tuple[BaseGeometry, list[Polygon]]:
    """Граница участка без мелких отверстий и сами эти отверстия (воронка вырезает заливку)."""
    holes = [Polygon(ring) for ring in area.interiors]
    small = [h for h in holes if math.dist(h.bounds[:2], h.bounds[2:]) <= SMALL_HOLE * reach]
    rest = [h.exterior for h in holes if all(h is not q for q in small)]
    return shapely.union_all([area.exterior, *rest]), small


@dataclass(frozen=True)
class _Spot:
    """Место возможной воронки: узел или мелкое отверстие и куски поверхности рядом."""

    at: Vec
    near: tuple[int, ...]


class Mesh:
    """Геометрия кусков поверхности: одна на все варианты плоскостей с теми же кусками."""

    def __init__(self, polys: Sequence[Polygon], area: Polygon, reach: float) -> None:
        self.polys, self.reach = list(polys), reach
        self.corners = [
            [(float(x), float(y)) for x, y in q.exterior.coords[:-1]] for q in self.polys
        ]
        self.middles = [(q.centroid.x, q.centroid.y) for q in self.polys]
        self.sizes = [float(q.area) for q in self.polys]
        border, small = walls(area, reach)
        # узел ищет куски вплотную, отверстие — от своей середины
        spots = [((h.centroid.x, h.centroid.y), PIT_REACH * reach) for h in small]
        found = {(round(x, 1), round(y, 1)): (x, y) for ring in self.corners for x, y in ring}
        spots += [(q, reach / 3) for q in found.values() if border.distance(Point(q)) > reach]
        tree = shapely.STRtree(self.polys)
        self.spots: list[_Spot] = []
        for at, radius in spots:
            near = tree.query(Point(at), predicate="dwithin", distance=radius)
            if len(near) >= MIN_DRAIN_FACETS:
                self.spots.append(_Spot(at, tuple(sorted(int(i) for i in near))))


class Relief:
    """Поверхность: куски и плоскость каждого."""

    def __init__(self, mesh: Mesh, planes: Sequence[Plane]) -> None:
        self.mesh, self.planes = mesh, list(planes)
        self.heights = [
            [plane.at(x, y) for x, y in ring]
            for plane, ring in zip(self.planes, mesh.corners, strict=True)
        ]
        every = [h for ring in self.heights for h in ring]
        self.low, self.top = min(every, default=0.0), max(every, default=0.0)

    def volume(self) -> tuple[float, float]:
        """Объём над низшей точкой (высота в центре тяжести × площадь) и площадь кусков."""
        parts = zip(self.planes, self.mesh.middles, self.mesh.sizes, strict=True)
        return sum((q.at(*c) - self.low) * size for q, c, size in parts), sum(self.mesh.sizes)

    def drains(self, up: float, slack: float) -> list[Drain]:
        """Воронки: узлы трёх и более скатов вдали от границы, от которых все они поднимаются.

        Воронка бывает отверстием в заливке: тогда узел — это отверстие. `up` = -1 ищет вершины.
        """
        out: list[Drain] = []
        tops: dict[int, float] = {}  # высшая точка ската: у воронки он бывает раздроблен дорожкой
        for plane, ring in zip(self.planes, self.heights, strict=True):
            tops[plane.key] = max(tops.get(plane.key, -math.inf), *(up * h for h in ring))
        for spot in self.mesh.spots:
            if any(math.dist(spot.at, d.at) <= 2 * self.mesh.reach for d in out):
                continue
            keys = {self.planes[i].key for i in spot.near}
            if len(keys) < MIN_DRAIN_FACETS:
                continue
            level = min(up * self.planes[i].at(*spot.at) for i in spot.near)
            lowest = min(up * h for i in spot.near for h in self.heights[i])
            rising = {key for key in keys if tops[key] > level + slack}
            if len(rising) > 1 and lowest >= level - slack:
                out.append(Drain(spot.at, self.planes[spot.near[0]].key))
        return out

    def under(self, here: Point, reach: float) -> Plane | None:
        """Плоскость поверхности под точкой или не дальше `reach` от неё."""
        near = min(((q.distance(here), i) for i, q in enumerate(self.mesh.polys)), default=None)
        return None if near is None or near[0] > reach else self.planes[near[1]]

    def misses(self, at: Vec, value: float, reach: float) -> float | None:
        """Насколько поверхность у точки не сходится с отметкой, мм; рядом кусков нет — None."""
        here = Point(at)
        gaps = [(q.distance(here), i) for i, q in enumerate(self.mesh.polys)]
        nearest = min(gaps, default=(math.inf, 0))[0]
        if nearest > reach:
            return None
        return min(abs(self.planes[i].at(*at) - value) for d, i in gaps if d <= nearest + 1.0)
