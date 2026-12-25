"""Вторая, наклонная сетка того же корпуса: оси «9/1″», «9/А″».

Своего плана она не задаёт, но говорит, докуда здание продолжается за основную сетку.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from cad_monolith import page_cache
from cad_monolith.axis_markers import Bubble

PRIMES: Final = "\"'″′"
# Линия начинается на ободе марки и идёт от неё цепочкой штрихов, pt.
_START_PT: Final = 2.0
_GAP_PT: Final = 20.0
_CHAIN_PT: Final = 100.0
# Отклонение штриха от луча через центр марки, pt.
_OFF_PT: Final = 0.35
# Ячейка поиска начала линии, pt.
_CELL_PT: Final = 32
_ANGLE_DEG: Final = 0.3
_MIN_DIGITS: Final = 3
_MIN_LETTERS: Final = 2

type Point = tuple[float, float]
type Segment = tuple[Point, Point]
type Ray = tuple[Point, Point]


class Ringed(Protocol):
    """Кольцо марки: центр и радиус."""

    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...
    @property
    def radius(self) -> float: ...


class Lines:
    """Отрезки листа: поиск начала у обода по ячейкам, цепочки — по всему массиву сразу."""

    def __init__(self, items: Sequence[Segment]) -> None:
        self.array: NDArray[np.float64] = np.array(items, dtype=np.float64).reshape(-1, 2, 2)
        self._cells: dict[tuple[int, int], list[Segment]] = defaultdict(list)
        for start, end in items:
            for a, b in ((start, end), (end, start)):
                self._cells[math.floor(a[0] / _CELL_PT), math.floor(a[1] / _CELL_PT)].append((a, b))

    def near(self, center: Point, reach: float) -> list[Segment]:
        """Отрезки от точки не дальше reach от центра, в обе стороны."""
        x0, x1 = (math.floor((center[0] + d) / _CELL_PT) for d in (-reach, reach))
        y0, y1 = (math.floor((center[1] + d) / _CELL_PT) for d in (-reach, reach))
        return [line for i in range(x0, x1 + 1) for j in range(y0, y1 + 1)
                for line in self._cells.get((i, j), ())]


def segments(paths: Sequence[page_cache.Record]) -> Lines:
    result: list[Segment] = []
    for path in paths:
        if path.get("type") not in ("s", "fs"):
            continue
        for item in path["items"]:
            if item[0] == "l" and item[1] != item[2]:
                a, b = item[1], item[2]
                result.append(((a.x, a.y), (b.x, b.y)))
    return Lines(result)


def rays(ring: Ringed, lines: Lines, least: float = _CHAIN_PT) -> list[Point]:
    """Направления своих линий марки: от обода через продолжение центра, не короче least."""
    center = ring.x, ring.y
    found: list[tuple[float, Point]] = []
    for start, end in lines.near(center, ring.radius + _START_PT):
        far = math.dist(end, center)
        if abs(math.dist(start, center) - ring.radius) > _START_PT:
            continue
        if far < ring.radius + _START_PT:
            continue
        unit = (end[0] - center[0]) / far, (end[1] - center[1]) / far
        if _off(start, center, unit) > _OFF_PT:
            continue
        tip = _chain(center, unit, ring.radius, lines)
        chain = math.dist(tip, center) - ring.radius
        if chain >= least:
            # Наклон — по дальнему концу цепочки: у первого штриха он с точностью записи координат.
            far = math.dist(tip, center)
            found.append((chain, ((tip[0] - center[0]) / far, (tip[1] - center[1]) / far)))
    result: list[Point] = []
    for _, unit in sorted(found, reverse=True):
        if all(_turn(unit, known) > _ANGLE_DEG for known in result):
            result.append(unit)
    return result


def axis_ends(ring: Ringed, lines: Lines) -> list[Point]:
    """Дальние концы своих линий марки."""
    return [_chain((ring.x, ring.y), unit, ring.radius, lines) for unit in rays(ring, lines)]


def _ray(ring: Ringed, lines: Lines) -> Ray | None:
    """Единственный луч марки."""
    found = rays(ring, lines)
    return ((ring.x, ring.y), found[0]) if len(found) == 1 else None


def _off(point: Point, center: Point, unit: Point) -> float:
    return abs((point[0] - center[0]) * unit[1] - (point[1] - center[1]) * unit[0])


def _turn(a: Point, b: Point) -> float:
    dot = a[0] * b[0] + a[1] * b[1]
    return math.degrees(math.atan2(abs(a[0] * b[1] - a[1] * b[0]), dot))


def _chain(center: Point, unit: Point, radius: float, lines: Lines) -> Point:
    """Дальний конец цепочки штрихов, которая начинается у обода."""
    shift = lines.array - np.array(center)
    off = np.abs(shift[..., 0] * unit[1] - shift[..., 1] * unit[0])
    own = (off <= _OFF_PT).all(axis=1)
    along = shift[own] @ np.array(unit)
    steps = sorted(
        (min(row), max(row), i, int(row[1] > row[0])) for i, row in enumerate(along.tolist())
    )
    end = radius
    tip = center
    points = lines.array[own]
    for a, b, i, side in steps:
        if a <= 0:
            continue
        if a - end > _GAP_PT:
            break
        if b > end:
            end = b
            tip = float(points[i, side, 0]), float(points[i, side, 1])
    return tip


def _cross(a: Ray, b: Ray) -> Point:
    (px, py), (ux, uy) = a
    (qx, qy), (vx, vy) = b
    t = ((qx - px) * vy - (qy - py) * vx) / (ux * vy - uy * vx)
    return px + t * ux, py + t * uy


def nodes(
    marks: Mapping[str, Sequence[Bubble]], prefix: str, lines: Lines
) -> tuple[list[Point], float] | None:
    """Узлы второй сетки корпуса и её наклон по модулю 90°; None, если она неоднозначна.

    Марки разрезов и узлов стоят прямо и в наклонное семейство не попадают.
    """
    digits: list[Ray] = []
    letters: list[Ray] = []
    for label, rings in marks.items():
        name = label.removeprefix(prefix)
        if name == label or name[-1:] not in PRIMES or not name.rstrip(PRIMES):
            continue
        rays = [ray for ring in rings if (ray := _ray(ring, lines))]
        (digits if name.rstrip(PRIMES).isdigit() else letters).extend(rays)

    def tilt(ray: Ray) -> float:
        return math.degrees(math.atan2(ray[1][1], ray[1][0])) % 90

    def near(a: float, b: float) -> bool:
        return min(abs(a - b), 90 - abs(a - b)) <= _ANGLE_DEG

    skew = [ray for ray in (*digits, *letters) if not near(tilt(ray), 0)]
    if not skew:
        return None
    main = max((tilt(ray) for ray in skew), key=lambda t: sum(near(t, tilt(r)) for r in skew))
    if not all(near(tilt(ray), main) for ray in skew):
        return None
    rows = [ray for ray in digits if ray in skew], [ray for ray in letters if ray in skew]
    if len(rows[0]) < _MIN_DIGITS or len(rows[1]) < _MIN_LETTERS:
        return None
    if any(abs(a[1][0] * b[1][0] + a[1][1] * b[1][1]) > 0.1 for a in rows[0] for b in rows[1]):
        return None
    return [_cross(a, b) for a in rows[0] for b in rows[1]], main
