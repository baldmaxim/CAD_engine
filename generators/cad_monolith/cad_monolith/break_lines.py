"""Линия обрыва: за ней чертёж конструкцию не показывает.

Это тонкая прямая с изломом: четыре коротких отрезка уводят её сперва в одну сторону, потом в
другую и возвращают на ту же прямую. Обрыв — предел чертежа, а не край плиты: контур, замкнутый
им, показывает видимую часть, а где плита кончается, лист не говорит.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from shapely import STRtree
from shapely.geometry import LineString, Point

# Излом — условный знак: размеры заданы на бумаге и от масштаба вида не зависят.
_JOINT_PT: Final = 0.3
_TOOTH_PT: Final = 15.0
_TEETH: Final = 4
_SWING_PT: Final = 1.0
_STRAIGHT_PT: Final = 0.5


def _offset(line: LineString, point: Point) -> tuple[float, float]:
    """Отход точки от прямой `line` вбок и её вынос вперёд за конец этой прямой."""
    (x0, y0), (x1, y1) = line.coords
    dx, dy = (x1 - x0) / line.length, (y1 - y0) / line.length
    return (
        (point.y - y1) * dx - (point.x - x1) * dy,
        (point.x - x1) * dx + (point.y - y1) * dy,
    )


def _continues(line: LineString, point: Point) -> bool:
    side, ahead = _offset(line, point)
    return abs(side) <= _STRAIGHT_PT and ahead > 0


def _is_zigzag(line: LineString, path: Sequence[Point]) -> bool:
    """Излом уходит от прямой в обе стороны поровну и кончается на ней же впереди."""
    first, middle, second, _ = (_offset(line, p)[0] for p in path)
    return (
        min(abs(first), abs(second)) >= _SWING_PT
        and max(abs(first + second), abs(middle)) <= _STRAIGHT_PT
        and _continues(line, path[-1])
    )


def break_lines(thin: Sequence[LineString]) -> list[LineString]:
    """Прямые, соединённые изломами, из тонких отрезков `thin`; сам излом спрямлён."""
    if not thin:
        return []
    # Отрезок берётся в обе стороны: путь входит в него с любого конца.
    ways = [(i, g) for i, line in enumerate(thin) for g in (line, line.reverse())]
    tree = STRtree([Point(g.coords[0]) for _, g in ways])

    def onward(at: Point, last: int) -> list[tuple[int, LineString]]:
        near = tree.query(at, predicate="dwithin", distance=_JOINT_PT)
        return [ways[int(j)] for j in near if ways[int(j)][0] != last]

    found: dict[int, LineString] = {}
    links: list[LineString] = []
    for start, line in ways:
        if line.length <= _TOOTH_PT:
            continue
        end = Point(line.coords[-1])
        paths: list[tuple[int, list[Point]]] = [(start, [])]
        for _ in range(_TEETH):
            paths = [
                (i, [*path, Point(tooth.coords[-1])])
                for last, path in paths
                for i, tooth in onward(path[-1] if path else end, last)
                if tooth.length <= _TOOTH_PT
            ]
        for last, path in paths:
            if not _is_zigzag(line, path):
                continue
            for i, after in onward(path[-1], last):
                # Тот же излом виден и с другой стороны: берётся один раз.
                if (
                    i > start
                    and after.length > _TOOTH_PT
                    and _continues(line, Point(after.coords[-1]))
                ):
                    found |= {start: line, i: after}
                    links.append(LineString([end, path[-1]]))
    return [*found.values(), *links]
