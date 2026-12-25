"""Горизонтальная сторона ската (v1.35): поперёк неё вода и течёт.

У сходящейся кровли это наружная сторона, у кровли из полос — линия стыка с соседней полосой, у
ската внутри участка — водораздел. Линии стыка важнее направления текста подписи.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.params import Params
from cad_walls.roof_contacts import Contact, Edge, Side, edges, loose_ends

Vec = tuple[float, float]

# Стороны на одной прямой: угол, градусы, и отступ, мм.
LINE_ANGLE = 2.0
LINE_OFFSET = 150.0
# Стыки полос параллельны, а стык и текст подписи параллельны или перпендикулярны, градусы.
STRIP_ANGLE = 5.0
TEXT_ANGLE = 15.0
# Единственный стык полосы: доля его длины, которую имеет параллельная сторона напротив.
OPPOSITE_SHARE = 0.5


@dataclass(frozen=True)
class Outer:
    """Горизонтальная сторона: `miss` — насколько ендовы не доходят до её концов, мм,
    `corners` — приходят в оба, `facing` — воронка (узел скатов) напротив неё, а не сбоку,
    `joint` — стык полос.
    """

    start: Vec
    end: Vec
    miss: float
    corners: bool
    facing: bool = True
    joint: bool = False

    @property
    def normal(self) -> Vec:
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        length = math.hypot(dx, dy)
        return dy / length, -dx / length


@dataclass
class _Line:
    """Куски стороны на одной прямой: направление, градусы, концы кусков и их длина."""

    turn: float
    points: list[Vec]
    total: float

    def ends(self) -> tuple[Vec, Vec]:
        t = math.radians(self.turn)
        ranked = sorted(self.points, key=lambda q: q[0] * math.cos(t) + q[1] * math.sin(t))
        return ranked[0], ranked[-1]


def _between(a: float, b: float, period: float = 180.0) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def _lines(rim: Sequence[Edge]) -> list[_Line]:
    out: list[_Line] = []
    for x0, y0, x1, y1 in rim:
        length = math.hypot(x1 - x0, y1 - y0)
        angle = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
        for line in out:
            off = max(_offset(q, line.points[0], line.turn) for q in ((x0, y0), (x1, y1)))
            if _between(angle, line.turn) <= LINE_ANGLE and off <= LINE_OFFSET:
                line.points += [(x0, y0), (x1, y1)]
                line.total += length
                break
        else:
            out.append(_Line(angle, [(x0, y0), (x1, y1)], length))
    return out


def _offset(point: Vec, origin: Vec, turn: float) -> float:
    """Расстояние от точки до прямой через `origin` под углом `turn`, градусы."""
    t = math.radians(turn)
    dx, dy = point[0] - origin[0], point[1] - origin[1]
    return abs(dy * math.cos(t) - dx * math.sin(t))


def _rim(sides: Sequence[Side]) -> list[Edge]:
    return [(*s.start, *s.end) for s in sides]


def outer_side(
    facet: BaseGeometry, area: Polygon, ends: Sequence[Vec], hubs: Sequence[Vec], p: Params
) -> Outer | None:
    """Самая длинная прямая сторона ската на внешнем контуре участка, не проходящая через воронку.

    `ends` — концы ендов ската, `hubs` — узлы, где он сходится с соседями (воронка у стены лежит
    на самой стороне: такая сторона от неё поднимается, а не горизонтальна).
    """
    gap, need = p.num("roof_join_gap_mm"), p.num("roof_join_min_mm")
    shell = area.exterior
    rim = [
        e
        for e in edges(facet)
        if shell.distance(Point((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)) <= gap
    ]
    free = [
        line
        for line in _lines(rim)
        if all(_offset(h, line.points[0], line.turn) > need for h in hubs)
    ]
    best = max(free, key=lambda line: line.total, default=None)
    if best is None or best.total < need:
        return None
    side = _side(best, ends, need)
    return replace(side, facing=_faces_inner(side, list(hubs) or list(ends), need))


def _side(line: _Line, ends: Sequence[Vec], need: float) -> Outer:
    first, last = line.ends()
    miss = max(min((math.dist(c, e) for e in ends), default=math.inf) for c in (first, last))
    return Outer(first, last, miss, miss <= need)


def strip_side(facet: BaseGeometry, joints: Sequence[Side]) -> Outer | None:
    """Скат-полоса: все его стыки параллельны, сток — поперёк них. Горизонтальность стыка —
    допущение: углов, куда приходят ендовы, у полосы нет."""
    lines = _lines(_rim(joints))
    if not lines:
        return None
    main = max(lines, key=lambda line: line.total)
    if any(_between(line.turn, main.turn) > STRIP_ANGLE for line in lines):
        return None
    if len(lines) == 1:
        across = [
            line
            for line in _lines(edges(facet))
            if _between(line.turn, main.turn) <= LINE_ANGLE
            and _offset(line.points[0], main.points[0], main.turn) > LINE_OFFSET
            and line.total >= OPPOSITE_SHARE * main.total
            and main.total >= OPPOSITE_SHARE * line.total
        ]
        if not across:
            return None
    return Outer(*main.ends(), math.inf, False, joint=True)


def inner_side(joints: Sequence[Contact], reach: float, text: Vec, need: float) -> Outer | None:
    """Скат внутри участка: самый длинный стык, вдоль или поперёк которого идёт текст подписи.

    Ендовы лежат к тексту наискось; есть стыки и вдоль, и поперёк — сторона не определена.
    """
    angle = math.degrees(math.atan2(text[1], text[0]))
    along = [
        line
        for line in _lines(_rim([s for c in joints for s in c.sides]))
        if _between(line.turn, angle, 90.0) <= TEXT_ANGLE and line.total >= need
    ]
    if not along or any(_between(line.turn, along[0].turn) > STRIP_ANGLE for line in along):
        return None
    best = max(along, key=lambda line: line.total)
    # ендовы — стыки, которые в эту линию не вошли
    others = [
        c
        for c in joints
        if any(_offset(q, best.points[0], best.turn) > LINE_OFFSET for q in c.points())
    ]
    return _side(best, [q for c in others for q in loose_ends(c, reach)], need)


def _faces_inner(side: Outer, inner: Sequence[Vec], tolerance: float) -> bool:
    """Перпендикуляр из самой дальней от стороны точки `inner` падает на неё."""
    if not inner:
        return True
    (ax, ay), (nx, ny) = side.start, side.normal
    x, y = max(inner, key=lambda q: abs((q[0] - ax) * nx + (q[1] - ay) * ny))
    length = math.dist(side.start, side.end)
    ux, uy = (side.end[0] - ax) / length, (side.end[1] - ay) / length
    return -tolerance <= (x - ax) * ux + (y - ay) * uy <= length + tolerance
