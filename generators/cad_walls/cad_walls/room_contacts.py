"""Проёмы и границы без стен на контуре помещения для блока `rooms` (v1.38).

Из завода вычитается настоящая длина касания: проём может стоять на двух помещениях, его могут
закрывать короб или пунктир кухонной зоны. Один участок контура вычитается один раз, даже если на
нём лежат два затвора или затвор и граница без стены.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import MITRE
from cad_walls.params import Params
from cad_walls.room_doors import KIND_DOOR, KIND_GAP, KIND_WINDOW, TOUCH_MM, Closer, Pt

# Участок, общий для двух затворов, достаётся первому из этого списка: у двери ширина доказана.
ORDER = (KIND_DOOR, KIND_GAP, KIND_WINDOW)
# Участки контура совпадают, если расстояние между ними не больше, мм.
SAME_MM = 1.0


@dataclass(frozen=True)
class Span:
    """Участок контура вдоль отрезка a-b: от и до по отрезку, отступ от него и сама линия."""

    lo: float
    hi: float
    off: float
    line: LineString


@dataclass(frozen=True)
class Contact:
    """Проём на контуре помещения: линия на его грани, ширина и участки контура."""

    closer: Closer
    line: tuple[Pt, Pt]
    width: float
    parts: tuple[LineString, ...]


def _span(line: LineString, a: Pt, b: Pt) -> Span | None:
    """Линия контура участком вдоль отрезка a-b; за концами отрезка — отрезана."""
    width = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / width, (b[1] - a[1]) / width
    p, q = line.coords[0], line.coords[-1]
    s, t = ((x - a[0]) * ux + (y - a[1]) * uy for x, y in (p, q))
    off = (p[1] - a[1]) * ux - (p[0] - a[0]) * uy
    if s > t:
        p, q, s, t = q, p, t, s
    lo, hi = max(s, 0.0), min(t, width)
    if hi <= lo:
        return None
    ends = [
        (p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f)
        for f in ((lo - s) / (t - s), (hi - s) / (t - s))
    ]
    return Span(lo, hi, off, LineString(ends))


def spans(
    face: Polygon, shell: BaseGeometry, a: Pt, b: Pt, taken: Sequence[LineString] = ()
) -> list[Span]:
    """Части контура грани вдоль отрезка a-b в пределах `shell`, кроме уже вычтенных `taken`."""
    width = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / width, (b[1] - a[1]) / width
    out: list[Span] = []
    for ring in (face.exterior, *face.interiors):
        for p, q in itertools.pairwise(ring.coords):
            length = math.dist(p, q)
            if length <= 0 or abs((q[0] - p[0]) * ux + (q[1] - p[1]) * uy) < 0.99 * length:
                continue
            cut = LineString([p, q]).intersection(shell)
            if cut.is_empty or cut.geom_type != "LineString":
                continue
            found = _span(cut, a, b)
            if found is not None:
                out += _rest(found, a, b, taken)
    return out


def _rest(span: Span, a: Pt, b: Pt, taken: Sequence[LineString]) -> list[Span]:
    """Участок без уже вычтенных; линия, лишь упёршаяся в него концом, его не занимает."""
    strips = [
        x.buffer(SAME_MM, cap_style="flat") for x in taken if x.distance(span.line) <= SAME_MM
    ]
    used = [x for x in strips if x.intersection(span.line).length > 2 * SAME_MM]
    if not used:
        return [span]
    left = shapely.get_parts(span.line.difference(shapely.union_all(used)))
    found = [_span(g, a, b) for g in left if isinstance(g, LineString) and not g.is_empty]
    return [x for x in found if x is not None]


def contacts(face: Polygon, shut: Sequence[Closer], params: Params) -> list[Contact]:
    """Проёмы помещения: части контура, лежащие на затворах вдоль проёма. Короче
    `room_opening_min_mm` — касание угла. Окна идут последними: у проёмов участков не отнимают."""
    least = params.num("room_opening_min_mm")
    out: list[tuple[int, Contact]] = []
    taken: list[LineString] = []
    for n in sorted(range(len(shut)), key=lambda n: (ORDER.index(shut[n].kind), n)):
        c = shut[n]
        near = c.shell.buffer(TOUCH_MM, join_style=MITRE)
        if not near.intersects(face):
            continue
        found = spans(face, near, c.a, c.b, taken)
        ux, uy = (c.b[0] - c.a[0]) / c.width, (c.b[1] - c.a[1]) / c.width
        # помещение видит одну сторону проёма; при двух (проём внутри помещения) — обе
        for side in ([s for s in found if s.off < 0], [s for s in found if s.off >= 0]):
            total = sum(s.hi - s.lo for s in side)
            if not side or total < least:
                continue
            lo, hi = min(s.lo for s in side), max(s.hi for s in side)
            off = max(side, key=lambda s: s.hi - s.lo).off
            line = (
                (c.a[0] + ux * lo - uy * off, c.a[1] + uy * lo + ux * off),
                (c.a[0] + ux * hi - uy * off, c.a[1] + uy * hi + ux * off),
            )
            parts = tuple(s.line for s in side)
            out.append((n, Contact(c, line, total, parts)))
            taken += parts
    return [contact for _, contact in sorted(out, key=lambda x: x[0])]
