"""Поверхность кровли под накладкой (v1.35): дорожка или фундамент лежит поверх скатов.

Накладка режется поперёк там, где меняется сосед. В каждой ячейке поверхность продолжают только её
соседи: плоскость ската с другого конца дорожки сюда не доходит. Соседи, сходящиеся вниз (ендова),
дают верхнюю из плоскостей, расходящиеся (водораздел) — нижнюю. С открытой стороны (шахта, стена)
соседа нет: туда доходит скат с другой стороны дорожки, если он сходится с соседями ячейки вниз и у
видимых сторон не выше них — иначе плоскость ушла бы под воронку.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import MITRE, OVERLAY_GRID_MM, _parts
from cad_walls.roof_contacts import SAME_LINE, Contact, Side, edge_span, edges
from cad_walls.roof_surface import MIN_PIECE_MM2, Piece, Plane, highest, lowest

Vec = tuple[float, float]

# Общая сторона ячейки и ската короче не учитывается, мм.
MIN_TOUCH_MM = 5.0
# Сторона ячейки без соседа длиннее этого — открытая (короче — зазоры черчения), мм.
OPEN_MM = 100.0
# На столько скат с другой стороны дорожки может быть выше видимой поверхности, мм.
ABOVE_MM = 5.0
# Излом мельче этого уклона (0,2 ‰) — скаты в одной плоскости.
FLAT = 0.0002


@dataclass
class _Cell:
    poly: Polygon
    # номер ската-соседа -> середины общих сторон
    near: dict[int, list[Vec]] = field(default_factory=dict)
    beside: list[int] = field(default_factory=list)
    # длина границы, у которой ни ската, ни другой ячейки
    free: float = 0.0


def bend(link: Contact, planes: Mapping[int, Plane]) -> int:
    """Излом на общей линии двух скатов: 1 — ендова, -1 — водораздел, 0 — одна плоскость."""
    p, q = planes[link.a], planes[link.b]
    total = sum(
        s.length * ((q.gx - p.gx) * s.normal[0] + (q.gy - p.gy) * s.normal[1]) for s in link.sides
    )
    return 0 if abs(total) <= FLAT * link.length else 1 if total > 0 else -1


def _cut(
    fill: BaseGeometry, side: Side, at: Vec, inward: float, gap: float, reach: float
) -> list[LineString]:
    """Разрез накладки от конца общей стороны поперёк неё до противоположной границы."""
    nx, ny = side.normal[0] * inward, side.normal[1] * inward
    ray = LineString(
        [(at[0] - nx * gap, at[1] - ny * gap), (at[0] + nx * reach, at[1] + ny * reach)]
    )
    # немного дальше границы: иначе линия с ней не пересечётся
    inside = shapely.intersection(ray, fill)
    parts = [g for g in shapely.get_parts(inside) if g.geom_type == "LineString" and g.length > 1]
    here = Point(at)
    if not parts:
        return []
    first = min(parts, key=lambda g: float(g.distance(here)))
    (ax, ay), (bx, by) = first.coords[0], first.coords[-1]
    return [LineString([(ax - nx, ay - ny), (bx + nx, by + ny)])]


def cover_groups(over: set[int], links: Sequence[Contact]) -> list[set[int]]:
    """Накладки, касающиеся друг друга, — по группам."""
    out: list[set[int]] = [{i} for i in sorted(over)]
    for c in links:
        if c.a in over and c.b in over:
            first = next(g for g in out if c.a in g)
            second = next(g for g in out if c.b in g)
            if first is not second:
                first |= second
                out = [g for g in out if g is not second]
    return out


class Cover:
    """Накладки `group`, касающиеся друг друга, — одна область, разделённая на ячейки.

    `links` — соседства всех заливок участка `fills`, `over` — номера всех накладок.
    """

    def __init__(
        self,
        group: set[int],
        fills: Sequence[BaseGeometry],
        links: Sequence[Contact],
        over: set[int],
        gap: float,
        width: float,
    ) -> None:
        self.links = {(c.a, c.b): c for c in links if not {c.a, c.b} & over}
        fill = fills[min(group)]
        if len(group) > 1:
            half = gap / 2
            joined = shapely.union_all([fills[i] for i in sorted(group)])
            fill = joined.buffer(half, join_style=MITRE).buffer(-half, join_style=MITRE)
        # сосед, общая сторона и куда от неё накладка: нормаль смотрит от первого ко второму
        sides = [(c.a, s, 1.0) for c in links if c.b in group and c.a not in over for s in c.sides]
        sides += [
            (c.b, s, -1.0) for c in links if c.a in group and c.b not in over for s in c.sides
        ]
        cuts = [
            cut
            for _, side, inward in sides
            for at in (side.start, side.end)
            for cut in _cut(fill, side, at, inward, gap, 2 * width)
        ]
        noded = shapely.union_all([fill.boundary, *cuts], grid_size=OVERLAY_GRID_MM)
        inside = fill.buffer(1.0)
        self.cells = [
            _Cell(q, free=float(q.length))
            for q in _parts(shapely.polygonize([noded]))
            if q.area > MIN_PIECE_MM2 and inside.covers(q.representative_point())
        ]
        tree = STRtree([LineString([s.start, s.end]) for _, s, _ in sides])
        for cell in self.cells:
            for n in sorted(tree.query(cell.poly, predicate="dwithin", distance=gap).tolist()):
                self._touch(cell, sides[n][0], sides[n][1], gap)
        self._spread()

    def _touch(self, cell: _Cell, key: int, side: Side, gap: float) -> None:
        """Середина части стороны ската, лежащей напротив ячейки."""
        (ax, ay), (bx, by) = side.start, side.end
        length = side.length
        ux, uy = (bx - ax) / length, (by - ay) / length
        for e in edges(cell.poly):
            size = math.hypot(e[2] - e[0], e[3] - e[1])
            if abs((e[2] - e[0]) * ux + (e[3] - e[1]) * uy) < SAME_LINE * size:
                continue
            low, high = edge_span((ax, ay, bx, by), e, gap)
            if high - low >= MIN_TOUCH_MM:
                t = (low + high) / 2
                cell.near.setdefault(key, []).append((ax + ux * t, ay + uy * t))
                cell.free -= high - low

    def _spread(self) -> None:
        """Ячейка без своих скатов (перекрёсток дорожек) берёт их у соседних."""
        polys = [c.poly for c in self.cells]
        if not polys:
            return
        left, right = STRtree(polys).query(polys, predicate="dwithin", distance=1.0)
        for i, j in zip(left.tolist(), right.tolist(), strict=True):
            common = polys[i].buffer(1.0).intersection(polys[j]).area if i != j else 0.0
            if common > 2 * MIN_TOUCH_MM:
                self.cells[i].beside.append(j)
                self.cells[i].free -= common  # полоса шириной 1 мм: площадь равна длине
        while True:
            taken = {
                i: {k: list(q) for j in sorted(c.beside) for k, q in self.cells[j].near.items()}
                for i, c in enumerate(self.cells)
                if not c.near
            }
            taken = {i: near for i, near in taken.items() if near}
            if not taken:
                return
            for i, near in taken.items():
                self.cells[i].near = near

    def _meet_down(self, a: int, b: int, planes: Mapping[int, Plane], cell: _Cell) -> bool:
        """Скаты сходятся вниз (ендова): каждый у своей стороны выше продолжения другого."""
        link = self.links.get((min(a, b), max(a, b)))
        if link is not None:
            return bend(link, planes) >= 0
        rise = sum(planes[a].at(*q) - planes[b].at(*q) for q in cell.near.get(a, []))
        rise += sum(planes[b].at(*q) - planes[a].at(*q) for q in cell.near.get(b, []))
        return rise >= 0

    def surface(self, planes: Mapping[int, Plane]) -> tuple[list[Piece], float]:
        """Куски поверхности под накладкой и площадь, где её продолжить нечем."""
        out: list[Piece] = []
        lost = 0.0
        for cell in self.cells:
            own = sorted(k for k in cell.near if k in planes)
            if not own:
                lost += cell.poly.area
                continue
            # скат соседней ячейки доходит сюда, если сходится в ендову с одним из здешних
            more = {k for j in cell.beside for k in self.cells[j].near if k in planes} - set(own)
            own += sorted(k for k in more if any(self._valley(k, m, planes) for m in own))
            if cell.free > OPEN_MM:
                own += self._across(cell, own, planes)
            root = {k: k for k in own}
            for a, b in combinations(own, 2):
                if self._meet_down(a, b, planes, cell):
                    old, new = root[b], root[a]
                    root = {k: new if r == old else r for k, r in root.items()}
            faces: list[Piece] = []
            for n, bowl in enumerate(sorted(set(root.values()))):
                part = highest(cell.poly, [planes[k] for k in own if root[k] == bowl])
                faces = part if n == 0 else lowest(faces, part)
            out += faces
        return out, lost

    def _across(self, cell: _Cell, own: Sequence[int], planes: Mapping[int, Plane]) -> list[int]:
        """Скаты с другой стороны дорожки, закрывающие открытую сторону ячейки."""
        every = sorted({k for c in self.cells for k in c.near if k in planes})
        linked = {k for k in every if any(self._valley(k, m, planes) for m in own)} | set(own)
        return [
            k
            for k in every
            if k not in own
            and any(self._valley(k, m, planes) for m in linked)
            and all(
                planes[k].at(*q) <= planes[m].at(*q) + ABOVE_MM
                for m, points in cell.near.items()
                if m in planes
                for q in points
            )
        ]

    def _valley(self, a: int, b: int, planes: Mapping[int, Plane]) -> bool:
        link = self.links.get((min(a, b), max(a, b)))
        return link is not None and bend(link, planes) > 0
