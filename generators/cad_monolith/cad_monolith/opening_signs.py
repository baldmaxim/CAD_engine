"""Знак проёма поверх сплошной заливки: проём начерчен, а тон плиты под ним не вырезан.

Знак — излом из двух наклонных отрезков между противоположными углами прямоугольника проёма.
Проём вырезается, когда его граница доказана: весь контур проходит по граням стен и начерченным
линиям либо открыта одна сторона, а вершина излома отступает от обеих сторон одинаково. В остальных
случаях площадь проёма неизвестна.
"""


from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import pymupdf
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint
from cad_monolith.plan_masks import Fragment, Layers, MaskProfile

# Чёрным заливают буквы и стрелки, серым темнее плиты — косынку знака.
_SIGN_GRAY_MIN: Final = 128
# Косынка идёт вдоль двух сторон проёма и занимает меньшую часть его прямоугольника.
_SIGN_SHARE: Final = .5
# Плита видна на большей части прямоугольника — проём не вырезан.
_COVERED_SHARE: Final = .5
# Отступы вершины от двух сторон равны с точностью печати координат.
_EVEN_MM: Final = 12.
# Ближе к стороне вершина стоит у засечек и смещённых контуров, а не у знака.
_OFFSET_MM: Final = 25.
_OFFSET_SHARE: Final = 1/3
# Мельче знаков не бывает: засечки размеров и стрелки.
_MIN_SIDE_MM: Final = 120.
_MIN_LONG_MM: Final = 300.
_MAX_LONG_MM: Final = 12_000.
# Плита под знаком: меньшая доля клетки или кромка уже — неточность стыка заливок.
_LEFT_SHARE: Final = .05
_EDGE_MM: Final = 12.
# Сторона проёма закрыта, если вдоль её половины идёт грань стены или начерчена линия.
_WALL_MM: Final = 40.
_LINE_MM: Final = 10.
_SIDE_SHARE: Final = .5
_CONTOUR_SHARE: Final = .95
# Одна сторона проёма бывает открыта к плите: её положение задаёт сам знак.
_CLOSED_SIDES: Final = 3
# Излом среди плиты с одной закрытой стороной — встреча двух соседних знаков или выносок.
_SIGN_SIDES: Final = 2

type Point = tuple[float, float]


@dataclass(frozen=True)
class Sign:
    cell: Polygon
    # Сам излом: проём лежит с той же стороны стен, что и он.
    arms: LineString
    # Вершина отступает от обеих сторон одинаково.
    even: bool


def read(paths: Sequence[Mapping[str, object]], k: float) -> list[Sign]:
    """Изломы знаков проёма среди одиночных отрезков листа. `k` — мм в пункте."""
    segments: set[tuple[Point, Point]] = set()
    for path in paths:
        items = path.get("items")
        if path.get("type") != "s" or not isinstance(items, list):
            continue
        for item in items:
            if item[0] != "l":
                continue
            a, b = ((round(q.x, 1), round(q.y, 1)) for q in item[1:3]
                    if isinstance(q, pymupdf.Point))
            if a[0] != b[0] and a[1] != b[1]:
                segments.add((min(a, b), max(a, b)))
    ends: dict[Point, list[Point]] = defaultdict(list)
    for a, b in segments:
        ends[a].append(b)
        ends[b].append(a)
    found: list[Sign] = []
    for (x, y), arms in ends.items():
        if len(arms) != 2:
            continue
        (ax, ay), (cx, cy) = arms
        x0, x1, y0, y1 = min(ax, cx), max(ax, cx), min(ay, cy), max(ay, cy)
        if not (x0 < x < x1 and y0 < y < y1):
            continue
        w, h = (x1-x0) * k, (y1-y0) * k
        if min(w, h) < _MIN_SIDE_MM or not _MIN_LONG_MM <= max(w, h) <= _MAX_LONG_MM:
            continue
        # Третий угол — тот, к которому вершина ближе.
        dx, dy = min(((abs(x-u) * k, abs(y-v) * k) for u, v in ((ax, cy), (cx, ay))),
                     key=lambda d: d[0]/w + d[1]/h)
        if min(dx, dy) < _OFFSET_MM or dx > _OFFSET_SHARE * w or dy > _OFFSET_SHARE * h:
            continue
        found.append(Sign(box(x0, y0, x1, y1), LineString([(ax, ay), (x, y), (cx, cy)]),
                          abs(dx-dy) <= _EVEN_MM))
    return found


def _straight(paths: Sequence[Mapping[str, object]]) -> MultiLineString:
    """Горизонтальные и вертикальные линии листа: контуры проёмов."""
    lines: list[tuple[Point, Point]] = []
    for path in paths:
        items = path.get("items")
        if path.get("type") == "f" or not isinstance(items, list):
            continue
        for item in items:
            if item[0] == "l":
                (_, a, b), least = item, min(abs(item[1].x-item[2].x), abs(item[1].y-item[2].y))
                if least < .1 and a != b:
                    lines.append(((a.x, a.y), (b.x, b.y)))
            elif item[0] == "re":
                corners = list(box(*item[1]).exterior.coords)
                lines.extend(pairwise(corners))
    return MultiLineString(lines)


def _edges(cell: Polygon, walls: BaseGeometry, lines: BaseGeometry, k: float) -> BaseGeometry:
    """Грани стен и начерченные линии вокруг прямоугольника с допуском на их положение."""
    around = cell.buffer(2 * _WALL_MM / k)
    return unary_union([walls.intersection(around).buffer(_WALL_MM / k),
                        lines.intersection(around).buffer(_LINE_MM / k)])


def _closed(cell: Polygon, edges: BaseGeometry) -> int:
    """Сколько сторон прямоугольника проходит по стенам или начерчено."""
    return sum(edges.intersection(side).length >= _SIDE_SHARE * side.length
               for side in map(LineString, pairwise(cell.exterior.coords)))


def _outlined(opening: BaseGeometry, edges: BaseGeometry) -> bool:
    contour = opening.boundary
    return bool(edges.intersection(contour).length >= _CONTOUR_SHARE * contour.length > 0)


def _inside(cell: Polygon, sign: BaseGeometry, walls: BaseGeometry) -> BaseGeometry:
    """Часть прямоугольника по ту же сторону стен, что и знак."""
    reach = _LEFT_SHARE * max(sign.length, sign.area)
    return unary_union([part for part in polygons_of(cell.difference(walls))
                        if max((shared := part.intersection(sign)).length, shared.area) > reach])


def _dark(
    paints: Sequence[Paint], plate: BaseGeometry, walls: BaseGeometry, profile: MaskProfile,
    k: float,
) -> list[tuple[Polygon, BaseGeometry]]:
    """Прямоугольники тёмных косынок, под которыми осталась плита, и проёмы в них."""
    found: list[tuple[Polygon, BaseGeometry]] = []
    for paint in paints:
        sign = paint.shape
        if not _SIGN_GRAY_MIN <= paint.gray < profile.gray_min or sign.is_empty:
            continue
        cell = box(*sign.bounds)
        inside = _inside(cell, sign, walls)
        rest = inside.difference(sign)
        if (
            cell.area * k * k >= profile.min_vertical_m2 * 1e6
            and sign.area < _SIGN_SHARE * cell.area
            and rest.intersection(plate).area > _COVERED_SHARE * rest.area
        ):
            found.append((cell, inside))
    return found


def _cut(layers: Layers, cells: Sequence[BaseGeometry], profile: MaskProfile, k: float) -> None:
    """Вырезать проёмы из плиты. Уже вырезанная часть и остаток — один проём."""
    whole = unary_union(cells)
    # Полоска между проёмом и стеной уже кромки — неточность знака, а не плита.
    layers.slab = [part for g in layers.slab for part in polygons_of(g.difference(whole))
                   if not part.buffer(-_EDGE_MM / k).is_empty]
    proofs = layers.evidence
    holes = [(g, proofs.pop(f"slab_hole-{i}", None)) for i, g in enumerate(layers.openings)]
    for cell in cells:
        for void in polygons_of(cell):
            near = [i for i, (g, _) in enumerate(holes) if g.intersection(void).area > 0]
            joined = unary_union([void, *(holes[i][0] for i in near)])
            if near and isinstance(joined, Polygon):
                # Доказательство снято с прежнего контура: выросшему проёму оно не подходит.
                old, proof = holes[near[0]]
                holes[near[0]] = (joined, proof if len(near) == 1 and joined.equals(old) else None)
                holes = [hole for i, hole in enumerate(holes) if i not in near[1:]]
            elif void.area * k * k < profile.small_ring_m2 * 1e6:
                layers.review.append(Fragment("ring", "small_ring", void))
            else:
                holes.append((void, None))
    layers.openings = [g for g, _ in holes]
    proofs.update({f"slab_hole-{i}": proof for i, (_, proof) in enumerate(holes) if proof})


def apply(
    layers: Layers, paths: Sequence[Mapping[str, object]], paints: Sequence[Paint],
    profile: MaskProfile, k: float,
) -> bool:
    """Вырезать проёмы по знакам. True — под каким-то знаком площадь плиты осталась неизвестной."""
    walls = unary_union(layers.vertical)
    plate = unary_union(layers.slab).difference(walls)
    lines = _straight(paths)
    clear: list[BaseGeometry] = []
    doubtful: list[BaseGeometry] = []
    for sign in read(paths, k):
        inside = _inside(sign.cell, sign.arms, walls)
        under = inside.intersection(plate)
        if under.area <= _LEFT_SHARE * inside.area or under.buffer(-_EDGE_MM / k).is_empty:
            continue
        edges = _edges(sign.cell, walls, lines, k)
        closed = _closed(sign.cell, edges)
        if closed >= _SIGN_SIDES:
            sure = (sign.even and closed >= _CLOSED_SIDES) or _outlined(inside, edges)
            (clear if sure else doubtful).append(inside)
    for cell, inside in _dark(paints, plate, walls, profile, k):
        sure = _outlined(inside, _edges(cell, walls, lines, k))
        (clear if sure else doubtful).append(inside)
    read_cells = unary_union(clear)
    doubtful = [g for g in doubtful if g.difference(read_cells).area > _LEFT_SHARE * g.area]
    if clear:
        _cut(layers, clear, profile, k)
    layers.review.extend(Fragment("ring", "covered_opening", g)
                         for g in polygons_of(unary_union(doubtful)))
    return bool(doubtful)
