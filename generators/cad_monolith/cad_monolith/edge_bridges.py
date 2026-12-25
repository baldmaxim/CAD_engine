"""Плита вида с заголовком, край которой толстым пером проведён с разрывами.

Обводка плиты рвётся на пилоне и колонне, у выхода лестницы, на знаке обрыва и под
наложенным сечением. Разрыв замыкается, только если это показывают линии самого листа:
концы смотрят друг на друга по одной прямой либо путь между ними начерчен более тонкой
линией. Залитая зона принимается по своей границе. Плитой становится область с подписью
толщины; область с двумя разными подписями остаётся спорной, а область, на которую указывает
надпись «Конструкции … см. том», принадлежит соседнему тому. Фундамент, который уходит в соседний
том за линию обрыва, отдаётся в спорные: лист показывает его видимую часть, но не край.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from math import hypot
from typing import Final

import pymupdf
from shapely import STRtree, union_all
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from cad_monolith import label_anchors, paint_zones
from cad_monolith.axes import Window
from cad_monolith.break_lines import break_lines
from cad_monolith.contour_plates import ContourPlates, stroke_lines
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint
from cad_monolith.label_anchors import Labels, Tag
from cad_monolith.line_ends import (
    FREE_PT,
    OFFSET_PT,
    End,
    along,
    chains_of,
    facing,
    free_ends,
    half_open,
    split,
    undashed,
)
from cad_monolith.paint_zones import BOLD_PT, MIN_PLATE_MM2, TOUCH_PT, Pen, width

# Рамки подписей, выноски и полки.
_THIN_PT: Final = 0.45
_NOTE_MM: Final = 1000.0
# Среднее перо: пилоны и парапеты; скрытые грани тоньше.
_MEDIUM_PT: Final = 0.7
_STEP: Final = 0.25
_NET_STEPS: Final = (0.25, 0.1, 0.4, 0.5)
_SAME: Final = 0.005
# Встречные концы: наибольший пустой разрыв и разрыв с линией внутри.
_OPEN_GAP_MM: Final = 1600.0
# Угол, закрытый колонной: стороны не доходят до него не дальше этого.
_OPEN_LEG_MM: Final = 620.0
_DRAWN_GAP_MM: Final = 3200.0
_DRAWN: Final = 0.95
_CLEAR_PT: Final = 2.0
# Полоса парапета или стены на краю плиты между двумя толстыми линиями.
_STRIP_MM: Final = (80.0, 620.0)
_STRIP_SHARE: Final = 0.35
_STRIP_LONG: Final = 3.0
_KEPT: Final = 0.98
# Сети с линиями среднего пера и соседнего плана: доля периметра на своей толстой линии.
_SAME_ROUGH: Final = 0.02
_WALLED: Final = 0.4
_TWIN_OWN: Final = 0.6
_TWIN_SAME: Final = 0.8
_MIN_HOLE_MM2: Final = 1e6


@dataclass(frozen=True)
class Twin:
    """План вертикалей того же листа и сдвиг, который переносит его в этот вид."""

    window: Window
    dx: float
    dy: float


@dataclass
class Bridged:
    slabs: list[Polygon] = field(default_factory=list)
    unsure: list[Polygon] = field(default_factory=list)


def _caps(chains: Sequence[LineString], k: float) -> list[End]:
    """Углы торца парапета: короткая сторона соединяет две длинные, и дальше них линий нет."""
    tree = STRtree(list(chains))
    found = []
    for chain in chains:
        for a, b in pairwise(chain.simplify(3 * FREE_PT).coords):
            size = hypot(b[0] - a[0], b[1] - a[1])
            if not _STRIP_MM[0] <= size * k <= _STRIP_MM[1]:
                continue
            nx, ny = (b[1] - a[1]) / size, (a[0] - b[0]) / size
            for dx, dy in ((nx, ny), (-nx, -ny)):
                corners = [End(Point(x, y), dx, dy) for x, y in (a, b)]
                if all(
                    not len(
                        tree.query(along(end, _CLEAR_PT), predicate="dwithin", distance=TOUCH_PT)
                    )
                    and _drawn(LineString([end.at, along(end, -_STRIP_LONG * size)]), chains, tree)
                    for end in corners
                ):
                    found += corners
    return found


def _drawn(path: LineString, pens: Sequence[LineString], tree: STRtree) -> bool:
    near = [pens[int(i)] for i in tree.query(path, predicate="dwithin", distance=TOUCH_PT)]
    if not near or path.length == 0:
        return path.length == 0
    cover = union_all(near).buffer(TOUCH_PT)
    return bool(path.intersection(cover).length >= _DRAWN * path.length)


def bridges(lines: Sequence[LineString], drawn: Sequence[LineString], k: float) -> list[LineString]:
    """Разрывы толстой обводки, которые замыкают линии листа.

    drawn — чёрные линии от среднего пера: ими начерчены пилон или стена, закрывшие край.
    """
    ends = [end for _, end in free_ends(lines)] + _caps(lines, k)
    tree = STRtree(list(drawn))
    found: list[LineString] = []
    for a, b in combinations(ends, 2):
        gx, gy = b.at.x - a.at.x, b.at.y - a.at.y
        gap = hypot(gx, gy)
        if gap == 0 or gap * k > 2 * _DRAWN_GAP_MM:
            continue
        cross = a.dx * b.dy - a.dy * b.dx
        if facing(a, b):
            link = LineString([a.at, b.at])
            if gap * k <= _OPEN_GAP_MM or (gap * k <= _DRAWN_GAP_MM and _drawn(link, drawn, tree)):
                found.append(link)
        elif abs(cross) > 0.5:
            # Угол закрыт колонной или пилоном: стороны сходятся рядом либо по его граням.
            first = (gx * b.dy - gy * b.dx) / cross
            second = (gx * a.dy - gy * a.dx) / cross
            if min(first, second) < -OFFSET_PT or max(first, second) * k > _DRAWN_GAP_MM:
                continue
            corner = Point(a.at.x + a.dx * first, a.at.y + a.dy * first)
            legs = [LineString([a.at, corner]), LineString([corner, b.at])]
            if max(first, second) * k <= _OPEN_LEG_MM or all(
                _drawn(leg, drawn, tree) for leg in legs
            ):
                found += [leg for leg in legs if leg.length > 0]
    return found


def _touches(lines: Sequence[LineString]) -> list[LineString]:
    """Концы, не доведённые до соседней линии на толщину пера: шум чертежа, а не разрыв."""
    tree = STRtree(list(lines))
    found = []
    for i, end in free_ends(lines):
        for j in map(int, tree.query(end.at, predicate="dwithin", distance=TOUCH_PT)):
            if j != i:
                link = LineString([end.at, lines[j].interpolate(lines[j].project(end.at))])
                if link.length > 0:
                    found.append(link)
    return found


def _faces(net: Sequence[BaseGeometry], same: float = _SAME) -> tuple[list[Polygon], list[Polygon]]:
    """Замкнутые области сети и те из них, что не зависят от точности узлов.

    Устойчивая область одинакова не меньше чем при трёх точностях из четырёх. Полоса парапета
    уже этой точности: она пригодна только как добавка к устойчивой плите.
    """
    runs = [list(polygonize(union_all(list(net), grid_size=step))) for step in _NET_STEPS]
    trees = [STRtree(run) for run in runs]
    steady = [
        face
        for face in runs[0]
        if sum(
            any(
                face.symmetric_difference(run[int(j)]).area < same * face.area
                for j in tree.query(face.representative_point(), predicate="within")
            )
            for run, tree in zip(runs, trees, strict=True)
        )
        >= 3
    ]
    return steady, runs[0]


def _with_strips(slab: Polygon, faces: Sequence[Polygon], k: float) -> Polygon:
    """Плита вместе с полосами парапета вдоль её края: полоса стоит на этой же плите."""
    whole = slab
    rest = [g for g in faces if _STRIP_MM[0] <= width(g) * k <= _STRIP_MM[1]]
    grown = True
    while grown:
        grown = False
        for strip in list(rest):
            if strip.distance(whole) > FREE_PT:
                continue
            shared = strip.exterior.intersection(whole.buffer(FREE_PT)).length
            if (
                shared < _STRIP_SHARE * strip.exterior.length
                or strip.intersection(whole).area > _SAME * strip.area
            ):
                continue
            joined = union_all([whole, strip], grid_size=0.01)
            if isinstance(joined, Polygon):
                whole = joined
                rest.remove(strip)
                grown = True
    return whole


def _absorb(face: Polygon, cells: Sequence[Polygon], solid: BaseGeometry) -> Polygon:
    """Область без линий, которых на плане плиты нет: они начерчены только соседним планом."""
    whole = face
    rest = [g for g in cells if g is not face]
    grown = True
    while grown:
        grown = False
        for cell in list(rest):
            seam = cell.exterior.intersection(whole.buffer(FREE_PT))
            if seam.length <= _CLEAR_PT or cell.intersection(whole).area > _SAME * cell.area:
                continue
            if seam.difference(solid).length > 0.5 * seam.length:
                joined = union_all([whole, cell], grid_size=0.01)
                if isinstance(joined, Polygon):
                    whole = joined
                    rest.remove(cell)
                    grown = True
    return _solid_rings(whole, solid)


def _tags_in(shape: Polygon, tags: Sequence[Tag]) -> list[Tag]:
    return [t for t in tags if any(shape.contains(p) for p in t.points)]


def _solid_rings(face: Polygon, solid: BaseGeometry) -> Polygon:
    """Область без колец пилонов и чужих линий: проём обведён своей толстой линией."""
    return Polygon(
        face.exterior,
        [r for r in face.interiors if r.intersection(solid).length > _DRAWN * r.length],
    )


@dataclass
class _Search:
    """Принятые и спорные области вида; каждая следующая сеть добирает оставшиеся подписи."""

    labels: Labels
    allowed: BaseGeometry
    k: float
    result: Bridged

    def take(self, faces: Sequence[Polygon], *, named: bool = False) -> None:
        """named — область узнана по тону подписанной заливки, своя подпись не обязательна."""
        slabs = self.result.slabs
        for face in faces:
            if (
                face.area * self.k * self.k < MIN_PLATE_MM2
                or face.intersection(self.allowed).area < 0.8 * face.area
                or self.is_foreign(face)
            ):
                continue
            inside = _tags_in(face, self.labels.plates)
            if not named and not any(t.own for t in inside):
                continue
            parts = [g for g in slabs if g.intersection(face).area > _SAME * g.area]
            covered = union_all(parts).intersection(face).area if parts else 0.0
            if covered >= _KEPT * face.area:
                continue
            whole = all(g.intersection(face).area >= _KEPT * g.area for g in parts)
            if len({(t.mm, t.level) for t in inside}) > 1 or not whole:
                self.result.unsure.append(face)
                continue
            slabs = [g for g in slabs if all(g is not h for h in parts)] + [face]
        self.result.slabs = slabs

    def is_foreign(self, face: Polygon) -> bool:
        """Выноска соседнего тома часто указывает на пилон, вырезанный из его же области."""
        large = [r for r in face.interiors if Polygon(r).area * self.k * self.k >= MIN_PLATE_MM2]
        body = Polygon(face.exterior, large)
        return any(body.contains(p) for p in self.labels.foreign)

    def left(self) -> list[Tag]:
        """Подписи с маркой, для которых плиты ещё нет."""
        return [
            t
            for t in self.labels.plates
            if t.own and not any(g.intersects(p) for g in self.result.slabs for p in t.points)
        ]

    def widen(self, cells: Sequence[Polygon], fresh: Sequence[Polygon]) -> None:
        self.result.slabs = [
            _with_strips(g, cells, self.k) if any(g is f for f in fresh) else g
            for g in self.result.slabs
        ]


def bridged_plates(
    pens: Sequence[Pen],
    paints: Sequence[Paint],
    labels: Labels,
    known: Sequence[Polygon],
    allowed: BaseGeometry,
    k: float,
    twin: Sequence[LineString] = (),
    seams: Sequence[LineString] = (),
    shown: Sequence[Polygon] = (),
) -> Bridged:
    """known — плиты, уже замкнутые без мостов: большая область той же плиты их заменяет.

    pens — чёрные линии вида с толщиной пера, twin — толстые линии плана вертикалей того же
    листа, перенесённые в этот вид по общим осям. seams — линии обрыва вида, shown — контуры,
    которые уже отданы в спорные: второй раз та же область не показывается.
    """
    bold = [g for g, w in pens if w >= BOLD_PT]
    found = _Search(labels, allowed, k, Bridged(list(known)))
    if not bold or not any(t.own for t in labels.plates):
        return found.result
    cuts = paint_zones.sections(paints, union_all(bold), labels.plates, k)
    edge = union_all(split(bold, _STEP))
    if cuts:
        edge = edge.difference(union_all(cuts).buffer(TOUCH_PT))
    lines = undashed(split([edge], _STEP))
    if not lines:
        return found.result
    medium = undashed(split([g for g, w in pens if _MEDIUM_PT <= w < BOLD_PT], _STEP))
    zones, strange = paint_zones.zones(paints, cuts, pens, labels.plates, k)
    borders = [g.boundary for g in zones]
    outline = [*lines, *bridges(lines, medium, k)]
    solid = union_all(outline).buffer(TOUCH_PT)

    found.take(zones, named=True)
    steady, cells = _faces([*outline, *borders])
    found.take(steady)
    found.widen(cells, found.result.slabs)
    # Подпись без марки «Пм»: парапет, площадка или плита соседнего тома — решает человек.
    named = [(g, _tags_in(g, labels.plates)) for g in steady]
    strange += [g for g, tags in named if tags and not any(t.own for t in tags)]

    if medium and (left := found.left()):
        # Плита стоит на своих стенах: остальные её стороны проведены их гранями.
        joined = split([*outline, *medium], _STEP)
        steady, cells = _faces([*joined, *_touches(joined), *borders], _SAME_ROUGH)
        walled = [_solid_rings(g, solid) for g in steady if _tags_in(g, left)]
        proven = [g for g in walled if _share(g, solid) >= _WALLED]
        strange += [g for g in walled if all(g is not h for h in proven)]
        found.take(proven)
        found.widen(cells, proven)

    if twin and (left := found.left()):
        # План вертикалей того же листа обводит ту же плиту: он показывает край, закрытый здесь
        # парапетом. Верить ему можно, только если остальной контур он повторяет.
        pair = union_all(list(twin))
        # Повторённые линии убираются, иначе двойная обводка прячет торцы парапета.
        own = split([union_all(lines).difference(pair.buffer(OFFSET_PT))], _STEP)
        joined = split([*own, *twin], _STEP)
        joined = undashed(split([*joined, *_touches(chains_of(joined))], _STEP))
        steady, cells = _faces([*joined, *bridges(joined, medium, k), *borders], _SAME_ROUGH)
        again = solid.intersection(pair.buffer(TOUCH_PT))
        whole = [_absorb(g, cells, solid) for g in steady if _tags_in(g, left)]
        found.take(
            [
                g
                for g in whole
                if _share(g, solid) >= _TWIN_OWN
                and _share(g, again) >= _TWIN_SAME * _share(g, solid)
            ]
        )

    # Край внутри плиты не замкнут: проём здесь есть, но где он кончается, лист не показал.
    # Обведённое с трёх сторон в плиту не входит и остаётся спорным.
    loops = [
        g
        for g in half_open(lines)
        if g.area * k * k >= _MIN_HOLE_MM2
        and any(h.buffer(-TOUCH_PT).contains(g) for h in found.result.slabs)
    ]
    slabs = found.result.slabs
    if loops:
        slabs = [part for g in slabs for part in polygons_of(g.difference(union_all(loops)))]
    spare = [
        g
        for g in (*found.result.unsure, *strange)
        if g.area * k * k >= MIN_PLATE_MM2
        and all(g.intersection(h).area < _KEPT * g.area for h in slabs)
        and not found.is_foreign(g)
    ]
    if seams:
        known = [*shown, *spare]
        left = [t for t in found.left() if not any(_tags_in(g, [t]) for g in known)]
        parts = _visible([*outline, *borders], seams, left)
        spare += [g for g in parts if g.area * k * k >= MIN_PLATE_MM2]
    found.result.unsure = loops + [g.exterior.buffer(1) for g in spare]
    found.result.slabs = slabs
    return found.result


def _visible(
    outline: Sequence[BaseGeometry], seams: Sequence[LineString], tags: Sequence[Tag]
) -> list[Polygon]:
    """Видимая часть плиты, которая за линией обрыва продолжается в соседнем томе.

    Границу томов лист не чертит, поэтому в область входит и полоса соседа до обрыва, и его
    выноска внутри — не повод область выбросить. Плитой она не становится: край плиты, если он
    есть, начерчен на листе соседнего тома.
    """
    net = split([*outline, *seams], _STEP)
    steady, _ = _faces([*net, *_touches(net)])
    cut = union_all(list(seams)).buffer(TOUCH_PT)
    return [g for g in steady if _tags_in(g, tags) and _share(g, cut) > 0]


def _share(face: Polygon, lines: BaseGeometry) -> float:
    return float(face.exterior.intersection(lines).length / face.exterior.length)


def complete(
    page: pymupdf.Page,
    win: Window,
    allowed: BaseGeometry,
    k: float,
    paints: Sequence[Paint],
    base: ContourPlates | None,
    twin: Twin | None = None,
    *,
    foundation: bool = False,
) -> ContourPlates | None:
    """Плиты вида с заголовком: замкнутые обводкой и добранные по разрывам, зонам и паре.

    Подпись толщины без плиты не теряется: место подписи уходит в спорные.
    foundation — собственный заголовок вида говорит о фундаменте.
    """
    area = box(*win)
    black = [(g, w) for g, w, c in stroke_lines(page) if max(c) < 0.05]
    pens = [(g, w) for g, w in black if area.contains(g)]
    thin = [g for g, w in black if w < _THIN_PT]
    labels = label_anchors.labels(page, thin, area, foundation=foundation)
    seams = break_lines([g for g in thin if g.intersects(area)]) if foundation else []
    other: list[LineString] = []
    if twin is not None:
        there = box(*twin.window)
        other = [
            translate(g, twin.dx, twin.dy) for g, w in black if w >= BOLD_PT and there.contains(g)
        ]
    before = base or ContourPlates()
    shown = [Polygon(g.exterior) for g in before.unsure]
    found = bridged_plates(pens, paints, labels, before.slabs, allowed, k, other, seams, shown)
    solid = union_all(found.slabs)
    unsure = found.unsure + [
        g
        for g in before.unsure
        if Polygon(g.exterior).intersection(solid).area < 0.5 * Polygon(g.exterior).area
    ]
    if found.slabs or unsure:
        named = [*found.slabs, *(Polygon(g.exterior) for g in unsure)]
        unsure += [
            tag.points[0].buffer(_NOTE_MM / k)
            for tag in labels.plates
            if allowed.contains(tag.points[0])
            and not any(g.intersects(p) for g in named for p in tag.points)
        ]
    if not found.slabs and not unsure:
        return None
    return ContourPlates(found.slabs, unsure, before.cuts)
