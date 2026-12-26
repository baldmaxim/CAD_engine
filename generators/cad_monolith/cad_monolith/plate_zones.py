"""Участки плиты с другой толщиной или отметкой и толщина плиты в точке.

Участок принимается, только если его край начерчен на листе, а внутри стоит его подпись (или в
него приходит её выноска) и других подписей в нём нет. Остальное — «неясная зона»: плита остаётся
с основной толщиной. Откосы и стенки приямков не считаются: на плане их сечения нет.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from shapely import STRtree, buffer, union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge as line_merge
from shapely.ops import nearest_points, polygonize

from cad_monolith.geom import parts_of, polygons_of
from cad_monolith.sheet_marks import (
    THIN,
    PointXY,
    Record,
    Seg,
    ThicknessNote,
    dash_runs,
    dashed,
)
from cad_monolith.stroke_contacts import round_contacts

# Точность узлов: область обязана совпасть при трёх значениях из четырёх.
_STEPS = (0.12, 0.24, 0.36, 0.48)
_MIN_ZONE_MM2 = 0.2e6
# Доля края участка, начерченная линией, стеной или краем плиты.
_CLOSED = 0.95
# Край заливки виден и сам: линии закрывают от 0,87 у подписанных зон, у обрезков до 0,64.
# Просвет — не шире проёма: у верных зон до 1,53 м, у заливки без клипа (К1 15) 2,7 м.
_CLOSED_FILL = 0.85
_MAX_GAP_MM = 2000.0
_DOOR_MM = 2500.0
# Доля подписанной площади, с которой толщина считается основной, и доля плиты под подписями.
_MAIN_SHARE = 0.5
_LABELLED_SHARE = 0.1
# Метка на плане у выноски, для которой области не нашлось.
_SPOT_PT = 12.0
# Обрезок у края соседнего участка — не участок.
_MIN_PIECE_MM2 = 5e4
_INK_PT = 1.2
_SEAM_PT = 0.3
# Полоска уже двух таких — остаток заливки вдоль границы участка.
_THIN_PIECE_PT = 5.0
# Просвет в заливке меньше — подпись или знак поверх неё, а не вырез.
_MIN_VOID_MM2 = 1e6
# Подложка соседнего здания светлее 0,7: участки она не ограничивает.
_UNDERLAY_GRAY = 0.7
# Просвет между штрихами пунктира: 7,1 pt на К1–К8.
_DASH_GAP_PT = 9.0


@dataclass(frozen=True)
class Zone:
    shape: Polygon
    mm: int | None
    top: float | None
    note: Polygon | None
    closed: float
    reason: str | None = None
    painted: bool = False
    # Толщина участков того же тона: подсказка человеку, в объём не входит.
    hint_mm: int | None = None


@dataclass(frozen=True)
class Part:
    """Кусок площади с одной толщиной: mm пусто — толщина не определена."""

    shape: BaseGeometry
    mm: int | None
    top: float | None


@dataclass(frozen=True)
class Plate:
    shape: BaseGeometry
    mm: int | None = None
    top: float | None = None
    zones: tuple[Zone, ...] = ()
    unresolved: tuple[Zone, ...] = ()
    # Основания толщины: подписи на площади плит и замкнутые области с подписью.
    notes: tuple[ThicknessNote, ...] = ()
    labelled: tuple[Zone, ...] = ()
    # Плиты вида, у которых своя толщина или отметка не та, что у основной площади вида.
    others: tuple[Part, ...] = ()
    # Заливки листа: подпись на них называет толщину залитого места, а не плиты вокруг.
    fills: BaseGeometry = field(default_factory=Polygon)
    # Вертикали: заливки под ними не видно.
    walls: BaseGeometry = field(default_factory=Polygon)

    def bare(self, shape: BaseGeometry, known: Sequence[Zone] = ()) -> bool:
        """Осталась незалитая часть без своей области: подпись на заливке не про неё.

        Белая клетка среди стен — тоже: шахта это или плита, без знака проёма не видно.
        """
        taken = [self.fills, self.walls.buffer(0.5), *(z.shape for z in known)]
        rest = shape.difference(union_all(taken))
        return bool(rest.area >= _LABELLED_SHARE * shape.area)

    def plates(self) -> list[Part]:
        """Площадь вида по плитам: основная толщина и плиты со своей."""
        ground = self.shape
        if self.others:
            ground = ground.difference(union_all([p.shape for p in self.others]))
        return [Part(ground, self.mm, self.top), *self.others]

    def host(self, area: BaseGeometry) -> tuple[int | None, float | None]:
        """Толщина и отметка той плиты, на которой лежит площадь."""
        spot = area.representative_point()
        own = next((p for p in self.others if _filled(p.shape).contains(spot)), None)
        return (own.mm, own.top) if own else (self.mm, self.top)

    def under(self, area: BaseGeometry) -> list[Part]:
        """Разбивка площади по участкам плиты; за краем плиты толщина 0."""
        parts = [Part(z.shape.intersection(area), z.mm, z.top) for z in self.zones]
        doubt = union_all([z.shape for z in self.unresolved]).difference(
            union_all([z.shape for z in self.zones])
        )
        rest = area.intersection(self.shape).difference(
            union_all([doubt, *(z.shape for z in self.zones)])
        )
        for own in self.others:
            parts.append(Part(rest.intersection(own.shape), own.mm, own.top))
            rest = rest.difference(own.shape)
        parts += [Part(rest, self.mm, self.top), Part(doubt.intersection(area), None, None)]
        parts.append(Part(area.difference(self.shape), 0, None))
        return [p for p in parts if p.shape.area > 1e-6]


def _filled(shape: BaseGeometry) -> BaseGeometry:
    return union_all([Polygon(g.exterior) for g in polygons_of(shape)])


def _rings(path: Record) -> BaseGeometry:
    """Залитая область пути: кольца разных подпутей не сшиваются."""
    rings: list[list[PointXY]] = []
    line: list[PointXY] = []
    for item in path["items"]:
        if item[0] in ("l", "c"):
            a, b = item[1], item[-1]
            if not line or line[-1] != (a.x, a.y):
                line = [(a.x, a.y)]
                rings.append(line)
            line.append((b.x, b.y))
            continue
        line = []
        if item[0] == "re":
            r = item[1]
            rings.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
        elif item[0] == "qu":
            q = item[1]
            rings.append([(p.x, p.y) for p in (q.ul, q.ur, q.lr, q.ll)])
    result: BaseGeometry = Polygon()
    for ring in rings:
        if len(ring) < 3:
            continue
        shape = Polygon(ring).buffer(0)
        nested = path.get("even_odd") or result.contains(shape)
        result = result.symmetric_difference(shape) if nested else result.union(shape)
    return result


def tones(drawings: Iterable[Record], area: BaseGeometry) -> dict[int, BaseGeometry]:
    """Видимые серые заливки внутри area: поздняя заливка закрывает раннюю.

    drawings — с клипами: полосу другой толщины CAD рисует прямоугольником под клипом.
    """
    seen: list[tuple[int, BaseGeometry]] = []
    clips: list[tuple[int, Record]] = []
    for path in drawings:
        while clips and clips[-1][0] >= path["level"]:
            clips.pop()
        if path["type"] == "clip":
            clips.append((path["level"], path))
            continue
        color = path.get("fill")
        if not color or path["type"] not in ("f", "fs") or (path.get("fill_opacity") or 0) < 0.99:
            continue
        shape = _rings(path).intersection(area)
        for _, clip in clips:
            if shape.area >= 1:
                shape = shape.intersection(_rings(clip))
        if shape.area < 1:
            continue
        seen = [(tone, g.difference(shape)) for tone, g in seen]
        if max(color) - min(color) <= 0.05 and 0.35 < color[0] < 0.985:
            seen.append((round(color[0] * 255), shape))
    groups: dict[int, list[BaseGeometry]] = defaultdict(list)
    for tone, g in seen:
        groups[tone].append(g)
    return {tone: union_all(gs) for tone, gs in groups.items()}


def _steady_faces(lines: Sequence[LineString], points: Sequence[PointXY]) -> list[Polygon | None]:
    """Замкнутая линиями область вокруг каждой точки, не зависящая от точности узлов."""
    runs: list[list[Polygon | None]] = []
    for step in _STEPS:
        faces = list(polygonize(union_all(list(lines), grid_size=step)))
        tree = STRtree(faces)
        hits = [tree.query(Point(p), predicate="within") for p in points]
        runs.append([faces[int(h[0])] if len(h) == 1 else None for h in hits])
    result: list[Polygon | None] = []
    for row in zip(*runs, strict=True):
        known = [g for g in row if g is not None]
        # Узлы сдвигают край до шага сетки: у мелкой ячейки это заметная доля площади.
        steady = (
            g
            for g in known
            if sum(
                g.symmetric_difference(h).area <= 0.005 * g.area + 0.25 * g.length for h in known
            )
            >= 3
        )
        result.append(next(steady, None))
    return result


def _corners(dashes: Sequence[LineString], others: Sequence[LineString]) -> list[LineString]:
    """Пунктир не доходит до угла или до стены на просвет штриха: соединить с ближайшей линией."""
    lines = [*dashes, *others]
    tree = STRtree(lines)
    links: list[LineString] = []
    for i, line in enumerate(dashes):
        own = line.buffer(0.1)
        for end in (Point(line.coords[0]), Point(line.coords[-1])):
            # Штрихи самого пунктира лежат на нём и углом не считаются.
            near = [int(j) for j in tree.query(end, "dwithin", _DASH_GAP_PT) if int(j) != i]
            gaps = [(end.distance(lines[j]), j) for j in near if not own.covers(lines[j])]
            if gaps and (best := min(gaps))[0] > 0.05:
                links.append(LineString(nearest_points(end, lines[best[1]])))
    return links


def _doorways(segs: Sequence[Seg], walls: BaseGeometry, k: float) -> list[LineString]:
    """Линии проёма в стене: тонкие, от угла одной стены до угла другой."""
    corners = [
        Point(p)
        for g in polygons_of(walls)
        for ring in (g.exterior, *g.interiors)
        for p in ring.coords[:-1]
    ]
    if not corners:
        return []
    tree = STRtree(corners)
    thin = [s for s in segs if s.solid and s.pen <= THIN]
    lines = [*(s.line for s in thin), *dash_runs(thin, 0.0, THIN)]
    return [
        g
        for g in lines
        if g.length * k <= _DOOR_MM
        and all(len(tree.query(Point(p), "dwithin", _INK_PT)) for p in g.coords)
    ]


def _whole(shape: Polygon, solid: BaseGeometry, small: float) -> Polygon:
    """Вертикали внутри участка плита накрывает; остальные пустоты остаются."""
    voids = [ring for ring in shape.interiors if Polygon(ring).difference(solid).area > small]
    return Polygon(shape.exterior, voids)


def _fills(
    painted: dict[int, BaseGeometry], solid: BaseGeometry, small: float
) -> list[tuple[int, Polygon]]:
    """Связные области одного тона; поверх заливки лежат подписи, выноски и стены."""
    return [
        (tone, _whole(part, solid, small))
        for tone, shape in painted.items()
        for part in polygons_of(shape.buffer(1.0).buffer(-1.0))
    ]


def _unlabelled(
    fills: Sequence[tuple[int, Polygon]],
    accepted: Sequence[Zone],
    found: Plate,
    solid: BaseGeometry,
    small: float,
) -> list[Zone]:
    """Заливка тоном другой толщины, чем у своей плиты, но без подписи: толщина не определена."""
    known = union_all([z.shape for z in (*found.zones, *found.unresolved)]).buffer(_SEAM_PT)
    painted = {
        t: union_all([g for tone, g in fills if tone == t]) for t in sorted({t for t, _ in fills})
    }
    read = [
        (z.mm, g)
        for z in accepted
        for g in polygons_of(z.shape.intersection(found.shape))
        if g.area > small
    ]
    result: list[Zone] = []
    for own in found.plates():
        if own.mm is None:
            continue
        main = union_all([z.shape for z in accepted if (z.mm, z.top) == (own.mm, own.top)])
        for tone, ground in painted.items():
            values = {
                mm for mm, g in read if mm != own.mm and ground.intersection(g).area > 0.5 * g.area
            }
            # Тон самой плиты ничего не говорит о толщине.
            if not values or ground.intersection(main).area > 0.5 * main.area:
                continue
            hint = values.pop() if len(values) == 1 else None
            result += [
                Zone(part, None, None, None, 0.0, "no_label", hint_mm=hint)
                for t, g in fills
                if t == tone
                for part in polygons_of(g.intersection(own.shape).difference(known))
                if part.difference(solid).area > small and part.buffer(-_THIN_PIECE_PT).area > 0
            ]
    return result


def _drawn(edge: BaseGeometry, ink: STRtree) -> tuple[float, float]:
    """Доля края, вдоль которой на листе есть линия, и самый длинный просвет."""
    near = ink.geometries[ink.query(edge, "dwithin", _INK_PT)]
    bare = edge.difference(union_all(buffer(near, _INK_PT, quad_segs=2)))
    gaps = [
        g.length for g in parts_of(line_merge(bare) if bare.geom_type != "LineString" else bare)
    ]
    return 1 - bare.length / edge.length, max(gaps, default=0.0)


def find(
    plate: BaseGeometry,
    walls: BaseGeometry,
    segs: Sequence[Seg],
    layered: Iterable[Record],
    notes: Sequence[ThicknessNote],
    k: float,
    slabs: Sequence[BaseGeometry] = (),
) -> Plate:
    """plate — принятая плита листа с вырезами; толщины читаются только с её площади.

    layered — пути листа с клипами, в порядке отрисовки. slabs — отдельные плиты вида: у плит
    без зазора общий контур, а толщины у каждой свои.
    """
    cover = _filled(plate)
    spots = [
        (Point(at), i)
        for i, note in enumerate(notes)
        for at in note.at
        if cover.contains(Point(at))
    ]
    if not spots:
        return Plate(plate)
    field = cover.buffer(3)
    own = [s for s in segs if s.gray <= _UNDERLAY_GRAY and field.covers(s.line)]
    # Плита из смежных заливок: шов между ними — не край участка.
    whole = plate.buffer(_SEAM_PT, join_style="mitre").buffer(-_SEAM_PT, join_style="mitre")
    edges = [
        LineString(ring.coords)
        for g in [*polygons_of(walls), *polygons_of(whole)]
        for ring in (g.exterior, *g.interiors)
    ]
    thick = [(s.line, s.pen) for s in own if s.solid and 3 <= s.pen <= 6]
    dashes = dashed(own)
    net = [g for g, _ in thick] + round_contacts(thick, 0.5) + edges
    ink = STRtree([*edges, *dashes, *(s.line for s in own if s.solid and s.pen >= 1.9)])
    # Подпись стоит на белом поверх заливки: её место — та же область.
    unit, solid = k * k, union_all([walls.buffer(0.5), *(n.frame.buffer(1) for n in notes)])
    small = _MIN_VOID_MM2 / unit
    anchors = [(p.x, p.y) for p, _ in spots]

    def closed_by(lines: Sequence[LineString]) -> list[Polygon]:
        return [_whole(g, solid, small) for g in _steady_faces(lines, anchors) if g is not None]

    gray = tones(layered, cover)
    fills, ground = _fills(gray, solid, small), union_all(list(gray.values()))
    painted = [g for _, g in fills]
    filled = union_all(painted)
    on_fill = {i for p, i in spots if filled.contains(p)}
    read = Plate(plate, fills=filled, walls=walls)
    faces = closed_by(net)
    accepted: list[Zone] = []
    open_: list[Zone] = []
    taken: BaseGeometry = Polygon()
    used: set[int] = set()
    aside: set[int] = set()

    def accept(
        shapes: Sequence[Polygon], *, fill_edge: bool = False, any_top: bool = False
    ) -> None:
        nonlocal taken
        for shape in sorted(shapes, key=lambda g: g.area):
            inside = {
                i
                for p, i in spots
                if i not in aside and shape.contains(p) and not taken.contains(p)
            }
            if inside and inside <= on_fill and read.bare(shape):
                # Область шире заливки: подпись на заливке говорит о залитом месте, а не о ней.
                continue
            values = {(notes[i].mm, notes[i].top) for i in inside}
            if any_top and len({mm for mm, _ in values}) == 1:
                values = {(mm, None) for mm, _ in values}
            if len(values) != 1 or shape.area * unit < _MIN_ZONE_MM2:
                continue
            closed, gap = _drawn(shape.exterior, ink)
            (mm, top), note = values.pop(), notes[min(inside)].box
            parts = polygons_of(shape.difference(taken))
            if closed < _CLOSED and not (
                fill_edge and closed >= _CLOSED_FILL and gap * k <= _MAX_GAP_MM
            ):
                if not any(shape.equals_exact(z.shape, 0.1) for z in open_):
                    open_.append(Zone(shape, mm, top, note, closed, "open_edge"))
                continue
            accepted.extend(
                Zone(
                    g,
                    mm,
                    top,
                    note,
                    closed,
                    painted=ground.intersection(g).area > 0.5 * g.difference(solid).area,
                )
                for g in parts
                if g.area * unit > _MIN_PIECE_MM2
            )
            taken = taken.union(shape)
            used.update(inside)

    # Сплошная толстая линия надёжнее края заливки, край заливки — надёжнее пунктира.
    for _ in range(2):
        accept(faces)
        accept(painted, fill_edge=True)
    everything = {i for _, i in spots}
    solid_middle = [s.line for s in own if s.solid and THIN < s.pen < 3]
    middle = [*solid_middle, *dashes]
    for extra in (_corners(dashes, [*solid_middle, *net]), _doorways(own, walls, k)):
        if len(used) < len(everything):
            middle = [*middle, *extra]
            accept(closed_by([*net, *middle]))
            accept(faces)
    # Подписи одной толщины с разными отметками: толщина известна, отметка — нет.
    accept(faces, any_top=True)
    # Выноска без своей области остаётся неясной и чужой подписи не мешает; лишний конец
    # выноски, у которой область уже есть, — тоже.
    aside.update(i for i in everything if notes[i].by_leader)
    accept(faces)
    lost = [notes[i] for i in sorted({i for _, i in spots} - used)]
    read = replace(
        read, notes=tuple(notes[i] for i in sorted(everything)), labelled=tuple(accepted)
    )
    found = _split(read, slabs or polygons_of(plate), open_, lost, _MIN_PIECE_MM2 / unit)
    return replace(
        found,
        unresolved=(*found.unresolved, *_unlabelled(fills, accepted, found, solid, small)),
    )


def _main(
    accepted: Sequence[Zone], shape: BaseGeometry, read: Plate
) -> tuple[int | None, float | None]:
    """Основная толщина и отметка — у большей части подписанной площади.

    Участки другой толщины CAD заливает серым, поэтому незалитое важнее залитого. Подпись участка
    становится основной, только если залита сама плита.
    """
    area = shape.area
    plain = [z for z in accepted if not z.painted]
    if sum(z.shape.area for z in plain) < _LABELLED_SHARE * area:
        if read.bare(shape, accepted):
            return None, None
        plain = list(accepted)
    by_mm: dict[int | None, float] = defaultdict(float)
    by_top: dict[tuple[int | None, float | None], float] = defaultdict(float)
    for z in plain:
        by_mm[z.mm] += z.shape.area
        by_top[z.mm, z.top] += z.shape.area
    total = sum(by_mm.values())
    main = max(by_mm, key=lambda mm: by_mm[mm], default=None)
    if main is None or total < _LABELLED_SHARE * area or by_mm[main] < _MAIN_SHARE * total:
        return None, None
    tops = {top: size for (mm, top), size in by_top.items() if mm == main}
    return main, max(tops, key=lambda top: tops[top])


def _over_seam(
    zone: Zone,
    slabs: Sequence[tuple[BaseGeometry, float | None]],
    notes: Sequence[ThicknessNote],
    small: float,
) -> list[Zone]:
    """Участок через шов плит — по куску на плиту, у каждой своя поправка; прочие не меняются.

    slabs — плиты вида с подписанной отметкой верха. Край, заливка и толщина у кусков общие, а
    отметка стоит у подписи. Кусок без подписи берёт её, если верх его плиты подписан и вровень с
    участком или с плитой под подписью; иначе ровный участок или идёт по плите, не видно.
    """
    over = [
        (level, pieces)
        for slab, level in slabs
        if (pieces := [g for g in polygons_of(zone.shape.intersection(slab)) if g.area > small])
    ]
    if len(over) < 2:
        return [zone]
    own = [n for n in notes if (n.mm, n.top) == (zone.mm, zone.top)]
    parts = [
        (g, level, next((n.box for n in own if any(g.contains(Point(at)) for at in n.at)), None))
        for level, pieces in over
        for g in pieces
    ]
    flush = {zone.top, *(level for _, level, label in parts if label)} - {None}
    return [
        replace(
            zone,
            shape=g,
            top=zone.top if label or level in flush else None,
            note=label or zone.note,
        )
        for g, level, label in parts
    ]


def _split(
    read: Plate,
    slabs: Sequence[BaseGeometry],
    open_: Sequence[Zone],
    lost: Sequence[ThicknessNote],
    small: float,
) -> Plate:
    """Участки — то, что отличается толщиной или отметкой от своей плиты, а не от всего вида."""
    accepted = read.labelled
    main = _main(accepted, read.shape, read)
    others: list[Part] = []
    levels: list[tuple[BaseGeometry, float | None]] = []
    for slab in slabs if len(slabs) > 1 else ():
        own = _own(slab, read)
        levels.append((slab, own.top))
        # Плита без своей толщины участков не проверяет: остаётся толщина вида.
        if own.mm is not None and (own.mm, own.top) != main:
            others.append(Part(slab, own.mm, own.top))
    found = replace(read, mm=main[0], top=main[1], others=tuple(others))
    taken = union_all([z.shape for z in accepted])
    zones: list[Zone] = []
    beyond: list[Zone] = []
    for z in accepted:
        parts = _over_seam(z, levels, read.notes, small)
        # С плитой сравнивается сама область: её кусок без отметки участком от этого не станет.
        different = [
            Zone(g, part.mm, part.top, part.note, part.closed)
            for part in parts
            for own in found.plates()
            if (z.mm, z.top) != (own.mm, own.top)
            for g in polygons_of(part.shape.intersection(own.shape))
            if g.area > small
        ]
        # Куски за швом — в конце: номера остальных участков не сдвигаются.
        head = 1 if len(parts) > 1 else len(different)
        zones += different[:head]
        beyond += different[head:]
    # Незамкнутый участок с той же толщиной и отметкой, что у плиты, количества не меняет.
    doubts = [
        z
        for z in open_
        if (z.mm, z.top) != found.host(z.shape)
        and not taken.contains(z.shape.representative_point())
    ]
    known = union_all([z.shape for z in doubts])
    doubts += [
        Zone(
            Point(n.at[0]).buffer(_SPOT_PT) if n.by_leader else n.box,
            n.mm,
            n.top,
            n.box,
            0.0,
            "no_region",
        )
        for n in lost
        if (n.mm, n.top) != found.host(Point(n.at[0]))
        and not any(known.contains(Point(at)) for at in n.at)
    ]
    return replace(found, zones=(*zones, *beyond), unresolved=tuple(doubts))


def record(zone: Zone, plate: Plate, k: float) -> dict[str, Any]:
    """Поля элемента: толщина, отметка, поправка объёма к плите, на которой лежит участок."""
    base, level = plate.host(zone.shape)
    delta = None
    if zone.reason is None and zone.mm is not None and base is not None:
        delta = round(zone.shape.area * k * k * (zone.mm - base) / 1e9, 3)
    hint = {}
    if zone.hint_mm is not None and base is not None:
        extra = zone.shape.area * k * k * (zone.hint_mm - base) / 1e9
        hint = {"candidate_mm": zone.hint_mm, "volume_candidate_m3": round(extra, 3)}
    return {
        "mm": zone.mm,
        "top_mm": millimetres(zone.top),
        "plate_mm": base,
        "plate_top_mm": millimetres(level),
        "volume_delta_m3": delta,
        "closed_share": round(zone.closed, 3),
        "label_pt": [round(v, 1) for v in zone.note.bounds] if zone.note else None,
        **({"reason": zone.reason} if zone.reason else {}),
        **hint,
    }


def summary(plate: Plate) -> dict[str, Any]:
    return {
        "plate_mm": plate.mm,
        "plate_top_mm": millimetres(plate.top),
        "zones": len(plate.zones),
        "unresolved": len(plate.unresolved),
    }


@dataclass(frozen=True)
class _Basis:
    mm: int | None
    top: float | None
    source: str
    proof: Sequence[ThicknessNote]
    notes: Sequence[ThicknessNote]


def _own(shape: BaseGeometry, plate: Plate) -> _Basis:
    """Толщина и верх одной плиты вида по её собственным подписям и областям."""
    cover = _filled(shape)
    notes = [n for n in plate.notes if any(cover.contains(Point(at)) for at in n.at)]
    own = [
        replace(z, shape=g)
        for z in plate.labelled
        for g in polygons_of(z.shape.intersection(shape))
    ]
    mm, top = _main(own, shape, plate)
    if mm is not None:
        proof = [n for n in notes if n.mm == mm and n.top == top] or [
            n for n in notes if n.mm == mm
        ]
        return _Basis(mm, top, "region", proof, notes)
    known = union_all([z.shape for z in own])
    free = [n for n in notes if not all(known.contains(Point(at)) for at in n.at)] or notes
    proof = free
    if plate.bare(shape, own):
        # Незалитую часть называет только подпись на ней самой.
        beside = [n for n in notes if not all(plate.fills.contains(Point(at)) for at in n.at)]
        proof = [n for n in free if n in beside] or beside
    if not proof or len({n.mm for n in (*free, *proof)}) != 1:
        return _Basis(None, None, "label", proof, notes)
    tops = {n.top for n in proof}
    return _Basis(proof[0].mm, tops.pop() if len(tops) == 1 else None, "label", proof, notes)


def origin(shape: BaseGeometry, plate: Plate) -> dict[str, Any]:
    """Толщина и верх одной плиты вида с основанием; без основания — причина, а не число.

    region — подписанная замкнутая область занимает большую часть подписанной площади плиты;
    label — на плите вне таких областей стоят подписи только одной толщины.
    zone_labels — подписаны только залитые участки, о самой плите лист не говорит.
    """
    own = _own(shape, plate)
    result: dict[str, Any] = {
        "labels_mm": sorted({n.mm for n in own.notes}),
        "zones": [i for i, z in enumerate(plate.zones, 1) if _inside(z, shape)],
        "unresolved": [i for i, z in enumerate(plate.unresolved, 1) if _inside(z, shape)],
    }
    if own.mm is None:
        reason = "no_label"
        if own.notes:
            reason = "labels_conflict" if own.proof else "zone_labels"
        # Справка: толщина незалитой части, с которой спорит подпись заливки без начерченного края,
        # а если залита большая часть плиты — толщина залитого.
        painted = plate.fills.intersection(shape).area > _MAIN_SHARE * shape.area
        beside = {n.mm for n in own.proof or (own.notes if painted else ())}
        hint = {"candidate_mm": beside.pop()} if len(beside) == 1 else {}
        return {"mm": None, "top_mm": None, "reason": reason, **result, **hint}
    label = [round(v, 1) for v in own.proof[0].box.bounds] if own.proof else None
    return {
        "mm": own.mm,
        "top_mm": millimetres(own.top),
        "source": own.source,
        "labels": len(own.proof),
        "label_pt": label,
        **result,
    }


def _inside(zone: Zone, shape: BaseGeometry) -> bool:
    return bool(shape.contains(zone.shape.representative_point()))


def millimetres(level: float | None) -> int | None:
    return None if level is None else round(level * 1000)
