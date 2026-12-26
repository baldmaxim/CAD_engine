"""Граница помещения по пунктиру для блока `rooms` (v1.38): кухонная зона и кухня-ниша.

1. Пунктир узнаётся по ритму: на одной прямой одним цветом и толщиной повторяются равные штрихи и
   просветы. Линии без ритма — мебель и стены.
2. Зона (`zone`) — часть грани вокруг подписи между пунктиром и стенами. Небольшой недоход пунктира
   до стены достраивается; контур, который не замкнулся, не выдумывается.
3. Серый пунктир главный. Тёмный — запасной: им же чертят оси и линии разрезов, поэтому линия,
   которая тем же ритмом продолжается за стеной, и штрихпунктир не годятся.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import MITRE, _diff, _parts
from cad_walls.params import Params
from cad_walls.room_ink import Floats, Ink
from cad_walls.room_open import (
    COLLINEAR_MM,
    HALF_MM,
    SIDE_MM,
    Rhythm,
    Run,
    _core,
    _inner,
    _strips,
    runs,
)
from cad_walls.room_work import LOOP, Work


def _reach(
    line: LineString, others: Sequence[BaseGeometry], params: Params, slack: float
) -> tuple[LineString, bool]:
    """Линия, доведённая концами до ближайшей из `others`; второе — достройка заметна.

    `slack` — промах сбоку: линия вровень с гранью стены упирается в её угол.
    """
    limit, seen = params.num("room_zone_reach_mm"), params.num("room_border_end_mm")
    ends = [np.array(line.coords[0]), np.array(line.coords[-1])]
    unit = (ends[1] - ends[0]) / line.length
    assumed = False
    for n, d in enumerate((-unit, unit)):
        start = Point(ends[n])
        if any(g.distance(start) <= HALF_MM for g in others):
            continue
        ray: BaseGeometry = LineString([ends[n], ends[n] + d * limit])
        if slack:
            ray = ray.buffer(slack, cap_style="flat")
        gaps = [start.distance(hit) for g in others if not (hit := g.intersection(ray)).is_empty]
        if gaps:
            ends[n] = ends[n] + d * min(gaps)
            assumed = assumed or min(gaps) > seen
    return LineString(ends), assumed


def _rays(at: Floats, by: Floats) -> npt.NDArray[np.object_]:
    return np.asarray(shapely.linestrings(np.stack([at, at + by], axis=1)), dtype=object)


def _along_wall(line: LineString, face: Polygon, params: Params) -> bool:
    """Линия по всей длине идёт у стены не дальше `room_zone_reach_mm`: просвет — не проход."""
    limit, pitch = params.num("room_zone_reach_mm"), params.num("room_border_min_mm")
    steps = np.linspace(0.0, line.length, max(3, int(line.length // pitch)))[1:-1]
    at = shapely.get_coordinates(shapely.line_interpolate_point(line, steps))
    (ax, ay), (bx, by) = line.coords
    side = np.array((ay - by, bx - ax)) / line.length * limit
    near = [shapely.intersects(face.boundary, _rays(at, d)) for d in (side, -side)]
    return any(float(hit.mean()) >= params.num("room_zone_wall_share") for hit in near)


def _sides(
    found: Sequence[Run], rhythms: Collection[Rhythm], params: Params, even: bool = False
) -> list[LineString]:
    """Линии пунктира в этих ритмах среди линий одного вида: у пунктира есть ритм, у мебели нет.

    Сторона короче штриха с просветом начерчена одним отрезком: она стоит углом к пунктиру.
    """
    sides = [run.line for run in found if any(run.keeps(r, params, even) for r in rhythms)]
    if not sides:
        return []
    return [*sides, *_corners(found, sides, max(dash + gap for dash, gap in rhythms), params)]


def _corners(
    found: Sequence[Run], sides: Sequence[LineString], limit: float, params: Params
) -> list[LineString]:
    reach = params.num("room_border_end_mm")
    ends = shapely.multipoints([c for line in sides for c in line.coords])
    return [
        run.line
        for run in found
        if not run.gaps
        and run.line.length <= limit
        and any(ends.distance(Point(c)) <= reach for c in run.line.coords)
    ]


Found = tuple[Polygon, list[LineString], bool]


def zone(
    face: Polygon, label: Point, area_m2: float | None, ink: Ink, params: Params, work: Work
) -> Found | None:
    """Часть грани вокруг подписи, отрезанная пунктиром: контур, линии, есть ли достройка.

    Тёмный пунктир ищется, только если по серому зоны нет. Он бывает и осью, и линией разреза,
    поэтому зона по нему без числа в подписи — догадка.
    """
    # дальше от подписи пунктир — чужая граница; плотный фон всего листа зону не касается
    near = label.buffer(params.num("room_zone_near_mm"), quad_segs=2)
    found = _grey(face, label, area_m2, ink, near, params, work)
    if found is not None:
        return found
    found = _dark(face, label, area_m2, ink, near, params, work)
    return None if found is None else (*found[:2], found[2] or area_m2 is None)


def _groups(ink: Ink) -> list[Ink]:
    """Обводки по видам: оттенок, толщина, пунктир."""
    keys = [(*s, bool(d)) for s, d in zip(ink.styles(), ink.dashed, strict=True)]
    kinds = {key: n for n, key in enumerate(dict.fromkeys(keys))}
    styles = np.array([kinds[key] for key in keys])
    return [ink.pick(styles == n) for n in kinds.values()]


def _grey(
    face: Polygon,
    label: Point,
    area_m2: float | None,
    ink: Ink,
    near: Polygon,
    params: Params,
    work: Work,
) -> Found | None:
    dark, light = params.num("room_facade_dark"), params.num("room_zone_light")
    grey = ink.pick((ink.shade > dark) & (ink.shade <= light) & (ink.length() > 1.0))
    grey = grey.pick(shapely.intersects(near, grey.lines()))
    shapely.prepare(face)
    grey = grey.pick(shapely.intersects(face, grey.lines()))
    sides: list[LineString] = []
    for part in _groups(grey):
        found = runs(part.seg, params.num("room_zone_dash_gap_mm"), work)
        rhythms = {r for run in found if (r := run.rhythm(params)) is not None}
        sides += [r.line for r in found] if part.dashed.any() else _sides(found, rhythms, params)
    return _bounded(face, label, area_m2, sides, params, work)


def _dark(
    face: Polygon,
    label: Point,
    area_m2: float | None,
    ink: Ink,
    near: Polygon,
    params: Params,
    work: Work,
) -> Found | None:
    """То же по тёмному пунктиру рядом с подписью: все стороны одного вида и ритма, и ни одна не
    уходит за стены. Линии самих стен отброшены: берутся только штрихи внутри грани."""
    gap, least = params.num("room_zone_dash_gap_mm"), params.num("room_border_min_mm")
    black = ink.pick((ink.shade <= params.num("room_facade_dark")) & ~ink.dashed)
    black = black.pick(black.length() >= least)
    room = _core(face, params).intersection(near)
    shapely.prepare(room)
    options: list[tuple[float, Found]] = []
    styles = black.styles()
    for part in _groups(black.pick(shapely.intersects(near, black.lines()))):
        found = runs(_clipped(part, room, least), gap, work)
        rhythms = {r for run in found if (r := run.rhythm(params, even=True)) is not None}
        if not rhythms:
            continue
        style = part.styles()[0]
        same = black.seg[np.array([s == style for s in styles], dtype=np.bool_)]
        for rhythm in sorted(rhythms):
            kept = [x for x in found if not _crosses(x.line, rhythm, same, face, params, work)]
            sides = _sides(kept, [rhythm], params, even=True)
            option = _bounded(face, label, area_m2, sides, params, work, HALF_MM)
            if option is not None:
                size = option[0].area / 1e6
                options.append((abs(size - area_m2) if area_m2 else size, option))
    return min(options, key=lambda x: x[0])[1] if options else None


def _clipped(ink: Ink, room: BaseGeometry, least: float) -> Floats:
    """Части отрезков внутри грани, без идущих вдоль стен."""
    lines = ink.lines()
    parts = shapely.get_parts(shapely.intersection(lines[shapely.intersects(room, lines)], room))
    parts = parts[(shapely.get_type_id(parts) == 1) & (shapely.length(parts) >= least)]
    return np.asarray(shapely.get_coordinates(parts), dtype=np.float64).reshape(-1, 4)


def _crosses(
    line: LineString, rhythm: Rhythm, seg: Floats, face: Polygon, params: Params, work: Work
) -> bool:
    """Пунктир продолжается тем же ритмом за стеной: ось или линия разреза, а не граница зоны.

    `seg` — отрезки того же вида со всего листа. У пунктиров по разные стороны стены крайние
    штрихи подогнаны под неё, и в один ритм они не складываются.
    """
    work.spend(len(seg))
    a = np.array(line.coords[0])
    unit = (np.array(line.coords[-1]) - a) / line.length
    off = np.abs((seg.reshape(-1, 2, 2) - a) @ np.array((-unit[1], unit[0]))).max(axis=1)
    size = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    even = params.num("room_dash_even_share") * rhythm[0]
    alike = seg[(off <= COLLINEAR_MM) & (np.abs(size - rhythm[0]) <= even)]
    near = face.buffer(params.num("room_border_end_mm"))
    return any(
        run.keeps(rhythm, params, even=True)
        and run.line.distance(line) <= COLLINEAR_MM
        and not near.covers(run.line)
        for run in runs(alike, params.num("room_zone_dash_gap_mm"), work)
    )


def _bounded(
    face: Polygon,
    label: Point,
    area_m2: float | None,
    sides: Sequence[LineString],
    params: Params,
    work: Work,
    slack: float = 0.0,
) -> Found | None:
    """Часть грани вокруг подписи между линиями пунктира и стенами.

    Часть, чья площадь расходится с подписью в разы, — не зона, а место, где контур прорвался.
    """
    least = params.num("room_border_min_mm")
    work.spend(len(sides) * (LOOP * len(sides) + shapely.count_coordinates(face)))
    along = [_along_wall(x, face, params) for x in sides]
    best = [x for x, wall in zip(sides, along, strict=True) if not wall]
    beside = [x for x, wall in zip(sides, along, strict=True) if wall]
    if not best:
        return None
    core = _core(face, params)
    lines: list[LineString] = []
    assumed: list[LineString] = []
    for n, line in enumerate(best):
        others = [face.boundary, *(x for m, x in enumerate(best) if m != n)]
        whole, extended = _reach(line, others, params, slack)
        parts = _inner(whole, core, params)
        lines += parts
        assumed += parts if extended else []
    if not lines:
        return None
    pieces = [p for p in _parts(_diff(face, _strips(lines))) if p.distance(label) <= HALF_MM]
    if not pieces or pieces[0].area >= face.area - params.num("room_min_area_mm2"):
        return None
    ratio = pieces[0].area / 1e6 / area_m2 if area_m2 else 1.0
    if max(ratio, 1 / ratio) > params.num("room_zone_label_ratio"):
        return None
    edge = pieces[0].buffer(SIDE_MM, join_style=MITRE)
    used = [x for x in lines if edge.intersection(x).length >= least]
    # сторона, нарисованная у стены с просветом: зона доведена до самой стены
    seen = params.num("room_border_end_mm")
    moved = [x for x in beside if x.centroid.distance(face.boundary) > seen]
    grown = any(edge.intersection(x).length >= least for x in moved)
    return pieces[0], used, grown or any(x in assumed for x in used)
