"""Грани и границы помещений без стен для блока `rooms` (v1.38).

1. Граница помещений (`split`): тёмная сплошная линия от стены до стены или до такой же линии,
   по разные стороны которой стоят разные марки. Ступень лестницы границей не служит. Без линии
   грань с двумя марками не делится.
2. Граница по пунктиру (кухонная зона, ниша) — в `room_zone`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import MITRE, _diff, _parts, _union_all
from cad_walls.params import Params
from cad_walls.room_contacts import spans
from cad_walls.room_ink import Floats, longer
from cad_walls.room_work import LOOP, Work

# Здесь — только допуски самого счёта; пороги, по которым узнаётся граница, — в params (`room_*`).
# Предел острого угла при раздувании: угол острее обрезается, а не вытягивается.
MITRE_LIMIT = 5.0
# Полуширина линии, которой режется грань, мм.
HALF_MM = 1.0
# Щель меньше — погрешность счёта, а не разрез, мм².
HEALED_MM2 = 1.0
# Отрезки лежат на одной прямой: косинус угла не меньше и отклонение концов не больше, мм.
COLLINEAR_COS = 0.9998
COLLINEAR_MM = 5.0
# Соседние части одной границы касаются линии с двух сторон не ближе этого допуска, мм.
SIDE_MM = 4.0


def _grow(geom: BaseGeometry, r: float) -> BaseGeometry:
    return geom.buffer(r, join_style=MITRE, mitre_limit=MITRE_LIMIT)


def sealed(parts: Sequence[BaseGeometry], params: Params) -> BaseGeometry:
    seam = params.num("room_seam_mm") / 2
    return _grow(_grow(_union_all(parts), seam), -seam)


def field_box(solid: BaseGeometry, params: Params) -> Polygon:
    """Поле вокруг препятствий: выход к его краю — выход наружу."""
    margin = params.num("room_field_margin_mm")
    x0, y0, x1, y1 = solid.bounds
    return box(x0 - margin, y0 - margin, x1 + margin, y1 + margin)


def free_faces(free: BaseGeometry, params: Params) -> list[Polygon]:
    """Части свободного места; щели уже `room_slot_mm` отрезаны."""
    slot = params.num("room_slot_mm") / 2
    clean = _grow(_grow(free, -slot), slot)
    tol = params.num("room_simplify_mm")
    out: list[Polygon] = []
    for part in _parts(clean):
        out += _parts(shapely.normalize(part.simplify(tol, preserve_topology=True)))
    return [p for p in out if p.area >= params.num("room_min_area_mm2")]


def healed(face: Polygon) -> Polygon:
    """Готовая грань без щелей от линий остекления: щель, что кончается внутри помещения, входила бы
    в периметр дважды. Щелей нет — контур остаётся прежним до последней вершины."""
    shut = _parts(_grow(_grow(face, 2 * HALF_MM), -2 * HALF_MM))
    whole = max(shut, key=lambda p: p.area, default=face)
    return whole if whole.area - face.area > HEALED_MM2 else face


def goes_out(face: Polygon, solid: BaseGeometry, params: Params) -> bool:
    """Грань вышла за препятствия к краю поля."""
    x0, y0, x1, y1 = solid.bounds
    a0, b0, a1, b1 = face.bounds
    half = params.num("room_field_margin_mm") / 2
    return bool(a0 < x0 - half or b0 < y0 - half or a1 > x1 + half or b1 > y1 + half)


# Штрих и просвет пунктира, мм.
Rhythm = tuple[float, float]


@dataclass(frozen=True)
class Run:
    """Отрезки одной прямой подряд: общая линия, длины отрезков и просветов между ними, мм."""

    line: LineString
    dashes: tuple[float, ...]
    gaps: tuple[float, ...]

    def rhythm(self, params: Params, even: bool = False) -> Rhythm | None:
        """Штрих и просвет линии, которая сама доказывает, что это пунктир."""
        few = len(self.dashes) < params.count("room_dash_min_count")
        if few or self.line.length < params.num("room_dash_run_mm"):
            return None
        found = (float(np.median(self.dashes[1:-1])), float(np.median(self.gaps)))
        return found if self.keeps(found, params, even) else None

    def keeps(self, rhythm: Rhythm, params: Params, even: bool = False) -> bool:
        """Линия начерчена в этом ритме.

        Крайние штрихи программа черчения подгоняет, чтобы пунктир кончался в углу: они длиннее
        обычного не больше чем на половину просвета. Внутри линии два крайних штриха, сошедшихся в
        вершине ломаной, выглядят одним длинным; таких меньше половины. При `even` внутренние
        штрихи равны все: штрихпунктир пунктиром не считается.
        """
        dash, gap = rhythm
        uneven = params.num("room_dash_even_share")
        edge = dash + gap / 2 + COLLINEAR_MM
        inner = self.dashes[1:-1]
        odd = [x for x in inner if abs(x - dash) > uneven * dash]
        return (
            len(self.gaps) > 0
            and all(abs(x - gap) <= uneven * gap for x in self.gaps)
            and max(self.dashes[0], self.dashes[-1]) <= edge
            and 2 * len(odd) <= (0 if even else max(0, len(inner) - 1))
            and all(x <= 2 * edge for x in odd)
        )


def runs(seg: Floats, gap: float, work: Work) -> list[Run]:
    """Отрезки одной прямой с просветами не больше `gap`, собранные в линии."""
    if not len(seg):
        return []
    delta = seg[:, 2:] - seg[:, :2]
    size = np.hypot(delta[:, 0], delta[:, 1])
    unit = delta / size[:, None]
    ends = seg.reshape(-1, 2, 2)
    parent = list(range(len(seg)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for left, right in work.pairs(np.asarray(shapely.linestrings(ends), dtype=object), gap):
        same = np.abs((unit[left] * unit[right]).sum(axis=1)) >= COLLINEAR_COS
        left, right = left[same], right[same]
        # прямую задаёт длинный отрезок пары
        swap = size[left] < size[right]
        long, short = np.where(swap, right, left), np.where(swap, left, right)
        rel = ends[short] - ends[long][:, :1]
        off = rel[:, :, 1] * unit[long][:, :1] - rel[:, :, 0] * unit[long][:, 1:]
        near = np.abs(off).max(axis=1, initial=0.0) <= COLLINEAR_MM
        work.spend(LOOP * int(near.sum()))
        for m, n in zip(left[near].tolist(), right[near].tolist(), strict=True):
            parent[max(root(m), root(n))] = min(root(m), root(n))
    groups: dict[int, list[int]] = {}
    for i in range(len(seg)):
        groups.setdefault(root(i), []).append(i)
    out: list[Run] = []
    for ids in groups.values():
        a = max(ids, key=lambda i: (size[i], -i))
        along = sorted(sorted((seg[i].reshape(2, 2) - seg[a][:2]) @ unit[a]) for i in ids)
        lo, reach = along[0]
        first = lo
        dashes: list[float] = []
        gaps: list[float] = []
        for start, end in along[1:]:
            if start - reach > HALF_MM:
                dashes.append(float(reach - first))
                gaps.append(float(start - reach))
                first = start
            reach = max(reach, end)
        dashes.append(float(reach - first))
        p, q = seg[a][:2] + unit[a] * lo, seg[a][:2] + unit[a] * reach
        line = LineString([(float(p[0]), float(p[1])), (float(q[0]), float(q[1]))])
        out.append(Run(line, tuple(dashes), tuple(gaps)))
    return out


def _core(face: Polygon, params: Params, seam: float = 0.0) -> BaseGeometry:
    """Грань без полосы вдоль стен; разрезы не шире двух `seam` стенами не считаются."""
    whole = face.buffer(seam, join_style=MITRE) if seam else face
    core = whole.buffer(-seam - params.num("room_border_along_mm"), join_style=MITRE)
    shapely.prepare(core)
    return core


def _inner(line: LineString, core: BaseGeometry, params: Params) -> list[LineString]:
    """Части линии внутри грани, доведённые до её края; участки вдоль стен отброшены."""
    along = params.num("room_border_along_mm")
    return [
        longer(g, along + HALF_MM)
        for g in shapely.get_parts(line.intersection(core))
        if isinstance(g, LineString) and g.length >= along
    ]


def _strips(lines: Sequence[LineString]) -> BaseGeometry:
    return _union_all([x.buffer(HALF_MM, cap_style="flat") for x in lines])


def _step(line: LineString, rows: Floats, params: Params) -> bool:
    """Линия — ступень: сбоку от неё с равным шагом идут ещё такие же. `rows` — концы линий."""
    step_mm, count = params.num("room_step_max_mm"), params.count("room_step_count")
    least = params.num("room_border_along_mm")
    a = np.array(line.coords)
    unit = (a[1] - a[0]) / line.length
    delta = rows[:, 1] - rows[:, 0]
    along = np.sort((rows - a[0]) @ unit, axis=1)
    common = np.minimum(along[:, 1], line.length) - np.maximum(along[:, 0], 0.0)
    same = np.abs(delta @ unit) >= COLLINEAR_COS * np.hypot(delta[:, 0], delta[:, 1])
    same &= common >= params.num("room_step_share") * line.length
    off = (rows[same, 0] - a[0]) @ np.array((-unit[1], unit[0]))
    near = np.append(off, 0.0)
    return any(
        least < abs(d) <= step_mm
        and all(np.abs(near - d * n).min() <= COLLINEAR_MM for n in range(2, count + 1))
        for d in off.tolist()
    )


def _borders(
    face: Polygon, core: BaseGeometry, dark: Floats, plain: Floats, params: Params, work: Work
) -> list[LineString]:
    """Линии грани, у которых оба конца стоят на стене или на другой такой линии."""
    reach, least = params.num("room_border_end_mm"), params.num("room_border_min_mm")
    found = shapely.linestrings(dark.reshape(-1, 2, 2))
    room = face.buffer(reach, join_style=MITRE)
    # линия, идущая сквозь стену, — ось или размер: у неё есть часть далеко за гранью
    whole = [
        r.line
        for r in runs(dark[shapely.intersects(core, found)], COLLINEAR_MM, work)
        if r.line.length >= least and r.line.difference(room).is_empty
    ]
    while True:
        work.spend(LOOP * len(whole))
        tree = STRtree(whole)
        kept: list[LineString] = []
        for n, line in enumerate(whole):
            ends = [Point(line.coords[0]), Point(line.coords[-1])]
            if all(
                face.boundary.distance(p) <= reach
                or any(int(i) != n for i in tree.query(p, predicate="dwithin", distance=reach))
                for p in ends
            ):
                kept.append(line)
        if len(kept) == len(whole):
            break
        whole = kept
    if not whole:
        return []
    plain = plain[shapely.intersects(core, shapely.linestrings(plain.reshape(-1, 2, 2)))]
    rows = np.array([r.line.coords for r in runs(plain, HALF_MM, work)], dtype=np.float64)
    work.spend(len(whole) * len(rows))
    return [x for x in whole if not _step(x, rows.reshape(-1, 2, 2), params)]


def split(
    face: Polygon,
    marks: Sequence[tuple[str, Point]],
    dark: Floats,
    plain: Floats,
    params: Params,
    work: Work,
) -> tuple[list[Polygon], list[LineString]]:
    """Грань, разделённая сплошными линиями между разными марками, и сами линии.

    Часть без марки границей не отделяется — она присоединяется ко всем соседям: ступени, рамки и
    размеры между двумя марками их поэтому не разделяют.
    """
    core = _core(face, params)
    borders = _borders(face, core, dark, plain, params, work)
    if not borders:
        return [face], []
    # граница может местами идти по разрезу от линии остекления: он её не прерывает
    whole = _core(face, params, 2 * HALF_MM)
    lines = [part for line in borders for part in _inner(line, whole, params)]
    work.crossings(np.array(lines, dtype=object))
    cut = _strips(lines)
    pieces = _parts(_diff(face, cut))
    if len(pieces) < 2:
        return [face], []
    work.spend(LOOP * len(pieces) * len(marks))
    owner = [{m for m, p in marks if piece.distance(p) <= HALF_MM} for piece in pieces]
    tree = STRtree([p.buffer(SIDE_MM, join_style=MITRE) for p in pieces])
    shared: list[tuple[int, int, LineString]] = []
    least = params.num("room_border_min_mm")
    for line in lines:
        near = [
            (int(i), tree.geometries[int(i)].intersection(line))
            for i in sorted(tree.query(line, predicate="intersects"))
        ]
        work.spend(LOOP * len(near) ** 2)
        for n, (i, a) in enumerate(near):
            shared += [(i, j, line) for j, b in near[n + 1 :] if a.intersection(b).length >= least]
    group = list(range(len(pieces)))
    for n in range(len(pieces)):
        if owner[n]:
            continue
        joined = {group[n], *(group[j if i == n else i] for i, j, _ in shared if n in (i, j))}
        group = [min(joined) if g in joined else g for g in group]
    used = [line for i, j, line in shared if group[i] != group[j]]
    if not used:
        return [face], []
    out: list[Polygon] = []
    for g in sorted(set(group)):
        body = _union_all([p for p, own in zip(pieces, group, strict=True) if own == g])
        # заделываются только разрезы этих линий: линии остекления в грани остаются
        shut = body.buffer(2 * HALF_MM, join_style=MITRE).buffer(-2 * HALF_MM, join_style=MITRE)
        out += _parts(_union_all([body, shut.intersection(cut)]))
    return out, list(dict.fromkeys(used))


def lies_along(line: LineString, ring: BaseGeometry, near_mm: float) -> bool:
    """Линия по всей длине идёт у наружного контура здания."""
    at = shapely.line_interpolate_point(line, np.linspace(0.0, 1.0, 9), normalized=True)
    return bool(shapely.distance(ring, at).max() <= near_mm)


def open_edges(
    face: Polygon, lines: Sequence[LineString], params: Params, gone: Sequence[LineString] = ()
) -> list[tuple[float, LineString]]:
    """Части контура, лежащие на границах без стен: длина и линия. Участки `gone` уже вычтены
    проёмами; участок, где совпали две границы, берётся один раз."""
    least = params.num("room_border_min_mm")
    out: list[tuple[float, LineString]] = []
    taken = list(gone)
    for line in dict.fromkeys(lines):
        a, b = line.coords[0], line.coords[-1]
        near = line.buffer(SIDE_MM, cap_style="flat")
        size = line.length
        ux, uy = (b[0] - a[0]) / size, (b[1] - a[1]) / size
        found = spans(face, near, (a[0], a[1]), (b[0], b[1]), taken)
        ends: list[list[float]] = []
        for lo, hi in sorted((s.lo, s.hi) for s in found):
            if ends and lo <= ends[-1][1] + HALF_MM:
                ends[-1][1] = max(ends[-1][1], hi)
            else:
                ends.append([lo, hi])
        for lo, hi in ends:
            if hi - lo >= least:
                part = [(a[0] + ux * s, a[1] + uy * s) for s in (lo, hi)]
                out.append((hi - lo, LineString(part)))
        taken += [s.line for s in found]
    return out
