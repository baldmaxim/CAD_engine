"""Затворы проёмов для блока `rooms` (v1.38): прямоугольник от откоса до откоса на толщину стены.

Помещение — замкнутая грань между стенами, поэтому каждый проём закрывается. Положение проёма
берётся по очереди: грани откосов из блока двери, перемычка найденного проёма, контур проёма из
блока двери, торец стены рядом с блоком. Из точки посреди проёма вдоль стены ищутся настоящие
откосы, а толщина затвора — общая полоса обоих откосов: его грани лежат в плоскости граней стены при
любом её повороте.

Затвор двери — `door`, безымянного разрыва — `gap`. Окно проёмом помещения не бывает.

Наружное остекление (витраж, лента окон) среди конструкций листа есть не всегда. Его линии берутся
из PDF (`facade`): тёмные сплошные обводки у наружного контура здания, идущие парами. Они нужны
только граням, которые без них выходят наружу.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from cad_walls.dxfin import Door
from cad_walls.levels import MITRE, _union_all
from cad_walls.openings import Opening
from cad_walls.params import Params

Pt = tuple[float, float]
Vec = npt.NDArray[np.float64]

KIND_DOOR = "door"
KIND_GAP = "gap"
KIND_WINDOW = "window"
# Полоса откоса измеряется на столько внутрь стены от найденного откоса, мм.
JAMB_PROBE_MM = 8.0
# Полоса откоса тоньше этого — касание угла, а не откос, мм.
JAMB_MIN_MM = 30.0
# Грани откосов из блока двери параллельны, если косинус угла не меньше.
PARALLEL = 0.996
# С обеих сторон проёма свободно не меньше этого, мм.
CLEAR_MM = 60.0
# Затвор, занятый препятствиями на большую долю, - не проём.
FILLED_SHARE = 0.25
# Торец стены: угол выпуклый, если синус поворота больше.
CONVEX = 0.7
# Грань лежит на затворе или стене, если расстояние не больше, мм.
TOUCH_MM = 5.0
# Полуширина линии остекления и продление её концов до соседней, мм.
LINE_HALF_MM = 1.0
LINE_EXTEND_MM = 40.0
# Заход затвора на стену: шов между ними не остаётся просветом, мм.
OVERLAP_MM = 2.0


@dataclass(frozen=True)
class Closer:
    """Затвор проёма: контур, концы оси на откосах, ширина в свету."""

    shell: Polygon
    kind: str
    opening_id: str | None
    a: Pt
    b: Pt

    @property
    def width(self) -> float:
        return math.dist(self.a, self.b)


class Solid:
    """Препятствия листа частями с индексом: лучи до откосов и полосы откосов."""

    def __init__(self, geom: BaseGeometry) -> None:
        self.parts = [
            g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty
        ]
        self.tree = STRtree(self.parts)

    def hits(self, line: LineString) -> list[BaseGeometry]:
        """Отрезки линии внутри препятствий."""
        out: list[BaseGeometry] = []
        for i in self.tree.query(line, predicate="intersects"):
            cut = self.parts[int(i)].intersection(line)
            out += [g for g in shapely.get_parts(cut) if not g.is_empty]
        return out

    def covers(self, point: Vec) -> bool:
        return len(self.tree.query(Point(point), predicate="intersects")) > 0

    def share(self, shape: Polygon) -> float:
        """Доля площади фигуры, занятая препятствиями."""
        taken = sum(
            self.parts[int(i)].intersection(shape).area
            for i in self.tree.query(shape, predicate="intersects")
        )
        return float(taken / shape.area)

    def reach(self, start: Vec, d: Vec, limit: float) -> float | None:
        """Расстояние от точки по направлению до ближайшего препятствия; дальше `limit` — None."""
        origin = Point(start)
        found = [origin.distance(g) for g in self.hits(LineString([start, start + d * limit]))]
        return min(found) if found else None

    def band(self, at: Vec, n: Vec, limit: float) -> tuple[float, float] | None:
        """Полоса препятствия поперёк проёма через точку: края вдоль `n`; точка снаружи — None."""
        line = LineString([at - n * limit, at + n * limit])
        for g in self.hits(line):
            if g.geom_type != "LineString":
                continue
            ends = sorted(float((np.asarray(c, dtype=np.float64) - at) @ n) for c in g.coords)
            if ends[0] <= 0 <= ends[-1]:
                return ends[0], ends[-1]
        return None


@dataclass(frozen=True)
class Guess:
    """Где искать проём: точка внутри него, направление вдоль стены, ожидаемые ширина и толщина.

    `firm` — толщина известна по граням откосов: полоса вдвое шире неё — угол стены за откосом.
    """

    mid: Vec
    u: Vec
    width: float
    depth: float
    firm: bool = False


def _vec(p: Sequence[float]) -> Vec:
    return np.array([float(p[0]), float(p[1])], dtype=np.float64)


def _unit(v: Vec) -> Vec | None:
    norm = float(np.hypot(*v))
    return None if norm < 1e-6 else v / norm


def _rect_guess(poly: Polygon) -> Guess | None:
    """Проём по прямоугольнику: длинная сторона — вдоль стены."""
    rect = poly.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return None
    c = np.asarray(rect.exterior.coords, dtype=np.float64)[:4]
    long_side, short = c[1] - c[0], c[2] - c[1]
    if float(np.hypot(*long_side)) < float(np.hypot(*short)):
        long_side, short = short, long_side
    u = _unit(long_side)
    if u is None:
        return None
    return Guess(c.mean(axis=0), u, float(np.hypot(*long_side)), float(np.hypot(*short)))


def _jamb_guess(door: Door) -> Guess | None:
    """Проём между двумя параллельными гранями откосов: общая их часть — толщина стены."""
    best: Guess | None = None
    for i, (a0, a1) in enumerate(door.jambs):
        p0, p1 = _vec(a0), _vec(a1)
        n = _unit(p1 - p0)
        if n is None:
            continue
        for b0, b1 in door.jambs[i + 1 :]:
            q0, q1 = _vec(b0), _vec(b1)
            m = _unit(q1 - q0)
            if m is None or abs(float(n @ m)) < PARALLEL:
                continue
            u = np.array([-n[1], n[0]], dtype=np.float64)
            width = float((q0 - p0) @ u)
            s = sorted((0.0, float((p1 - p0) @ n)))
            t = sorted((float((q0 - p0) @ n), float((q1 - p0) @ n)))
            lo, hi = max(s[0], t[0]), min(s[1], t[1])
            if hi - lo < JAMB_MIN_MM or abs(width) < JAMB_MIN_MM:
                continue
            guess = Guess(p0 + n * (lo + hi) / 2 + u * width / 2, u, abs(width), hi - lo, True)
            if best is None or guess.depth < best.depth:
                best = guess
    return best


def fit(solid: Solid, guess: Guess, params: Params) -> tuple[Polygon, Pt, Pt] | None:
    """Затвор по настоящим откосам вокруг догадки; откосов нет или ширина не та — None."""
    limit = params.num("room_door_max_mm")
    depth_max = params.num("room_door_max_depth_mm")
    if solid.covers(guess.mid):
        return None
    left = solid.reach(guess.mid, -guess.u, limit)
    right = solid.reach(guess.mid, guess.u, limit)
    if left is None or right is None or left + right < JAMB_MIN_MM:
        return None
    width = left + right
    slack = params.num("room_door_width_slack_mm")
    if width > limit or abs(width - guess.width) > max(slack, guess.width * 0.35):
        return None
    n = np.array([-guess.u[1], guess.u[0]], dtype=np.float64)
    a, b = guess.mid - guess.u * left, guess.mid + guess.u * right
    lo, hi = -guess.depth / 2, guess.depth / 2
    bands = [
        solid.band(p, n, depth_max)
        for p in (a - guess.u * JAMB_PROBE_MM, b + guess.u * JAMB_PROBE_MM)
    ]
    known = [band for band in bands if band is not None]
    if known:
        low, high = max(x[0] for x in known), min(x[1] for x in known)
        # полоса во весь пробный отрезок у обоих откосов — проём между сплошными стенами: толщину
        # откосы не задают, остаётся ожидаемая
        limit_mm = 2 * guess.depth if guess.firm else depth_max
        if JAMB_MIN_MM <= high - low <= limit_mm:
            lo, hi = low, high
    centre = (a + b) / 2
    if any(solid.covers(centre + n * y) for y in (lo - CLEAR_MM, hi + CLEAR_MM)):
        return None  # с одной стороны стена: это не проём, а место вдоль неё
    ends = (a - guess.u * OVERLAP_MM, b + guess.u * OVERLAP_MM)
    shell = Polygon([ends[0] + n * lo, ends[1] + n * lo, ends[1] + n * hi, ends[0] + n * hi])
    mid = n * (lo + hi) / 2
    if solid.share(shell) > FILLED_SHARE:
        return None  # затвор лёг на стену
    first, last = a + mid, b + mid
    return shell, (float(first[0]), float(first[1])), (float(last[0]), float(last[1]))


def _guesses(opening: Opening, door: Door | None, lintel: Polygon | None) -> Iterator[Guess]:
    """Догадки о положении проёма от надёжной к слабой."""
    if door is not None and door.void is None:
        jamb = _jamb_guess(door)
        if jamb is not None:
            yield jamb
    if lintel is not None:
        guess = _rect_guess(lintel)
        if guess is not None:
            if opening.direction is not None:
                u = _vec(opening.direction)
                depth = opening.thickness or guess.depth
                yield Guess(guess.mid, u, opening.width, depth)
            else:
                yield guess
    if door is not None and door.void is not None:
        guess = _rect_guess(door.void)
        if guess is not None:
            yield guess


def end_gaps(solid: Solid, params: Params) -> list[Guess]:
    """Просветы от торца стены до препятствия напротив: место двери, чей проём не распознан."""
    lo, hi = params.num("room_gap_min_mm"), params.num("room_gap_max_mm")
    depth_max = params.num("room_door_max_depth_mm")
    out: list[Guess] = []
    for part in solid.parts:
        body = orient(part.simplify(2.0), 1.0)
        for ring in (body.exterior, *body.interiors):
            c = np.asarray(ring.coords, dtype=np.float64)[:-1]
            if len(c) < 4:
                continue
            step = np.roll(c, -1, axis=0) - c
            size = np.hypot(step[:, 0], step[:, 1])
            unit = step / size[:, None]
            before = np.roll(unit, 1, axis=0)
            turn = before[:, 0] * unit[:, 1] - before[:, 1] * unit[:, 0]
            ends = (turn > CONVEX) & (np.roll(turn, -1) > CONVEX)
            for i in np.flatnonzero(ends & (size >= JAMB_MIN_MM) & (size <= depth_max)):
                n = np.array([unit[i][1], -unit[i][0]], dtype=np.float64)
                at = c[i] + step[i] / 2
                gap = solid.reach(at + n, n, hi)
                if gap is not None and gap + 1 >= lo:
                    out.append(Guess(at + n * (gap + 1) / 2, n, gap + 1, float(size[i]), True))
    return out


def _near_door(door: Door, gaps: Sequence[Guess], params: Params) -> list[Guess]:
    """Просветы у блока двери: не дальше полотна, ближние первыми."""
    leaf = max(door.width, door.height)
    limit = leaf + params.num("room_door_width_slack_mm")
    centre = _vec(door.center)
    near = [(float(np.hypot(*(g.mid - centre))), i) for i, g in enumerate(gaps)]
    return [gaps[i] for d, i in sorted(near) if d <= limit * 0.75 and gaps[i].width <= limit]


def windows(
    openings: Sequence[Opening],
    lintels: dict[str, Polygon],
    places: BaseGeometry,
    outline: BaseGeometry,
) -> list[Closer]:
    """Окна в местах `places`, у которых остекление на чертеже не найдено, — линией.

    Пролёт окна часто взят между колоннами, а остекление идёт снаружи них: линия стоит по грани
    пролёта, ближней к наружному контуру здания."""
    out: list[Closer] = []
    for o in openings:
        guess = _rect_guess(lintels[o.id]) if o.kind == KIND_WINDOW and o.id in lintels else None
        if guess is None or not places.intersects(lintels[o.id]):
            continue
        half = guess.u * (guess.width / 2 + LINE_EXTEND_MM)
        side = np.array([-guess.u[1], guess.u[0]], dtype=np.float64) * guess.depth / 2
        mid = min((guess.mid - side, guess.mid + side), key=lambda p: outline.distance(Point(p)))
        a, b = mid - half, mid + half
        strip = LineString([a, b]).buffer(LINE_HALF_MM, cap_style="flat")
        ends = ((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))
        out.append(Closer(strip, KIND_WINDOW, o.id, *ends))
    return out


def beside(door: Door, face: Polygon, solid: Solid, shut: Sequence[Closer], params: Params) -> bool:
    """Блок двери стоит у помещения: не дальше полотна, без стены и чужого проёма между ними."""
    limit = 0.75 * (max(door.width, door.height) + params.num("room_door_width_slack_mm"))
    at = Point(door.center)
    if face.distance(at) > limit:
        return False
    way = shapely.shortest_line(at, face)
    return not solid.hits(way) and not any(c.shell.intersects(way) for c in shut)


def unnamed(
    solid: Solid, shut: Sequence[Closer], places: BaseGeometry, params: Params
) -> list[Closer]:
    """Затворы безымянных просветов в местах `places`: двери там нет или движок её не нашёл."""
    layer = params.num("room_door_max_depth_mm") / 2
    axes = [LineString([c.a, c.b]) for c in shut]
    out: list[Closer] = []
    for gap in end_gaps(solid, params):
        at = Point(gap.mid)
        if not places.intersects(at) or any(x.distance(at) <= layer for x in axes):
            continue
        found = fit(solid, gap, params)
        if found is not None:
            out.append(Closer(found[0], KIND_GAP, None, found[1], found[2]))
            axes.append(LineString([found[1], found[2]]))
    return out


def closers(
    openings: Sequence[Opening],
    doors: Sequence[Door],
    lintels: dict[str, Polygon],
    solid: Solid,
    params: Params,
) -> tuple[list[Closer], list[Opening]]:
    """Затворы дверей и разрывов; вторым — двери, для которых откосы не нашлись."""
    by_handle = {d.handle: d for d in doors}
    out: list[Closer] = []
    lost: list[Opening] = []

    def shut(o: Opening, guesses: Iterable[Guess]) -> bool:
        for guess in guesses:
            found = fit(solid, guess, params)
            if found is not None:
                out.append(Closer(found[0], o.kind, o.id, found[1], found[2]))
                return True
        return False

    for o in openings:
        if o.kind not in (KIND_DOOR, KIND_GAP):
            continue
        door = by_handle.get(o.handle) if o.handle is not None else None
        if not shut(o, _guesses(o, door, lintels.get(o.id))):
            lost.append(o)
    gaps = end_gaps(solid, params) if lost else []
    layer = params.num("room_door_max_depth_mm") / 2
    still: list[Opening] = []
    for o in lost:
        door = by_handle.get(o.handle) if o.handle is not None else None
        # просвет, уже закрытый затвором другой двери (и её наружные слои), занят
        near = _near_door(door, gaps, params) if door is not None else []
        axes = [LineString([c.a, c.b]) for c in out] if near else []
        if not shut(o, [g for g in near if all(x.distance(Point(g.mid)) > layer for x in axes)]):
            still.append(o)
    return out, still


# Отрезки (N, 4): x0, y0, x1, y1 в мм вида.
Strokes = npt.NDArray[np.float64]
# Доли длины отрезка, в которых ищется парная линия, и сколько из них должно её найти.
PAIR_SAMPLES = (0.2, 0.5, 0.8)
PAIR_HITS = 2
# Парные линии параллельны, если угол между ними меньше, градусы: хорды соседних дуг.
PAIR_ANGLE = 6.0


def _paired(seg: Strokes, params: Params) -> Strokes:
    """Отрезки, у которых рядом идёт параллельный: две грани витража."""
    near, far = params.num("room_facade_pair_min_mm"), params.num("room_facade_pair_max_mm")
    delta = seg[:, 2:] - seg[:, :2]
    length = np.hypot(delta[:, 0], delta[:, 1])
    unit = delta / length[:, None]
    normal = np.column_stack([-unit[:, 1], unit[:, 0]])
    tree = STRtree(shapely.linestrings(seg.reshape(-1, 2, 2)))
    cos = math.cos(math.radians(PAIR_ANGLE))
    good = np.zeros(len(seg), dtype=bool)
    for sign in (1.0, -1.0):
        hits = np.zeros(len(seg), dtype=np.int64)
        for f in PAIR_SAMPLES:
            at = seg[:, :2] + delta * f
            probe = np.stack([at + normal * sign * near, at + normal * sign * far], axis=1)
            i, j = tree.query(shapely.linestrings(probe), predicate="intersects")
            parallel = np.abs((unit[i] * unit[j]).sum(axis=1)) >= cos
            hits[np.unique(i[parallel])] += 1
        good |= hits >= PAIR_HITS
    return seg[good]


@dataclass(frozen=True)
class Contact:
    """Проём на контуре помещения: линия на его грани и ширина."""

    closer: Closer
    line: tuple[Pt, Pt]
    width: float


def spans(face: Polygon, shell: BaseGeometry, a: Pt, b: Pt) -> list[tuple[float, float, float]]:
    """Части контура грани вдоль отрезка a-b в пределах `shell`: от, до и отступ от отрезка."""
    width = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / width, (b[1] - a[1]) / width
    out: list[tuple[float, float, float]] = []
    for ring in (face.exterior, *face.interiors):
        for p, q in itertools.pairwise(ring.coords):
            length = math.dist(p, q)
            if length <= 0 or abs((q[0] - p[0]) * ux + (q[1] - p[1]) * uy) < 0.99 * length:
                continue
            cut = LineString([p, q]).intersection(shell)
            if cut.is_empty or cut.geom_type != "LineString":
                continue
            s = sorted((x - a[0]) * ux + (y - a[1]) * uy for x, y in cut.coords)
            lo, hi = max(s[0], 0.0), min(s[-1], width)
            x, y = cut.coords[0]
            if hi > lo:
                out.append((lo, hi, (y - a[1]) * ux - (x - a[0]) * uy))
    return out


def contacts(face: Polygon, shut: Sequence[Closer], params: Params) -> list[Contact]:
    """Проёмы помещения: часть контура, лежащая на затворе вдоль проёма."""
    share = params.num("room_opening_share")
    out: list[Contact] = []
    for c in shut:
        near = c.shell.buffer(TOUCH_MM, join_style=MITRE)
        if not near.intersects(face):
            continue
        found = spans(face, near, c.a, c.b)
        ux, uy = (c.b[0] - c.a[0]) / c.width, (c.b[1] - c.a[1]) / c.width
        # помещение видит одну сторону проёма; при двух (проём внутри помещения) — обе
        for side in ([s for s in found if s[2] < 0], [s for s in found if s[2] >= 0]):
            total = sum(hi - lo for lo, hi, _ in side)
            if not side or total < share * c.width:
                continue
            lo, hi = min(s[0] for s in side), max(s[1] for s in side)
            off = max(side, key=lambda s: s[1] - s[0])[2]
            line = (
                (c.a[0] + ux * lo - uy * off, c.a[1] + uy * lo + ux * off),
                (c.a[0] + ux * hi - uy * off, c.a[1] + uy * hi + ux * off),
            )
            out.append(Contact(c, line, total))
    return out


def outline(solid: BaseGeometry, params: Params) -> BaseGeometry:
    """Наружный контур здания линией: разрывы между препятствиями закрыты."""
    reach = params.num("room_facade_gap_mm") / 2
    hull = solid.buffer(reach, join_style=MITRE).buffer(-reach, join_style=MITRE)
    return _union_all([g.exterior for g in shapely.get_parts(hull) if isinstance(g, Polygon)])


def facade(strokes: Strokes, ring: BaseGeometry, params: Params) -> BaseGeometry:
    """Линии наружного остекления: парные обводки у наружного контура здания `ring`."""
    if not len(strokes):
        return Polygon()
    band = ring.buffer(params.num("room_facade_band_mm"))
    lines = shapely.linestrings(strokes.reshape(-1, 2, 2))
    shapely.prepare(band)
    seg = strokes[shapely.intersects(band, lines)]
    if not len(seg):
        return Polygon()
    seg = _paired(seg, params)
    delta = seg[:, 2:] - seg[:, :2]
    unit = delta / np.hypot(delta[:, 0], delta[:, 1])[:, None]
    longer = np.concatenate(
        [seg[:, :2] - unit * LINE_EXTEND_MM, seg[:, 2:] + unit * LINE_EXTEND_MM], axis=1
    )
    strips = shapely.buffer(
        shapely.linestrings(longer.reshape(-1, 2, 2)), LINE_HALF_MM, cap_style="flat"
    )
    return _union_all([*strips]).intersection(band)
