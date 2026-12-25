"""Подъём кровли (v1.35): плоскости скатов участка и объём уклонообразующего слоя.

Кровля — непрерывная поверхность из плоских скатов. Подъём — высота поверхности над низшей точкой
участка (плита под ней плоская); наименьшая толщина слоя сюда не входит. Условия добавляются
по очереди, следующее — только скатам, чья плоскость ещё не определена:

1. непрерывность на общих сторонах и отметки с выносок;
2. наружная сторона ската, к углам которой приходят ендовы, горизонтальна;
3. величина уклона из подписи; ось — поперёк горизонтальной стороны (`roof_sides`), направление
   текста — только когда такой стороны нет; знак выбирает `roof_signs`: сток внутрь участка;
4. допущения: горизонтальна длинная наружная сторона напротив воронки; воронки участка на одной
   высоте.

Если подписи спорят с отметками участка разной высоты (расхождение больше допуска), величину задают
отметки: допущения (4) применяются раньше подписей (3), подпись остаётся проверкой.

`ok` — только когда готовая поверхность сошлась со всеми отметками на участке и допущений не было;
участок без отметок (`basis = labels`) проверить нечем, он всегда `partial`. Скат, чья плоскость не
определена, числа не получает: объём `null`. Под накладками поверхность продолжает `roof_cover`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon

from cad_walls.levels import _clusters, _parts
from cad_walls.params import Params
from cad_walls.roof_contacts import Contact, Side, contacts, loose_ends, overlays
from cad_walls.roof_cover import Cover, bend, cover_groups
from cad_walls.roof_result import (
    BASIS_LABELS,
    BASIS_MARKS,
    BASIS_MIXED,
    REASON_ASSUMED,
    REASON_AXIS_TEXT,
    REASON_COMPLEX,
    REASON_DIRECTION,
    REASON_NO_DATA,
    REASON_NO_FACETS,
    REASON_RESIDUAL,
    REASON_UNDETERMINED,
    RISE_OK,
    RISE_PARTIAL,
    Rise,
    SlopeHint,
    no_rise,
)
from cad_walls.roof_sides import Outer, inner_side, outer_side, strip_side
from cad_walls.roof_signs import choose
from cad_walls.roof_surface import MIN_DRAIN_FACETS, PIT_REACH, Mesh, Relief, walls
from cad_walls.roof_system import (
    AXIS,
    DRAIN,
    JOIN,
    LABEL,
    LEVEL,
    MARK,
    Fit,
    Row,
    System,
    TooComplexError,
)

__all__ = ["Rise", "SlopeHint", "no_rise", "solve_rise"]

Vec = tuple[float, float]
Mark = tuple[Vec, int]

# Точность условий, мм: стык скатов, отметка на листе, горизонтальная сторона, воронки.
SIGMA_JOIN = 2.0
SIGMA_MARK = 5.0
SIGMA_LEVEL = 5.0
# Подпись уклона округлена до промилле.
LABEL_ROUNDING = 0.0005


@dataclass(frozen=True)
class _Result:
    relief: Relief
    known: frozenset[int]
    residual: float
    volume: float
    covered: float
    drains: int
    score: tuple[int, int, int]


def _agreed(found: Sequence[Mark], gap: float, slope: float) -> tuple[list[Mark], bool]:
    """Отметки одной поверхности и держится ли её перепад на одиночной отметке.

    Основа — самая многочисленная группа с разницей соседних высот до `gap`; дальняя отметка
    присоединяется, если до каждой из принятых уклон не круче `slope`. Отметка парапета или
    соседнего уровня стоит от своих соседей ближе и отсеивается.
    """
    groups = _clusters([v for _, v in found], gap)
    main = max(groups, key=lambda g: (len(g), g[0]), default=[])
    used = [m for m in found if m[1] in main]
    rest = sorted(
        (m for m in found if m[1] not in main),
        key=lambda m: (min(abs(m[1] - v) for v in main), m[1], m[0]),
    )
    for at, value in rest:
        if all(abs(value - v) <= slope * math.dist(at, q) for q, v in used):
            used.append((at, value))
    kept = _clusters([v for _, v in used], gap)
    return used, len(kept) > 1 and any(len(g) == 1 for g in kept)


class _Solver:
    """Участок: скаты, их соседство и накопленные условия."""

    def __init__(
        self,
        area: Polygon,
        fills: Sequence[MultiPolygon],
        slopes: Sequence[SlopeHint],
        marks: Sequence[tuple[Point, int]],
        spare: Sequence[tuple[Point, int]],
        p: Params,
        overlaid: bool,
    ) -> None:
        self.area, self.fills, self.p = area, list(fills), p
        self.gap = p.num("roof_join_gap_mm") + 0.5
        self.reach = p.num("roof_slope_reach_mm")
        self.need = p.num("roof_join_min_mm")
        self.std = p.num("roof_rise_max_std_mm")
        self.limit = p.num("roof_rise_max_residual_mm")
        links = contacts(self.fills, self.gap, self.need - 0.5)
        width = p.num("roof_overlay_max_width_mm")
        size = p.num("roof_overlay_max_share") * float(area.area)
        self.over = overlays(self.fills, links, self.gap, width, size) if overlaid else set()
        self.covers = [
            Cover(group, self.fills, links, self.over, self.gap, width)
            for group in cover_groups(self.over, links)
        ]
        self.solid = [i for i in range(len(self.fills)) if i not in self.over]
        self.tree = shapely.STRtree([self.fills[i] for i in self.solid])
        self.slopes = list(slopes)
        self.joins = [c for c in links if not {c.a, c.b} & self.over]
        self.own: dict[int, list[Contact]] = {i: [] for i in self.solid}
        for c in self.joins:
            self.own[c.a].append(c)
            self.own[c.b].append(c)
        self.loose = [(q, n) for n, c in enumerate(self.joins) for q in self._ends(c)]
        self.doubts: dict[str, set[int]] = {}
        self.forced: set[str] = set()
        self.misfit = 0.0
        self.mesh: Mesh | None = None
        self.border, self.pits = walls(area, self.need)
        self.system = System([self.fills[i] for i in self.solid], self.solid)
        for c in self.joins:
            for at in c.points():
                self.system.add(Row(JOIN, SIGMA_JOIN, at, c.a, minus=(at, c.b)))
        self.spare = [((q.x, q.y), v) for q, v in spare]
        self.marks, self.lone = self._marks(marks)
        self.strips = [
            c
            for c in self.joins
            if all(strip_side(self.fills[i], self._sides(i)) is not None for i in (c.a, c.b))
        ]
        self.outer = self._outers()

    def _sides(self, i: int) -> list[Side]:
        return [s for c in self.own[i] for s in c.sides]

    def _ends(self, c: Contact) -> list[Vec]:
        return loose_ends(c, 2 * self.gap)

    def _nearest(self, point: Point) -> int | None:
        """Скат (не накладка) под точкой или не дальше `roof_slope_reach_mm` от неё."""
        near = min(((self.fills[i].distance(point), i) for i in self.solid), default=None)
        return None if near is None or near[0] > self.reach else near[1]

    def _marks(self, marks: Sequence[tuple[Point, int]]) -> tuple[list[Mark], bool]:
        """Отметки на скатах. Отсеянная (парапет, соседний уровень) в расчёт не идёт, но если
        стоит на участке, с готовой поверхностью сверяется."""
        owner = {((q.x, q.y), v): i for q, v in marks if (i := self._nearest(q)) is not None}
        used, lone = _agreed(
            sorted(owner),
            self.p.num("level_cluster_gap_mm"),
            self.p.num("roof_line_max_slope_permille") / 1000,
        )
        for at, value in used:
            row = Row(MARK, SIGMA_MARK, at, owner[at, value], value=float(value))
            self.system.add(row)
        rest = [((q.x, q.y), v) for q, v in marks if self.area.covers(q)]
        self.spare += [m for m in rest if m not in used]
        return used, lone

    def _outers(self) -> dict[int, Outer]:
        out: dict[int, Outer] = {}
        for i in self.solid:
            own = self.own[i]
            sides = self._sides(i)
            side = strip_side(self.fills[i], sides)
            if side is None:
                loose = [q for c in own for q in self._ends(c)]
                hubs = [q for q in loose if len(self._around(q)) >= MIN_DRAIN_FACETS]
                if not hubs:
                    # воронка у стены: на границе участка сошлись ендовы разных пар скатов
                    hubs = [q for q in loose if self._meet(q) > 1]
                ends = [q for s in sides for q in (s.start, s.end)]
                side = outer_side(self.fills[i], self.area, ends, hubs, self.p)
            if side is not None:
                out[i] = side
        return out

    def _meet(self, at: Vec) -> int:
        """Сколько ендов приходит в точку."""
        return len({n for q, n in self.loose if math.dist(at, q) <= self.need})

    def _around(self, at: Vec, reach: float | None = None) -> list[int]:
        """Скаты у точки; на границе участка — пусто."""
        here, radius = Point(at), reach or self.need
        if self.border.distance(here) <= self.need:
            return []
        near = self.tree.query(here, predicate="dwithin", distance=radius)
        return sorted(self.solid[int(n)] for n in near)

    # --- условия по очереди ---

    def _doubt(self, reason: str, facets: Sequence[int]) -> None:
        self.doubts.setdefault(reason, set()).update(facets)

    def _known(self) -> frozenset[int]:
        return self.system.known(self.std)

    def _level(self, i: int) -> None:
        side = self.outer[i]
        self.system.add(Row(LEVEL, SIGMA_LEVEL, side.start, i, minus=(side.end, i)))

    def _corner_levels(self, known: frozenset[int]) -> None:
        for i, side in self.outer.items():
            if i not in known and side.corners:
                self._level(i)

    def _axis(self, i: int, text: Vec) -> Vec:
        """Ось стока ската: поперёк его горизонтальной стороны, иначе — вдоль текста."""
        # у ската без соседей форма направления стока не даёт
        side = self.outer.get(i) if self.own[i] else None
        if side is None or not (side.corners or side.facing):
            side = inner_side(self.own[i], 2 * self.gap, text, self.need)
        if side is None:
            self._doubt(REASON_AXIS_TEXT, [i])
            return text
        if not side.corners:
            self._doubt(REASON_ASSUMED, [i])
        # знак «+» — подъём к наружной стороне и от стыка полос
        (x, y), (nx, ny) = side.start, side.normal
        middle = self.fills[i].centroid
        towards = (x - middle.x) * nx + (y - middle.y) * ny > 0
        return (nx, ny) if towards != side.joint else (-nx, -ny)

    def _labels(self, known: frozenset[int]) -> list[int]:
        """Подписи скатов, не определённых отметками; возвращает эти скаты по номеру знака."""
        by_fill: dict[int, list[SlopeHint]] = {}
        for hint in self.slopes:
            here = min(range(len(self.fills)), key=lambda k: self.fills[k].distance(hint.point))
            i = None if here in self.over else self._nearest(hint.point)
            if i is not None and i not in known:
                by_fill.setdefault(i, []).append(hint)
        for number, (i, hints) in enumerate(sorted(by_fill.items())):
            axis = self._axis(i, hints[0].axis)
            size = self.system.extent(i)
            sigma = max(LABEL_ROUNDING * size, SIGMA_JOIN)
            cross = (-axis[1], axis[0])
            self.system.add(Row(AXIS, sigma, (0.0, 0.0), i, gradient=cross))
            for hint in hints:
                rise = hint.permille / 1000 * size
                self.system.add(
                    Row(LABEL, sigma, (0.0, 0.0), i, gradient=axis, value=rise, sign=number)
                )
        return sorted(by_fill)

    def _assume(self) -> None:
        """Допущения для скатов, не определённых ни отметками, ни подписями.

        По одному, начиная со стороны, к концам которой ендовы подходят ближе всего: каждое может
        определить соседние скаты, и им допущение уже не нужно.
        """
        queue = sorted(
            (i for i, o in self.outer.items() if not o.corners and o.facing),
            key=lambda i: (self.outer[i].miss, i),
        )
        known = self._known()
        for i in queue:
            if i not in known:
                self._level(i)
                self._doubt(REASON_ASSUMED, [i])
                known = self._known()

    def _lowest(self, best: _Result) -> tuple[Vec, int] | None:
        """Воронка найденной части; зажата шахтой или стеной — нижний конец ендовы, если он и есть
        низ поверхности."""
        found = best.relief.drains(1.0, self.limit)
        if found:
            return found[0].at, found[0].plane
        planes = {q.key: q for q in best.relief.planes}
        ends = [
            (planes[self.joins[n].a].at(*q), q, self.joins[n].a)
            for q, n in self.loose
            if {self.joins[n].a, self.joins[n].b} <= best.known and bend(self.joins[n], planes) > 0
        ]
        z, at, plane = min(ends, default=(math.inf, (0.0, 0.0), 0))
        return (at, plane) if z <= best.relief.low + self.limit else None

    def _level_drains(self, signed: Sequence[int]) -> None:
        """Воронки неопределённой части — на высоте воронок определённой."""
        best, _, _ = self._choose(signed)
        low = self._lowest(best) if best.covered < self._full() else None
        if low is None:
            return
        added: list[Vec] = []
        pits = [((h.centroid.x, h.centroid.y), PIT_REACH * self.need) for h in self.pits]
        for end, reach in [*pits, *((q, self.need) for q, _ in self.loose)]:
            near = self._around(end, reach)
            # узел у определённого ската (угол края) уже имеет высоту и воронкой не считается
            if len(near) < MIN_DRAIN_FACETS or set(near) & best.known:
                continue
            if all(math.dist(end, q) > PIT_REACH * self.need for q in added):
                self.system.add(Row(DRAIN, SIGMA_LEVEL, end, near[0], minus=low))
                added.append(end)
        if added:
            self.forced.add(REASON_ASSUMED)

    # --- решение ---

    def _evaluate(self, fit: Fit, signs: tuple[float, ...], known: frozenset[int]) -> _Result:
        vector = np.array(signs)
        planes = {i: q for i, q in fit.planes(vector).items() if i in known}
        polys = [(q, planes[i]) for i in sorted(planes) for q in _parts(self.fills[i])]
        lost = sum(self.fills[i].area for i in self.solid if i not in planes)
        for cover in self.covers:
            pieces, open_mm2 = cover.surface(planes)
            polys += [(piece.poly, piece.plane) for piece in pieces]
            lost += open_mm2
        shapes = [q for q, _ in polys]
        old = self.mesh
        if old is None or len(old.polys) != len(shapes) or any(map(_differ, old.polys, shapes)):
            self.mesh = old = Mesh(shapes, self.area, self.need)
        relief = Relief(old, [plane for _, plane in polys])
        volume, size = relief.volume()
        residual = float(fit.misses(vector).max(initial=0.0))
        slack = min(residual, self.limit) + 10.0
        up, down = len(relief.drains(1.0, slack)), len(relief.drains(-1.0, slack))
        volume = volume / size * float(self.area.area) if size else 0.0
        covered = 1.0 - lost / float(self.area.area)
        # между полосами воронок нет: там сток внутрь — ендова, а не водораздел
        folds = sum(bend(c, planes) for c in self.strips if {c.a, c.b} <= known)
        score = (up, -down, folds)
        return _Result(relief, known, residual, volume, covered, up, score)

    def _choose(self, signed: Sequence[int]) -> tuple[_Result, bool, list[int]]:
        """Лучший вариант знаков, однозначен ли он и скаты, где сток внутрь участка принят."""
        known, fit = self._known(), self.system.solve(len(signed))
        done: dict[tuple[float, ...], _Result] = {}

        def build(signs: tuple[float, ...]) -> _Result:
            if signs not in done:
                done[signs] = self._evaluate(fit, signs, known)
            return done[signs]

        choice = choose(fit, build, self.limit, SIGMA_JOIN)
        return build(choice.signs), choice.clear, [signed[n] for n in choice.guessed]

    def solve(self, labels_first: bool = True) -> Rise:
        if not self.solid:
            return no_rise(REASON_NO_FACETS)
        if len(self.marks) < 2 and not self.slopes:
            return no_rise(REASON_NO_DATA)
        self._corner_levels(self._known() if self.marks else frozenset())
        by_marks = self._known() if self.marks else frozenset()
        signed = self._labels(by_marks) if labels_first else []
        self._assume()
        self._level_drains(signed)
        if not labels_first:
            signed = self._labels(self._known())
        best, clear, guessed = self._choose(signed)
        self._doubt(REASON_ASSUMED, guessed)
        basis = BASIS_MARKS
        if signed:
            basis = BASIS_MIXED if self.spread() else BASIS_LABELS
        return self._report(best, clear, basis)

    def spread(self) -> bool:
        """Отметки участка разной высоты: есть и низ, и край."""
        return len({value for _, value in self.marks}) > 1

    def _full(self) -> float:
        return 1.0 - self.p.num("roof_rise_minor_share")

    def _reasons(self, residual: float) -> list[str]:
        """Причины `partial`: допущение считается, когда его скаты в сумме не мелочь."""
        minor = (1.0 - self._full()) * float(self.area.area)
        sizes = {r: sum(self.fills[i].area for i in ids) for r, ids in self.doubts.items()}
        found = {r for r, size in sizes.items() if size > minor} | self.forced
        order = (REASON_RESIDUAL, REASON_ASSUMED, REASON_AXIS_TEXT)
        return [r for r in order if r in found or (r == REASON_RESIDUAL and residual > self.limit)]

    def _report(self, best: _Result, clear: bool, basis: str) -> Rise:
        if best.covered < self._full() or not best.relief.planes:
            reason = REASON_UNDETERMINED if self.slopes else REASON_NO_DATA
            return replace(no_rise(reason), basis=basis, drains=best.drains)
        if not clear:
            return replace(no_rise(REASON_DIRECTION), basis=basis)
        allowed = self.p.num("roof_label_tolerance_permille") + LABEL_ROUNDING * 1000
        conflicts = 0
        flat = False
        for hint in self.slopes:
            plane = best.relief.under(hint.point, self.reach)
            if plane is None or abs(plane.slope * 1000 - hint.permille) <= allowed:
                continue
            conflicts += 1
            flat |= plane.slope * 1000 <= allowed < hint.permille
            here = min(range(len(self.fills)), key=lambda k: self.fills[k].distance(hint.point))
            if here in self.over:
                self.forced.add(REASON_ASSUMED)  # подпись спорит с тем, что под ней дорожка
        relief = best.relief
        if flat and relief.top - relief.low <= self.limit:
            # отметки на одной высоте, а по подписям уклон есть: ноль — не ответ
            return replace(no_rise(REASON_UNDETERMINED), basis=basis, label_conflicts=conflicts)
        if basis == BASIS_LABELS or (self.lone and (conflicts or not self.slopes)):
            self.forced.add(REASON_ASSUMED)
        checked = [relief.misses(q, v, self.reach) or 0.0 for q, v in self.marks]
        self.misfit = max([best.residual, *checked])
        dropped = [relief.misses(q, v, self.reach) or 0.0 for q, v in self.spare]
        residual = max([self.misfit, *dropped])
        reasons = self._reasons(residual)
        return Rise(
            status=RISE_PARTIAL if reasons else RISE_OK,
            reason=",".join(reasons) or None,
            volume_mm3=round(best.volume),
            mean_mm=round(best.volume / self.area.area, 1),
            max_mm=round(relief.top - relief.low),
            residual_mm=round(residual),
            drains=best.drains,
            label_conflicts=conflicts,
            basis=basis,
        )


def _differ(a: Polygon, b: Polygon) -> bool:
    return a is not b


def solve_rise(
    area: Polygon,
    facets: Sequence[Polygon],
    slopes: Sequence[SlopeHint],
    marks: Sequence[tuple[Point, int]],
    p: Params,
    *,
    planes: Sequence[int] | None = None,
    overlaid: bool = True,
    spare: Sequence[tuple[Point, int]] = (),
) -> Rise:
    """Подъём участка `area` по его скатам.

    `marks` — отметки с выносок, `spare` — отметки на участке, не признанные своими ни одним
    скатом: с ними только сверяется готовая поверхность. `planes` — номер заливки каждого ската:
    куски одной заливки лежат в одной плоскости (дорожка разрезала скат). `overlaid` — среди них
    бывают накладки; у скатов, построенных по линиям, их нет.
    """
    key = list(planes) if planes is not None else list(range(len(facets)))
    fills: dict[int, list[Polygon]] = {}
    for number, facet in zip(key, facets, strict=True):
        clipped = facet if area.covers(facet) else shapely.intersection(facet, area)
        fills.setdefault(number, []).extend(q for q in _parts(clipped) if q.area > 1.0)
    # порядок скатов на результат не влияет
    whole = sorted(
        (MultiPolygon(parts) for parts in fills.values() if parts),
        key=lambda g: (*(round(v) for v in g.bounds), round(g.area)),
    )
    if not whole:
        return no_rise(REASON_NO_FACETS)
    if len(whole) > p.num("roof_rise_max_facets"):
        return no_rise(REASON_COMPLEX)
    try:
        solver = _Solver(area, whole, slopes, marks, spare, p, overlaid)
        rise = solver.solve()
        found = rise.volume_mm3 is not None
        # расхождение подписи с парой отметок «низ — край» делится между ними пополам
        if not solver.spread() or (found and 2 * solver.misfit <= solver.limit):
            return rise
        # подписи спорят с отметками: отметки главнее, недостающее дают допущения, а не подписи
        other = _Solver(area, whole, slopes, marks, spare, p, overlaid)
        second = other.solve(labels_first=False)
    except TooComplexError:
        return no_rise(REASON_COMPLEX)
    if second.volume_mm3 is None or (found and other.misfit >= solver.misfit):
        return rise
    return second
