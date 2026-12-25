"""Деление заливок на участки кровли (v1.35): рампы и ступени плиты.

1. Рампа — заливка с подписью уклона не меньше `roof_line_max_slope_permille`; с кровлей она не
   сливается. Заливка без подписи — рампа, только если граничит с одними рампами и не больше их.
2. Ступень — соседние скаты, чьи высоты на общей стороне по отметкам с выносок расходятся больше
   `roof_step_mm`. Высоту ската задаёт плоскость, на которой лежит большинство его отметок; её нет —
   отметки продлеваются до стороны в пределах наибольшего уклона кровли, и разрез ставится, только
   когда непрерывной поверхность быть не может. Отметки по центру текста ступень не определяют;
   нет отметок с обеих сторон — скаты не разделяются.
3. Скат без отметок отходит к соседу с самой длинной общей стороной. Если два ската со ступенью
   связаны в обход неё непрерывными скатами, участок не делится, а `torn` это отмечает. Части
   одной кровли по разные стороны ступени помнят об этом общим `whole`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

from shapely import STRtree
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from cad_walls.params import Params
from cad_walls.roof_contacts import Edge, contacts, edges, shared_mm

Vec = tuple[float, float]
Pair = tuple[int, int]
Slope = tuple[Point, int]
Mark = tuple[Vec, int]

KIND_ROOF = "roof"
KIND_RAMP = "ramp"
# Запас сравнения длин и расстояний, мм: шум перевода пт -> мм.
NOISE_MM = 0.5
# Отметка другого уровня: ни одному скату у этой точки не принадлежит.
ALIEN = -1
# Плоскость ската по отметкам: отклонение отметки, мм, наименьшее число согласных отметок, предел
# перебора и вытянутость тройки точек (высота треугольника к его стороне).
FIT_MM = 30.0
MIN_FIT_MARKS = 4
MAX_FIT_MARKS = 40
FIT_SPREAD = 0.1


@dataclass(frozen=True)
class Tip:
    """Отметка в мм вида; `exact` — точка взята с конца выноски, а не по центру текста."""

    point: Point
    value_mm: int
    exact: bool


@dataclass(frozen=True)
class Group:
    """Заливки одного участка."""

    facets: list[int]
    kind: str = KIND_ROOF
    torn: bool = False
    whole: int = 0


@dataclass(frozen=True)
class Split:
    """Участки по заливкам, уклоны рамп и хозяева: заливки каждой отметки и каждой подписи."""

    groups: list[Group]
    steep: dict[int, int]
    tips: list[set[int]]
    labels: list[int | None]


@dataclass(frozen=True)
class _Fit:
    """Плоскость по отметкам: z = gx·x + gy·y + c."""

    gx: float
    gy: float
    c: float

    def at(self, q: Vec) -> float:
        return self.gx * q[0] + self.gy * q[1] + self.c


@dataclass
class _Heights:
    """Отметки заливок: номер заливки -> точки и значения; `owners` — заливки каждой отметки.

    Пустое множество — принадлежность не выяснена, `ALIEN` — отметка другого уровня.
    """

    marks: dict[int, list[Mark]] = field(default_factory=dict)
    planes: dict[int, _Fit] = field(default_factory=dict)
    owners: list[set[int]] = field(default_factory=list)

    def span(self, facet: int, at: Vec, slope: float) -> tuple[float, float] | None:
        """Возможные высоты заливки в точке; нет отметок или они спорят между собой — None."""
        if facet in self.planes:
            z = self.planes[facet].at(at)
            return z - FIT_MM, z + FIT_MM
        found = self.marks.get(facet)
        if not found:
            return None
        low = max(v - slope * math.dist(at, q) for q, v in found)
        high = min(v + slope * math.dist(at, q) for q, v in found)
        return None if low > high else (low, high)


def _fit(marks: Sequence[Mark], slope: float) -> _Fit | None:
    """Плоскость не круче `slope`, на которой лежит большинство отметок (и не меньше четырёх)."""
    best: tuple[int, float] = (0, 0.0)
    found: _Fit | None = None
    for (p0, z0), (p1, z1), (p2, z2) in combinations(marks[:MAX_FIT_MARKS], 3):
        ax, ay, bx, by = p1[0] - p0[0], p1[1] - p0[1], p2[0] - p0[0], p2[1] - p0[1]
        cross = ax * by - ay * bx
        if abs(cross) < FIT_SPREAD * max(ax * ax + ay * ay, bx * bx + by * by, 1.0):
            continue
        gx = ((z1 - z0) * by - (z2 - z0) * ay) / cross
        gy = ((z2 - z0) * ax - (z1 - z0) * bx) / cross
        if math.hypot(gx, gy) > slope:
            continue
        plane = _Fit(gx, gy, z0 - gx * p0[0] - gy * p0[1])
        errors = [abs(plane.at(q) - v) for q, v in marks]
        near = [e for e in errors if e <= FIT_MM]
        score = (len(near), -sum(near))
        if score > best:
            best, found = score, plane
    enough = best[0] >= MIN_FIT_MARKS and 2 * best[0] > len(marks)
    return found if enough else None


def neighbours(facets: Sequence[BaseGeometry], p: Params) -> dict[Pair, float]:
    """Пары заливок с общей стороной не короче `roof_join_min_mm` и её длина."""
    gap = p.num("roof_join_gap_mm") + NOISE_MM
    need = p.num("roof_join_min_mm") - NOISE_MM
    rims = [edges(f) for f in facets]
    tree = STRtree(list(facets))
    out: dict[Pair, float] = {}
    for i, facet in enumerate(facets):
        for j in sorted(int(k) for k in tree.query(facet, predicate="dwithin", distance=gap)):
            if j <= i:
                continue
            first = _near(rims[i], facets[j].bounds, gap)
            length = shared_mm(first, _near(rims[j], facet.bounds, gap), gap)
            if length >= need:
                out[i, j] = length
    return out


def _near(rim: Sequence[Edge], box: tuple[float, float, float, float], gap: float) -> list[Edge]:
    """Стороны, чья рамка не дальше `gap` от рамки соседа: остальные общими быть не могут."""
    x0, y0, x1, y1 = box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap
    return [
        e
        for e in rim
        if max(e[0], e[2]) >= x0
        and min(e[0], e[2]) <= x1
        and max(e[1], e[3]) >= y0
        and min(e[1], e[3]) <= y1
    ]


def label_owners(
    facets: Sequence[BaseGeometry], points: Sequence[Point], p: Params
) -> list[int | None]:
    """Заливка каждой подписи: под ней или ближайшая не дальше `roof_slope_reach_mm`."""
    if not facets:
        return [None] * len(points)
    tree, reach = STRtree(list(facets)), p.num("roof_slope_reach_mm")
    out: list[int | None] = []
    for here in points:
        near = tree.query(here, predicate="dwithin", distance=reach).tolist()
        out.append(min(near, key=lambda i: (facets[i].distance(here), i), default=None))
    return out


def ramps(
    facets: Sequence[BaseGeometry], slopes: Sequence[Slope], pairs: dict[Pair, float], p: Params
) -> dict[int, int]:
    """Заливки-рампы и их уклон, промилле."""
    steep = p.num("roof_line_max_slope_permille")
    labels: dict[int, list[int]] = {}
    owners = label_owners(facets, [here for here, _ in slopes], p)
    for owner, (_, permille) in zip(owners, slopes, strict=True):
        if owner is not None:
            labels.setdefault(owner, []).append(permille)
    out = {i: max(found) for i, found in labels.items() if min(found) >= steep}
    around: dict[int, set[int]] = {}
    for i, j in pairs:
        around.setdefault(i, set()).add(j)
        around.setdefault(j, set()).add(i)
    lone = {
        i: near
        for i, near in around.items()
        if i not in labels
        and near <= set(out)
        and facets[i].area <= sum(facets[k].area for k in near)
    }
    return out | {i: min(out[k] for k in near) for i, near in lone.items()}


def _heights(facets: Sequence[BaseGeometry], tips: Sequence[Tip], p: Params) -> _Heights:
    """Чьи отметки: сначала скаты с плоскостью по большинству, затем остальные."""
    reach, slope = p.num("roof_slope_reach_mm"), p.num("roof_line_max_slope_permille") / 1000
    slack, level = p.num("roof_step_mm") / 2, p.num("level_cluster_gap_mm")
    out = _Heights(owners=[set() for _ in tips])
    marks = [((t.point.x, t.point.y), t.value_mm) for t in tips]
    near = {
        n: {i for i, f in enumerate(facets) if f.distance(t.point) <= reach}
        for n, t in enumerate(tips)
        if t.exact
    }
    for i in range(len(facets)):
        plane = _fit([marks[n] for n, ids in near.items() if i in ids], slope)
        if plane is not None:
            out.planes[i] = plane
    unclear: dict[int, set[int]] = {}
    for n, ids in near.items():
        at, value = marks[n]
        fitted = {i: abs(out.planes[i].at(at) - value) for i in ids if i in out.planes}
        fits = {i for i, error in fitted.items() if error <= FIT_MM}
        rest = ids - set(fitted)
        if fits or not ids:
            out.owners[n] = fits
        elif not rest:
            # отклонение внутри уровня остаётся невязкой ската, большее — чужая отметка
            best = min(fitted, key=lambda i: (fitted[i], i))
            out.owners[n] = {best} if fitted[best] <= level else {ALIEN}
        elif len(rest) == 1:
            out.owners[n] = rest
        else:
            unclear[n] = rest
    for n, ids in enumerate(out.owners):
        for i in ids - {ALIEN}:
            out.marks.setdefault(i, []).append(marks[n])
    # отметка у границы нескольких скатов — тех, чьим собственным отметкам она не противоречит
    while True:
        taken: dict[int, set[int]] = {}
        for n, ids in unclear.items():
            at, value = marks[n]
            spans = {i: out.span(i, at, slope) for i in ids}
            fits = {
                i
                for i, s in spans.items()
                if s is not None and s[0] - slack <= value <= s[1] + slack
            }
            if fits:
                taken[n] = fits
        if not taken:
            return out
        for n, fits in taken.items():
            out.owners[n] = fits
            for i in fits:
                out.marks.setdefault(i, []).append(marks[n])
            del unclear[n]


def _steps(facets: Sequence[BaseGeometry], heights: _Heights, p: Params) -> dict[Pair, bool]:
    """Пары с известными высотами: ступень на общей стороне (True) или непрерывность (False)."""
    slope, step = p.num("roof_line_max_slope_permille") / 1000, p.num("roof_step_mm")
    gap = p.num("roof_join_gap_mm") + NOISE_MM
    out: dict[Pair, bool] = {}
    for c in contacts(facets, gap, p.num("roof_join_min_mm") - NOISE_MM):
        found = [
            (a, b)
            for at in c.points()
            if (a := heights.span(c.a, at, slope)) is not None
            and (b := heights.span(c.b, at, slope)) is not None
        ]
        if found:
            out[c.a, c.b] = any(a[0] - b[1] > step or b[0] - a[1] > step for a, b in found)
    return out


def split(
    facets: Sequence[BaseGeometry], slopes: Sequence[Slope], tips: Sequence[Tip], p: Params
) -> Split:
    """Заливки по участкам: рампы отдельно, по разные стороны ступени — отдельно."""
    pairs = neighbours(facets, p)
    steep = ramps(facets, slopes, pairs, p)
    heights = _heights(facets, tips, p)
    known = _steps(facets, heights, p)
    cuts = [pair for pair, step in known.items() if step]
    root, whole = list(range(len(facets))), list(range(len(facets)))

    def find(i: int, tree: list[int]) -> int:
        while tree[i] != i:
            tree[i] = tree[tree[i]]
            i = tree[i]
        return i

    def apart(a: int, b: int) -> bool:
        return any({find(i, root), find(j, root)} == {a, b} for i, j in cuts)

    # сначала доказанная непрерывность, затем — по длине общей стороны
    rank = sorted(pairs, key=lambda q: (known.get(q) is not False, -pairs[q], q))
    for i, j in rank:
        if (i in steep) != (j in steep):
            continue
        a, b = find(i, whole), find(j, whole)
        whole[max(a, b)] = min(a, b)
        a, b = find(i, root), find(j, root)
        if a == b or known.get((i, j)):
            continue
        if known.get((i, j)) is None and apart(a, b):
            continue
        root[max(a, b)] = min(a, b)
    members: dict[int, list[int]] = {}
    for i in range(len(facets)):
        members.setdefault(find(i, root), []).append(i)
    torn = {find(i, root) for i, j in cuts if find(i, root) == find(j, root)}
    groups = [
        Group(ids, KIND_RAMP if ids[0] in steep else KIND_ROOF, key in torn, find(key, whole))
        for key, ids in members.items()
    ]
    return Split(groups, steep, heights.owners, label_owners(facets, [q for q, _ in slopes], p))
