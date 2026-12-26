"""Независимая диагностика сетки «корпус/ось» для планов без готовых ROI."""

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import pairwise
from typing import Final

import pymupdf

from cad_monolith.axes import GOST_AXIS_LETTERS, Axes, Window, Word
from cad_monolith.axis_markers import Bubble, Marks, recover, region_marks
from cad_monolith.params import Params

type Point = tuple[float, float]
# Буква оси, место поперёк и вдоль ряда, радиус марки.
type Letter = tuple[str, float, float, float]


def closed_ring(center: Bubble, segments: Iterable[tuple[Point, Point]]) -> bool:
    """Проверить все рёбра одного замкнутого вписанного многоугольника."""
    r = center.radius
    adj: dict[Point, set[Point]] = defaultdict(set)
    if not math.isfinite(r) or r <= 0:
        return False
    vertices: list[Point] = []

    def vertex(q: Point) -> Point:
        # Каждая хорда округлена отдельно: общий угол соседних хорд расходится на сотые доли pt.
        known = next((v for v in vertices if math.dist(v, q) <= .01*r), None)
        if known is None:
            vertices.append(q)
            return q
        return known

    for a, b in segments:
        if .04*r < math.dist(a, b) < .55*r and all(
            abs(math.hypot(x-center.x, y-center.y)-r) < .03*r for x, y in (a, b)
        ):
            a, b = vertex(a), vertex(b)
            adj[a].add(b)
            adj[b].add(a)
    if len(adj) < 12 or any(len(v) != 2 for v in adj.values()):
        return False
    pts = sorted(adj, key=lambda a: math.atan2(a[1]-center.y, a[0]-center.x))
    return all(b in adj[a] for a, b in pairwise(pts + pts[:1]))


def _square(items: list[tuple[object, ...]], rect: pymupdf.Rect) -> bool:
    """Квадратный фон: один `re` либо три-четыре ребра подряд через все четыре угла.

    PDF хранит координаты с точностью float32, поэтому дальше 2048 pt от начала листа тот же
    прямоугольник приходит отдельными отрезками.
    """
    if abs(rect.height-rect.width) >= .02*rect.width:
        return False
    if len(items) == 1:
        return items[0][0] == "re"
    points: list[Point] = []
    for item in items:
        if item[0] != "l" or len(items) not in (3, 4):
            return False
        a, b = item[1], item[2]
        if not isinstance(a, pymupdf.Point) or not isinstance(b, pymupdf.Point):
            return False
        if not points:
            points.append((a.x, a.y))
        elif math.dist(points[-1], (a.x, a.y)) > .001*rect.width:
            return False
        points.append((b.x, b.y))
    tol = .02*rect.width
    corners = [(abs(x-rect.x0) <= tol, abs(y-rect.y0) <= tol) for x, y in points]
    on_box = all((left or abs(x-rect.x1) <= tol) and (top or abs(y-rect.y1) <= tol)
                 for (x, y), (left, top) in zip(points, corners, strict=True))
    # Соседние углы различаются ровно по одной стороне: диагональ — не прямоугольник.
    return (on_box and len(set(corners)) == 4 and (len(points) == 4 or corners[0] == corners[-1])
            and all((a[0] != b[0]) != (a[1] != b[1]) for a, b in pairwise(corners)))


def polygon_marks(drawings: Iterable[Mapping[str, object]], ws: list[Word], clip: Window) -> Marks:
    """Фон подписи задаёт окно поиска, но сам по себе не подтверждает марку."""
    boxes: list[Bubble] = []
    whole: list[Bubble] = []
    cells: dict[tuple[int, int], list[tuple[Point, Point]]] = defaultdict(list)
    for path in drawings:
        items, rect = path.get("items"), path.get("rect")
        if not isinstance(items, list) or not isinstance(rect, pymupdf.Rect):
            continue
        if path.get("type") == "f" and items and _square(items, rect):
            boxes.append(Bubble((rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2, rect.width/2))
        if path.get("type") in ("s", "fs"):
            chords = [((i[1].x, i[1].y), (i[2].x, i[2].y)) for i in items if i[0] == "l"]
            for a, b in chords:
                cells[math.floor(a[0]/32), math.floor(a[1]/32)].append((a, b))
            ring = Bubble((rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2, rect.width/2)
            if (path["type"] == "fs" and len(chords) == len(items) >= 12
                    and abs(rect.height-rect.width) < .02*rect.width
                    and closed_ring(ring, chords)):
                whole.append(ring)
    # Окружность одним залитым путём заменяет квадратный фон, если его нет.
    alone = [r for r in whole
             if not any(math.dist((r.x, r.y), (b.x, b.y)) < r.radius for b in boxes)]
    result: Marks = {}
    for label, rings in region_marks(ws, boxes+alone, clip).items():
        for ring in rings:
            if ring in alone:
                result.setdefault(label, []).append(ring)
                continue
            d = ring.radius*1.04
            segments = (s for i in range(math.floor((ring.x-d)/32), math.floor((ring.x+d)/32)+1)
                        for j in range(math.floor((ring.y-d)/32), math.floor((ring.y+d)/32)+1)
                        for s in cells.get((i, j), []))
            if closed_ring(ring, segments):
                result.setdefault(label, []).append(ring)
    return result


def _trial(marks: Marks, p: Params) -> Axes | None:
    reversed_marks = {f"{axis}/{building}": rings for label, rings in marks.items()
                      for building, _, axis in [label.partition("/")]
                      if building.isascii() and building.isdigit() and axis and "/" not in axis}
    return recover(reversed_marks, p)


def prefix_grid(marks: Marks, p: Params) -> Axes | None:
    """Сохранить исходные марки; не объединять разные корпуса/виды."""
    grid = _trial(marks, p)
    if not grid:
        return None
    prefix = grid.building_suffix
    xs = {n: f"{prefix}/{n}" for n in grid.x_by_num}
    ys = {ch: f"{prefix}/{ch}" for ch in grid.y_by_let}
    if any(len(marks[label]) != 1 for label in (*xs.values(), *ys.values())):
        return None
    return replace(grid, x_labels=xs, y_labels=ys)


def _inside(grid: Axes, marks: Marks) -> tuple[Marks, Window]:
    """Марки, попавшие в окно сетки вместе с её собственными рядами марок."""
    along = [*grid.x_by_num.values(), *grid.col_xs]
    across = [*grid.y_by_let.values(), *grid.row_ys]
    xs, ys = (across, along) if grid.rotation_deg == 90 else (along, across)
    margin = 2*max(b.radius for rings in marks.values() for b in rings)
    left, top = min(xs)-margin, min(ys)-margin
    right, bottom = max(xs)+margin, max(ys)+margin
    local: Marks = {}
    for label, rings in marks.items():
        for b in rings:
            if (left-b.radius <= b.x <= right+b.radius
                    and top-b.radius <= b.y <= bottom+b.radius):
                local.setdefault(label, []).append(b)
    return local, (left, top, right, bottom)


def isolate_prefix(marks: Marks, p: Params) -> tuple[Axes, Marks, Window] | None:
    """Выделить одну полную сетку; вторые марки допустимы только вне её окна."""
    trial = _trial(marks, p)
    if not trial:
        return None
    local, window = _inside(trial, marks)
    grid = prefix_grid(local, p)
    if (not grid or grid.rotation_deg != trial.rotation_deg
            or grid.building_suffix != trial.building_suffix
            or grid.x_by_num != trial.x_by_num or grid.y_by_let != trial.y_by_let
            or set(local) != set(grid.x_labels.values()) | set(grid.y_labels.values())):
        return None
    return grid, local, window


# Порядок букв на чертежах: исключённые ГОСТ 21.101 знаки иногда всё же используют.
_ALPHABET: Final = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
_LATIN: Final = str.maketrans("ABCEHKMPT", "АВСЕНКМРТ")


def cyrillic_axis(label: str) -> str:
    """Буква оси, набранная латинским двойником: `5/A` и `5/А` — одна марка."""
    building, sep, axis = label.partition("/")
    if sep and building.isascii() and building.isdigit() and len(axis) == 1:
        return f"{building}/{axis.translate(_LATIN)}"
    return label


def _contiguous(order: list[str]) -> bool:
    """Между соседними буквами могут отсутствовать только исключённые ГОСТ знаки."""
    return not any(ch in GOST_AXIS_LETTERS for a, b in pairwise(order)
                   for ch in _ALPHABET[_ALPHABET.index(a)+1:_ALPHABET.index(b)])


def _monotone(values: list[float]) -> bool:
    return (all(a < b for a, b in pairwise(values))
            or all(a > b for a, b in pairwise(values)))


def plan_grids(
    marks: Marks, p: Params, *, two_sides: bool = False,
) -> list[tuple[Axes, Marks, Window]]:
    """Все возможные сетки листа, где марки разрезов стоят рядом с марками плана.

    Ряд цифр и ряд букв лежат на двух соседних сторонах плана, поэтому буквы берутся только по
    одну сторону от ряда цифр. Выбор между сетками здесь не делается: его решают линии осей.
    Вторым элементом идут все марки внутри окна сетки, в том числе посторонние и повторные.
    С `two_sides` ряд букв может быть поделён между двумя сторонами плана.
    """
    result: list[tuple[Axes, Marks, Window]] = []
    seen: set[tuple[object, ...]] = set()
    for building in sorted({label.partition("/")[0] for label in marks}):
        if not (building.isascii() and building.isdigit()):
            continue
        for rot in (0, 90):
            digits: list[tuple[int, float, float, float]] = []
            letters: list[Letter] = []
            for label, rings in marks.items():
                head, _, axis = label.partition("/")
                if head != building:
                    continue
                for b in rings:
                    x, y = (b.y, b.x) if rot == 90 else (b.x, b.y)
                    if (axis.isascii() and axis.isdigit() and str(int(axis)) == axis
                            and 1 <= int(axis) <= p.count("axis_digit_max")):
                        digits.append((int(axis), x, y, b.radius))
                    elif len(axis) == 1 and axis in _ALPHABET:
                        letters.append((axis, x, y, b.radius))
            for _, _, edge, radius in digits:
                # Марка, сдвинутая меньше чем на радиус, остаётся в том же ряду.
                row = [d for d in digits if abs(d[2]-edge) < radius and _same(d[3], radius)]
                xs = {n: x for n, x, _, _ in row}
                order = sorted(xs)
                if (len(xs) < 4 or len(xs) != len(row)
                        or any(b-a != 1 for a, b in pairwise(order))
                        or not _monotone([xs[n] for n in order])):
                    continue
                for half in (-1, 1):
                    sides = [_column(letters, xs.values(), edge, radius, sign, half)
                             for sign in (-1, 1)]
                    columns = [c for c in sides if _series(c)]
                    if two_sides:
                        # Цифры стоят на листе по разу: план один, и общая ось не нужна.
                        alone = all(len(marks[f"{building}/{n}"]) == 1 for n in xs)
                        both = _both_sides(*sides, alone=alone)
                        if both and _series(both) and all(len(c) < len(both) for c in columns):
                            columns = [both]
                    for column in columns:
                        ys = {ch: y for ch, _, y, _ in column}
                        grid = Axes(xs, ys, [edge], sorted({c[1] for c in column}),
                                    adaptive_fallback=True, rotation_deg=rot,
                                    building_suffix=building,
                                    x_labels={n: f"{building}/{n}" for n in xs},
                                    y_labels={ch: f"{building}/{ch}" for ch in ys})
                        key = (building, rot, tuple(sorted(xs.items())), tuple(sorted(ys.items())))
                        if key not in seen:
                            seen.add(key)
                            local, window = _inside(grid, marks)
                            result.append((grid, _single(local, grid), window))
    return result


def _column(letters: Iterable[Letter], xs: Iterable[float], edge: float, radius: float,
            sign: int, half: int) -> list[Letter]:
    """Ближний к плану ряд букв с одной стороны ряда цифр."""
    outer = max(sign*x for x in xs)
    side = [c for c in letters if sign*c[1] > outer and half*(c[2]-edge) > 0
            and _same(c[3], radius)]
    first = min((sign*c[1] for c in side), default=0.)
    return [c for c in side if sign*c[1]-first < 2*radius]


def _series(column: list[Letter]) -> bool:
    ys = {ch: y for ch, _, y, _ in column}
    names = sorted(ys, key=_ALPHABET.index)
    return (len(ys) >= 4 and len(ys) == len(column) and _contiguous(names)
            and _monotone([ys[ch] for ch in names]))


def _both_sides(
    left: list[Letter], right: list[Letter], *, alone: bool,
) -> list[Letter] | None:
    """Ряд букв, поделённый между двумя сторонами плана.

    Стороны связывает общая ось: её марки стоят на одной высоте. Без общей оси половины могут
    принадлежать разным планам, поэтому ряд собирается, только если план на листе один.
    """
    known = {c[0]: c for c in left}
    shared = [c for c in right if c[0] in known]
    if (not left or not right or not (shared or alone) or len(known) != len(left)
            or any(abs(c[2]-known[c[0]][2]) > .1*c[3] for c in shared)):
        return None
    return [*left, *(c for c in right if c[0] not in known)]


def _single(local: Marks, grid: Axes) -> Marks:
    """Две марки одной оси на противоположных сторонах плана — одна ось."""
    across = grid.y_by_let
    result = dict(local)
    for ch, y in across.items():
        label = grid.letter_label(ch)
        rings = local.get(label, [])
        if len(rings) == 2 and len(grid.col_xs) >= 2 and all(
            abs((b.x if grid.rotation_deg == 90 else b.y)-y) <= .1*b.radius for b in rings
        ):
            result[label] = [b for b in rings
                             if (b.x if grid.rotation_deg == 90 else b.y) == y][:1]
    return result


def joined(ws: list[Word]) -> list[Word]:
    """Марка «9/ Д», разбитая пробелом на два слова: вторая часть стоит вплотную справа."""
    result: list[Word] = []
    for word in ws:
        x0, y0, x1, y1, text = word
        if result and len(text) <= 2:
            a0, b0, a1, b1, head = result[-1]
            if (re.fullmatch(r"\d+/", head) and abs(b0-y0) < .2*(b1-b0)
                    and 0 <= x0-a1+.05*(b1-b0) < .5*(b1-b0)):
                result[-1] = (a0, min(b0, y0), x1, max(b1, y1), head+text)
                continue
        result.append(word)
    return result


def _same(a: float, b: float) -> bool:
    return abs(a-b) <= .1*b

