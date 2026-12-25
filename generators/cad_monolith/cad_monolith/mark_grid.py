"""Сетка вида по маркам осей с любой подписью: кольцо, подпись внутри и своя линия оси.

Запасной путь для видов, где штатное чтение рядов «1…N» и «А…Я» не подтверждено линиями.
Местные оси («1п», «Юп», «Жн», «32п/1») стоят в одном ряду с осями соседних корпусов («1/Ж»,
«8/А»), поэтому порядок подписей здесь ничего не доказывает. Марку оси доказывает геометрия:
одиночное кольцо, одна подпись внутри и длинная линия точно через его центр. Двойное кольцо —
общая ось площадки, она в местную сетку не входит.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Final

import pymupdf

from cad_monolith.axes import Axes, DashTracks, Window, Word, snap_axes
from cad_monolith.axis_markers import Bubble, circles
from cad_monolith.params import Params
from cad_monolith.prefix_grid import closed_ring

type Point = tuple[float, float]
type Segment = tuple[Point, Point]

# Подпись марки: цифра или прописная буква, дальше не больше пяти знаков.
_LABEL: Final = re.compile(r"[0-9А-ЯA-Z][0-9А-Яа-яA-Za-z/'.]{0,5}")
# Местная ось: строчная кириллическая буква сразу после номера или буквы («1п», «Жн», «8/4п»).
_LOCAL: Final = re.compile(r"(?:^|/)(?:[0-9]{1,2}|[А-Я])[а-я]{1,2}(?:/|$)")
# Радиус кольца марки на листе, pt.
_MIN_RADIUS: Final = 5.
_MAX_RADIUS: Final = 40.
# Сторона ячейки индекса хорд, pt.
_CELL: Final = 32
MIN_AXES: Final = 3
# Наружное кольцо общей оси: радиус в долях внутреннего и наименьшее число его хорд.
_HALO_MIN: Final = 1.1
_HALO_MAX: Final = 1.6
_HALO_CHORDS: Final = 12
# Ось между двумя одноимёнными марками: доля промежутка под длинными штрихами. У штрихпунктира
# замерено 0,68–0,83 (СТ 13, 19, 20, 23, 29: 85 осей), у случайной пары — 0,02.
_PAIR_COVER: Final = .6
# Одиночная марка: длина линии от кольца и наибольший разрыв штрихпунктира, pt.
_SOLO_PT = 210.
_SOLO_GAP_PT = 20.
# Промежуток между парой марок не короче стольких радиусов: иначе это соседние марки ряда.
_PAIR_MIN_GAP: Final = 6.
# Марки одной сетки одного размера: допуск радиуса кольца.
_SAME_RADIUS: Final = .1


@dataclass(frozen=True)
class Ring:
    x: float
    y: float
    radius: float
    # Вокруг или внутри есть второе кольцо с тем же центром.
    double: bool = False


@dataclass(frozen=True)
class MarkGrid:
    """Оси вида в pt неповёрнутого листа: x — у вертикальных линий, y — у горизонтальных."""

    x: dict[str, float]
    y: dict[str, float]
    # Марки с кольцом и подписью, но без своей линии: в сетку не вошли.
    loose: tuple[str, ...] = ()
    # Центры колец этих марок того же размера: здесь может проходить непрочитанная ось.
    loose_at: tuple[Point, ...] = ()

    @property
    def labels(self) -> set[str]:
        return self.x.keys() | self.y.keys()


@dataclass
class Refusal:
    """Причина, по которой сетка не построена."""

    reason: str
    details: list[str] = field(default_factory=list)


def is_local(label: str) -> bool:
    return bool(_LOCAL.search(label))


def _square(rect: pymupdf.Rect) -> bool:
    return (2*_MIN_RADIUS <= rect.width <= 2*_MAX_RADIUS
            and abs(rect.height-rect.width) <= .02*rect.width)


def rings(drawings: Sequence[Mapping[str, object]]) -> list[Ring]:
    """Кольца марок: окружность из четырёх дуг либо замкнутый вписанный многоугольник из хорд.

    Многоугольник ищется вокруг квадратной заливки-подложки и в отдельном пути из одних отрезков.
    """
    found = [b for b in circles(drawings) if _MIN_RADIUS <= b.radius <= _MAX_RADIUS]
    seats: list[Bubble] = []
    cells: dict[tuple[int, int], list[Segment]] = defaultdict(list)
    for path in drawings:
        items, rect = path.get("items"), path.get("rect")
        if not isinstance(items, list) or not isinstance(rect, pymupdf.Rect):
            continue
        kind = path.get("type")
        lines = all(item[0] == "l" for item in items)
        if _square(rect) and (kind == "f" or (kind == "s" and lines and 12 <= len(items) <= 128)):
            seats.append(Bubble((rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2, rect.width/2))
        if kind in ("s", "fs"):
            for item in items:
                if item[0] == "l":
                    a, b = item[1], item[2]
                    cells[math.floor(a.x/_CELL), math.floor(a.y/_CELL)].append(
                        ((a.x, a.y), (b.x, b.y)))
    for seat in seats:
        reach = seat.radius*1.04
        segments = [
            s for i in range(math.floor((seat.x-reach)/_CELL), math.floor((seat.x+reach)/_CELL)+1)
            for j in range(math.floor((seat.y-reach)/_CELL), math.floor((seat.y+reach)/_CELL)+1)
            for s in cells.get((i, j), ())
        ]
        if closed_ring(seat, segments):
            found.append(seat)
    unique: list[Bubble] = []
    for b in found:
        if not any(math.hypot(b.x-u.x, b.y-u.y) <= .05*u.radius
                   and abs(b.radius-u.radius) <= .05*u.radius for u in unique):
            unique.append(b)
    return [
        Ring(b.x, b.y, b.radius, _halo(b, cells) or any(
            other is not b and math.hypot(b.x-other.x, b.y-other.y) <= .1*b.radius
            for other in unique
        ))
        for b in unique
    ]


def _halo(ring: Bubble, cells: Mapping[tuple[int, int], Sequence[Segment]]) -> bool:
    """Наружное кольцо из хорд с тем же центром; оно бывает разомкнуто у линии оси."""
    reach = _HALO_MAX*ring.radius
    radii: dict[int, int] = defaultdict(int)
    for i in range(math.floor((ring.x-reach)/_CELL), math.floor((ring.x+reach)/_CELL)+1):
        for j in range(math.floor((ring.y-reach)/_CELL), math.floor((ring.y+reach)/_CELL)+1):
            for a, b in cells.get((i, j), ()):
                ra = math.hypot(a[0]-ring.x, a[1]-ring.y)
                rb = math.hypot(b[0]-ring.x, b[1]-ring.y)
                if (abs(ra-rb) <= .03*ring.radius and _HALO_MIN*ring.radius < ra <= reach
                        and .04*ra < math.dist(a, b) < .55*ra):
                    radii[round(ra/(.03*ring.radius))] += 1
    return any(radii[key]+radii.get(key+1, 0) >= _HALO_CHORDS for key in list(radii))


def marks(
    ws: Sequence[Word], found: Sequence[Ring], clip: Window, *, long_captions: bool = False,
) -> dict[str, list[Ring]]:
    """Одиночное кольцо целиком внутри вида и ровно одно слово внутри него.

    long_captions — принять и подпись шире кольца («32п/2»). Её ширина говорит только о числе
    знаков: это марка, если набрана тем же шрифтом, что поместившиеся подписи таких же колец.
    """
    left, top, right, bottom = clip
    result: dict[str, list[Ring]] = defaultdict(list)
    fitted: list[tuple[Ring, float]] = []
    wide: list[tuple[str, Ring, float]] = []
    for ring in found:
        if ring.double or not (left <= ring.x-ring.radius and ring.x+ring.radius <= right
                               and top <= ring.y-ring.radius and ring.y+ring.radius <= bottom):
            continue
        inside = [w for w in ws
                  if math.hypot((w[0]+w[2])/2-ring.x, (w[1]+w[3])/2-ring.y) <= ring.radius]
        if len(inside) != 1:
            continue
        x0, y0, x1, y1, label = inside[0]
        letter, size = sorted((x1-x0, y1-y0))
        if (not _LABEL.fullmatch(label) or size < .4*ring.radius
                or math.hypot((x0+x1)/2-ring.x, (y0+y1)/2-ring.y) > .45*ring.radius):
            continue
        if size > 2.4*ring.radius:
            wide.append((label, ring, letter))
            continue
        fitted.append((ring, letter))
        result[label].append(ring)
    for label, ring, letter in wide if long_captions else ():
        if any(_alike(ring.radius, other.radius) and _alike(letter, height)
               for other, height in fitted):
            result[label].append(ring)
    return result


def _alike(a: float, b: float) -> bool:
    return abs(a-b) <= _SAME_RADIUS*min(a, b)


def readings(
    ws: Sequence[Word], found: Sequence[Ring], clip: Window,
) -> Iterator[dict[str, list[Ring]]]:
    """Прочтения марок по порядку: длинные подписи — лишь когда без них осей не хватило."""
    strict = marks(ws, found, clip)
    yield strict
    extended = marks(ws, found, clip, long_captions=True)
    if extended != strict:
        yield extended


def _line_totals(tracks: DashTracks) -> dict[tuple[bool, float], float]:
    totals: dict[tuple[bool, float], float] = defaultdict(float)
    for (horizontal, pos, _), segments in tracks.items():
        totals[horizontal, pos] += math.fsum(length for _, length in segments)
    return totals


def locate(
    found: Mapping[str, Sequence[Ring]], drawings: list[dict[str, object]], clip: Window, p: Params,
    *, solo: bool = False,
) -> MarkGrid | Refusal:
    """Сетка из марок со своей линией. Спорная марка — отказ, а не выбор.

    solo — принять и короткую ось, которая начинается прямо от кольца одиночной марки.

    Линия оси — те же длинные тонкие отрезки, что в snap_axes, с тем же порогом суммы штрихов.
    Она обязана пройти через центр кольца с точностью шага округления.
    """
    tracks: DashTracks = {}
    snap_axes(Axes({}, {}, [], []), drawings, p, clip_pt=clip, tracks=tracks)
    least = p.num("axis_snap_total_min_pt")
    resolution = 1/p.num("axis_snap_round_div")
    lines: dict[bool, list[float]] = {False: [], True: []}
    for (horizontal, pos), total in _line_totals(tracks).items():
        if total > least:
            lines[horizontal].append(pos)
    # На узком плане ось короче порога суммы: её доказывают две одноимённые марки на концах.
    for group in found.values():
        for i, first in enumerate(group):
            for second in group[i+1:]:
                for horizontal in (False, True):
                    if _joined(first, second, horizontal, tracks, resolution):
                        lines[horizontal].append(first.y if horizontal else first.x)
    # Второй марки может не быть: ось маленького плана начинается прямо от кольца.
    for label, group in found.items():
        if solo and is_local(label):
            for ring in group:
                for horizontal in (False, True):
                    if _starts(ring, horizontal, tracks, resolution):
                        lines[horizontal].append(ring.y if horizontal else ring.x)
    # Размер марок сетки задают местные марки со своей линией; чужой размер — другая схема.
    sizes = sorted(ring.radius for label, group in found.items() if is_local(label)
                   for ring in group if _on_line(ring, lines, resolution))
    if not sizes:
        return Refusal("no_local_marks")
    if sizes[-1] > sizes[0]*(1+_SAME_RADIUS):
        return Refusal("mixed_mark_sizes", [f"{sizes[0]:.1f}", f"{sizes[-1]:.1f}"])
    x: dict[str, float] = {}
    y: dict[str, float] = {}
    loose: list[str] = []
    loose_at: list[Point] = []
    for label in sorted(found):
        seats: dict[bool, set[float]] = {False: set(), True: set()}
        for ring in found[label]:
            if abs(ring.radius-sizes[0]) > _SAME_RADIUS*sizes[0]:
                continue
            for horizontal in _on_line(ring, lines, resolution):
                seats[horizontal].add(ring.y if horizontal else ring.x)
        if seats[False] and seats[True]:
            return Refusal("mark_two_directions", [label])
        own = seats[False] or seats[True]
        if not own:
            loose.append(label)
            loose_at += [(ring.x, ring.y) for ring in found[label]
                         if abs(ring.radius-sizes[0]) <= _SAME_RADIUS*sizes[0]]
            continue
        if max(own)-min(own) > resolution:
            return Refusal("mark_repeated", [label])
        (y if seats[True] else x)[label] = sorted(own)[0]
    for axes in (x, y):
        order = sorted(axes.items(), key=lambda item: item[1])
        same = [f"{a[0]}={b[0]}" for a, b in pairwise(order)
                if b[1]-a[1] <= resolution]
        if same:
            return Refusal("marks_on_one_line", same)
    if len(x) < MIN_AXES or len(y) < MIN_AXES:
        return Refusal("few_marks", [f"x={len(x)}", f"y={len(y)}"])
    return MarkGrid(dict(sorted(x.items(), key=lambda item: item[1])),
                    dict(sorted(y.items(), key=lambda item: item[1])), tuple(loose),
                    tuple(loose_at))


def _joined(
    first: Ring, second: Ring, horizontal: bool, tracks: DashTracks, resolution: float,
) -> bool:
    """Две марки на концах одной линии: штрихи закрывают большую часть промежутка между ними."""
    center, other = (first.y, second.y) if horizontal else (first.x, second.x)
    start, end = sorted((first.x, second.x) if horizontal else (first.y, second.y))
    start, end = start+first.radius, end-second.radius
    if abs(center-other) > resolution or end-start < _PAIR_MIN_GAP*first.radius:
        return False
    spans = sorted(
        (max(a, start), min(a+length, end))
        for (flat, pos, _), segments in tracks.items()
        if flat == horizontal and abs(pos-center) <= resolution
        for a, length in segments
    )
    covered, reach = 0., start
    for a, b in spans:
        if b > max(a, reach):
            covered += b-max(a, reach)
            reach = b
    return covered >= _PAIR_COVER*(end-start)


def _starts(ring: Ring, horizontal: bool, tracks: DashTracks, resolution: float) -> bool:
    """От края кольца в одну сторону идёт линия длиной не меньше `_SOLO_PT` без больших разрывов."""
    center, along = (ring.y, ring.x) if horizontal else (ring.x, ring.y)
    spans = [
        (a, a+length)
        for (flat, pos, _), segments in tracks.items()
        if flat == horizontal and abs(pos-center) <= resolution
        for a, length in segments
    ]
    for side in (1, -1):
        out = sorted(tuple(sorted(((a-along)*side, (b-along)*side))) for a, b in spans)
        reach, ink = ring.radius, 0.
        for near, far in out:
            if far <= reach:
                continue
            if near-reach > (ring.radius if ink == 0 else _SOLO_GAP_PT):
                break
            ink += far-max(near, reach)
            reach = far
        if reach-ring.radius >= _SOLO_PT and ink >= _PAIR_COVER*(reach-ring.radius):
            return True
    return False


def _on_line(ring: Ring, lines: Mapping[bool, Sequence[float]], resolution: float) -> list[bool]:
    """Направления (False — вертикальная линия), в которых через центр кольца идёт линия оси."""
    return [horizontal for horizontal, center in ((False, ring.x), (True, ring.y))
            if any(abs(pos-center) <= resolution for pos in lines[horizontal])]


def confirmed(candidate: Mapping[str, object]) -> bool:
    """Штатная сетка вида есть, и у каждой её марки найдена линия."""
    axes, buildings = candidate.get("axes"), candidate.get("building_axes")
    grids = list(buildings.values()) if isinstance(buildings, dict) and buildings else [axes]
    proven = candidate.get("line_confirmed_marks")
    if not isinstance(proven, list):
        return False
    return all(
        isinstance(grid, dict) and isinstance(grid.get("x_pt"), dict)
        and isinstance(grid.get("y_pt"), dict)
        and (grid["x_pt"].keys() | grid["y_pt"].keys()).issubset(proven)
        for grid in grids
    )


def replace_candidate(candidate: dict[str, object], grid: MarkGrid) -> dict[str, object]:
    """Кандидат вида с сеткой по маркам вместо неподтверждённой штатной.

    Корпусные сетки не заполняются: принадлежность осей корпусам здесь не установлена.
    """
    prior = candidate.get("reason")
    labels = sorted(grid.labels)
    # Предупреждения штатного чтения сетка по маркам не снимает: их видит человек.
    kept = {
        key: candidate[key]
        for key in ("marker_warnings", "multi_building", "building_suffixes")
        if candidate.get(key)
    }
    return {
        "roi": candidate["roi"],
        "bounds_norm": candidate["bounds_norm"],
        "axes": {
            "x_pt": {label: round(v, 3) for label, v in grid.x.items()},
            "y_pt": {label: round(v, 3) for label, v in grid.y.items()},
            "rotation_deg": 0,
        },
        "building_axes": {},
        "circle_marks": labels,
        "line_confirmed_marks": labels,
        **kept,
        "mark_grid": {
            "replaced": str(prior) if prior else "unconfirmed_axes",
            "loose_marks": list(grid.loose),
            **({"loose_pt": [[round(x, 3), round(y, 3)] for x, y in grid.loose_at]}
               if grid.loose_at else {}),
        },
    }
