"""Локальная проверка масштаба по прямым размерам с разрезными засечками."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import pymupdf

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.tick_ends import contested


@dataclass(frozen=True)
class Control:
    vertical: bool
    track: float
    start: float
    end: float
    value: int

    @property
    def ratio(self) -> float:
        return self.value / (self.end - self.start)


type Halves = dict[tuple[float, float], set[tuple[bool, bool]]]
type Runs = dict[tuple[bool, float], list[tuple[float, float]]]

# Общая вершина двух отрезков дальше 2048 pt расходится при округлении на сотые доли pt.
_JOINT_PT: Final = .03
# Засечка пером 0,4 мм: 1,2 pt с запасом на округление. Шаг печати координат — 0,24 pt.
_WIDE_PEN_PT: Final = 1.25
_PRINT_STEP_PT: Final = .25


def _joined(values: Iterable[float]) -> dict[float, float]:
    """Одна координата для чисел, разошедшихся только при округлении."""
    result: dict[float, float] = {}
    base = -math.inf
    for v in sorted(set(values)):
        if v-base > _JOINT_PT:
            base = v
        result[v] = base
    return result


def _joints(halves: Halves, runs: Runs) -> tuple[Halves, Runs]:
    xs = _joined([x for x, _ in halves] + [at for vertical, at in runs if vertical])
    ys = _joined([y for _, y in halves] + [at for vertical, at in runs if not vertical])
    points: Halves = defaultdict(set)
    tracks: Runs = defaultdict(list)
    for (x, y), signs in halves.items():
        points[xs[x], ys[y]] |= signs
    for (vertical, at), spans in runs.items():
        tracks[vertical, xs[at] if vertical else ys[at]].extend(spans)
    return points, tracks


def controls(
    page: pymupdf.Page, clip: Window, *, bold_ticks: bool = False, sure_ends: bool = False,
    wide_ticks: bool = False,
) -> list[Control]:
    """Две встречные половины засечки, общая линия и подпись по центру.

    wide_ticks принимает и засечку пером 0,4 мм с концами, округлёнными до шага печати.

    sure_ends отбрасывает размер, у конца которого вплотную стоит вторая засечка, меняющая
    масштаб сверх допуска (tick_ends.contested).
    """
    box = pymupdf.Rect(clip)
    pen = _WIDE_PEN_PT if wide_ticks else .9 if bold_ticks else .6
    skew = _PRINT_STEP_PT if wide_ticks else .15
    halves: Halves = defaultdict(set)
    runs: Runs = defaultdict(list)
    for path in page_cache.drawings(page, clip=box):
        if path["type"] != "s" or path["width"] > pen:
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            if a not in box or b not in box:
                continue
            dx, dy = b.x-a.x, b.y-a.y
            if 1.5 <= abs(dx) <= 3 and abs(abs(dx)-abs(dy)) <= skew:
                halves[a.x, a.y].add((dx > 0, dy > 0))
                halves[b.x, b.y].add((dx < 0, dy < 0))
            elif path["width"] <= .6 and (dx == 0 or dy == 0):
                vertical = dx == 0
                u, v = (a.y, b.y) if vertical else (a.x, b.x)
                runs[vertical, a.x if vertical else a.y].append((min(u,v), max(u,v)))
    words = page_cache.words(page, clip=box)
    exact = _read(words, halves, runs, sure_ends)
    # Допуск на стык — только подписям, которым точных засечек не нашлось.
    rest = [w for i, w in enumerate(words) if i not in exact]
    found = {*exact.values(), *_read(rest, *_joints(halves, runs), sure_ends).values()}
    return sorted(found, key=lambda c: (c.vertical,c.track,c.start,c.end,c.value))


def _read(
    words: list[page_cache.Word], halves: Halves, runs: Runs, sure_ends: bool,
) -> dict[int, Control]:
    """Размеры по номеру подписи: засечки на концах, линия между ними, число посередине."""
    ticks: dict[tuple[bool, float], set[float]] = defaultdict(set)
    for (x,y), signs in halves.items():
        if any((not sx, not sy) in signs for sx, sy in signs):
            ticks[True,x].add(y)
            ticks[False,y].add(x)
    result: dict[int, Control] = {}
    for i, word in enumerate(words):
        x0,y0,x1,y1,text = word[:5]
        if not (3 <= len(text) <= 6 and text.isascii() and text.isdigit()
                and 500 <= int(text) <= 200000):
            continue
        vertical = y1-y0 > x1-x0
        x,y = (x0+x1)/2, (y0+y1)/2
        mid, across = (y,x) if vertical else (x,y)
        height = min(y1-y0, x1-x0)
        options = []
        for key, positions in ticks.items():
            if key[0] != vertical or abs(key[1]-across) > height:
                continue
            for a,b in pairwise(sorted(positions)):
                if b-a < 25 or abs(mid-(a+b)/2) > 1:
                    continue
                if sure_ends and contested(sorted(positions), a, b, mid):
                    continue
                if any(lo <= a+.15 and hi >= b-.15 for lo,hi in runs.get(key, [])):
                    options.append(Control(vertical, key[1], a, b, int(text)))
        if len(options) == 1:
            result[i] = options[0]
    return result


def consensus(items: Iterable[Control], tolerance: float) -> tuple[float, list[Control]] | None:
    """Только согласованные размеры двух направлений, без выбора по надписи М."""
    unique = set(items)
    if not unique:
        return None
    k = statistics.median(c.ratio for c in unique)
    valid = [c for c in unique if abs(c.ratio/k-1) <= tolerance]
    if len(valid) < .8*len(unique):
        return None
    for vertical in (False, True):
        spans = {(round(c.start, 1),round(c.end, 1)) for c in valid if c.vertical == vertical}
        if len(spans) < 2:
            return None
    # Одинаковая погрешность концов в pt сильнее искажает короткие размеры.
    # После отсева выбросов подбираем единственный коэффициент через начало.
    fitted = math.fsum(c.value*(c.end-c.start) for c in valid) / math.fsum(
        (c.end-c.start)**2 for c in valid)
    if any(abs(c.ratio/fitted-1) > tolerance for c in valid):
        return None
    return fitted, sorted(valid, key=lambda c: (c.vertical,c.track,c.start,c.end,c.value))
