"""К какой области вида относится подпись «t=…» и надпись «Конструкции … см. том».

Подпись толщины стоит в рамке. Рамка либо лежит внутри своей плиты, либо вынесена, и тогда
от неё идёт выноска. Надпись соседнего тома стоит на полке, и область показывает её выноска.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import hypot
from typing import Final

import pymupdf
from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from cad_monolith import page_cache
from cad_monolith.legend_fill import _frame as _along
from cad_monolith.legend_fill import _rows

_THICKNESS: Final = re.compile(r"^t\s*=\s*(\d{3,4})$")
_LEVEL: Final = re.compile(r"^[±+–-]?\s*\d{1,3}[.,]\d{3}$")
_PLATE: Final = re.compile(r"^Пм\d{1,3}[а-я]?$")
_FOREIGN: Final = re.compile(
    r"^конструкции\s+(?:пристро|паркинг|стилобат|корпус|к\d)\w*(?:\s+\d+)?$"
)
# Доли высоты строки: поле рамки, отрыв выноски от рамки и от полки.
_FRAME: Final = 1.6
_FRAME_GAP: Final = 0.08
_SHELF_GAP: Final = 0.6
_JOINT_PT: Final = 0.3
_MAX_STEPS: Final = 3
_MAX_LEADERS: Final = 2
# Марка «Пм…» стоит над своей рамкой в 1–4 высотах строки, чужая — не ближе 11.
_MARK: Final = 6.0
# Образец рамки в условных обозначениях: пояснение начинается сразу за рамкой, строкой выше.
_SAMPLE: Final = re.compile(r"^[-–—]\s*отметка\s+верха\b")
_SAMPLE_GAP: Final = 3.0
_SAMPLE_SHIFT: Final = 2.0


@dataclass(frozen=True)
class Tag:
    """Подпись плиты: толщина, отметка и точки, на которые она указывает.

    own — над рамкой стоит марка «Пм…»: у плит соседнего тома и у парапетов марки нет. На виде
    фундамента марок может не быть вовсе, и плиту там называет рамка с отметкой и толщиной.
    """

    mm: int
    level: str
    points: tuple[Point, ...]
    own: bool = True


@dataclass
class Labels:
    plates: list[Tag] = field(default_factory=list)
    foreign: list[Point] = field(default_factory=list)


def _ends(line: LineString) -> tuple[Point, Point]:
    return Point(line.coords[0]), Point(line.coords[-1])


def _follow(end: Point, last: int, thin: Sequence[LineString], tree: STRtree) -> Point:
    """Конец ломаной выноски; на развилке выноска кончается."""
    seen = {last}
    for _ in range(_MAX_STEPS):
        onward = [
            (i, far)
            for i in map(int, tree.query(end, predicate="dwithin", distance=_JOINT_PT))
            if i not in seen
            for near, far in (_ends(thin[i]), _ends(thin[i])[::-1])
            if near.distance(end) <= _JOINT_PT and far.distance(end) > _JOINT_PT
        ]
        if len(onward) != 1:
            break
        seen.add(onward[0][0])
        end = onward[0][1]
    return end


def _leaders(
    base: BaseGeometry, gap: float, least: float, thin: Sequence[LineString], tree: STRtree
) -> list[Point]:
    """Концы выносок, начатых у рамки или полки `base`."""
    found: list[Point] = []
    for i in map(int, tree.query(base, predicate="dwithin", distance=gap)):
        a, b = _ends(thin[i])
        near, far = sorted((a, b), key=lambda p: float(p.distance(base)))
        # Линия, которая проходит сквозь рамку, — не выноска.
        inside = base.area > 0 and thin[i].intersection(base).length > 2 * gap
        if near.distance(base) <= gap and far.distance(base) >= least and not inside:
            end = _follow(far, i, thin, tree)
            if all(end.distance(p) > 1 for p in found):
                found.append(end)
    return found


def _frame(
    bounds: BaseGeometry, height: float, thin: Sequence[LineString], tree: STRtree
) -> BaseGeometry | None:
    """Ячейка рамки с подписью и примыкающая к ней ячейка отметки."""
    reach = bounds.buffer(_FRAME * height, join_style="mitre")
    near = [thin[int(i)] for i in tree.query(reach, predicate="contains")]
    cells = list(polygonize(union_all(near, grid_size=0.05))) if near else []
    own = [c for c in cells if c.contains(bounds.centroid)]
    if not own:
        return None
    cell = min(own, key=lambda c: c.area)
    beside = [
        c
        for c in cells
        if c is not cell
        and c.intersection(cell.buffer(0.1)).length > 0.8 * cell.length / 2
        and 0.5 < c.area / cell.area < 2
    ]
    return union_all([cell, *beside]).buffer(0.05)


def samples(page: pymupdf.Page) -> list[Point]:
    """Середины «t=…» из образца рамки в условных обозначениях: плиту они не подписывают."""
    notes = [
        (direction, _along(bounds, direction))
        for text, direction, bounds in _rows(page)
        if _SAMPLE.match(text)
    ]
    found = []
    for block in page_cache.blocks(page, flags=0) if notes else []:
        for line in block.get("lines", []):
            if not _THICKNESS.match(" ".join("".join(s["text"] for s in line["spans"]).split())):
                continue
            for direction, (start, _, low, high) in notes:
                _, end, bottom, top = _along(tuple(line["bbox"]), direction)
                height = top - bottom
                if (
                    0 <= start - end <= _SAMPLE_GAP * height
                    and abs(low + high - bottom - top) / 2 <= _SAMPLE_SHIFT * height
                ):
                    found.append(box(*line["bbox"]).centroid)
    return found


def labels(
    page: pymupdf.Page,
    thin: Sequence[LineString],
    area: BaseGeometry,
    *,
    foundation: bool = False,
) -> Labels:
    """thin — тонкие чёрные отрезки листа; берутся подписи, стоящие в `area`.

    foundation — заголовок вида говорит о фундаменте.
    """
    rows = []
    legend = samples(page)
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            shape = box(*line["bbox"])
            if area.contains(shape.centroid) and shape.centroid not in legend:
                rows.append((text, shape))
    levels = [(text, shape) for text, shape in rows if _LEVEL.match(text)]
    marks = [shape.centroid for text, shape in rows if _PLATE.match(text)]
    result = Labels()
    tree = STRtree(list(thin))
    for text, shape in rows:
        x0, y0, x1, y1 = shape.bounds
        height = min(x1 - x0, y1 - y0)
        if match := _THICKNESS.match(text):
            frame = _frame(shape, height, thin, tree)
            points = _leaders(frame, _FRAME_GAP * height, 0.3 * height, thin, tree) if frame else []
            if len(points) > _MAX_LEADERS:
                # Рамку пересекает штриховка: выноски среди её линий не выбрать.
                points = []
            inside = frame if frame is not None else shape.buffer(height)
            beside = [t for t, g in levels if inside.contains(g.centroid)]
            level = beside[0].replace(",", ".").replace(" ", "") if len(beside) == 1 else ""
            own = (foundation and level != "") or any(
                shape.centroid.distance(p) <= _MARK * height for p in marks
            )
            result.plates.append(Tag(int(match[1]), level, tuple(points or [shape.centroid]), own))
        elif _FOREIGN.match(text.lower()):
            result.foreign += _shelf(shape, height, thin, tree) or [shape.centroid]
    return result


def _shelf(
    shape: BaseGeometry, height: float, thin: Sequence[LineString], tree: STRtree
) -> list[Point]:
    """Концы выноски от полки под надписью."""
    x0, y0, x1, y1 = shape.bounds
    along = (1.0, 0.0) if x1 - x0 > y1 - y0 else (0.0, 1.0)

    def parallel(line: LineString) -> bool:
        (ax, ay), (bx, by) = line.coords[0], line.coords[-1]
        return abs((bx - ax) * along[0] + (by - ay) * along[1]) > 0.98 * hypot(bx - ax, by - ay)

    under = [
        thin[int(i)]
        for i in tree.query(shape, predicate="dwithin", distance=0.3 * height)
        if parallel(thin[int(i)])
    ]
    if not under:
        return []
    shelf = union_all(under)
    slanted = [g for g in thin if not parallel(g)]
    if not slanted:
        return []
    return _leaders(shelf, _SHELF_GAP * height, 0.5 * height, slanted, STRtree(slanted))
