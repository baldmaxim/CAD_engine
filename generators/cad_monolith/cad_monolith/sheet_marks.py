"""Подписи листа и их выноски: общая опора зон толщины и балок.

Координаты — неповёрнутые PDF-пункты. Перья — в долях пера штриховки листа.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import atan2, cos, degrees, dist, inf, pi, radians, sin
from typing import Any

from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import line_edges

type PointXY = tuple[float, float]
type Record = Mapping[str, Any]
_LEVEL = re.compile(r"([+\-−–±]?)\s*(\d+)[.,](\d{3})")
# Просвет между строками одной подписи — доля высоты строки: до 0,51 в томе П.
_ROW_GAP = 0.6
# Выноска начинается у рамки подписи, на полке или через короткий поводок (3–6 pt на К2 и К6).
_FRAME_PT = 6.0
_LINK_PT = 1.2
# Стрелка хода лестницы у подписи короче 10 pt, выноски — от 24.
_MIN_LEAD_PT = 15.0
# Полка между рамкой и наклонной линией: до 13 pt на К1.
_SHELF_PT = 20.0
_ON_LINE_PT = 0.8
# Выноски и рамки чертятся пером штриховки; среднее перо — от 1,9.
THIN = 1.5


@dataclass(frozen=True)
class Seg:
    """Прямой отрезок обводки: перо в долях пера штриховки."""

    line: LineString
    pen: float
    solid: bool
    gray: float


@dataclass(frozen=True)
class Row:
    """Строка текста листа вместе с направлением письма."""

    text: str
    box: Polygon
    along: PointXY


@dataclass(frozen=True)
class ThicknessNote:
    """Подпись «отметка / t=…»: точки, к которым она относится."""

    mm: int
    top: float | None
    box: Polygon
    frame: Polygon
    at: tuple[PointXY, ...]
    by_leader: bool


def level_m(text: str) -> float | None:
    m = _LEVEL.fullmatch(text.strip())
    if not m:
        return None
    value = float(f"{m[2]}.{m[3]}")
    return -value if m[1] in ("-", "−", "–") else value


def segments(drawings: Iterable[Record], pen: float) -> list[Seg]:
    """Отрезки обводки листа; штрихи пунктира в PDF — отдельные отрезки."""
    result: list[Seg] = []
    for path in drawings:
        if path["type"] not in ("s", "fs") or not path.get("width"):
            continue
        color = min(path.get("color") or (0.0,))
        solid = path.get("dashes") in (None, "[] 0")
        for item in path["items"]:
            for a, b in line_edges(item):
                if dist(a, b) > 0.05:
                    line = LineString([(a.x, a.y), (b.x, b.y)])
                    result.append(Seg(line, path["width"] / pen, solid, color))
    return result


def rows(blocks: Iterable[Record]) -> list[Row]:
    return [
        Row(
            " ".join("".join(span["text"] for span in line["spans"]).split()),
            box(*line["bbox"]),
            (line["dir"][0], line["dir"][1]),
        )
        for block in blocks
        for line in block.get("lines", ())
    ]


class Thin:
    """Тонкие отрезки листа с поиском по месту: рамки, полки и выноски подписей."""

    def __init__(self, segs: Sequence[Seg], walls: BaseGeometry) -> None:
        # Штриховка стены лежит в стене целиком и выноской не бывает.
        solid = walls.buffer(0.5)
        self.lines = [
            s.line for s in segs if s.solid and s.pen <= THIN and not solid.covers(s.line)
        ]
        self.tree = STRtree(self.lines)

    def near(self, shape: BaseGeometry, reach: float) -> list[LineString]:
        return [self.lines[int(i)] for i in self.tree.query(shape, "dwithin", reach)]

    def frame(self, label: Polygon) -> Polygon:
        """Рамка вокруг подписи; без рамки — сама подпись."""
        x0, y0, x1, y1 = label.bounds
        wide, high = x1 - x0, y1 - y0
        # Рамка шире текста до половины его длины.
        field = box(*label.bounds).buffer(0.45 * max(wide, high), join_style="mitre")
        sides = [
            g
            for g in self.near(label, 0.45 * max(wide, high))
            if min(abs(g.coords[0][0] - g.coords[1][0]), abs(g.coords[0][1] - g.coords[1][1])) < 0.2
            and 0.8 * min(wide, high) <= g.length <= 1.8 * max(wide, high)
            and field.covers(g)
        ]
        return box(*union_all([label, *sides]).bounds)

    def _divider(self, frame: Polygon) -> LineString | None:
        """Черта между отметкой и толщиной, продолженная до краёв рамки."""
        x0, y0, x1, y1 = frame.bounds
        across = LineString([(x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)])
        return next(
            (
                across
                for g in self.near(across, _ON_LINE_PT)
                if across.buffer(_ON_LINE_PT).covers(g.intersection(frame))
                and g.intersection(frame).length >= 0.9 * across.length
            ),
            None,
        )

    def leads(self, label: Polygon) -> list[PointXY]:
        """Дальние концы выносок подписи: линия от рамки, сразу или через поводок.

        Прямая вдоль листа — выноска, только если начата у середины стороны начерченной рамки и
        кончается свободно: ось проходит под рамкой, у размера и таблицы конец на другой линии.
        """
        frame = self.frame(label)
        framed = frame.area > label.area
        outer = frame.buffer(1.5, join_style="mitre")
        starts: list[tuple[PointXY, PointXY]] = []
        whole: set[PointXY] = set()
        for g in self.near(frame, _FRAME_PT):
            # Полка бывает продолжением средней линии рамки: важна только часть снаружи.
            rest = g.difference(frame.buffer(0.3, join_style="mitre")) if g.intersects(frame) else g
            if isinstance(rest, LineString) and not rest.is_empty and not outer.covers(rest):
                own_ends = [q for q in _both(rest) if frame.distance(Point(q[0])) <= 1.5]
                starts += own_ends
                if g.intersection(frame).length <= 1.5:
                    whole.update(tip for tip, _ in own_ends)
        found: list[PointXY] = []
        middle = self._divider(frame)
        for tip, end in starts:
            straight = (
                framed
                and tip in whole
                and _from_middle(frame, tip, end)
                and len(self.near(Point(end), _LINK_PT)) == 1
            )
            ends = [(tip, end)] if straight or _slanted(tip, end) else []
            # Продолжение черты между строками подписи — выноска любой длины и наклона.
            own = middle is not None and middle.distance(Point(tip)) <= _ON_LINE_PT
            if own or dist(tip, end) <= _SHELF_PT:
                # Поводок или полка: дальше идёт сама выноска, она может быть и прямой.
                ends += [
                    (end, far)
                    for g in self.near(Point(end), _LINK_PT)
                    for near, far in _both(g)
                    if dist(near, end) <= _LINK_PT and not _straight(tip, end, far)
                ]
            if own and not ends:
                ends = [(tip, end)]
            for start, far in ends:
                if (
                    dist(far, start) >= _MIN_LEAD_PT
                    and not frame.buffer(5).covers(Point(far))
                    and all(dist(far, q) > 1 for q in found)
                ):
                    found.append(far)
        return found


def _both(line: LineString) -> tuple[tuple[PointXY, PointXY], tuple[PointXY, PointXY]]:
    a, b = line.coords[0], line.coords[-1]
    return (a, b), (b, a)


def _slanted(a: PointXY, b: PointXY) -> bool:
    return min(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1.0


def _from_middle(frame: Polygon, tip: PointXY, end: PointXY) -> bool:
    """Линия идёт наружу под прямым углом к стороне рамки из её середины."""
    x0, y0, x1, y1 = frame.bounds
    middle = ((x0 + x1) / 2, (y0 + y1) / 2)
    return any(
        abs(end[i] - tip[i]) <= 0.2
        and abs(tip[i] - middle[i]) <= _ON_LINE_PT
        and abs(end[1 - i] - middle[1 - i]) > abs(tip[1 - i] - middle[1 - i])
        for i in (0, 1)
    )


def _straight(a: PointXY, b: PointXY, c: PointXY) -> bool:
    """Продолжение той же прямой (или возврат по ней): это не излом выноски."""
    cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    return abs(cross) <= 0.05 * dist(a, b) * dist(b, c)


def thickness_notes(
    words: Sequence[tuple[Any, ...]], pattern: re.Pattern[str], thin: Thin
) -> list[ThicknessNote]:
    """Подписи толщины. С выноской подпись относится к её концу, без выноски — к своему месту."""
    levels = [(box(*w[:4]), value) for w in words if (value := level_m(str(w[4]))) is not None]
    result: list[ThicknessNote] = []
    for w in words:
        m = pattern.fullmatch(str(w[4]))
        if not m:
            continue
        own = box(*w[:4])
        near = [(own.distance(g), g, value) for g, value in levels]
        gap = _ROW_GAP * min(w[2] - w[0], w[3] - w[1])
        near = sorted((q for q in near if q[0] <= gap), key=lambda q: q[0])
        label = box(*union_all([own, *(g for _, g, _ in near[:1])]).bounds)
        tips = thin.leads(label)
        center = (label.centroid.x, label.centroid.y)
        result.append(
            ThicknessNote(
                int(m[1]),
                near[0][2] if near else None,
                label,
                thin.frame(label),
                tuple(tips) or (center,),
                bool(tips),
            )
        )
    return result


# Просвет между штрихами: 7,1 pt на К1–К8.
_DASH_GAP_PT = 9.0
_DASH_PT = 25.0
_MIDDLE = 2.9
_THICK = 6.5


def dashed(segs: Sequence[Seg]) -> list[LineString]:
    """Пунктир среднего и толстого пера: контуры конструкций под плитой и её утолщений."""
    return [*dash_runs(segs, THIN, _MIDDLE), *dash_runs(segs, _MIDDLE, _THICK)]


def dash_runs(segs: Iterable[Seg], finest: float, boldest: float) -> list[LineString]:
    """Пунктир, склеенный в сплошные линии: штрихи одной прямой с малым просветом."""
    lanes: dict[tuple[int, int], list[tuple[float, float, float, PointXY]]] = defaultdict(list)
    for s in segs:
        if not finest < s.pen <= boldest or s.line.length > _DASH_PT:
            continue
        (ax, ay), (bx, by) = s.line.coords
        angle = atan2(by - ay, bx - ax) % pi
        turn = round(degrees(angle)) % 180
        ux, uy = cos(radians(turn)), sin(radians(turn))
        offset = (ay + by) / 2 * ux - (ax + bx) / 2 * uy
        low, high = sorted((ax * ux + ay * uy, bx * ux + by * uy))
        lanes[turn, round(offset)].append((low, high, offset, (ux, uy)))
    result: list[LineString] = []
    for (turn, lane), own in lanes.items():
        # Прямая может лечь на границу полосы: соседняя полоса берётся вместе со своей.
        row = sorted([*own, *lanes.get((turn, lane + 1), [])], key=lambda q: q[0])
        first, last, offsets = row[0][0], row[0][1], [row[0][2]]
        (ux, uy), count = row[0][3], 1
        for low, high, offset, _ in [*row[1:], (inf, inf, 0.0, (0.0, 0.0))]:
            if low - last <= _DASH_GAP_PT and abs(offset - offsets[-1]) <= 0.6:
                last, count = max(last, high), count + 1
                offsets.append(offset)
                continue
            if count >= 2:
                mid = sum(offsets) / len(offsets)
                result.append(
                    LineString([(q * ux - mid * uy, q * uy + mid * ux) for q in (first, last)])
                )
            first, last, offsets, count = low, high, [offset], 1
    return result
