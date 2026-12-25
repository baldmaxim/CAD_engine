"""Плита по образцу «контур перекрытия» из условных обозначений листа.

На части планов плита не залита: её край — толстая линия, назначение которой названо в
условных обозначениях. Перо берётся с образца, область принимается только с марками капителей
или, если марок на листе нет, с подписью толщины. Область с надписью «Конструкции … см. том»
принадлежит другому тому и плитой этого листа не становится.

Край, ушедший под стену, замыкается, только если путь закрыт средней линией. План, обрезанный
рамкой листа, замыкается по обрезу и показывается в спорных.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import hypot
from typing import Final

import numpy as np
import pymupdf
import shapely
from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from cad_monolith import label_anchors, page_cache
from cad_monolith.axes import Window
from cad_monolith.geom import parts_of, polygons_of
from cad_monolith.geometry_source import Paint, probe
from cad_monolith.legend_fill import _frame, _rows

type Stroke = tuple[LineString, float]
_CONTOUR: Final = re.compile(r"^[-–—]\s*контур\s+(?:плиты\s+)?(?:перекрыти|покрыти)\w+$")
_FOREIGN: Final = re.compile(
    r"^конструкции\s+(?:пристро|паркинг|стилобат|корпус|к\d)\w*(?:\s+\d+)?$"
)
_SURFACE: Final = re.compile(r"^[-–—]\s*поверхность\s+фундамент\w+(?:\s+\w+)?$")
_CAPITAL: Final = re.compile(r"^Кп\d+")
_THICKNESS: Final = re.compile(r"^t\s*=\s*\d{3,4}$")
# Перо образца бывает тоньше пера плана: легенду чертят в своём масштабе.
_PEN: Final = (0.95, 1.3)
# Среднее перо — грани стен и проёмов; тоньше — размеры, выноски и оси.
_MEDIUM: Final = 0.45
_MAX_CLOSE_MM: Final = 3200.0
# Штрих пунктира свободен с обоих концов и короток.
_DASH_PT: Final = 15.0
_DASH_GAP_PT: Final = 10.0
_MIN_CUT_PT: Final = 200.0
_SAME: Final = 0.005
_MIN_PLATE_MM2: Final = 2e7
# Без образца край плиты ищется самым толстым чёрным пером не тоньше этого, pt.
_BOLD_PT: Final = 1.0
_BOLD_PENS: Final = 4
_MIN_TITLED_MM2: Final = 5e6
# Граница с соседним томом проведена средним пером: длинное замыкание — только в спорные.
_FAR_CLOSE_MM: Final = 90000.0
# Тон плана и тон образца легенды расходятся на несколько единиц из 255.
_TONE_SHIFT: Final = 4
_NOTE_PT: Final = 60.0
_MAX_TRACE_MM2: Final = 1.5e6
_STEPS: Final = (0.25, 0.1, 0.4, 0.5)


@dataclass
class ContourPlates:
    slabs: list[Polygon] = field(default_factory=list)
    # Полосы вдоль края областей, которые не доказаны: в объём не идут.
    unsure: list[Polygon] = field(default_factory=list)
    # Участки, где край проведён по обрезу плана, а не по линии чертежа.
    cuts: list[Polygon] = field(default_factory=list)


def stroke_lines(page: pymupdf.Page) -> list[tuple[LineString, float, tuple[float, ...]]]:
    found = []
    for path in page_cache.drawings(page):
        width, color = path.get("width"), path.get("color")
        if not width or color is None or path["type"] not in ("s", "fs"):
            continue
        for item in path["items"]:
            pairs: list[tuple[pymupdf.Point, pymupdf.Point]] = []
            if item[0] == "l":
                pairs = [(item[1], item[2])]
            elif item[0] == "re":
                r = pymupdf.Rect(item[1])
                ring = (r.tl, r.tr, r.br, r.bl, r.tl)
                pairs = list(pairwise(ring))
            found += [
                (LineString([tuple(a), tuple(b)]), float(width), tuple(color))
                for a, b in pairs
                if tuple(a) != tuple(b)
            ]
    return found


def _sample(
    page: pymupdf.Page, strokes: Sequence[tuple[LineString, float, tuple[float, ...]]]
) -> tuple[float, tuple[float, ...]] | None:
    """Перо и цвет единственного образца слева от подписи «контур перекрытия»."""
    pens = set()
    for text, direction, bounds in _rows(page):
        if not _CONTOUR.match(text):
            continue
        start, _, low, high = _frame(bounds, direction)
        h = high - low
        for line, width, color in strokes:
            a, b, c, d = line.bounds
            p0, p1, q0, q1 = _frame((a, b, c, d), direction)
            if p1 < start and start - p0 < 5 * h and low - 0.5 * h <= q0 and q1 <= high + 0.5 * h:
                pens.add((round(width, 2), tuple(round(v, 2) for v in color)))
    return next(iter(pens)) if len(pens) == 1 else None


def _texts(page: pymupdf.Page) -> list[tuple[str, Point]]:
    found = []
    legend = label_anchors.samples(page)
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            point = box(*line["bbox"]).centroid
            if point not in legend:
                found.append((text, point))
    return found


def _split(lines: Sequence[LineString], step: float) -> list[LineString]:
    return [g for g in parts_of(union_all(list(lines), grid_size=step)) if g.length > 0]


def _free(lines: Sequence[LineString]) -> list[tuple[int, Point, Point]]:
    """Свободные концы: номер отрезка, конец и точка, откуда отрезок к нему приходит."""
    tree = STRtree(list(lines))
    ends = []
    for i, line in enumerate(lines):
        first, last = Point(line.coords[0]), Point(line.coords[-1])
        for end, back in ((first, Point(line.coords[1])), (last, Point(line.coords[-2]))):
            if len(tree.query(end.buffer(0.1), predicate="intersects")) == 1:
                ends.append((i, end, back))
    return ends


def _cuts(
    lines: Sequence[LineString], medium: Sequence[LineString], tree: STRtree
) -> list[LineString]:
    """Обрез плана: два встречных края кончаются на одной прямой, и за ней плана нет."""
    found = []
    ends = _free(lines)
    for i, (_, p, p0) in enumerate(ends):
        for _, q, q0 in ends[i + 1 :]:
            dx, dy = abs(p.x - q.x), abs(p.y - q.y)
            if min(dx, dy) > 5 or max(dx, dy) < _MIN_CUT_PT:
                continue
            across = (lambda z: z.y) if dx > dy else (lambda z: z.x)
            along = (lambda z: z.x) if dx > dy else (lambda z: z.y)
            if any(
                abs(along(b) - along(a)) > 0.35 * hypot(b.x - a.x, b.y - a.y)
                for a, b in ((p, p0), (q, q0))
            ):
                continue
            side = across(p0) > across(p)
            if side != (across(q0) > across(q)):
                continue
            sign = 1 if side else -1
            level = (across(p) + across(q)) / 2
            chord = LineString([p, q])
            inner = LineString([chord.interpolate(6), chord.interpolate(chord.length - 6)])

            depths = [
                [(across(Point(c)) - level) * sign for c in medium[int(j)].coords]
                for j in tree.query(inner.buffer(3), predicate="intersects")
            ]
            if any(min(d) < -3 and max(d) > 3 for d in depths):
                continue
            lo, hi = sorted((along(p), along(q)))
            near, far = sorted((level - sign * 4, level - sign * 60))
            beyond = box(lo, near, hi, far) if dx > dy else box(near, lo, far, hi)
            if not any(g.intersects(beyond) for g in lines):
                found.append(chord)
    return found


def _covered(link: LineString, bands: np.ndarray) -> float:
    """Длина прямого пути внутри выпуклых полос; каждая даёт на нём один отрезок."""
    start = Point(link.coords[0])
    spans = []
    for piece in shapely.intersection(link, bands):
        if piece.length > 0:
            ends = [start.distance(Point(c)) for c in piece.coords]
            spans.append((min(ends), max(ends)))
    total = tip = 0.0
    for low, high in sorted(spans):
        total += max(0.0, high - max(low, tip))
        tip = max(tip, high)
    return total


def _links(
    lines: Sequence[LineString], medium: Sequence[LineString], tree: STRtree, reach: float
) -> list[LineString]:
    """Край ушёл под стену: конец соединяется с ближней линией вдоль начерченной грани."""
    own = STRtree(list(lines))
    bands = shapely.buffer(np.array(list(medium), dtype=object), 3)
    links = []
    for i, end, _ in _free(lines):
        options = []
        for raw in own.query(end.buffer(reach), predicate="intersects"):
            line = lines[int(raw)]
            if int(raw) == i:
                continue
            link = LineString([end, line.interpolate(line.project(end))])
            if link.length > 0.1:
                options.append(link)
        for link in sorted(options, key=lambda g: g.length):
            if _covered(link, bands[tree.query(link.buffer(3))]) > 0.95 * link.length:
                links.append(link)
                break
    return links


def _hidden(
    lines: Sequence[LineString], ends: Sequence[Point], medium: Sequence[LineString], tree: STRtree
) -> list[LineString]:
    """Край под вышележащей конструкцией показан пунктиром: ровная цепочка штрихов до края.

    Цепочка начинается у свободного конца, идёт по одной прямой с зазором не больше
    `_DASH_GAP_PT` и кончается у другой линии контура.
    """
    own = union_all(list(lines))
    links = []
    for end in ends:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tip = 0.0
            ray = LineString([end, (end.x + dx * 2000, end.y + dy * 2000)])
            hits = ray.intersection(own).difference(end.buffer(5))
            if hits.is_empty:
                continue
            reach = end.distance(hits)
            dashes = sorted(
                sorted((x - end.x) * dx + (y - end.y) * dy for x, y in medium[int(j)].coords)
                for j in tree.query(ray, predicate="dwithin", distance=0.3)
                if all(
                    abs((x - end.x) * dy - (y - end.y) * dx) < 0.5 for x, y in medium[int(j)].coords
                )
            )
            count = 0
            for low, high in dashes:
                if high <= tip:
                    continue
                if low - tip > _DASH_GAP_PT:
                    break
                tip, count = max(tip, high), count + 1
            if count >= 5 and tip >= reach - 1:
                links.append(LineString([end, (end.x + dx * reach, end.y + dy * reach)]))
    return links


def _areas(net: Sequence[LineString]) -> list[Polygon]:
    """Замкнутые области, одинаковые не меньше чем при трёх точностях узлов из четырёх."""
    runs = [list(polygonize(union_all(list(net), grid_size=step))) for step in _STEPS]
    trees = [STRtree(run) for run in runs]
    steady = []
    for face in runs[0]:
        core = face.representative_point()
        same = sum(
            any(
                face.symmetric_difference(run[int(j)]).area < _SAME * face.area
                for j in tree.query(core, predicate="within")
            )
            for run, tree in zip(runs, trees, strict=True)
        )
        if same >= 3:
            steady.append(face)
    return steady


def contour_plates(
    page: pymupdf.Page, win: Window, allowed: BaseGeometry, k: float, *, titled: bool = False
) -> ContourPlates | None:
    """None — образца контура на листе нет или по нему ничего не замкнулось.

    titled — вид с собственным заголовком плана плиты: образца нет, край ищется самым толстым
    чёрным пером, а плитой становится только область с подписью толщины.
    """
    strokes = stroke_lines(page)
    pen = _sample(page, strokes)
    texts = _texts(page)
    if pen is not None:
        return _outlined(strokes, pen, texts, win, allowed, k)
    if not titled:
        return None
    area = box(*win)
    black = {round(w, 2) for g, w, c in strokes if max(c) < 0.05 and area.contains(g)}
    total = ContourPlates()
    for width in sorted((w for w in black if w >= _BOLD_PT), reverse=True)[:_BOLD_PENS]:
        found = _outlined(strokes, (width, (0.0,)), texts, win, allowed, k, titled=True)
        if found is None:
            continue
        # Плиты одного вида бывают разных перьев; повтор той же области не добавляется.
        fresh = [
            g
            for g in found.slabs
            if all(g.intersection(h).area < _SAME * g.area for h in total.slabs)
        ]
        total.slabs += fresh
        total.cuts += [c for c in found.cuts if any(c.distance(g) < 1 for g in fresh)]
        total.unsure += found.unsure
    known = union_all(total.slabs)
    total.unsure = [
        g for g in total.unsure if Polygon(g.exterior).intersection(known).area < 0.1 * g.area
    ]
    return total if total.slabs or total.unsure else None


def _outlined(
    strokes: Sequence[tuple[LineString, float, tuple[float, ...]]],
    pen: tuple[float, tuple[float, ...]],
    texts: Sequence[tuple[str, Point]],
    win: Window,
    allowed: BaseGeometry,
    k: float,
    *,
    titled: bool = False,
) -> ContourPlates | None:
    width, color = pen
    area = box(*win)
    own = [
        (g, w)
        for g, w, c in strokes
        if (
            max(c) < 0.05
            if titled
            else len(c) == len(color)
            and max(abs(a - b) for a, b in zip(c, color, strict=True)) < 0.05
        )
        and area.contains(g)
    ]
    thick = [g for g, w in own if _PEN[0] * width <= w <= _PEN[1] * width]
    low = _MEDIUM * width * (0.9 if titled else 1)
    medium = [g for g, w in own if low <= w <= _PEN[1] * width]
    if not thick:
        return None
    lines = _split(thick, _STEPS[0])
    loose = [i for i, _, _ in _free(lines)]
    lines = [g for i, g in enumerate(lines) if not (g.length < _DASH_PT and loose.count(i) == 2)]
    if not lines:
        return None
    tree = STRtree(medium)
    cuts = _cuts(lines, medium, tree)
    base = _split([*lines, *cuts], _STEPS[0])
    thickness = [p for t, p in texts if _THICKNESS.match(t)]
    capitals = [p for t, p in texts if _CAPITAL.match(t)]
    marks = thickness if titled else capitals or thickness
    foreign = [p for t, p in texts if _FOREIGN.match(t.lower())]
    least = _MIN_TITLED_MM2 if titled else _MIN_PLATE_MM2

    def faces(reach: float) -> list[Polygon]:
        links = _links(base, medium, tree, reach / k)
        ends = [end for _, end, _ in _free(base) if all(g.distance(end) > 0.1 for g in links)]
        net = [*base, *links]
        net += _hidden(net, ends, medium, tree)
        return [
            face
            for face in _areas(net)
            if face.area * k * k >= least and face.intersection(allowed).area >= 0.8 * face.area
        ]

    result = ContourPlates()
    for face in faces(_MAX_CLOSE_MM):
        if any(face.contains(p) for p in foreign):
            if any(face.contains(p) for p in capitals):
                result.unsure.append(face.exterior.buffer(1))
            continue
        if any(face.contains(p) for p in marks):
            edge = face.exterior.buffer(0.5)
            closed = [cut for cut in cuts if cut.within(edge)]
            if titled and closed:
                # Рядом стоит план соседнего тома: сторона без толстой линии — граница с ним,
                # а не обрез листа, и край плиты по ней не подтверждён.
                result.unsure.append(face.exterior.buffer(1))
                continue
            result.slabs.append(face)
            result.cuts += [g for cut in closed for g in polygons_of(cut.buffer(3))]
        elif any(face.contains(p) for p in thickness):
            result.unsure.append(face.exterior.buffer(1))
    if titled:
        known = union_all([*result.slabs, *(Polygon(g.exterior) for g in result.unsure)])
        result.unsure += [
            face.exterior.buffer(1)
            for face in faces(_FAR_CLOSE_MM)
            if face.intersection(known).area < 0.1 * face.area
            and any(face.contains(p) for p in thickness)
            and not any(face.contains(p) for p in foreign)
        ]
    return result if result.slabs or result.unsure else None


def _named_tone(page: pymupdf.Page, paints: Sequence[Paint]) -> int | None:
    """Тон единственного образца «поверхность фундамента …» слева от подписи."""
    tones = set()
    for text, direction, bounds in _rows(page):
        if not _SURFACE.match(text):
            continue
        start, _, low, high = _frame(bounds, direction)
        h = high - low
        for paint in paints:
            p0, p1, q0, q1 = _frame(paint.shape.bounds, direction)
            if p1 < start < p0 + 11 * h and low - 0.5 * h <= q0 and q1 <= high + 0.5 * h:
                tones.add(paint.gray)
    return next(iter(tones)) if len(tones) == 1 else None


def foundation_fill(
    page: pymupdf.Page, paints: Sequence[Paint], win: Window, allowed: BaseGeometry, k: float
) -> list[Polygon]:
    """Фундамент светлой заливкой, названной в условных обозначениях, без чужих томов.

    Каждая надпись «Конструкции …» внутри заливки обязана попасть в свою замкнутую область;
    иначе граница с соседним томом не доказана и заливка не принимается целиком.
    """
    sheet = probe(page, tuple(page.rect * page.derotation_matrix)).paints
    tone = _named_tone(page, sheet)
    if tone is None:
        return []
    shapes = [p.shape for p in paints if abs(p.gray - tone) <= _TONE_SHIFT]
    # Мелкие куски — образец легенды и подложка подписей.
    parts = [
        g
        for g in polygons_of(union_all(shapes).intersection(allowed))
        if g.area * k * k >= _MIN_PLATE_MM2
    ]
    if not parts:
        return []
    fill = union_all(parts)
    # Надпись вдали от заливки относится к другому виду листа.
    notes = [
        p for t, p in _texts(page) if _FOREIGN.match(t.lower()) and fill.distance(p) < _NOTE_PT
    ]
    if not notes and any(p.gray != tone for p in paints if abs(p.gray - tone) <= _TONE_SHIFT):
        # Другой тон без границ с соседним томом ничего не доказывает.
        return []
    others: list[Polygon] = []
    if notes:
        others = _foreign_areas(page, win, fill, notes, k)
        if not others:
            return []
    rest = polygons_of(fill.difference(union_all(others).buffer(0.6)) if others else fill)
    small = _MAX_TRACE_MM2 / k / k
    return [
        # Светлое пятно с сечением колонны — её след, а не проём в фундаменте.
        Polygon(g.exterior, [r for r in g.interiors if Polygon(r).area > small])
        for g in rest
        if g.area * k * k >= _MIN_PLATE_MM2
    ]


def _foreign_areas(
    page: pymupdf.Page, win: Window, fill: BaseGeometry, notes: Sequence[Point], k: float
) -> list[Polygon]:
    """По одной области на каждую надпись; перо границы — самое толстое, которое её замыкает."""
    area = box(*win)
    own = [(g, w) for g, w, c in stroke_lines(page) if max(c) < 0.05 and area.contains(g)]
    pens = sorted({round(w, 2) for _, w in own}, reverse=True)
    for pen in pens[:5]:
        thick = [g for g, w in own if _PEN[0] * pen <= w <= _PEN[1] * pen]
        medium = [g for g, w in own if _MEDIUM * pen <= w <= _PEN[1] * pen]
        if len(thick) < 4 * len(notes):
            continue
        lines = _split(thick, _STEPS[0])
        tree = STRtree(medium)
        faces = _areas([*lines, *_links(lines, medium, tree, _MAX_CLOSE_MM / k)])
        found = [
            face
            for face in faces
            if face.intersection(fill).area > 0.9 * face.area
            and any(face.contains(p) for p in notes)
        ]
        if all(sum(g.contains(p) for g in found) == 1 for p in notes):
            return found
    return []
