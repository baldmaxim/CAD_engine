"""Точка знака отметки (v1.35): куда указывает выноска, а не где стоит текст.

Отметка на листе — текст в рамке или над полкой; место, к которому она относится, — дальний конец
выноски. Модуль возвращает для каждого знака `levels.PlanMark` эту точку, а если выноска не найдена
однозначно — центр текста. Поддержаны виды:

1. Рамка: прямоугольник вокруг текста; от середины её стороны (прямо или через полку вдоль стороны)
   идёт выноска из одного-двух звеньев к кружку. Без кружка точка принимается, только если выноска
   начата ровно в середине стороны или продолжает сторону рамки из угла.
2. Полка без рамки: линия под текстом или сбоку от него на середине высоты; от одного её конца идёт
   звено, обычно наклонное. Кружка может не быть.
3. Знак-галочка: две короткие наклонные линии, сходящиеся в вершине у полки; точка — вершина.

Связь ищется по совпадению концов линий одного пера, порядок рисования не используется. Линия
чертежа, проходящая сквозь рамку, конца на рамке не имеет и выноской не считается; развилка — отказ.
Рамки стопкой: выноску на общей стороне получает та рамка, у которой нет другой; единственная
выноска стопки относится ко всем её отметкам.

Расчёт — в осях текста (u — вдоль строки, v — вниз) и в долях кегля, поэтому поворот страницы и
масштаб листа на него не влияют.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Literal, Protocol, TypedDict, cast

import numpy as np
import pymupdf
import shapely
from shapely import STRtree

from cad_walls.levels import PlanMark, _display, _in_zone, parse_mark
from cad_walls.params import Params

Pt = tuple[float, float]
Bounds = tuple[float, float, float, float]
# Перо линии: толщина и цвет. Рамка, полка и выноска одного знака нарисованы одним пером.
Pen = tuple[float, ...]

# --- Допуски, доли кегля (кегль 2,5-3,5 мм листа) ---
# Совпадение концов линий: погрешность записи координат, 0,1-0,2 пт.
JOIN = 0.02
# Начало выноски в середине стороны рамки, совпадение сторон соседних рамок.
ALIGN = 0.05
# Линия короче — хвостик полки, звеном не считается.
MIN_LINK = 0.05
# Звено выноски длиннее — уже линия чертежа (около 100 мм листа).
MAX_LINK = 30.0
# Знак текста и сторона рамки: расстояние от центра строки по высоте (строка плюс поля).
BOX_HALF_MIN, BOX_HALF_MAX = 0.4, 2.2
# Рамка шире текста не больше чем на это поле с каждой стороны; уже — не меньше доли текста
# (цифры могут выходить за рамку).
BOX_PAD = 2.0
BOX_MIN_SHARE = 0.6
# Полка под текстом: расстояние от центра строки и доля ширины текста, которую она подчёркивает.
SHELF_MIN, SHELF_MAX = 0.4, 1.2
SHELF_SHARE = 0.6
SHELF_PAD = 2.0
# Полка сбоку: отклонение от середины строки, зазор до текста, наименьшая длина.
SIDE_V, SIDE_GAP, SIDE_LENGTH = 0.3, 1.2, 0.3
# Кружок на конце выноски: радиус от и до (0,1-1,4 мм листа).
DOT_MIN, DOT_MAX = 0.04, 0.4
# Знак-галочка: длина наклонной стороны.
LEG_MIN, LEG_MAX = 0.25, 1.6

# Высота рамки фрагмента PyMuPDF: верхний и нижний выносы букв вместе.
SPAN_HEIGHT = 1.4

# --- Прочее ---
# Направления в пределах этого угла — одно, градусы.
PARALLEL = 2.0
# Наклон сторон знака-галочки к полке, градусы (обычно 45 или 60).
LEG_ANGLE_MIN, LEG_ANGLE_MAX = 30.0, 75.0
# Кружок: вершин не меньше, разброс радиуса и смещение центра не больше доли радиуса.
DOT_POINTS = 6
DOT_SPREAD = 0.12
# Отрезков в выноске, считая полку и её продолжение по той же прямой.
MAX_LINKS = 4
# Путь длиннее — контур чертежа: в нём нет ни рамки, ни выноски.
MAX_ITEMS = 40
# Сторон у залитого треугольника знака-галочки.
TRIANGLE_ITEMS = 3


class _Span(TypedDict):
    text: str
    size: float
    bbox: Bounds


class _Line(TypedDict):
    dir: Pt
    spans: list[_Span]


class _Block(TypedDict, total=False):
    lines: list[_Line]


class _Content(TypedDict):
    blocks: list[_Block]


class _Reader(Protocol):
    """Чтение страницы: у этих методов PyMuPDF нет аннотаций."""

    def get_cdrawings(self) -> list[Mapping[str, object]]: ...

    def get_text(self, option: Literal["dict"], *, flags: int) -> _Content: ...


@dataclass(frozen=True)
class MarkTip:
    """Точка отметки в пт отображаемой страницы: конец выноски или центр текста."""

    value_mm: int
    x_pt: float
    y_pt: float
    source: Literal["leader", "text"]


@dataclass(frozen=True)
class _Seg:
    a: Pt
    b: Pt
    pen: Pen

    def flip(self) -> _Seg:
        return _Seg(self.b, self.a, self.pen)

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def angle(self) -> float:
        """Наклон к строке, 0-90 градусов."""
        return math.degrees(
            math.atan2(abs(self.b[1] - self.a[1]), abs(self.b[0] - self.a[0])),
        )

    @property
    def flat(self) -> bool:
        return self.angle < PARALLEL


@dataclass(frozen=True)
class _Tip:
    """Конец выноски в осях текста."""

    at: Pt
    dot: bool


@dataclass(frozen=True)
class _Text:
    """Строка отметки: центр, кегль и направление на отображаемой странице."""

    x: float
    y: float
    em: float
    ux: float
    uy: float
    half: float  # половина ширины, доли кегля

    def local(self, p: Pt) -> Pt:
        dx, dy = (p[0] - self.x) / self.em, (p[1] - self.y) / self.em
        return dx * self.ux + dy * self.uy, dy * self.ux - dx * self.uy

    def page(self, p: Pt) -> Pt:
        u, v = p[0] * self.em, p[1] * self.em
        return self.x + u * self.ux - v * self.uy, self.y + u * self.uy + v * self.ux


@dataclass(frozen=True)
class _Box:
    """Рамка в осях текста."""

    u0: float
    v0: float
    u1: float
    v1: float
    pen: Pen

    def outside(self, p: Pt, by: float) -> bool:
        return not (self.u0 - by <= p[0] <= self.u1 + by and self.v0 - by <= p[1] <= self.v1 + by)

    def on_edge(self, p: Pt) -> bool:
        if self.outside(p, JOIN):
            return False
        sides = (p[0] - self.u0, self.u1 - p[0], p[1] - self.v0, self.v1 - p[1])
        return min(abs(s) for s in sides) <= JOIN

    def has_side(self, seg: _Seg) -> bool:
        """Отрезок целиком лежит на контуре рамки."""
        return self.on_edge(seg.a) and self.on_edge(seg.b)

    @property
    def middles(self) -> tuple[Pt, ...]:
        u, v = (self.u0 + self.u1) / 2, (self.v0 + self.v1) / 2
        return (u, self.v0), (u, self.v1), (self.u0, v), (self.u1, v)

    @property
    def corners(self) -> tuple[Pt, ...]:
        return tuple((u, v) for u in (self.u0, self.u1) for v in (self.v0, self.v1))


def _close(a: Pt, b: Pt, by: float = JOIN) -> bool:
    return math.dist(a, b) <= by


def _matrix(m: pymupdf.Matrix) -> Sequence[float]:
    return float(m.a), float(m.b), float(m.c), float(m.d), float(m.e), float(m.f)


def _moved(p: Pt, matrix: Sequence[float] | None) -> Pt:
    """Точка после поворота страницы; без поворота — та же."""
    if matrix is None:
        return p
    a, b, c, d, e, f = matrix
    return p[0] * a + p[1] * c + e, p[0] * b + p[1] * d + f


def _ring_points(items: Sequence[tuple[object, ...]]) -> list[Pt]:
    """Вершины пути; кривая даёт концы и среднюю точку."""
    out: list[Pt] = []
    for item in items:
        if item[0] == "l":
            out += cast(tuple[Pt, Pt], item[1:3])
        elif item[0] == "c":
            a, b, c, d = cast(tuple[Pt, Pt, Pt, Pt], item[1:5])
            middle = tuple((a[i] + 3 * b[i] + 3 * c[i] + d[i]) / 8 for i in (0, 1))
            out += [a, cast(Pt, middle), d]
        else:
            return []
    return out


def _sides(item: tuple[object, ...]) -> list[tuple[Pt, Pt]]:
    """Прямые стороны элемента пути в координатах неповёрнутой страницы."""
    if item[0] == "l":
        return [cast(tuple[Pt, Pt], item[1:3])]
    if item[0] == "re":
        x0, y0, x1, y1 = cast(Bounds, item[1])
        ring: list[Pt] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    elif item[0] == "qu":
        ul, ur, ll, lr = cast(tuple[Pt, Pt, Pt, Pt], item[1])
        ring = [ul, ur, lr, ll]
    else:
        return []
    return [(ring[i - 1], ring[i]) for i in range(4)]


class _Paths:
    """Пути страницы с поиском по месту; элементы пути разбираются только при попадании."""

    def __init__(self, page: pymupdf.Page) -> None:
        # Кортежи вместо объектов PyMuPDF: чтение тяжёлой страницы в 2-3 раза быстрее.
        self._raw = cast(_Reader, page).get_cdrawings()
        rects = np.fromiter(
            chain.from_iterable(cast(Bounds, d["rect"]) for d in self._raw), dtype=np.float64
        ).reshape(-1, 4)
        self._tree = STRtree(shapely.box(*rects.T))
        self._segs: dict[int, list[tuple[Pt, Pt, Pen]]] = {}
        # Поиск — в координатах путей, ответы — в отображаемых. `levels._display` на каждой точке
        # заново читает поворот страницы из PDF: на сотнях тысяч точек это секунды.
        turned = bool(page.rotation)
        self._turn = _matrix(page.rotation_matrix) if turned else None
        self._back = _matrix(page.derotation_matrix) if turned else None

    def _hits(self, x: float, y: float, rx: float, ry: float) -> list[int]:
        ax, ay = _moved((x - rx, y - ry), self._back)
        bx, by = _moved((x + rx, y + ry), self._back)
        area = shapely.box(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        return sorted(int(i) for i in self._tree.query(area))

    def _strokes(self, index: int) -> list[tuple[Pt, Pt, Pen]]:
        known = self._segs.get(index)
        if known is not None:
            return known
        path = self._raw[index]
        items = cast(Sequence[tuple[object, ...]], path["items"])
        out: list[tuple[Pt, Pt, Pen]] = []
        dashes = str(path.get("dashes") or "[]").replace(" ", "")
        stroked = "s" in str(path["type"]) and dashes.startswith("[]")
        # Залитый треугольник знака может не иметь обводки.
        if (stroked and len(items) <= MAX_ITEMS) or len(items) <= TRIANGLE_ITEMS:
            if stroked:
                color = cast(Sequence[float], path.get("color") or ())
                pen = (round(float(cast(float, path.get("width") or 0.0)), 2), *_rounded(color))
            else:
                pen = (-1.0, *_rounded(cast(Sequence[float], path.get("fill") or ())))
            for item in items:
                for a, b in _sides(item):
                    out.append((_moved(a, self._turn), _moved(b, self._turn), pen))
        self._segs[index] = out
        return out

    def near(self, text: _Text, at: Pt, ru: float, rv: float) -> list[_Seg]:
        """Отрезки, рамка которых задевает окно вокруг точки, в осях текста и без дублей."""
        x, y = text.page(at)
        cu, cv = abs(text.ux) * text.em, abs(text.uy) * text.em
        found: dict[tuple[Pt, Pt, Pen], _Seg] = {}
        for i in self._hits(x, y, ru * cu + rv * cv, ru * cv + rv * cu):
            for a, b, pen in self._strokes(i):
                seg = _Seg(text.local(a), text.local(b), pen)
                # Линии бывают записаны дважды, в обе стороны: иначе дубль выглядит развилкой.
                ends = sorted((round(p[0] / JOIN), round(p[1] / JOIN)) for p in (seg.a, seg.b))
                found.setdefault((ends[0], ends[1], pen), seg)
        return [s for s in found.values() if s.length > JOIN]

    def dot(self, text: _Text, at: Pt) -> bool:
        """Есть ли маленький кружок с центром в точке."""
        x, y = text.page(at)
        for i in self._hits(x, y, 0.0, 0.0):
            x0, y0, x1, y1 = cast(Bounds, self._raw[i]["rect"])
            r = max(x1 - x0, y1 - y0) / 2
            if not DOT_MIN * text.em <= r <= DOT_MAX * text.em:
                continue
            cx, cy = _moved(((x0 + x1) / 2, (y0 + y1) / 2), self._turn)
            if math.hypot(cx - x, cy - y) > max(DOT_SPREAD * r, JOIN * text.em):
                continue
            items = cast(Sequence[tuple[object, ...]], self._raw[i]["items"])
            points = _ring_points(items)
            if len({(round(px, 2), round(py, 2)) for px, py in points}) < DOT_POINTS:
                continue
            away = [math.hypot(px - (x0 + x1) / 2, py - (y0 + y1) / 2) for px, py in points]
            if max(away) - min(away) <= DOT_SPREAD * r:
                return True
        return False


def _rounded(color: Iterable[float]) -> tuple[float, ...]:
    return tuple(round(float(c), 2) for c in color)


def _read_texts(page: pymupdf.Page, marks: Sequence[PlanMark], p: Params) -> list[_Text | None]:
    """Строки отметок: у `PlanMark` есть только центр, кегль и направление — у фрагмента."""
    spans: list[_Text] = []
    flags = int(pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    for block in cast(_Reader, page).get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                em = span["size"]
                if em <= 0 or parse_mark(span["text"], None, p) is None:
                    continue
                x0, y0, x1, y1 = span["bbox"]
                cx, cy = _display(page, (x0 + x1) / 2, (y0 + y1) / 2)
                dx, dy = line["dir"]
                # Ширина наклонной строки — по описанному прямоугольнику.
                w, h = x1 - x0, y1 - y0
                if abs(dy) < 1e-3 or abs(dx) < 1e-3:
                    width = w if abs(dx) > abs(dy) else h
                elif abs(dx) >= abs(dy):
                    width = (w - SPAN_HEIGHT * em * abs(dy)) / abs(dx)
                else:
                    width = (h - SPAN_HEIGHT * em * abs(dx)) / abs(dy)
                ox, oy = _display(page, 0.0, 0.0)
                ex, ey = _display(page, dx, dy)
                norm = math.hypot(ex - ox, ey - oy) or 1.0
                ux, uy = (ex - ox) / norm, (ey - oy) / norm
                spans.append(_Text(cx, cy, em, ux, uy, max(width, em) / em / 2))
    out: list[_Text | None] = []
    for m in marks:
        near = min(spans, key=lambda s: math.hypot(s.x - m.x_pt, s.y - m.y_pt), default=None)
        fits = near is not None and math.hypot(near.x - m.x_pt, near.y - m.y_pt) <= JOIN * near.em
        out.append(near if fits else None)
    return out


def _find_box(segs: Sequence[_Seg], half: float) -> _Box | None:
    """Наименьшая рамка вокруг текста из четырёх линий одного пера."""
    far = half + BOX_PAD
    posts: list[tuple[float, float, float, Pen]] = []
    beams: list[tuple[float, float, float, Pen]] = []
    for s in segs:
        (u0, u1), (v0, v1) = sorted((s.a[0], s.b[0])), sorted((s.a[1], s.b[1]))
        if s.flat:
            beams.append((u0, u1, (v0 + v1) / 2, s.pen))
        elif (
            s.angle > 90 - PARALLEL
            and BOX_HALF_MIN <= -v0 <= BOX_HALF_MAX
            and BOX_HALF_MIN <= v1 <= BOX_HALF_MAX
            and half * BOX_MIN_SHARE <= abs(u0 + u1) / 2 <= far
        ):
            posts.append(((u0 + u1) / 2, v0, v1, s.pen))
    found: list[_Box] = []
    for left in posts:
        for right in posts:
            if left[0] >= 0 or right[0] <= 0 or left[3] != right[3]:
                continue
            if abs(left[1] - right[1]) > ALIGN or abs(left[2] - right[2]) > ALIGN:
                continue
            closed = all(
                any(
                    b[3] == left[3]
                    and abs(b[0] - left[0]) <= ALIGN
                    and abs(b[1] - right[0]) <= ALIGN
                    and abs(b[2] - v) <= ALIGN
                    for b in beams
                )
                for v in (left[1], left[2])
            )
            if closed:
                found.append(_Box(left[0], left[1], right[0], left[2], left[3]))
    return min(found, key=lambda b: (b.u1 - b.u0) * (b.v1 - b.v0), default=None)


def _next_links(paths: _Paths, text: _Text, last: _Seg, box: _Box | None) -> list[_Seg]:
    """Линии того же пера, начатые в конце звена; само звено, рамка и возврат по нему — нет."""
    out: list[_Seg] = []
    for s in paths.near(text, last.b, JOIN, JOIN):
        if s.pen != last.pen or (box is not None and box.has_side(s)):
            continue
        for seg in (s, s.flip()):
            if _close(seg.a, last.b) and not _close(seg.b, last.a):
                out.append(seg)
    return out


def _walk(paths: _Paths, text: _Text, root: _Seg, box: _Box | None) -> _Tip | None:
    """Конец выноски от первого звена: до кружка, иначе до конца первого звена после полки.

    Звено после полки обычно наклонное; лежащее с ней на одной прямой — тоже выноска.
    """
    seg = root
    bare: _Tip | None = None
    slanted = False
    for step in range(MAX_LINKS):
        if seg.length > MAX_LINK:
            break
        if paths.dot(text, seg.b):
            return _Tip(seg.b, dot=True)
        if not slanted and (step or not seg.flat):
            bare, slanted = _Tip(seg.b, dot=False), not seg.flat
        links = _next_links(paths, text, seg, box)
        if not links:
            return bare or _Tip(seg.b, dot=False)
        if len(links) > 1:
            break  # развилка: конец звена без кружка лежит на линиях чертежа
        seg = links[0]
    return bare


def _distinct(tips: Iterable[_Tip]) -> list[_Tip]:
    out: list[_Tip] = []
    for t in tips:
        if not any(_close(t.at, o.at, ALIGN) for o in out):
            out.append(t)
    return out


def _side_goes_on(paths: _Paths, text: _Text, seg: _Seg, box: _Box) -> bool:
    """Звено продолжает сторону рамки из угла и свободно на конце.

    Продолжение на конце означает соседнюю рамку или ячейку таблицы, а не выноску.
    """
    corner = any(_close(seg.a, c) for c in box.corners)
    straight = seg.flat or seg.angle > 90 - PARALLEL
    return corner and straight and not _next_links(paths, text, seg, box)


def _box_tips(paths: _Paths, text: _Text, box: _Box, frames: Sequence[_Box]) -> list[_Tip]:
    """Концы выносок, начатых на контуре рамки; с кружком — предпочтительнее."""
    middle = ((box.u0 + box.u1) / 2, (box.v0 + box.v1) / 2)
    ru, rv = (box.u1 - box.u0) / 2 + JOIN, (box.v1 - box.v0) / 2 + JOIN
    segs = [s for s in paths.near(text, middle, ru, rv) if not any(f.has_side(s) for f in frames)]
    # Концы полок, лежащих на стороне рамки и начатых в её середине: выноска идёт от них.
    starts = list(box.middles)
    for s in segs:
        if s.pen == box.pen and box.has_side(s):
            for seg in (s, s.flip()):
                if any(_close(seg.a, m, ALIGN) for m in box.middles):
                    starts.append(seg.b)
    dotted: list[_Tip] = []
    bare: list[_Tip] = []
    for s in segs:
        for seg in (s, s.flip()):
            if not box.on_edge(seg.a) or not box.outside(seg.b, ALIGN) or seg.length < MIN_LINK:
                continue
            tip = _walk(paths, text, seg, box)
            if tip is None:
                continue
            anchored = any(_close(seg.a, m, ALIGN) for m in starts)
            if tip.dot and (anchored or seg.pen == box.pen):
                dotted.append(tip)
            elif seg.pen == box.pen and (anchored or _side_goes_on(paths, text, seg, box)):
                bare.append(tip)
    return _distinct(dotted or bare)


def _shelf_tips(paths: _Paths, text: _Text, segs: Sequence[_Seg]) -> list[_Tip]:
    """Концы выносок от полки под текстом или сбоку от него."""
    half = text.half
    tips: list[_Tip] = []
    straight: list[_Tip] = []
    for s in segs:
        if not s.flat:
            continue
        left, right = (s, s.flip()) if s.a[0] < s.b[0] else (s.flip(), s)
        v = (s.a[1] + s.b[1]) / 2
        u0, u1 = left.a[0], left.b[0]
        ways: list[_Seg] = []
        if SHELF_MIN <= v <= SHELF_MAX and u1 - u0 <= 2 * half + SHELF_PAD:
            if min(u1, half) - max(u0, -half) >= SHELF_SHARE * 2 * half:
                ways = [left, right]
        elif abs(v) <= SIDE_V and s.length >= SIDE_LENGTH:
            if -ALIGN <= u0 - half <= SIDE_GAP:
                ways = [left]
            elif -ALIGN <= -half - u1 <= SIDE_GAP:
                ways = [right]
        for way in ways:
            tip = _walk(paths, text, way, None)
            if tip is None:
                continue
            slope = math.degrees(math.atan2(abs(tip.at[1] - way.b[1]), abs(tip.at[0] - way.b[0])))
            # Без кружка прямой угол не принимается: его даёт таблица или стена.
            if tip.dot or PARALLEL < slope < 90 - PARALLEL:
                tips.append(tip)
            elif (
                # Звено на одной прямой с полкой: другой конец полки — под текстом и свободен,
                # иначе это линия чертежа или штриховка покрытия.
                slope <= PARALLEL
                and not _close(tip.at, way.b)
                and abs(way.a[0]) <= half
                and not _next_links(paths, text, way.flip(), None)
            ):
                straight.append(tip)
    return _distinct(tips or straight)


def _sign_tips(segs: Sequence[_Seg]) -> list[_Tip]:
    """Вершины знаков-галочек: две короткие наклонные линии от полки сходятся в точке."""
    shelves = [s for s in segs if s.flat and s.length >= LEG_MIN and abs(s.a[1]) <= BOX_HALF_MAX]
    legs = [
        leg
        for s in segs
        if LEG_MIN <= s.length <= LEG_MAX and LEG_ANGLE_MIN <= s.angle <= LEG_ANGLE_MAX
        for leg in (s, s.flip())
    ]
    tips: list[_Tip] = []
    for one in legs:
        for two in legs:
            left, right = one.b[0] - one.a[0], two.b[0] - two.a[0]
            rise, other = one.b[1] - one.a[1], two.b[1] - two.a[1]
            if not (left < 0 < right and rise * other > 0 and one.pen == two.pen):
                continue
            if not _close(one.a, two.a) or abs(one.angle - two.angle) > 2 * PARALLEL:
                continue
            for shelf in shelves:
                lo, hi = sorted((shelf.a[0], shelf.b[0]))
                if any(
                    lo - JOIN <= leg.b[0] <= hi + JOIN and abs(leg.b[1] - shelf.a[1]) <= JOIN
                    for leg in (one, two)
                ):
                    tips.append(_Tip(one.a, dot=False))
                    break
    return _distinct(tips)


def _stacked(a: Bounds, b: Bounds) -> bool:
    """Рамки одна над другой с общей стороной (пт, оси страницы)."""
    height = min(a[3] - a[1], b[3] - b[1], a[2] - a[0], b[2] - b[0])
    by = 2 * ALIGN * height
    for i, j in ((0, 1), (1, 0)):
        same = abs(a[i] - b[i]) <= by and abs(a[i + 2] - b[i + 2]) <= by
        if same and min(abs(a[j] - b[j + 2]), abs(b[j] - a[j + 2])) <= by:
            return True
    return False


def _settle(tips: list[list[Pt]], boxes: Sequence[Bounds | None], ems: Sequence[float]) -> None:
    """Разбор общих выносок: занятая чужая снимается, единственная на стопку — общая."""

    def same(i: int, a: Pt, b: Pt) -> bool:
        return math.dist(a, b) <= ALIGN * ems[i]

    changed = True
    while changed:
        changed = False
        for i, own in enumerate(tips):
            if len(own) < 2:
                continue
            taken = [o[0] for j, o in enumerate(tips) if j != i and len(o) == 1]
            left = [t for t in own if not any(same(i, t, x) for x in taken)]
            if left and len(left) < len(own):
                tips[i] = left
                changed = True
    framed = [i for i, b in enumerate(boxes) if b is not None]
    seen: set[int] = set()
    for first in framed:
        if first in seen:
            continue
        group, queue = {first}, [first]
        while queue:
            here = boxes[queue.pop()]
            for j in framed:
                there = boxes[j]
                if j in group or here is None or there is None or not _stacked(here, there):
                    continue
                group.add(j)
                queue.append(j)
        seen |= group
        shared: list[Pt] = []
        for t in chain.from_iterable(tips[i] for i in sorted(group)):
            if not any(same(first, t, o) for o in shared):
                shared.append(t)
        if len(shared) == 1:
            for i in group:
                tips[i] = list(shared)


def _page_bounds(text: _Text, box: _Box) -> Bounds:
    (x0, y0), (x1, y1) = text.page((box.u0, box.v0)), text.page((box.u1, box.v1))
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _local_box(text: _Text, bounds: Bounds, pen: Pen) -> _Box:
    (u0, v0), (u1, v1) = text.local(bounds[:2]), text.local(bounds[2:])
    return _Box(min(u0, u1), min(v0, v1), max(u0, u1), max(v0, v1), pen)


def read_tips(
    page: pymupdf.Page, marks: Sequence[PlanMark], zone: Bounds | None, p: Params
) -> list[MarkTip]:
    """Точки знаков отметок в том же порядке и числе, что `marks`.

    Точка вне вида `zone` не принимается: выноска ушла на соседний вид, остаётся центр текста.
    """
    if not marks:
        return []
    texts = _read_texts(page, marks, p)
    paths = _Paths(page)
    around = [
        paths.near(t, (0.0, 0.0), t.half + BOX_PAD, BOX_HALF_MAX) if t is not None else []
        for t in texts
    ]
    found = [
        _find_box(segs, t.half) if t is not None else None
        for t, segs in zip(texts, around, strict=True)
    ]
    boxes = [
        _page_bounds(t, b) if t is not None and b is not None else None
        for t, b in zip(texts, found, strict=True)
    ]
    tips: list[list[Pt]] = []
    for text, box, bounds, segs in zip(texts, found, boxes, around, strict=True):
        if text is None:
            tips.append([])
            continue
        if box is not None and bounds is not None:
            # Соседние рамки: их стороны касаются своей и выноской не считаются.
            frames = [
                _local_box(text, b, box.pen)
                for b in boxes
                if b is not None and b != bounds and _stacked(b, bounds)
            ]
            ends = _box_tips(paths, text, box, frames)
        else:
            ends = _sign_tips(segs) or _shelf_tips(paths, text, segs)
        tips.append([text.page(t.at) for t in ends])
    _settle(tips, boxes, [t.em if t is not None else 1.0 for t in texts])
    view = page.rect
    out: list[MarkTip] = []
    for m, ends_pt in zip(marks, tips, strict=True):
        if len(ends_pt) == 1:
            x, y = ends_pt[0]
            on_page = view.x0 <= x <= view.x1 and view.y0 <= y <= view.y1
            if on_page and _in_zone(x, y, zone):
                out.append(MarkTip(m.value_mm, x, y, "leader"))
                continue
        out.append(MarkTip(m.value_mm, m.x_pt, m.y_pt, "text"))
    return out
