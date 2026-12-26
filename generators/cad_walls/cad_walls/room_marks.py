"""Марки помещений и экспликация листа (v1.38): текст PDF для блока `rooms`.

1. Слова страницы — фрагменты текста, разрезанные по пробелам, в пт отображаемой страницы. Фрагмент
   (span), а не слово PyMuPDF: две марки рядом PyMuPDF склеивает в одно слово.
2. Строка экспликации — марка, правее неё на той же строке название и площадь с двумя знаками.
   Таблица — не меньше `room_table_min_rows` таких строк одна под другой: пара «марка, число» на
   самом плане таблицей не становится.
3. Название продолжается на следующих строках, если они начинаются под ним и стоят плотнее строк
   таблицы. Строка без марки от левого края таблицы — заголовок раздела (группа помещений или номер
   квартиры); раздел действует до следующего заголовка и переходит в следующую колонку.
4. Марка плана — слово с маркой вне таблиц.

5. Подпись «кухонная зона N м²» — слова рядом или одно под другим (`ZoneNote`). Число подписи — то,
   за которым стоит единица; степень из «м²» отдельным знаком — не число.

Площадь экспликации служит только проверкой и выбором строки при повторе марки: в контур и величины
помещения она не входит.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Point

from cad_walls.levels import Frame, _display, _in_zone
from cad_walls.params import Params

# Знаков марок на странице не больше: дальше — не план, а сводная ведомость.
MAX_MARKS = 5000
# Центры слов одной строки по высоте расходятся не больше этой доли высоты слова.
ROW_TOL = 0.35
# Строка-продолжение стоит не дальше этой доли высоты слова от предыдущей; строка таблицы — дальше.
WRAP_PITCH = 1.05
# Просвет между соседними строками одной таблицы, в высотах слова.
TABLE_GAP = 3.0
# Начало заголовка раздела — не правее края марки больше чем на столько высот слова.
TITLE_INDENT = 0.3
# Подпись зоны: слова, число с единицей; промежуток между словами и шаг строк — в высотах слова.
ZONE_WORDS = ("кухонная", "зона")
ZONE_AREA = re.compile(r"^(\d{1,3}(?:[.,]\d{1,2})?)(м.*)?$")
UNIT = "м"
# Знак ниже этой доли высоты слов подписи — индекс, а не число.
INDEX_SHARE = 0.8
WORD_GAP = 1.0
LINE_STEP = 1.6
LETTER = re.compile(r"[^\W\d_]")
# Строки таблицы, которые заголовком раздела не бывают: шапка и итоги.
NOT_TITLE = re.compile(r"№|экспликац|наименование|площадь|итого|всего", re.IGNORECASE)

Zone = tuple[float, float, float, float]


@dataclass(frozen=True)
class Token:
    """Слово страницы и его рамка в пт отображаемой страницы."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class RoomRow:
    """Строка экспликации."""

    mark: str
    name: str
    section_title: str
    area_m2: float


@dataclass(frozen=True)
class RoomMark:
    """Марка помещения на плане: центр текста, пт отображаемой страницы."""

    mark: str
    x_pt: float
    y_pt: float


@dataclass(frozen=True)
class ZoneNote:
    """Подпись зоны на плане («кухонная зона 6 м²»): центр подписи, пт, и число в ней, м²."""

    x_pt: float
    y_pt: float
    area_m2: float | None
    # половина последнего знака числа: подпись округлена
    rounding_m2: float = 0.0


@dataclass(frozen=True)
class RoomText:
    """Марки плана, строки экспликации и подписи кухонных зон страницы."""

    marks: tuple[RoomMark, ...] = ()
    rows: tuple[RoomRow, ...] = ()
    zones: tuple[ZoneNote, ...] = ()


@dataclass(frozen=True)
class _Row:
    mark: Token
    name: tuple[Token, ...]
    area: Token


def read_tokens(page: Any) -> list[Token]:
    """Слова страницы сверху вниз, слева направо."""
    out: list[Token] = []
    for block in page.get_text("rawdict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                word: list[Any] = []
                for char in [*span.get("chars", []), {"c": " "}]:
                    if not str(char["c"]).isspace():
                        word.append(char)
                    elif word:
                        out.append(_token(page, word))
                        word = []
    out.sort(key=lambda t: (round(t.y0, 1), round(t.x0, 1), t.text))
    return out


def _token(page: Any, chars: Sequence[Any]) -> Token:
    corners = [
        _display(page, float(x), float(y))
        for c in chars
        for x, y in ((c["bbox"][0], c["bbox"][1]), (c["bbox"][2], c["bbox"][3]))
    ]
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return Token("".join(str(c["c"]) for c in chars), min(xs), min(ys), max(xs), max(ys))


def _lines(tokens: Sequence[Token]) -> list[list[Token]]:
    """Слова по строкам: сверху вниз, в строке слева направо."""
    lines: list[list[Token]] = []
    for t in sorted(tokens, key=lambda t: (t.yc, t.x0, t.text)):
        if lines and t.yc - lines[-1][0].yc <= ROW_TOL * min(t.height, lines[-1][0].height):
            lines[-1].append(t)
        else:
            lines.append([t])
    return [sorted(line, key=lambda t: (t.x0, t.text)) for line in lines]


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def _table_row(
    mark: Token,
    tokens: Sequence[Token],
    mark_re: re.Pattern[str],
    area_re: re.Pattern[str],
    reach: float,
) -> _Row | None:
    """Строка таблицы от марки вправо: название, затем площадь; другая марка строку обрывает."""
    name: list[Token] = []
    right = sorted(
        (
            t
            for t in tokens
            if t.x0 >= mark.x1
            and t.x0 - mark.x1 <= reach
            and abs(t.yc - mark.yc) <= ROW_TOL * mark.height
        ),
        key=lambda t: (t.x0, t.text),
    )
    for t in right:
        if mark_re.fullmatch(t.text):
            return None
        if area_re.fullmatch(t.text) and any(LETTER.search(n.text) for n in name):
            return _Row(mark, tuple(name), t)
        name.append(t)
    return None


def _columns(rows: Sequence[_Row], min_rows: int) -> list[list[_Row]]:
    """Строки одной таблицы: марки одна под другой; коротких столбцов нет."""
    columns: list[list[_Row]] = []
    for row in sorted(rows, key=lambda r: (r.mark.y0, r.mark.x0)):
        for col in columns:
            last = col[-1].mark
            overlap = min(last.x1, row.mark.x1) - max(last.x0, row.mark.x0)
            width = min(last.x1 - last.x0, row.mark.x1 - row.mark.x0)
            if overlap >= width / 2:
                col.append(row)
                break
        else:
            columns.append([row])
    kept = [col for col in columns if len(col) >= min_rows]
    return sorted(kept, key=lambda col: (min(r.mark.x0 for r in col), col[0].mark.y0))


def _text(tokens: Sequence[Token]) -> str:
    return " ".join(t.text for t in tokens)


def _read_column(
    col: Sequence[_Row], tokens: Sequence[Token], section: str
) -> tuple[list[RoomRow], str, Zone]:
    """Строки таблицы с разделами; возвращает и раздел, действующий после её конца."""
    by_mark = {id(r.mark): r for r in col}
    height = max(r.mark.height for r in col)
    left = min(r.mark.x0 for r in col) - 2 * height
    title_x = max(r.mark.x0 for r in col) + TITLE_INDENT * height
    right = max(r.area.x1 for r in col) + height
    lines = _lines([t for t in tokens if left <= t.x0 and t.x1 <= right])
    first = next(i for i, line in enumerate(lines) if any(id(t) in by_mark for t in line))
    start = first
    while start > 0 and lines[start][0].y0 - lines[start - 1][0].y0 <= TABLE_GAP * height:
        start -= 1
    out: list[RoomRow] = []
    names: list[list[Token]] = []
    title: list[Token] = []
    previous = lines[start][0].y0
    end = previous
    bottom = max(r.mark.y1 for r in col)
    for line in lines[start:]:
        top = line[0].y0
        if top > bottom and top - previous > TABLE_GAP * height:
            break
        wrapped = top - previous <= WRAP_PITCH * height
        previous, end = top, max(end, *(t.y1 for t in line))
        row = next((by_mark[id(t)] for t in line if id(t) in by_mark), None)
        if row is not None:
            out.append(RoomRow(row.mark.text, "", section, _number(row.area.text)))
            names.append(list(row.name))
            title = []
            continue
        if not any(LETTER.search(t.text) or len(t.text) > 2 for t in line):
            continue
        if line[0].x0 <= title_x:
            text = _text(line)
            if NOT_TITLE.search(text):
                title = []
                continue
            title = [*title, *line] if wrapped and title else list(line)
            section = _text(title)
        elif wrapped and names and line[0].x0 >= names[-1][0].x0 - TITLE_INDENT * height:
            names[-1] += [t for t in line if LETTER.search(t.text)]
    done = [
        RoomRow(r.mark, _text(n), r.section_title, r.area_m2)
        for r, n in zip(out, names, strict=True)
    ]
    return done, section, (left, lines[start][0].y0, right, end)


def read_rooms(page: Any, params: Params) -> RoomText:
    """Марки плана и экспликация страницы; марки таблиц в марки плана не входят."""
    tokens = read_tokens(page)
    mark_re = re.compile(params.text("room_mark_regex"))
    area_re = re.compile(params.text("room_area_regex"))
    marks = [t for t in tokens if mark_re.fullmatch(t.text)][:MAX_MARKS]
    found = [
        row
        for m in marks
        if (row := _table_row(m, tokens, mark_re, area_re, params.num("room_row_reach_pt")))
    ]
    rows: list[RoomRow] = []
    zones: list[Zone] = []
    section = ""
    for col in _columns(found, params.count("room_table_min_rows")):
        part, section, zone = _read_column(col, tokens, section)
        rows += part
        zones.append(zone)
    plan = tuple(
        RoomMark(t.text, t.xc, t.yc)
        for t in marks
        if not any(z[0] <= t.xc <= z[2] and z[1] <= t.yc <= z[3] for z in zones)
    )
    return RoomText(plan, tuple(rows), _zone_notes(tokens))


def _zone_notes(tokens: Sequence[Token]) -> tuple[ZoneNote, ...]:
    """Подписи «кухонная зона N м²»: слова стоят в строку или одно под другим."""

    def after(t: Token, below: bool) -> list[Token]:
        """Слова сразу правее `t`, а при `below` — и на следующей строке под ним."""
        right = [
            u
            for u in tokens
            if 0 <= u.x0 - t.x1 + 0.2 * t.height <= WORD_GAP * t.height
            and abs(u.y1 - t.y1) <= ROW_TOL * t.height
        ]
        under = [
            u
            for u in tokens
            if below
            and 0 < u.yc - t.yc <= LINE_STEP * t.height
            and min(u.x1, t.x1) - max(u.x0, t.x0) > 0
        ]
        return [*sorted(right, key=lambda u: u.x0), *sorted(under, key=lambda u: (u.yc, u.x0))]

    def number(t: Token, height: float) -> str | None:
        """Число площади в слове: в кегль подписи, единица — в том же слове или сразу за ним."""
        found = ZONE_AREA.match(t.text)
        if found is None or t.height < INDEX_SHARE * height:
            return None
        unit = found.group(2) or next((u.text for u in after(t, False)), "")
        return found.group(1) if unit.startswith(UNIT) else None

    out: list[ZoneNote] = []
    for first in tokens:
        if first.text.lower() != ZONE_WORDS[0]:
            continue
        second = next((u for u in after(first, True) if u.text.lower() == ZONE_WORDS[1]), None)
        if second is None:
            continue
        # число стоит и под серединой надписи из двух слов
        x0, x1 = min(first.x0, second.x0), max(first.x1, second.x1)
        both = Token(second.text, x0, second.y0, x1, second.y1)
        near = [*after(second, True), *after(both, True)]
        value, last = next(((v, u) for u in near if (v := number(u, first.height))), (None, second))
        box = [first, second, last]
        x = (min(t.x0 for t in box) + max(t.x1 for t in box)) / 2
        y = (min(t.y0 for t in box) + max(t.y1 for t in box)) / 2
        digits = len(value.replace(",", ".").partition(".")[2]) if value else 0
        area = _number(value) if value else None
        out.append(ZoneNote(x, y, area, 0.5 * 10**-digits if value else 0.0))
    return tuple(out)


# Перебор строк при повторе марки: больше — берутся ближайшие по площади.
MAX_PERMUTED = 6


def assign_rows(
    areas: Sequence[float | None], rows: Sequence[RoomRow], params: Params
) -> list[tuple[RoomRow | None, bool]]:
    """Строки экспликации помещениям с одной маркой по площади, м² (None — контура нет).

    Берётся расклад с наименьшей суммой расхождений. Второе значение — сомнение: другой расклад не
    хуже в пределах допуска площади, и выбор недоказуем.
    """
    if not rows:
        return [(None, False)] * len(areas)
    if len(areas) == 1 and len(rows) == 1:
        return [(rows[0], False)]

    def cost(i: int, row: RoomRow | None) -> float:
        area = areas[i]
        if row is None or area is None:
            return 0.0 if row is None else row.area_m2
        return abs(area - row.area_m2)

    order = sorted(range(len(areas)), key=lambda i: (areas[i] is None, i))
    pool: list[RoomRow | None] = [*rows, *[None] * max(0, len(areas) - len(rows))]
    out: list[tuple[RoomRow | None, bool]] = [(None, True)] * len(areas)
    if len(pool) > MAX_PERMUTED:
        for i in order:
            pick = min(pool, key=lambda r: (r is None, cost(i, r)))
            pool.remove(pick)
            out[i] = (pick, True)
        return out
    options = sorted(
        (
            (sum(cost(i, r) for i, r in zip(order, chosen, strict=True)), n, chosen)
            for n, chosen in enumerate(itertools.permutations(pool, len(areas)))
        ),
        key=lambda o: (round(o[0], 6), o[1]),
    )
    best, _, chosen = options[0]
    tol = params.num("room_area_check_m2")
    rivals = [other for total, _, other in options[1:] if total - best <= tol]
    for n, i in enumerate(order):
        out[i] = (chosen[n], any(other[n] != chosen[n] for other in rivals))
    return out


@dataclass
class Label:
    """Марка на виде, мм: её грань, строка экспликации и сомнения."""

    mark: str
    at: Point
    face: int | None = None
    row: RoomRow | None = None
    reasons: list[str] = field(default_factory=list)


def view_labels(
    text: RoomText, frame: Frame, view_zone: Zone | None
) -> tuple[list[Label], list[Label]]:
    """Марки вида и марки вне рамки вида, сверху вниз, слева направо.

    Марка вне вида и без строки экспликации — образец из условных обозначений: пропускается.
    """
    known = {r.mark for r in text.rows}
    inside: list[Label] = []
    outside: list[Label] = []
    for m in sorted(text.marks, key=lambda m: (round(m.y_pt, 1), round(m.x_pt, 1), m.mark)):
        label = Label(m.mark, Point(frame.to_mm(m.x_pt, m.y_pt)))
        if _in_zone(m.x_pt, m.y_pt, view_zone):
            inside.append(label)
        elif m.mark in known:
            outside.append(label)
    return inside, outside
