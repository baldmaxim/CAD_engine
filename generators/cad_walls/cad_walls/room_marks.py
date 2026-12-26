"""Марки помещений и экспликация листа (v1.38): текст PDF для блока `rooms`.

1. Слова страницы — фрагменты текста, разрезанные по пробелам, в пт отображаемой страницы. Фрагмент
   (span), а не слово PyMuPDF: две марки рядом PyMuPDF склеивает в одно слово.
2. Строка экспликации — марка, правее неё на той же строке название и площадь с двумя знаками.
   Таблица — не меньше `room_table_min_rows` таких строк одна под другой: пара «марка, число» на
   самом плане таблицей не становится.
   В одном столбце бывает несколько таблиц: он рвётся там, где строк нет дольше
   `room_table_break` шагов или между строками пусто. Подписи помещений столбцом — не таблица:
   ни одна не стоит сразу под другой.
3. Название продолжается на следующих строках, если они идут сразу за своей строкой таблицы одна
   за другой, начинаются под названием, стоят плотнее строк таблицы и набраны тем же кеглем.
   Строка без марки от левого края таблицы — заголовок раздела (группа помещений или номер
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

# Подпись зоны: слова, число с единицей.
ZONE_WORDS = ("кухонная", "зона")
ZONE_AREA = re.compile(r"^(\d{1,3}(?:[.,]\d{1,2})?)(м.*)?$")
UNIT = "м"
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
    # марки в рамке таблицы, которые не стоят в её строках: марки плана, задетые рамкой
    hidden: tuple[RoomMark, ...] = ()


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


def _lines(tokens: Sequence[Token], params: Params) -> list[list[Token]]:
    """Слова по строкам: сверху вниз, в строке слева направо."""
    tol = params.num("room_row_tol")
    lines: list[list[Token]] = []
    for t in sorted(tokens, key=lambda t: (t.yc, t.x0, t.text)):
        if lines and t.yc - lines[-1][0].yc <= tol * min(t.height, lines[-1][0].height):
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
    params: Params,
) -> _Row | None:
    """Строка таблицы от марки вправо: название, затем площадь; другая марка строку обрывает."""
    reach, tol = params.num("room_row_reach_pt"), params.num("room_row_tol")
    name: list[Token] = []
    right = sorted(
        (
            t
            for t in tokens
            if t.x0 >= mark.x1
            and t.x0 - mark.x1 <= reach
            and abs(t.yc - mark.yc) <= tol * mark.height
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


def _above(last: Token, mark: Token) -> bool:
    """Марки стоят одна под другой: перекрываются по ширине не меньше чем на половину узкой."""
    overlap = min(last.x1, mark.x1) - max(last.x0, mark.x0)
    return overlap >= min(last.x1 - last.x0, mark.x1 - mark.x0) / 2


def _columns(rows: Sequence[_Row]) -> list[list[_Row]]:
    """Столбцы строк слева направо: строка достаётся ближайшей строке над собой."""
    columns: list[list[_Row]] = []
    for row in sorted(rows, key=lambda r: (r.mark.y0, r.mark.x0)):
        near = [col for col in columns if _above(col[-1].mark, row.mark)]
        if near:
            max(near, key=lambda col: col[-1].mark.y0).append(row)
        else:
            columns.append([row])
    return sorted(columns, key=lambda col: (min(r.mark.x0 for r in col), col[0].mark.y0))


def _frame(rows: Sequence[_Row]) -> Zone:
    """Рамка строк таблицы: по высоте — от первой марки до последней, по ширине — с полями."""
    height = max(r.mark.height for r in rows)
    return (
        min(r.mark.x0 for r in rows) - 2 * height,
        min(r.mark.y0 for r in rows),
        max(r.area.x1 for r in rows) + height,
        max(r.mark.y1 for r in rows),
    )


def _tables(col: Sequence[_Row], tokens: Sequence[Token], params: Params) -> list[list[_Row]]:
    """Таблицы одного столбца строк; подписи помещений, стоящие на плане столбцом, — не таблица.

    Строки таблицы идут подряд, а между разделами стоят их заголовки. Столбец рвётся там, где до
    следующей строки больше `room_table_break` шагов или пусто. У подписей плана шага нет: ни одна
    не стоит сразу под другой.
    """
    height = max(r.mark.height for r in col)
    dense = params.num("room_table_gap") * height
    left, _, right, _ = _frame(col)
    gaps = [row.mark.y0 - above.mark.y0 for above, row in itertools.pairwise(col)]
    # строка, напечатанная дважды, шага не задаёт
    limit = params.num("room_table_break") * min((g for g in gaps if g >= height), default=0.0)
    tables = [[col[0]]]
    for (above, row), gap in zip(itertools.pairwise(col), gaps, strict=True):
        if gap > dense and (
            gap > limit
            or not any(
                left <= t.x0 and t.x1 <= right and above.mark.y1 < t.yc < row.mark.y0
                for t in tokens
            )
        ):
            tables.append([])
        tables[-1].append(row)
    return [
        table
        for table in tables
        if len(table) >= params.count("room_table_min_rows")
        and any(
            height <= row.mark.y0 - above.mark.y0 <= dense
            for above, row in itertools.pairwise(table)
        )
    ]


def _text(tokens: Sequence[Token]) -> str:
    return " ".join(t.text for t in tokens)


def _read_table(
    table: Sequence[_Row], tokens: Sequence[Token], marks: set[int], section: str, params: Params
) -> tuple[list[RoomRow], str]:
    """Строки таблицы с разделами; возвращает и раздел, действующий после её конца. `marks` — `id`
    всех марок страницы: строка текста с чужой маркой — уже план, за неё таблица не продолжается."""
    apart, indent = params.num("room_table_gap"), params.num("room_table_indent")
    alike = params.num("room_text_height_share")
    by_mark = {id(r.mark): r for r in table}
    height = max(r.mark.height for r in table)
    left, _, right, _ = _frame(table)
    title_x = max(r.mark.x0 for r in table) + indent * height
    lines = _lines([t for t in tokens if left <= t.x0 and t.x1 <= right], params)

    def on_plan(line: Sequence[Token]) -> bool:
        return any(id(t) in marks and id(t) not in by_mark for t in line)

    listed = [i for i, line in enumerate(lines) if any(id(t) in by_mark for t in line)]
    start, last = listed[0], listed[-1]
    while (
        start > 0
        and lines[start][0].y0 - lines[start - 1][0].y0 <= apart * height
        and not on_plan(lines[start - 1])
    ):
        start -= 1
    out: list[RoomRow] = []
    names: list[list[Token]] = []
    title: list[Token] = []
    previous = lines[start][0].y0
    # название строки продолжается, пока под ним вплотную идут его же строки
    named = False
    for n, line in enumerate(lines[start:], start=start):
        top = line[0].y0
        if n > last and (top - previous > apart * height or on_plan(line)):
            break
        wrapped = top - previous <= params.num("room_wrap_pitch") * height
        previous = top
        row = next((by_mark[id(t)] for t in line if id(t) in by_mark), None)
        if row is not None:
            out.append(RoomRow(row.mark.text, "", section, _number(row.area.text)))
            names.append(list(row.name))
            title, named = [], True
            continue
        named = named and wrapped
        if not any(LETTER.search(t.text) or len(t.text) > 2 for t in line):
            continue
        if line[0].x0 <= title_x:
            named = False
            text = _text(line)
            if NOT_TITLE.search(text):
                title = []
                continue
            title = [*title, *line] if wrapped and title else list(line)
            section = _text(title)
        elif named and line[0].x0 >= names[-1][0].x0 - indent * height:
            size = names[-1][0].height
            same = [t for t in line if alike * size <= t.height <= size / alike]
            names[-1] += [t for t in same if LETTER.search(t.text)]
    done = [
        RoomRow(r.mark, _text(n), r.section_title, r.area_m2)
        for r, n in zip(out, names, strict=True)
    ]
    return done, section


def read_rooms(page: Any, params: Params) -> RoomText:
    """Марки плана и экспликация страницы; марки таблиц в марки плана не входят."""
    tokens = read_tokens(page)
    mark_re = re.compile(params.text("room_mark_regex"))
    area_re = re.compile(params.text("room_area_regex"))
    marks = [t for t in tokens if mark_re.fullmatch(t.text)][: params.count("room_marks_max")]
    found = [row for m in marks if (row := _table_row(m, tokens, mark_re, area_re, params))]
    rows: list[RoomRow] = []
    zones: list[Zone] = []
    sections: list[str] = []
    listed: set[int] = set()
    for table in [t for col in _columns(found) for t in _tables(col, tokens, params)]:
        zone = _frame(table)
        # раздел продолжается в следующей колонке той же таблицы, а не в таблице под ней
        beside = [
            s for z, s in zip(zones, sections, strict=True) if z[1] < zone[3] and zone[1] < z[3]
        ]
        section = beside[-1] if beside else ""
        part, section = _read_table(table, tokens, {id(t) for t in marks}, section, params)
        listed |= {id(r.mark) for r in table}
        rows += part
        zones.append(zone)
        sections.append(section)
    plan: list[RoomMark] = []
    hidden: list[RoomMark] = []
    for t in marks:
        if not any(z[0] <= t.xc <= z[2] and z[1] <= t.yc <= z[3] for z in zones):
            plan.append(RoomMark(t.text, t.xc, t.yc))
        elif id(t) not in listed:
            hidden.append(RoomMark(t.text, t.xc, t.yc))
    return RoomText(tuple(plan), tuple(rows), _zone_notes(tokens, params), tuple(hidden))


def _zone_notes(tokens: Sequence[Token], params: Params) -> tuple[ZoneNote, ...]:
    """Подписи «кухонная зона N м²»: слова стоят в строку или одно под другим."""
    tol, word_gap = params.num("room_row_tol"), params.num("room_note_word_gap")
    line_step, index = params.num("room_note_line_step"), params.num("room_text_height_share")

    def after(t: Token, below: bool) -> list[Token]:
        """Слова сразу правее `t`, а при `below` — и на следующей строке под ним."""
        right = [
            u
            for u in tokens
            if 0 <= u.x0 - t.x1 + 0.2 * t.height <= word_gap * t.height
            and abs(u.y1 - t.y1) <= tol * t.height
        ]
        under = [
            u
            for u in tokens
            if below
            and 0 < u.yc - t.yc <= line_step * t.height
            and min(u.x1, t.x1) - max(u.x0, t.x0) > 0
        ]
        return [*sorted(right, key=lambda u: u.x0), *sorted(under, key=lambda u: (u.yc, u.x0))]

    def number(t: Token, height: float) -> str | None:
        """Число площади в слове: в кегль подписи, единица — в том же слове или сразу за ним."""
        found = ZONE_AREA.match(t.text)
        if found is None or t.height < index * height:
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
