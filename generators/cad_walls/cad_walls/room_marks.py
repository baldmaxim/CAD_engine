"""Марки помещений и экспликация листа (v1.38): текст PDF для блока `rooms`.

1. Слова страницы — фрагменты текста, разрезанные по пробелам, в пт отображаемой страницы. Фрагмент
   (span), а не слово PyMuPDF: две марки рядом PyMuPDF склеивает в одно слово.
2. Строки экспликации — таблицы страницы; где таблица, а где подписи плана, решает `room_tables`.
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

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Point

from cad_walls.levels import Frame, _display, _in_zone
from cad_walls.params import Params
from cad_walls.room_tables import (
    LETTER,
    Table,
    Token,
    Zone,
    find_tables,
    frame,
    lines_of,
    text_of,
    within,
)

# Подпись зоны: слова, число с единицей.
ZONE_WORDS = ("кухонная", "зона")
ZONE_AREA = re.compile(r"^(\d{1,3}(?:[.,]\d{1,2})?)(м.*)?$")
UNIT = "м"
# Строки таблицы, которые заголовком раздела не бывают: шапка и итоги.
NOT_TITLE = re.compile(r"№|экспликац|наименование|площадь|итого|всего", re.IGNORECASE)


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
    # марки в рамке таблицы, которые в помещения не идут, но могут стоять на плане: не из её строк
    # или из строк, похожих на подписи плана (`Table.doubt`)
    hidden: tuple[RoomMark, ...] = ()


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


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def _read_table(
    table: Table, tokens: Sequence[Token], marks: set[int], section: str, params: Params
) -> tuple[list[RoomRow], str]:
    """Строки таблицы с разделами; возвращает и раздел, действующий после её конца. `marks` — `id`
    всех марок страницы: строка текста с чужой маркой — уже план, за неё таблица не продолжается."""
    indent, alike = params.num("room_table_indent"), params.num("room_name_height_share")
    by_mark = {id(r.mark): r for r in table.rows}
    height = max(r.mark.height for r in table.rows)
    title_x = max(r.mark.x0 for r in table.rows) + indent * height
    lines = lines_of(within(tokens, frame(table.rows)), params)
    own = {*by_mark, *(id(t) for t in table.blank)}

    def on_plan(line: Sequence[Token]) -> bool:
        return any(id(t) in marks and id(t) not in own for t in line)

    listed = [i for i, line in enumerate(lines) if any(id(t) in by_mark for t in line)]
    start, last = listed[0], listed[-1]
    while (
        start > 0
        and lines[start][0].y0 - lines[start - 1][0].y0 <= table.reach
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
        if n > last and (top - previous > table.reach or on_plan(line)):
            break
        wrapped = top - previous <= params.num("room_wrap_pitch") * height
        previous = top
        row = next((by_mark[id(t)] for t in line if id(t) in by_mark), None)
        if row is not None:
            out.append(RoomRow(row.mark.text, "", section, _number(row.area.text)))
            names.append(list(row.name))
            title, named = [], True
            continue
        if any(id(t) in marks for t in line):  # строка без площади — не заголовок
            title, named = [], False
            continue
        named = named and wrapped
        if not any(LETTER.search(t.text) or len(t.text) > 2 for t in line):
            continue
        if line[0].x0 <= title_x:
            named = False
            text = text_of(line)
            if NOT_TITLE.search(text):
                title = []
                continue
            title = [*title, *line] if wrapped and title else list(line)
            section = text_of(title)
        elif named and line[0].x0 >= names[-1][0].x0 - indent * height:
            size = names[-1][0].height
            same = [t for t in line if alike * size <= t.height <= size / alike]
            names[-1] += [t for t in same if LETTER.search(t.text)]
    done = [
        RoomRow(r.mark, text_of(n), r.section_title, r.area_m2)
        for r, n in zip(out, names, strict=True)
    ]
    return done, section


def read_rooms(page: Any, params: Params) -> RoomText:
    """Марки плана и экспликация страницы; марки таблиц в марки плана не входят."""
    tokens = read_tokens(page)
    mark_re = re.compile(params.text("room_mark_regex"))
    marks = [t for t in tokens if mark_re.fullmatch(t.text)][: params.count("room_marks_max")]
    rows: list[RoomRow] = []
    zones: list[Zone] = []
    sections: list[str] = []
    listed: set[int] = set()
    for table in find_tables(tokens, marks, params):
        zone = frame(table.rows, table.blank)
        # раздел продолжается в следующей колонке той же таблицы, а не в таблице под ней
        beside = [
            s for z, s in zip(zones, sections, strict=True) if z[1] < zone[3] and zone[1] < z[3]
        ]
        section = beside[-1] if beside else ""
        part, section = _read_table(table, tokens, {id(t) for t in marks}, section, params)
        listed |= {id(r.mark) for r in table.rows} - {id(t) for t in table.doubt}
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
    line_step, index = params.num("room_note_line_step"), params.num("room_note_height_share")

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
