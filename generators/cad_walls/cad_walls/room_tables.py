"""Таблицы экспликации среди слов страницы (v1.40): где таблица, а где подписи плана.

1. Строка таблицы — марка, правее неё на той же строке название и площадь с двумя знаками. Так же
   выглядит подпись помещения на плане, поэтому решает то, что стоит между строками столбца.
2. Соседние строки — из одной таблицы, если стоят рядом (`room_table_gap`) или место между ними
   занято текстом самой таблицы: продолжением названия, заголовком у левого края. Чужая марка,
   голое число (размер) и шапка строки разделяют.
3. Таблица — не меньше `room_table_min_rows` таких строк, марки и площади которых стоят ровно друг
   под другом. Группа короче, продолжающая столбцы таблицы через пустое место, — её часть.
   Короткие группы без таблицы рядом — таблица, только если соседних строк в них больше, чем
   разрывов: среди подписей плана рядом стоят одна-две.
4. Строки реже `room_table_gap` — таблица, если шаг у них ровный, а таблиц с обычным шагом на листе
   нет: у подписей плана шаг неровный.
5. Строки за пустым местом и строки с крупным шагом могут быть и подписями плана: `Table.doubt`.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from cad_walls.params import Params

LETTER = re.compile(r"[^\W\d_]")
DIGIT = re.compile(r"\d")
# Шапка экспликации: строки над ней — не из таблицы под ней.
HEADER = re.compile(r"экспликац|наименование", re.IGNORECASE)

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
class Row:
    """Слова строки таблицы."""

    mark: Token
    name: tuple[Token, ...]
    area: Token


@dataclass(frozen=True)
class Table:
    """Строки одной таблицы сверху вниз."""

    rows: tuple[Row, ...]
    # строки и заголовки таблицы стоят друг от друга не дальше, пт
    reach: float
    # марки строк без площади над первой и под последней строкой
    blank: tuple[Token, ...] = ()
    # марки строк, которые могут быть подписями плана
    doubt: tuple[Token, ...] = ()


def lines_of(tokens: Sequence[Token], params: Params) -> list[list[Token]]:
    """Слова по строкам: сверху вниз, в строке слева направо."""
    tol = params.num("room_row_tol")
    lines: list[list[Token]] = []
    for t in sorted(tokens, key=lambda t: (t.yc, t.x0, t.text)):
        if lines and t.yc - lines[-1][0].yc <= tol * min(t.height, lines[-1][0].height):
            lines[-1].append(t)
        else:
            lines.append([t])
    return [sorted(line, key=lambda t: (t.x0, t.text)) for line in lines]


def text_of(tokens: Sequence[Token]) -> str:
    return " ".join(t.text for t in tokens)


def within(tokens: Sequence[Token], zone: Zone) -> list[Token]:
    """Слова в полосе рамки: по высоте она не ограничивает."""
    return [t for t in tokens if zone[0] <= t.x0 and t.x1 <= zone[2]]


def frame(rows: Sequence[Row], blank: Sequence[Token] = ()) -> Zone:
    """Рамка строк таблицы: по высоте — от первой марки до последней, по ширине — с полями."""
    height = max(r.mark.height for r in rows)
    marks = [*(r.mark for r in rows), *blank]
    return (
        min(m.x0 for m in marks) - 2 * height,
        min(m.y0 for m in marks),
        max(r.area.x1 for r in rows) + height,
        max(m.y1 for m in marks),
    )


def _row(
    mark: Token,
    tokens: Sequence[Token],
    mark_re: re.Pattern[str],
    area_re: re.Pattern[str],
    params: Params,
) -> Row | None:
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
            return Row(mark, tuple(name), t)
        name.append(t)
    return None


def _above(last: Token, mark: Token) -> bool:
    """Марки стоят одна под другой: перекрываются по ширине не меньше чем на половину узкой."""
    overlap = min(last.x1, mark.x1) - max(last.x0, mark.x0)
    return overlap >= min(last.x1 - last.x0, mark.x1 - mark.x0) / 2


def _columns(rows: Sequence[Row]) -> list[list[Row]]:
    """Столбцы строк слева направо: строка достаётся ближайшей строке над собой."""
    columns: list[list[Row]] = []
    for row in sorted(rows, key=lambda r: (r.mark.y0, r.mark.x0)):
        near = [col for col in columns if _above(col[-1].mark, row.mark)]
        if near:
            max(near, key=lambda col: col[-1].mark.y0).append(row)
        else:
            columns.append([row])
    return sorted(columns, key=lambda col: (min(r.mark.x0 for r in col), col[0].mark.y0))


@dataclass
class _Block:
    """Группы строк столбца подряд: таблица или короткие группы через разрывы."""

    rows: list[Row]
    groups: int = 1
    # в разрывах между группами нет ничего чужого
    whole: bool = True
    table: bool = False
    # марки строк, которые могут быть подписями плана
    doubt: list[Token] = field(default_factory=list)


class _Column:
    """Столбец строк: шаг и то, что стоит между строками."""

    def __init__(
        self, rows: Sequence[Row], tokens: Sequence[Token], marks: set[int], params: Params
    ) -> None:
        self.rows, self.params, self.marks = rows, params, marks
        self.least = params.count("room_table_min_rows")
        self.height = max(r.mark.height for r in rows)
        self.dense = params.num("room_table_gap") * self.height
        self.indent = params.num("room_table_indent") * self.height
        self.align = params.num("room_table_align") * self.height
        self.area_re = re.compile(params.text("room_area_regex"))
        self.words = within(tokens, frame(rows))
        gaps = [b.mark.y0 - a.mark.y0 for a, b in itertools.pairwise(rows)]
        # строка, напечатанная дважды, шага не задаёт
        self.pitch = min((g for g in gaps if g >= self.height), default=0.0)
        self.step = (1 + params.num("room_table_step_tol")) * self.pitch
        self.limit = params.num("room_table_break") * self.pitch

    def _under(self, a: Token, b: Token) -> bool:
        """Слова одного столбца таблицы: совпадают левые края, середины или правые края."""
        return min(abs(a.x0 - b.x0), abs(a.xc - b.xc), abs(a.x1 - b.x1)) <= self.align

    def _aligned(self, a: Row, b: Row) -> bool:
        return self._under(a.mark, b.mark) and self._under(a.area, b.area)

    def _between(self, above: Row, row: Row) -> list[list[Token]]:
        """Строки текста между двумя строками столбца."""
        words = within(self.words, frame((above, row)))
        return lines_of([t for t in words if above.mark.y1 < t.yc < row.mark.y0], self.params)

    def _wraps(self, line: Sequence[Token], row: Row, previous: float) -> bool:
        """Продолжение названия строки `row`; `previous` — верх строки текста над ним."""
        pitch = self.params.num("room_wrap_pitch") * self.height
        return line[0].y0 - previous <= pitch and line[0].x0 >= row.name[0].x0 - self.indent

    def _heads(self, line: Sequence[Token], *rows: Row) -> bool:
        """Начало у левого края таблицы: заголовок раздела или строка без площади."""
        return line[0].x0 <= max(r.mark.x0 for r in rows) + self.indent

    def _foreign(self, above: Row, row: Row) -> bool:
        """Между строками стоит то, чего в таблице не бывает: чужая марка или размер. Соседних строк
        марка не разделяет: это марка плана, задевшая таблицу."""
        near = row.mark.y0 - above.mark.y0 <= self.dense
        previous, wrapped = above.mark.y0, True
        for line in self._between(above, row):
            wrapped = wrapped and self._wraps(line, above, previous)
            previous = line[0].y0
            if any(id(t) in self.marks and not self._under(t, above.mark) for t in line):
                if near:
                    continue
                return True
            if wrapped or self._heads(line, above, row):
                continue
            text = text_of(line)
            if (
                DIGIT.search(text)
                and not LETTER.search(text)
                and not any(self.area_re.fullmatch(t.text) for t in line)
            ):
                return True
        return False

    def _headed(self, above: Row, row: Row) -> bool:
        """Между строками стоит шапка таблицы."""
        return any(HEADER.search(text_of(line)) for line in self._between(above, row))

    def _next(self, above: Row, row: Row, reach: float) -> bool:
        """Следующая строка той же таблицы: стоит рядом или место до неё занято текстом таблицы."""
        if self._foreign(above, row) or self._headed(above, row):
            return False
        gap = row.mark.y0 - above.mark.y0
        if gap <= reach:
            return True
        between = self._between(above, row)
        tops = [above.mark.y0, *(line[0].y0 for line in between), row.mark.y0]
        return (
            gap <= self.limit
            and max(b - a for a, b in itertools.pairwise(tops)) <= reach
            and (
                self._wraps(between[0], above, above.mark.y0)
                or any(self._heads(line, above, row) for line in between)
            )
        )

    def _continues(self, above: Row, row: Row) -> bool:
        """Строка за разрывом продолжает столбцы строки над ним."""
        return row.mark.y0 - above.mark.y0 <= self.limit and self._aligned(above, row)

    def _once(self, rows: Sequence[Row]) -> list[Row]:
        """Строки без повторов: напечатанная дважды — одна."""
        repeats = (b.mark.y0 - a.mark.y0 < self.height for a, b in itertools.pairwise(rows))
        return [rows[0], *(row for row, again in zip(rows[1:], repeats, strict=True) if not again)]

    def _is_table(self, block: _Block) -> bool:
        """Строк довольно, они стоят ровно, соседних среди них больше, чем разрывов."""
        rows = self._once(block.rows)
        return (
            block.whole
            and len(rows) - block.groups > block.groups - 1
            and any(sum(self._aligned(r, q) for q in rows) >= self.least for r in rows)
        )

    def _blocks(self, reach: float) -> list[_Block]:
        """Таблицы столбца и то, что между ними: короткие группы строк подряд — один блок."""
        groups = [_Block([self.rows[0]])]
        for above, row in itertools.pairwise(self.rows):
            if self._next(above, row, reach):
                groups[-1].rows.append(row)
            else:
                groups.append(_Block([row]))
        out: list[_Block] = []
        for group in groups:
            group.table = self._is_table(group)
            if out and not group.table and not out[-1].table:
                last = out[-1]
                if self._continues(last.rows[-1], group.rows[0]):
                    last.whole &= not self._foreign(last.rows[-1], group.rows[0])
                    last.rows += group.rows
                    last.groups += 1
                    continue
            out.append(group)
        return out

    def _blank(self, rows: Sequence[Row], reach: float) -> tuple[Token, ...]:
        """Марки строк без площади: в шаге таблицы над её первой и под последней строкой."""
        lines = lines_of(within(self.words, frame(rows)), self.params)
        first, last = (
            next(i for i, line in enumerate(lines) if any(t is r.mark for t in line))
            for r in (rows[0], rows[-1])
        )
        found: list[Token] = []
        for row, beyond in ((rows[0], lines[:first][::-1]), (rows[-1], lines[last + 1 :])):
            previous = row.mark.y0
            for line in beyond:
                if abs(line[0].y0 - previous) > min(reach, self.step):
                    break
                previous = line[0].y0
                marks = [t for t in line if id(t) in self.marks]
                named = marks and any(t.x0 >= marks[0].x1 and LETTER.search(t.text) for t in line)
                if len(marks) == 1 and named and self._under(marks[0], row.mark):
                    found += marks
                elif marks or line[0].x0 < row.name[0].x0 - self.indent:
                    break
        return tuple(found)

    def _joins(self, above: _Block, below: _Block) -> bool:
        """Короткая группа и таблица рядом с ней — одна таблица, прерванная пустым местом."""
        a, b = above.rows[-1], below.rows[0]
        return self._continues(a, b) and not self._foreign(a, b)

    def tables(self, sparse: bool) -> list[Table]:
        """Таблицы столбца; `sparse` — те, чьи строки стоят реже обычного, но с ровным шагом."""
        widest = self.params.num("room_table_step_max") * self.height
        if sparse and not self.dense < self.pitch <= widest:
            return []
        reach = max(self.dense, self.step) if sparse or self.pitch <= self.dense else self.dense
        blocks = self._blocks(reach)
        for block in blocks:
            if sparse or not block.table:
                block.doubt = [r.mark for r in block.rows]
            block.table = block.table or self._is_table(block)
        for n, block in enumerate(blocks):
            if block.table or not block.whole or len(self._once(block.rows)) >= self.least:
                continue
            above = blocks[n - 1] if n > 0 else None
            below = blocks[n + 1] if n + 1 < len(blocks) else None
            if above is not None and above.table and self._joins(above, block):
                above.rows += block.rows
                above.doubt += block.doubt
            elif below is not None and below.table and self._joins(block, below):
                # строки над шапкой — не из таблицы под ней
                if not self._headed(block.rows[-1], below.rows[0]):
                    below.rows = block.rows + below.rows
                    below.doubt += block.doubt
        return [
            Table(tuple(b.rows), reach, self._blank(b.rows, reach), tuple(b.doubt))
            for b in blocks
            if b.table
        ]


def find_tables(tokens: Sequence[Token], marks: Sequence[Token], params: Params) -> list[Table]:
    """Таблицы страницы по столбцам слева направо, в столбце — сверху вниз."""
    mark_re = re.compile(params.text("room_mark_regex"))
    area_re = re.compile(params.text("room_area_regex"))
    ids = {id(m) for m in marks}
    rows = [row for m in marks if (row := _row(m, tokens, mark_re, area_re, params))]
    columns = [
        _Column(col, tokens, ids, params)
        for col in _columns(rows)
        if len(col) >= params.count("room_table_min_rows")
    ]
    return [t for col in columns for t in col.tables(False)] or [
        t for col in columns for t in col.tables(True)
    ]
