"""cad_walls v1.40: таблицы экспликации и подписи плана в одной полосе листа (синтетика).

Слова заданы рамками, без PDF: кегль 10, поэтому пороги в долях высоты слова считаются в уме.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import pytest

from cad_walls import room_marks
from cad_walls.params import DEFAULT_PARAMS_PATH, load_params
from cad_walls.room_marks import RoomText, read_rooms
from cad_walls.room_tables import Token
from tests.test_rooms import GAP, Obj, cut, items, opening, rooms, shell, unplaced

Read = Callable[[Sequence[Token]], RoomText]
H = 10.0


@pytest.fixture
def read(monkeypatch: pytest.MonkeyPatch) -> Read:
    """Марки и строки страницы, на которой стоят заданные слова."""

    def run(words: Sequence[Token]) -> RoomText:
        ordered = sorted(words, key=lambda t: (t.y0, t.x0, t.text))
        monkeypatch.setattr(room_marks, "read_tokens", lambda page: ordered)
        return read_rooms(None, load_params(None))

    return run


def word(x: float, y: float, value: str, height: float = H) -> Token:
    return Token(value, x, y, x + 5 * len(value), y + height)


def row(
    y: float, mark: str, name: str = "Комната", x: float = 500, area: str = "9,00"
) -> list[Token]:
    """Строка таблицы и такая же подпись плана: марка, название, площадь."""
    return [word(x, y, mark), word(x + 60, y, name), word(x + 200, y, area)]


def table(y: float, flat: int, count: int = 3, x: float = 500) -> list[Token]:
    """Строки квартиры `flat` через 12 пт: 1,2 высоты слова."""
    return [t for n in range(count) for t in row(y + 12 * n, f"1-{flat}/{n + 1}", x=x)]


def marks(got: RoomText) -> list[str]:
    return [m.mark for m in got.marks]


def rows(got: RoomText) -> list[str]:
    return [r.mark for r in got.rows]


def hidden(got: RoomText) -> list[str]:
    return [m.mark for m in got.hidden]


def column(*tops: float, x: float = 500, flat: int = 5) -> list[Token]:
    """Строки «марка, название, площадь» одна под другой на заданных высотах."""
    return [t for n, y in enumerate(tops, start=1) for t in row(y, f"1-{flat}/{n}", x=x)]


def sizes(*tops: float) -> list[Token]:
    """Размеры в полосе столбца, под названиями."""
    return [word(560, y, "1200") for y in tops]


FIRST, SECOND = ["1-1/1", "1-1/2", "1-1/3"], ["1-2/1", "1-2/2", "1-2/3"]


def test_marks_between_two_tables_are_rooms(read: Read) -> None:
    """Экспликации над планом и под ним, марки плана — в той же полосе между ними."""
    plan = [word(505, 200, "1-1/1"), word(620, 260, "1-2/2"), word(505, 330, "1-2/3")]
    got = read([*table(100, 1), *plan, *table(400, 2)])
    assert rows(got) == FIRST + SECOND
    assert (marks(got), got.hidden) == (["1-1/1", "1-2/2", "1-2/3"], ())


# --- таблица с крупным шагом и подписи плана столбцом ---------------------------------------------


@pytest.mark.parametrize(
    ("step", "listed", "doubt"),
    [(30, True, False), (31, True, True), (32, True, True), (60, True, True), (61, False, False)],
)
def test_even_column_is_a_table(read: Read, step: float, listed: bool, doubt: bool) -> None:
    """Шаг строк 3 высоты слова — обычный, до 6 высот — крупный: такую таблицу выдаёт ровный шаг.
    Ровно стоят и подписи одинаковых помещений, поэтому марки строк остаются на виду."""
    names = [f"1-5/{n}" for n in range(1, 7)]
    got = read(column(*(100 + step * n for n in range(6))))
    assert (rows(got), marks(got)) == ((names, []) if listed else ([], names))
    assert hidden(got) == (names if doubt else [])


@pytest.mark.parametrize(("last", "listed"), [(184, True), (185, False)])
def test_large_step_is_even_within_tenth(read: Read, last: float, listed: bool) -> None:
    """Шаги 40 и 44 пт — ровно на 10 % больше; 45 — уже неровный столбец, подписи плана."""
    got = read(column(100, 140, last))
    assert (len(got.rows), len(got.marks)) == ((3, 0) if listed else (0, 3))


@pytest.mark.parametrize(
    "words",
    [
        [*column(100, 125, 200, 260, 330), *sizes(160, 230, 300)],  # две рядом, 2,5 высоты
        [*column(94, 125, 200, 260, 330), *sizes(160, 230, 300)],  # две рядом, 3,1 высоты
        column(100, 125, 200, 260, 330),
        [*column(100, 130, 160, 190, 220), *sizes(115, 145, 175, 205)],  # размер между всеми
        [*column(100, 140, 180, 220, 260), *sizes(120, 160, 200, 240)],
        [*column(100, 140, 180, 220, 260), word(620, 160, "9-9/9"), word(620, 240, "9-9/9")],
        column(100, 125, 160, 185, 230),  # две пары: соседних строк столько же, сколько разрывов
    ],
    ids=["near", "near-3", "empty", "sizes", "sizes-even", "mark", "pairs"],
)
def test_captions_in_column_are_not_a_table(read: Read, words: list[Token]) -> None:
    """Подписи помещений столбцом: шаг неровный или между ними стоит то, чего в таблице нет."""
    got = read(words)
    plan = [m for m in marks(got) if m != "9-9/9"]
    assert (rows(got), plan) == ([], [f"1-5/{n}" for n in range(1, 6)])


def test_shifted_captions_are_not_a_table(read: Read) -> None:
    """Подписи рядом по высоте, но сдвинуты вбок на 4 пт: столбцы таблицы стоят ровнее, 3 пт."""
    words = [*row(100, "1-5/1"), *row(120, "1-5/2", x=504), *row(140, "1-5/3", x=508)]
    assert rows(read(words)) == []
    words = [*row(100, "1-5/1"), *row(120, "1-5/2", x=503), *row(140, "1-5/3", x=500)]
    assert len(read(words).rows) == 3


@pytest.mark.parametrize("x", [100, 500], ids=["other-column", "same-column"])
def test_even_captions_beside_a_table_stay_on_plan(read: Read, x: float) -> None:
    """Таблица листа — с шагом 1,2 высоты: ровный столбец через 4 высоты — подписи плана."""
    got = read([*table(100, 1), *column(300, 340, 380, 420, x=x)])
    assert (rows(got), hidden(got)) == (FIRST, [])
    assert marks(got) == ["1-5/1", "1-5/2", "1-5/3", "1-5/4"]


@pytest.mark.parametrize(
    "words",
    [[*row(300, "1-5/1"), *column(300, 340)], [*column(300, 350), *column(301, 351)]],
    ids=["one-of-two", "both"],
)
def test_captions_printed_twice_are_not_a_table(read: Read, words: list[Token]) -> None:
    """Напечатанная дважды подпись — одна: подписей на плане две, для таблицы нужно три строки."""
    got = read([*table(100, 1, x=100), *words])
    assert rows(got) == FIRST
    assert set(marks(got)) == {"1-5/1", "1-5/2"}


def test_table_printed_twice_is_a_table(read: Read) -> None:
    """Повтор со сдвигом 1 пт не мешает: строки 1,2 высоты и короткая группа за 46 пт — таблица."""
    once, short = table(100, 1), column(170, 182)
    again = [word(t.x0 + 1, t.y0 + 1, t.text) for t in [*once, *short]]
    got = read([*once, *short, *again])
    assert rows(got) == [*FIRST, "1-5/1", "1-5/2"]
    assert marks(got) == []


@pytest.mark.parametrize("steps", [(40, 40, 40), (12, 40, 22)], ids=["even", "uneven"])
def test_long_names_do_not_break_table(read: Read, steps: tuple[int, ...]) -> None:
    """Название в 4 строки (и в 1, 4, 2): место между марками занято его продолжением."""
    words: list[Token] = []
    y = 100.0
    for n, step in enumerate((*steps, 12), start=1):
        words += row(y, f"1-5/{n}")
        words += [word(560, y + 10 * k, "отдыха") for k in range(1, step // 10)]
        y += step
    got = read(words)
    assert (rows(got), marks(got), hidden(got)) == ([f"1-5/{n}" for n in range(1, 5)], [], [])
    assert got.rows[1].name == "Комната" + " отдыха" * 3


@pytest.mark.parametrize("lines", [(3, 3, 3), (2, 4, 3)], ids=["even", "uneven"])
def test_single_rows_under_long_headings(read: Read, lines: tuple[int, ...]) -> None:
    """Одна строка под каждым заголовком в несколько строк: столбец занят заголовками."""
    words, y = row(100, "1-1/1"), 100.0
    for n, count in enumerate(lines, start=2):
        words += [word(500, y + 12 * k, "Арендатор") for k in range(1, count + 1)]
        y += 12 * (count + 1)
        words += row(y, f"1-{n}/1")
    got = read(words)
    assert (rows(got), hidden(got)) == (["1-1/1", "1-2/1", "1-3/1", "1-4/1"], [])
    assert [r.section_title for r in got.rows] == ["", "Арендатор", "Арендатор", "Арендатор"]


def test_captions_between_two_tables(read: Read) -> None:
    captions = [t for n in range(3) for t in row(230 + 40 * n, f"1-2/{n + 1}", "Спальня")]
    got = read([*table(100, 1), *captions, *table(450, 2)])
    assert (rows(got), marks(got)) == (FIRST + SECOND, SECOND)
    assert {r.name for r in got.rows} == {"Комната"}


def test_mark_between_tables_is_on_plan(read: Read) -> None:
    """Две таблицы в одной полосе через 8 шагов строк, между ними марка плана."""
    got = read([*table(100, 1), word(600, 170, "9-9/9"), *table(220, 2)])
    assert (rows(got), marks(got), hidden(got)) == (FIRST + SECOND, ["9-9/9"], [])


# --- короткая группа строк за пустым местом -------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("above", [True, False], ids=["above", "below"])
def test_short_group_belongs_to_table(read: Read, above: bool, count: int) -> None:
    """Одна-две строки за пустым местом продолжают столбцы таблицы: её часть. Могли бы стоять и на
    плане, поэтому марки остаются на виду."""
    lower = 100 + 12 * (count - 1) + 46 if above else 100
    tail = table(100 if above else 170, 2, count=count)
    got = read([*tail, *table(lower, 1)])
    short = SECOND[:count]
    assert rows(got) == (short + FIRST if above else FIRST + short)
    assert (marks(got), hidden(got)) == ([], short)


@pytest.mark.parametrize(("gap", "joined"), [(96, True), (97, False)])
def test_short_group_is_within_eight_steps(read: Read, gap: float, joined: bool) -> None:
    """Шаг строк 12 пт: группа дальше 8 шагов, 96 пт, — уже план."""
    got = read([*table(100, 1), *row(124 + gap, "1-2/1")])
    assert (rows(got), marks(got)) == (([*FIRST, "1-2/1"], []) if joined else (FIRST, ["1-2/1"]))


@pytest.mark.parametrize(
    ("tail", "joined"),
    [
        (row(170, "1-2/1", x=503), True),  # столбцы сдвинуты на 0,3 высоты слова
        (row(170, "1-2/1", x=504), False),
        # марка на месте, а площадь сдвинута
        ([word(500, 170, "1-2/1"), word(560, 170, "Зал"), word(704, 170, "9,00")], False),
        # число короче: у таблицы совпадают правые края
        ([word(500, 170, "1-2/1"), word(560, 170, "Зал"), word(695, 170, "19,00")], True),
        ([*row(170, "1-2/1"), *sizes(148)], False),  # между ними размер
        ([*row(170, "1-2/1"), word(620, 148, "9-9/9")], False),  # или марка плана
        ([*row(170, "1-2/1"), word(600, 148, "МОП")], True),  # заголовок посередине таблицы
    ],
    ids=["near", "shifted", "area", "right-edge", "size", "mark", "heading"],
)
def test_short_group_continues_columns_of_table(
    read: Read, tail: list[Token], joined: bool
) -> None:
    got = read([*table(100, 1), *tail])
    assert (rows(got), "1-2/1" in marks(got)) == (
        ([*FIRST, "1-2/1"] if joined else FIRST),
        not joined,
    )


def test_three_captions_under_table_stay_on_plan(read: Read) -> None:
    """Подписи ближе 8 шагов к таблице и ровно под её столбцами: их три, и это не короткая группа.
    А три группы по две строки — таблица с разделами через пустое место."""
    got = read([*table(100, 1), *column(170, 215, 275)])
    assert (rows(got), marks(got)) == (FIRST, ["1-5/1", "1-5/2", "1-5/3"])
    got = read(column(100, 112, 150, 162, 200, 212))
    assert (len(got.rows), marks(got), len(hidden(got))) == (6, [], 6)


@pytest.mark.parametrize("y", [70, 85], ids=["far", "near"])
def test_row_above_header_is_not_of_the_table(read: Read, y: float) -> None:
    """Шапка начинает таблицу: подпись плана над ней — не её строка."""
    got = read([*row(y - 28, "9-9/9"), word(560, y, "Наименование"), *table(100, 1)])
    assert (rows(got), marks(got)) == (FIRST, ["9-9/9"])


# --- крайние строки без площади -------------------------------------------------------------------


@pytest.mark.parametrize("area", ["-", "12", ""])
@pytest.mark.parametrize("y", [88, 136], ids=["first", "last"])
def test_edge_row_without_area_is_not_on_plan(read: Read, y: float, area: str) -> None:
    """Строка таблицы, у которой вместо площади прочерк, целое число или пусто."""
    blank = [t for t in row(y, "1-1/9", "Лоджия", area=area) if t.text]
    got = read([word(500, 76, "Квартира"), word(545, 76, "1"), *table(100, 1), *blank])
    assert (rows(got), marks(got), hidden(got)) == (FIRST, [], ["1-1/9"])
    # строка без площади — не заголовок раздела, а заголовок над ней — таблицы
    assert {r.section_title for r in got.rows} == {"Квартира 1"}


@pytest.mark.parametrize("step", [12, 32], ids=["usual", "large"])
def test_rows_without_area_inside_and_at_the_edge(read: Read, step: float) -> None:
    """Две строки без площади под таблицей и одна внутри неё: шаг таблицы не прерывается."""
    lines = {n: "9,00" if n in (1, 2, 4, 5) else "-" for n in range(1, 8)}
    got = read([t for n, a in lines.items() for t in row(100 + step * n, f"1-5/{n}", area=a)])
    assert (rows(got), marks(got)) == (["1-5/1", "1-5/2", "1-5/4", "1-5/5"], [])
    assert {"1-5/3", "1-5/6", "1-5/7"} <= set(hidden(got))
    assert {r.section_title for r in got.rows} == {""}


@pytest.mark.parametrize(
    "words",
    [
        row(138, "9-9/9", "Зал", area="-"),  # 14 пт под строкой: больше шага 12 с допуском 10 %
        row(136, "9-9/9", "Зал", x=504, area="-"),  # не под марками таблицы
        [word(500, 136, "9-9/9")],  # марка без названия — не строка
        [*row(136, "9-9/9", "Зал", area="-"), word(640, 136, "9-9/8")],  # две марки в строке
    ],
    ids=["far", "shifted", "no-name", "two-marks"],
)
def test_plan_mark_right_under_table_stays_on_plan(read: Read, words: list[Token]) -> None:
    got = read([*table(100, 1), *words])
    assert (rows(got), "9-9/9" in marks(got), hidden(got)) == (FIRST, True, [])


def test_headings_do_not_break_table(read: Read) -> None:
    """Между разделами 4 шага: место занято заголовком и шапкой, таблица одна — марок на плане нет.

    Первая строка напечатана дважды: нулевое расстояние шагом таблицы не становится.
    """
    head = [word(500, 142, "Квартира"), word(545, 142, "2")]
    got = read([*row(100, "1-1/1"), *table(100, 1), *head, *table(172, 2, count=2)])
    assert (rows(got), marks(got)) == ([*FIRST, "1-2/1", "1-2/2"], [])
    assert [r.section_title for r in got.rows] == [""] * 3 + ["Квартира 2"] * 2


def test_row_belongs_to_nearest_table_above(read: Read) -> None:
    """Марки сдвинуты вбок, строка на 236 пт стоит и под верхней таблицей, и под нижней: она
    принадлежит нижней, а верхняя вниз на план не вытягивается."""
    got = read(
        [
            *table(100, 1),
            word(560, 170, "9-9/9"),
            *table(200, 2, x=525),
            *row(236, "1-2/4", x=512.5),
        ]
    )
    assert (rows(got), marks(got)) == ([*FIRST, *SECOND, "1-2/4"], ["9-9/9"])


def test_section_goes_to_column_beside_only(read: Read) -> None:
    """Раздел продолжается в колонке рядом, но не в таблице под планом."""
    head = [word(500, 85, "Квартира"), word(545, 85, "1")]
    got = read([*head, *table(100, 1), *table(100, 2, x=800), *table(400, 3)])
    sections = {r.mark[:3]: r.section_title for r in got.rows}
    assert sections == {"1-1": "Квартира 1", "1-2": "Квартира 1", "1-3": ""}


@pytest.mark.parametrize(("y", "title"), [(154, "МОП"), (155, "Квартира 1")])
def test_heading_under_last_row_opens_next_column(read: Read, y: float, title: str) -> None:
    """Заголовок сразу под последней строкой (она на 124 пт) — для колонки рядом; дальше 3 высот
    слова это уже текст листа."""
    head = [word(500, 85, "Квартира"), word(545, 85, "1")]
    got = read([*head, *table(100, 1), word(500, y, "МОП"), *table(100, 2, x=800)])
    assert [r.section_title for r in got.rows] == ["Квартира 1"] * 3 + [title] * 3


@pytest.mark.parametrize(
    ("y", "height", "name"),
    [
        (134.5, H, "Комната отдыха"),  # продолжение: 10,5 пт под строкой
        (134.6, H, "Комната"),  # дальше 1,05 высоты слова
        (133, 8, "Комната отдыха"),  # кегль не мельче 0,8 от названия
        (133, 7.9, "Комната"),
        (133, 12.5, "Комната отдыха"),  # и не крупнее 1 / 0,8
        (133, 12.6, "Комната"),
    ],
)
def test_name_continues_right_below_in_same_size(
    read: Read, y: float, height: float, name: str
) -> None:
    """Последняя строка таблицы на 124 пт, под её названием — ещё одно слово."""
    got = read([*table(100, 1), word(560, y, "отдыха", height)])
    assert [r.name for r in got.rows] == ["Комната", "Комната", name]


@pytest.mark.parametrize(
    "under",
    [
        [word(560, 140, "Секция"), word(560, 149, "Этап")],
        [word(500, 134, "МОП"), word(560, 144, "Этап")],
    ],
    ids=["note", "heading"],
)
def test_text_under_table_is_not_a_name(read: Read, under: list[Token]) -> None:
    """Под таблицей примечание или заголовок: следующая строка стоит вплотную к ним, а не к
    названию."""
    assert [r.name for r in read([*table(100, 1), *under]).rows] == ["Комната"] * 3


def test_plan_line_ends_table(read: Read) -> None:
    """Строка с чужой маркой — уже план: ни названием, ни заголовком раздела она не становится."""
    above = [word(500, 80, "9-9/8"), word(560, 80, "Зал")]
    below = [word(560, 133, "Холл"), word(600, 133, "9-9/9")]
    got = read([*above, *table(100, 1), *below])
    assert [(r.name, r.section_title) for r in got.rows] == [("Комната", "")] * 3
    assert (marks(got), got.hidden) == (["9-9/8", "9-9/9"], ())


# --- от слов листа до помещений -------------------------------------------------------------------


def sheet(got: RoomText, zone: tuple[float, float, float, float] | None = None) -> Obj:
    """Санузел 2000×1500 с дверью: на листе он занимает 0…200 пт по ширине и 850…1000 по высоте."""
    return rooms(cut(shell(2000, 1500), GAP), got, [opening("door", GAP, (950, 400))], zone=zone)


def lost(out: Obj) -> list[object]:
    return [x["mark"] for x in cast(list[Obj], out["expl_unplaced"])]


@pytest.mark.parametrize(
    "words",
    [
        [*row(100, "1-5/1", "С/У", area="3,00"), *column(132, 164, 196, 228, flat=6)],
        [*table(100, 1), *row(170, "1-5/1", "С/У", area="3,00"), *row(182, "1-5/2")],
        [*row(100, "1-5/1", "С/У", area="3,00"), *table(112, 6), *row(148, "1-6/4", area="-")],
    ],
    ids=["large-step", "short-group", "no-area"],
)
def test_room_gets_its_row(read: Read, words: list[Token]) -> None:
    """Строка санузла прочитана: название и площадь на месте, сверка сходится, марки таблицы вне
    вида помещениями не становятся."""
    out = sheet(read([word(90, 915, "1-5/1"), *words]), (0.0, 700.0, 400.0, 1000.0))
    (room,) = items(out)
    assert (room["name"], room["expl_area_m2"], room["reasons"]) == ("С/У", 3.0, [])
    assert unplaced(out) == {}


@pytest.mark.parametrize(
    "words",
    [column(100, 140, 180), [*table(100, 6), *column(170, 182)]],
    ids=["even-column", "short-group"],
)
def test_captions_taken_for_rows_are_not_lost_silently(read: Read, words: list[Token]) -> None:
    """Ровный столбец и группа под столбцами таблицы — таблица, даже если это подписи плана. Стоят
    они на виде — строки названы потерянными, вне вида — это экспликация другого этажа."""
    got = read([word(90, 915, "1-1/1"), *words])
    out = sheet(got)
    captions = [t.text for t in words if t.text.startswith("1-5/")]
    assert (out["status"], lost(out)) == ("partial", captions)
    out = sheet(got, (0.0, 700.0, 400.0, 1000.0))
    assert (lost(out), out["expl_absent_rows"]) == ([], len(words) // 3)


# --- слова одной надписи ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "down", "listed"),
    [(775, 0, True), (776, 0, False), (700, 3.5, True), (700, 3.6, False)],
)
def test_area_belongs_to_row(read: Read, x: float, down: float, listed: bool) -> None:
    """Площадь строки — не дальше 250 пт от марки (та кончается на 525) и ниже её не больше чем
    на 0,35 высоты слова."""
    words = [t for t in table(100, 1) if t.text != "9,00"]
    got = read([*words, *(word(x, 100 + 12 * n + down, "9,00") for n in range(3))])
    assert (rows(got), marks(got)) == ((FIRST, []) if listed else ([], FIRST))


def test_marks_of_summary_page_are_cut(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Марок больше предела — сводная ведомость: читаются первые, время листа не растёт."""
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
    raw["room_marks_max"]["value"] = 2
    path = tmp_path / "params.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    words = [word(100, 100 * n, f"1-1/{n}") for n in range(1, 4)]
    monkeypatch.setattr(room_marks, "read_tokens", lambda page: words)
    assert marks(read_rooms(None, load_params(path))) == ["1-1/1", "1-1/2"]


@pytest.mark.parametrize(("x", "title"), [(503, "МОП"), (504, "")])
def test_heading_starts_at_marks(read: Read, x: float, title: str) -> None:
    """Заголовок раздела — от края марок, правее не больше чем на 0,3 высоты слова."""
    got = read([word(x, 85, "МОП"), *table(100, 1)])
    assert {r.section_title for r in got.rows} == {title}


@pytest.mark.parametrize(
    ("second", "number", "found"),
    [
        (word(148, 300, "зона"), word(150, 312, "6,0м²"), (6.0,)),
        (word(149, 300, "зона"), word(150, 312, "6,0м²"), ()),  # просвет между словами
        (word(100, 316, "зона"), word(100, 332, "6,0м²"), (6.0,)),
        (word(100, 317, "зона"), word(100, 332, "6,0м²"), ()),  # шаг строк до 1,6 высоты
        (word(100, 316, "зона"), word(100, 333, "6,0м²"), (None,)),
        (word(145, 300, "зона"), word(145, 312, "6,0м²", 8), (6.0,)),
        (word(145, 300, "зона"), word(145, 312, "6,0м²", 7.9), (None,)),  # степень, а не число
    ],
)
def test_words_of_zone_note(
    read: Read, second: Token, number: Token, found: tuple[float | None, ...]
) -> None:
    """Подпись зоны: «кухонная» стоит в (100, 300) и кончается на 140 пт. Слова одной строки — не
    дальше 0,8 высоты друг от друга: предел 1, из него 0,2 — на неточность рамок."""
    got = read([word(100, 300, "Кухонная"), second, number])
    assert tuple(z.area_m2 for z in got.zones) == found
