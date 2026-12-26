"""cad_walls v1.40: таблицы экспликации и подписи плана в одной полосе листа (синтетика).

Слова заданы рамками, без PDF: кегль 10, поэтому пороги в долях высоты слова считаются в уме.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from cad_walls import room_marks
from cad_walls.params import DEFAULT_PARAMS_PATH, load_params
from cad_walls.room_marks import RoomText, Token, read_rooms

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


FIRST, SECOND = ["1-1/1", "1-1/2", "1-1/3"], ["1-2/1", "1-2/2", "1-2/3"]


def test_marks_between_two_tables_are_rooms(read: Read) -> None:
    """Экспликации над планом и под ним, марки плана — в той же полосе между ними."""
    plan = [word(505, 200, "1-1/1"), word(620, 260, "1-2/2"), word(505, 330, "1-2/3")]
    got = read([*table(100, 1), *plan, *table(400, 2)])
    assert rows(got) == FIRST + SECOND
    assert (marks(got), got.hidden) == (["1-1/1", "1-2/2", "1-2/3"], ())


@pytest.mark.parametrize("between", [True, False], ids=["text", "empty"])
@pytest.mark.parametrize(("step", "listed"), [(30, True), (31, False), (100, False)])
def test_captions_in_column_are_not_a_table(
    read: Read, step: float, listed: bool, between: bool
) -> None:
    """Подписи «марка, название, площадь» столбцом. Сразу одна под другой — не дальше 3 высот слова,
    30 пт; реже таблица не печатается, сколько бы подписей ни стояло и что бы ни было между ними."""
    words = [t for n in range(4) for t in row(100 + step * n, f"1-1/{n + 1}", x=100)]
    if between:
        words += [word(160, 115 + step * n, "2400") for n in range(3)]
    got = read(words)
    names = [f"1-1/{n}" for n in range(1, 5)]
    assert (rows(got), marks(got)) == ((names, []) if listed else ([], names))


def test_captions_between_two_tables(read: Read) -> None:
    captions = [t for n in range(3) for t in row(230 + 40 * n, f"1-2/{n + 1}", "Спальня")]
    got = read([*table(100, 1), *captions, *table(450, 2)])
    assert (rows(got), marks(got)) == (FIRST + SECOND, SECOND)
    assert {r.name for r in got.rows} == {"Комната"}


@pytest.mark.parametrize(("gap", "apart"), [(96, False), (97, True)])
def test_table_breaks_at_eight_steps(read: Read, gap: float, apart: bool) -> None:
    """Шаг строк 12 пт: строки дальше 8 шагов, 96 пт, — уже другая таблица, и марка между ними
    стоит на плане, хотя пустого места там нет."""
    got = read([*table(100, 1), word(600, 170, "9-9/9"), *table(124 + gap, 2)])
    assert rows(got) == FIRST + SECOND
    assert (marks(got), [m.mark for m in got.hidden]) == (
        (["9-9/9"], []) if apart else ([], ["9-9/9"])
    )


@pytest.mark.parametrize(("gap", "listed"), [(30, True), (31, False)])
def test_captions_under_table_after_empty_place(read: Read, gap: float, listed: bool) -> None:
    """Под таблицей пусто больше 3 высот слова: две подписи ниже — план, а не её строки."""
    got = read([*table(100, 1), *table(124 + gap, 2, count=2)])
    lower = ["1-2/1", "1-2/2"]
    assert (rows(got), marks(got)) == ((FIRST + lower, []) if listed else (FIRST, lower))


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
