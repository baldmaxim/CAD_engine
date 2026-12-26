"""cad_walls v1.38: марки помещений и экспликация из текста PDF (синтетические страницы)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from cad_walls.params import load_params
from cad_walls.room_marks import RoomRow, RoomText, read_rooms
from cad_walls.room_rows import assign_rows
from tests import synth

P = load_params(None)
Word = tuple[float, float, str]
MUPDF: Any = pymupdf  # у PyMuPDF нет аннотаций
FONT: Any = synth.FONT
# Экспликация: марка, название, площадь; шаг строк 16 пт при высоте текста 8.
TABLE: tuple[Word, ...] = (
    (500, 84, "Экспликация помещений"),
    (500, 100, "Квартира 1"),
    (500, 116, "1-1/1"),
    (560, 116, "Прихожая"),
    (700, 116, "6,25"),
    (500, 132, "1-1/2"),
    (560, 132, "Кухня-столовая"),
    (700, 132, "20,05"),
    (500, 148, "1-1/3"),
    (560, 148, "Санузел"),
    (700, 148, "3.40"),
    (500, 164, "МОП"),
    (500, 180, "1-1.1"),
    (560, 180, "Помещение уборочного"),
    (700, 180, "4,00"),
    (560, 188, "инвентаря"),
    (500, 204, "1-1-2"),
    (560, 204, "Коридор"),
    (700, 204, "12,30"),
)


# Степень из «м²» отдельным знаком: x, y, текст; кегль — INDEX_SIZE.
IDX: Word = (122.5, 306.5, "2")
INDEX_SIZE = 5


def read(tmp_path: Path, words: Sequence[Word], rotate: int = 0) -> RoomText:
    doc = MUPDF.open()
    page = doc.new_page(width=900, height=500)
    for word in words:
        x, y, value = word
        writer = MUPDF.TextWriter(page.rect)
        writer.append((x, y), value, font=FONT, fontsize=INDEX_SIZE if word is IDX else 8)
        # цвет разный у соседних надписей: каждая — свой фрагмент текста
        writer.write_text(page, color=(0, 0, 0) if len(value) % 2 else (0.1, 0, 0))
    page.set_rotation(rotate)
    path = tmp_path / "page.pdf"
    doc.save(str(path))
    doc.close()
    with MUPDF.open(str(path)) as saved:
        return read_rooms(saved[0], P)


def test_table_rows_sections_and_wrapped_name(tmp_path: Path) -> None:
    got = read(tmp_path, TABLE)
    assert got.marks == ()
    assert got.rows == (
        RoomRow("1-1/1", "Прихожая", "Квартира 1", 6.25),
        RoomRow("1-1/2", "Кухня-столовая", "Квартира 1", 20.05),
        RoomRow("1-1/3", "Санузел", "Квартира 1", 3.4),
        RoomRow("1-1.1", "Помещение уборочного инвентаря", "МОП", 4.0),
        RoomRow("1-1-2", "Коридор", "МОП", 12.3),
    )


@pytest.mark.parametrize("mark", ["1-2/3", "11-12/13", "1-2.10", "1-2-3"])
def test_plan_mark_kinds(tmp_path: Path, mark: str) -> None:
    got = read(tmp_path, [*TABLE, (100, 300, mark)])
    assert [m.mark for m in got.marks] == [mark]
    assert got.marks[0].x_pt == pytest.approx(100 + FONT.text_length(mark, 8) / 2, abs=1)
    assert len(got.rows) == 5


@pytest.mark.parametrize("word", ["1200", "2,50", "1-2", "26-12-2026", "EI-60/1", "1-2/3а"])
def test_other_text_is_not_a_mark(tmp_path: Path, word: str) -> None:
    assert read(tmp_path, [(100, 300, word)]).marks == ()


def test_single_line_on_plan_is_not_a_table(tmp_path: Path) -> None:
    """Марка с названием и площадью на самом плане — марка, а не экспликация."""
    got = read(tmp_path, [(100, 300, "1-1/1"), (140, 300, "Санузел"), (200, 300, "3,40")])
    assert ([m.mark for m in got.marks], got.rows) == (["1-1/1"], ())


def test_plan_mark_inside_table_frame_is_kept_apart(tmp_path: Path) -> None:
    """Марка плана, попавшая в рамку таблицы, помещением не становится, но и не теряется: по ней
    видно, что её квартира на листе есть."""
    got = read(tmp_path, [*TABLE, (640, 140, "9-9/9"), (100, 300, "1-1/1")])
    assert [m.mark for m in got.marks] == ["1-1/1"]
    assert [m.mark for m in got.hidden] == ["9-9/9"]
    assert read(tmp_path, TABLE).hidden == ()


def test_adjacent_marks_are_read_apart(tmp_path: Path) -> None:
    """Две надписи вплотную PyMuPDF отдаёт одним словом; фрагменты текста у них разные."""
    step = FONT.text_length("1-3.10", 8)
    got = read(tmp_path, [(100, 300, "1-3.10"), (100 + step, 300, "11-3.14")])
    assert sorted(m.mark for m in got.marks) == ["1-3.10", "11-3.14"]


def test_rotated_page_uses_displayed_coordinates(tmp_path: Path) -> None:
    (mark,) = read(tmp_path, [(100, 300, "1-1/1")], rotate=90).marks
    # страница 900×500, повёрнутая на 90°: x' = 500 - y, y' = x
    assert mark.x_pt == pytest.approx(500 - 297, abs=2)
    assert mark.y_pt == pytest.approx(100 + FONT.text_length("1-1/1", 8) / 2, abs=1)


def test_assign_rows() -> None:
    small, big = RoomRow("1-1.1", "Санузел", "", 3.0), RoomRow("1-1.1", "Зал", "", 30.0)
    assert assign_rows([31.0, 2.9], [small, big], P) == [(big, False), (small, False)]
    # одно помещение, две строки: берётся ближняя по площади
    assert assign_rows([2.9], [big, small], P) == [(small, False)]
    # помещений больше, чем строк: лишнее без названия, и это видно
    assert assign_rows([2.9, 30.0, 8.0], [small, big], P)[2] == (None, True)
    assert assign_rows([None], [small], P) == [(small, False)]
    assert assign_rows([5.0], [], P) == [(None, False)]
    many = [RoomRow("1-1.1", str(n), "", float(n)) for n in range(1, 9)]
    assert assign_rows([4.1, 7.0], many, P) == [(many[3], True), (many[6], True)]
    # до шести строк на марку сравниваются все расклады, и сомнения нет
    assert assign_rows([4.1], many[:6], P) == [(many[3], False)]
    assert assign_rows([4.1], many[:7], P) == [(many[3], True)]


@pytest.mark.parametrize("turned", [False, True])
def test_assign_rows_serves_closed_rooms_first(turned: bool) -> None:
    """Площадь помещения без контура неизвестна: на выбор строки соседа она не влияет."""
    niche, hall = RoomRow("7-3/2", "Кухня-ниша", "", 5.57), RoomRow("7-3/2", "Зал", "", 14.09)
    rows = [hall, niche] if turned else [niche, hall]
    for area in (5.2, 5.56, 5.57, 5.6, 5.9):
        assert assign_rows([area, None], rows, P) == [(niche, False), (hall, False)]
        assert assign_rows([None, area], rows, P) == [(hall, False), (niche, False)]
    # строка одна — она у помещения с контуром, даже если площадь не сходится
    for area in (3.0, 10.0):
        assert assign_rows([None, area], [niche], P) == [(None, True), (niche, False)]
    # какая из двух строк досталась марке без контура — неизвестно
    assert assign_rows([None], [niche, hall], P) == [(niche, True)]


@pytest.mark.parametrize(
    ("words", "area", "rounding"),
    [
        ([(100, 300, "Кухонная зона 6.0 м²")], 6.0, 0.05),
        (
            [(100, 300, "Кухонная"), (141, 300, "зона"), (100, 310, "6,25"), (120, 310, "м²")],
            6.25,
            0.005,
        ),
        ([(100, 300, "кухонная"), (100, 310, "зона"), (100, 320, "6 м²")], 6.0, 0.5),
        ([(100, 300, "Кухонная зона")], None, 0.0),
        # степень — отдельный знак меньшего кегля, поднятый над строкой
        (
            [(100, 300, "Кухонная"), (141, 300, "зона"), (101, 309, "8,4"), (116, 309, "м"), IDX],
            8.4,
            0.05,
        ),
        # то же, число под вторым словом
        (
            [(80, 300, "Кухонная"), (121, 300, "зона"), (105, 309, "12"), (116, 309, "м"), IDX],
            12.0,
            0.5,
        ),
        # числа в подписи нет: степень им не становится
        ([(100, 300, "Кухонная"), (141, 300, "зона"), (116, 309, "м"), IDX], None, 0.0),
        # число без единицы — размер, а не площадь
        ([(100, 300, "Кухонная"), (141, 300, "зона"), (101, 309, "900")], None, 0.0),
    ],
    ids=[
        "line",
        "wrapped",
        "column",
        "no-number",
        "index",
        "index-under-words",
        "index-only",
        "no-unit",
    ],
)
def test_kitchen_zone_note(
    tmp_path: Path, words: Sequence[Word], area: float | None, rounding: float
) -> None:
    (got,) = read(tmp_path, words).zones
    assert (got.area_m2, got.rounding_m2) == (area, pytest.approx(rounding))
    assert 80 < got.x_pt < 220
    assert 290 < got.y_pt < 325


def test_other_zone_text_is_not_a_note(tmp_path: Path) -> None:
    words = [(100, 300, "Кухонная"), (300, 300, "зона"), (100, 400, "Входная зона 6.0 м²")]
    assert read(tmp_path, words).zones == ()
