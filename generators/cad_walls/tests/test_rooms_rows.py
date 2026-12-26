"""cad_walls v1.38: строки экспликации без марки на плане и повтор марки (синтетика)."""

from __future__ import annotations

from typing import cast

import pytest
from shapely.geometry import box

from cad_walls.room_marks import RoomMark, RoomRow, RoomText
from tests.test_rooms import (
    FRAME,
    GAP,
    ONE,
    ROW,
    Obj,
    Pt,
    cut,
    items,
    num,
    opening,
    pair,
    rooms,
    shell,
    text,
    unplaced,
    wall,
)
from tests.test_rooms_open import dashes, note

CLOSET = ("1-1/2", "Кладовая", 2.0)
# Санузел 2000×1500 с дверью 900.
WALLS = cut(shell(2000, 1500), GAP)
ENTRY = [opening("door", GAP)]


def lost(out: Obj) -> list[str]:
    return [str(row["mark"]) for row in cast(list[Obj], out["expl_unplaced"])]


def at(mark: str, x: float, y: float) -> RoomMark:
    return RoomMark(mark, x / FRAME.k, FRAME.oy - y / FRAME.k)


# --- строки без марки ----------------------------------------------------------------------------


def test_row_without_mark_is_reported() -> None:
    """Марки 1-1/2 на плане нет: помещения с контуром в порядке, но блок неполон."""
    out = rooms(WALLS, text(ONE, ROW, CLOSET), ENTRY)
    assert (items(out)[0]["status"], unplaced(out)) == ("ok", {})
    assert out["expl_unplaced"] == [
        {"mark": "1-1/2", "name": "Кладовая", "section_title": "Раздел", "expl_area_m2": 2.0}
    ]
    assert (out["status"], out["marks_total"], out["expl_absent_rows"]) == ("partial", 1, 0)
    assert out["message"] == (
        "помещений 1, проверить 0; марок без замкнутого контура: 0; "
        "строк экспликации без марки на плане: 1"
    )


def test_rows_of_flats_not_on_view_are_only_counted() -> None:
    """Экспликация общая на несколько листов: ни одной марки квартиры 2-1 и блока 1-2 здесь нет."""
    rows = (ROW, ("2-1/1", "Санузел", 3.0), ("2-1/2", "Кухня", 9.0), ("1-2.1", "Тамбур", 4.0))
    out = rooms(WALLS, text(ONE, *rows), ENTRY)
    assert (out["status"], out["message"]) == ("ok", "")
    assert (out["expl_unplaced"], out["expl_absent_rows"]) == ([], 3)


def test_row_of_mark_without_contour_is_not_lost() -> None:
    """Марка на плане есть, контура нет: помещение уже названо в `marks_unplaced`."""
    out = rooms(cut(shell(2000, 1500), box(-100, -100, 2100, 0)), text(ONE, ROW))
    assert (unplaced(out), out["expl_unplaced"]) == ({"1-1/1": "not_closed"}, [])


def test_mark_out_of_view_does_not_lose_its_row() -> None:
    """Второй вид листа: его помещения названы марками `outside_view`, а не потерянными строками."""
    words = text({**ONE, "1-1/2": (9000, 9000)}, ROW, CLOSET)
    out = rooms(cut(shell(2000, 1500)), words, zone=(0, 700, 400, 1000))
    assert (unplaced(out), out["expl_unplaced"]) == ({"1-1/2": "outside_view"}, [])


def test_mark_taken_by_table_frame_still_shows_its_flat() -> None:
    """Марка плана попала в рамку таблицы: её строка и строки её квартиры — потерянные."""
    rows = (ROW, ("3-1/1", "Санузел", 3.0), ("3-1/2", "Кухня", 9.0))
    base = text(ONE, *rows)
    out = rooms(
        cut(shell(2000, 1500)), RoomText(base.marks, base.rows, (), (at("3-1/1", 5000, 800),))
    )
    assert (lost(out), out["expl_absent_rows"]) == (["3-1/1", "3-1/2"], 0)
    # та же марка вне вида ничего о виде не говорит
    away = RoomText(base.marks, base.rows, (), (at("3-1/1", 9000, 9000),))
    out = rooms(cut(shell(2000, 1500)), away, zone=(0, 700, 400, 1000))
    assert (lost(out), out["expl_absent_rows"]) == ([], 2)


@pytest.mark.parametrize(
    ("owner", "kitchens", "found"),
    [
        ("Гостиная", ["Кухня-ниша"], []),  # зона найдена: это и есть кухня без марки
        ("Гостиная", ["Кухня-ниша", "Кухня"], ["1-1/3"]),  # зона одна, кухонь две
        ("Кухня-гостиная", ["Кухня-ниша"], ["1-1/2"]),  # зона принадлежит кухне с маркой
    ],
)
def test_kitchen_found_as_zone_is_not_lost(
    owner: str, kitchens: list[str], found: list[str]
) -> None:
    rows = [("1-1/1", owner, 15.0)]
    rows += [(f"1-1/{n}", name, 6.0) for n, name in enumerate(kitchens, start=2)]
    out = rooms(
        cut(shell(5000, 3000)),
        text({"1-1/1": (900, 1500)}, *rows, zones=[note(4000, 1500, 6.0)]),
        ink=dashes((3000, 0), (3000, 3000)),
    )
    assert [x["kind"] for x in items(out)] == ["room", "kitchen_zone"]
    assert lost(out) == found


def test_kitchen_without_zone_is_lost() -> None:
    out = rooms(cut(shell(2000, 1500)), text(ONE, ROW, ("1-1/2", "Кухня-ниша", 6.0)))
    assert lost(out) == ["1-1/2"]


def test_faces_without_mark_are_counted() -> None:
    """Из трёх замкнутых граней марка в одной; место снаружи стен гранью не считается."""
    walls, places = pair(2000, 4000)
    walls[:1] = [*WALLS, wall("c", shell(1000, 1500, y=1600))]
    out = rooms(walls, text({"1-1/1": places["left"]}, ROW), ENTRY)
    assert (out["faces_unmarked"], len(items(out)), out["status"]) == (2, 1, "ok")


def test_unknown_is_not_zero() -> None:
    """Блок не построен: числа строк и граней неизвестны."""
    for out in (rooms(cut(shell(2000, 1500)), RoomText()), rooms([], text(ONE, ROW))):
        assert out["expl_unplaced"] == []
        assert (out["expl_absent_rows"], out["faces_unmarked"]) == (None, None)
        assert out["steps_skipped"] is None


# --- повтор марки ---------------------------------------------------------------------------------


def twice(first: Pt, second: Pt, *rows: tuple[str, float]) -> RoomText:
    """Одна марка 1-1.1 в двух местах и её строки экспликации."""
    marks = (at("1-1.1", *first), at("1-1.1", *second))
    return RoomText(marks, tuple(RoomRow("1-1.1", name, "", area) for name, area in rows))


@pytest.mark.parametrize("turned", [False, True])
def test_row_goes_to_room_with_contour(turned: bool) -> None:
    """Помещение 3 м² и та же марка без контура: санузел — у помещения, зал — у второй марки."""
    rows = [("Зал", 14.09), ("Санузел", 3.0)]
    out = rooms(WALLS, twice((1000, 800), (6000, 800), *(rows[::-1] if turned else rows)), ENTRY)
    (room,) = items(out)
    assert (room["name"], room["reasons"]) == ("Санузел", [])
    (other,) = cast(list[Obj], out["marks_unplaced"])
    assert (other["name"], other["reason"], out["expl_unplaced"]) == ("Зал", "not_closed", [])


def test_only_row_stays_in_view() -> None:
    """Строка одна, та же марка есть вне вида: расхождение площади не прячется отдачей строки ей."""
    words = twice((1000, 800), (9000, 9000), ("Санузел", 1.0))
    out = rooms(WALLS, words, ENTRY, zone=(0, 700, 400, 1000))
    (room,) = items(out)
    assert (room["name"], room["reasons"], unplaced(out)) == ("Санузел", ["area_mismatch"], {})


def test_area_of_open_face_is_not_used() -> None:
    """Место снаружи стен — не помещение: его 11,8 м² ближе к строке, но строку не выбирают."""
    out = rooms(WALLS, twice((1000, 800), (2600, 800), ("Терраса", 12.0)), ENTRY)
    (room,) = items(out)
    assert (room["name"], room["reasons"]) == ("Терраса", ["area_mismatch"])
    assert unplaced(out) == {"1-1.1": "not_closed"}


def test_room_without_row_of_repeated_mark_is_check() -> None:
    """Два помещения с одной маркой, строка одна: второе безымянно — на проверку."""
    walls, places = pair(2000, 4000)
    out = rooms(walls, twice(places["left"], places["right"], ("Санузел", 3.0)))
    # стены в этой фикстуре сплошные: у обоих не найден вход
    assert [(r["name"], r["reasons"]) for r in items(out)] == [
        ("Санузел", ["no_opening"]),
        ("", ["area_unverified", "mark_duplicate", "no_opening"]),
    ]
    # марки нет в экспликации вовсе — повтор ни о чём не говорит
    out = rooms(walls, twice(places["left"], places["right"]))
    assert [r["reasons"] for r in items(out)] == [["area_unverified", "no_opening"]] * 2


def test_two_labels_in_one_room_need_one_row() -> None:
    """Марка напечатана дважды в одном помещении: строка одна, сомнения нет."""
    out = rooms(WALLS, twice((1500, 800), (500, 800), ("Санузел", 3.0)), ENTRY)
    (room,) = items(out)
    assert (room["name"], room["reasons"], out["status"]) == ("Санузел", [], "ok")
    assert num(room, "expl_area_m2") == 3.0
