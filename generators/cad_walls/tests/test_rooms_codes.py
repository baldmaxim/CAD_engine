"""cad_walls v1.40: чего блок `rooms` не построил и что не с чем сверить (синтетика)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from shapely.geometry import box

from cad_walls.room_marks import RoomMark, RoomRow, RoomText
from tests.test_rooms import (
    GAP,
    ONE,
    ROW,
    Obj,
    Pt,
    cut,
    gates,
    items,
    num,
    opening,
    rooms,
    shell,
    stroke,
    text,
    wall,
)
from tests.test_rooms_open import dashes, note, sides

DOOR = opening("door", GAP, (950, 400))
WALLS = cut(shell(2000, 1500), GAP)
VIEW = (0.0, 700.0, 400.0, 1000.0)


def head(out: Obj) -> tuple[object, ...]:
    return out["status"], out["marks_total"], items(out), out["steps_skipped"]


# --- нечего считать и не построено ------------------------------------------------------------


@pytest.mark.parametrize("zone", [None, VIEW], ids=["sheet", "view"])
def test_rows_without_marks_are_missing(zone: tuple[float, float, float, float] | None) -> None:
    """Экспликация прочитана, марок на виде нет: этаж есть, а помещений не построено."""
    rows = RoomText((), (RoomRow("1-1/1", "Санузел", "", 3.0), RoomRow("1-1/2", "Зал", "", 9.0)))
    out = rooms(WALLS, rows, [DOOR], zone=zone)
    assert head(out) == ("missing", 0, [], None)
    assert out["message"] == (
        "на листе есть экспликация (строк 2), а марок помещений на виде нет: помещения не построены"
    )


@pytest.mark.parametrize("marks", [(), (RoomMark("0-0", 900.0, 100.0),)], ids=["none", "legend"])
def test_sheet_without_marks_and_rows_is_not_floor(marks: Sequence[RoomMark]) -> None:
    """Ни марок, ни экспликации; образец из условных обозначений вне вида маркой не считается."""
    out = rooms(WALLS, RoomText(tuple(marks)), [DOOR], zone=VIEW)
    assert head(out) == ("not_floor", 0, [], None)
    assert out["message"] == "на виде нет марок помещений"


def test_marks_outside_view_are_named_not_missing() -> None:
    """Марка со строкой стоит вне вида: лист неполон, и видно, какая это марка."""
    out = rooms(WALLS, text({"1-1/1": (9000, 9000)}, ROW), [DOOR], zone=VIEW)
    assert head(out) == ("partial", 1, [], 0)


# --- сверить не с чем -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "expl", "reasons"),
    [
        ([ROW], 3.0, []),
        ([], None, ["area_unverified"]),  # строки нет
        ([("1-1/2", "Зал", 3.0)], None, ["area_unverified"]),  # строка чужая
        ([("1-1/1", "Санузел", 0.0)], 0.0, ["area_unverified"]),  # в строке нет площади
        ([("1-1/1", "Санузел", 9.0)], 9.0, ["area_mismatch"]),
    ],
    ids=["same", "no-row", "other-row", "zero", "mismatch"],
)
def test_room_without_explication_area_is_check(
    rows: Sequence[tuple[str, str, float]], expl: float | None, reasons: list[str]
) -> None:
    """Площадь сверить не с чем — помещение на проверку; контур от этого не меняется."""
    (room,) = items(rooms(WALLS, text(ONE, *rows), [DOOR]))
    assert (room["reasons"], room["expl_area_m2"]) == (reasons, expl)
    assert room["status"] == ("check" if reasons else "ok")
    assert (num(room, "area_mm2"), gates(room)) == (3_000_000, [("door", "o1", 900.0)])


@pytest.mark.parametrize(
    ("label", "reasons"), [(6.0, []), (None, ["area_unverified"]), (9.0, ["area_mismatch"])]
)
def test_kitchen_zone_is_checked_by_its_label(label: float | None, reasons: list[str]) -> None:
    """У кухонной зоны строки экспликации нет по определению, её сверяют с числом подписи; числа
    нет — сверить не с чем."""
    out = rooms(
        cut(shell(5000, 3000)),
        text({"1-1/1": (900, 1500)}, zones=[note(4000, 1500, label)]),
        ink=dashes((3000, 0), (3000, 3000)),
    )
    room, zone = items(out)
    # стены сплошные: у комнаты входа нет, у зоны внутри неё вход — граница без стены
    assert (room["kind"], room["reasons"]) == ("room", ["area_unverified", "no_opening"])
    assert (sides(zone), zone["openings"]) == ([3000], [])
    assert (zone["kind"], zone["zone_label_m2"], zone["reasons"]) == (
        "kitchen_zone",
        label,
        reasons,
    )
    assert zone["status"] == ("check" if reasons else "ok")


# --- войти неоткуда ---------------------------------------------------------------------------


def test_room_without_entry_is_check() -> None:
    """Замкнутый контур без проёма: дверь потеряна, завод по ней не вычтен."""
    (room,) = items(rooms(cut(shell(2000, 1500)), text(ONE, ROW)))
    assert (room["status"], room["reasons"]) == ("check", ["no_opening"])
    assert (room["openings"], room["open_edges"], num(room, "area_mm2")) == ([], [], 3_000_000)


def test_any_way_in_is_enough() -> None:
    """Проём или граница без стены: и то и другое — вход, замечания нет."""
    (room,) = items(rooms(WALLS, text(ONE, ROW), [opening("gap", GAP, handle=None)]))
    assert (gates(room), room["reasons"]) == ([("gap", "o1", 900.0)], ["gap_unknown"])
    marks: dict[str, Pt] = {"1-1/1": (1000, 1500), "1-1/2": (4000, 700)}
    words = text(marks, ("1-1/1", "Комната", 9.0), ("1-1/2", "Кухня-ниша", 6.0))
    pair = items(rooms(cut(shell(5000, 3000)), words, ink=[stroke((3000, 0), (3000, 3000))]))
    assert [(sides(r), r["openings"], r["reasons"]) for r in pair] == [([3000], [], [])] * 2


def test_door_of_next_room_is_not_an_entry() -> None:
    """Дверь есть, но у соседней комнаты: у этой входа нет."""
    walls = [*WALLS, wall("next", box(2100, -100, 5200, 1600).difference(box(2200, 0, 5100, 1500)))]
    marks: dict[str, Pt] = {**ONE, "1-1/2": (3000, 800)}
    out = rooms(walls, text(marks, ROW, ("1-1/2", "Зал", 4.35)), [DOOR])
    assert [(r["mark"], r["reasons"]) for r in items(out)] == [
        ("1-1/1", []),
        ("1-1/2", ["no_opening"]),
    ]
