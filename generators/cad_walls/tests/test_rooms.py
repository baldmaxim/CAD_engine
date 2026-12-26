"""cad_walls v1.38: помещения листа — блок `rooms` (синтетика, размеры посчитаны руками)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import pytest
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls.constructions import Construction
from cad_walls.dxfin import Door
from cad_walls.levels import Frame
from cad_walls.openings import Opening
from cad_walls.params import load_params
from cad_walls.room_ink import Ink
from cad_walls.room_marks import RoomMark, RoomRow, RoomText, ZoneNote
from cad_walls.rooms import RoomInput, build_rooms

P = load_params(None)
# Кадр синтетики: 1 пт = 10 мм, начало — левый нижний угол листа 1000×1000 пт.
FRAME = Frame(0.0, 1000.0, 10.0)
Obj = dict[str, object]
Pt = tuple[float, float]
# Обводка: x0, y0, x1, y1 в мм, оттенок (0 — чёрный), толщина в пт, пунктир, длина фигуры в мм.
Stroke = tuple[float, float, float, float, float, float, bool, float]


def wall(name: str, poly: BaseGeometry, kind: str = "masonry") -> Construction:
    assert isinstance(poly, Polygon)
    family = "masonry" if kind == "masonry" else "monolith"
    return Construction(name, kind, family, poly, [], 100.0, 100.0, poly.length / 2)


def shell(w: float, h: float, t: float = 100.0, x: float = 0.0, y: float = 0.0) -> Polygon:
    """Кольцо стен толщиной `t` вокруг помещения `w`×`h` с левым нижним углом (x, y)."""
    out = box(x - t, y - t, x + w + t, y + h + t).difference(box(x, y, x + w, y + h))
    assert isinstance(out, Polygon)
    return out


def cut(poly: Polygon, *holes: BaseGeometry) -> list[Construction]:
    """Стены после вырезания проёмов."""
    rest: BaseGeometry = poly
    for hole in holes:
        rest = rest.difference(hole)
    parts = [rest] if isinstance(rest, Polygon) else list(getattr(rest, "geoms", []))
    return [wall(f"w{n}", g) for n, g in enumerate(parts, start=1)]


def stroke(a: Pt, b: Pt, shade: float = 0.0, width: float = 0.24, dashed: bool = False) -> Stroke:
    return (*a, *b, shade, width, dashed, math.dist(a, b))


def text(
    marks: dict[str, Pt], *rows: tuple[str, str, float], zones: Sequence[ZoneNote] = ()
) -> RoomText:
    """Марки в мм вида и строки экспликации (марка, название, площадь м²)."""
    return RoomText(
        tuple(RoomMark(m, x / FRAME.k, FRAME.oy - y / FRAME.k) for m, (x, y) in marks.items()),
        tuple(RoomRow(m, name, "Раздел", area) for m, name, area in rows),
        tuple(zones),
    )


def door(center: Pt, size: float = 900.0, void: Polygon | None = None, handle: str = "D1") -> Door:
    return Door("B1", handle, center, size, size, void)


def opening(
    kind: str,
    lintel: Polygon | None,
    center: Pt = (0.0, 0.0),
    width: float = 900.0,
    status: str = "ok",
    name: str = "o1",
    handle: str | None = "D1",
) -> tuple[Opening, Polygon | None]:
    return (
        Opening(name, kind, status, None, [], width, "gap", 100.0, None, handle, center),
        lintel,
    )


def rooms(
    walls: Sequence[Construction],
    words: RoomText,
    openings: Sequence[tuple[Opening, Polygon | None]] = (),
    doors: Sequence[Door] = (),
    frames: Sequence[Construction] = (),
    insulation: BaseGeometry | None = None,
    glazing: Sequence[BaseGeometry] = (),
    ink: Sequence[Stroke] = (),
    zone: tuple[float, float, float, float] | None = None,
) -> Obj:
    return build_rooms(
        RoomInput(
            walls,
            frames,
            insulation if insulation is not None else Polygon(),
            glazing,
            [o for o, _ in openings],
            {o.id: lintel for o, lintel in openings if lintel is not None},
            doors,
            words,
            FRAME,
            zone,
            lambda: Ink.of(ink),
        ),
        P,
    )


def items(out: Obj) -> list[Obj]:
    return cast(list[Obj], out["items"])


def unplaced(out: Obj) -> dict[str, str]:
    return {str(x["mark"]): str(x["reason"]) for x in cast(list[Obj], out["marks_unplaced"])}


def num(item: Obj, key: str) -> float:
    return float(cast(float, item[key]))


def gates(item: Obj) -> list[tuple[str, object, float]]:
    return [
        (str(o["kind"]), o["opening_id"], float(cast(float, o["width_mm"])))
        for o in cast(list[Obj], item["openings"])
    ]


ONE = {"1-1/1": (1000.0, 800.0)}
ROW = ("1-1/1", "Санузел", 3.0)
# Дверь 900 в нижней стене помещения 2000×1500 и её перемычка на толщину стены.
GAP = box(500, -100, 1400, 0)


def test_room_with_door() -> None:
    out = rooms(cut(shell(2000, 1500), GAP), text(ONE, ROW), [opening("door", GAP, (950, 400))])
    assert (out["status"], out["message"], out["marks_total"]) == ("ok", "", 1)
    (room,) = items(out)
    assert (room["id"], room["mark"], room["name"]) == ("r001", "1-1/1", "Санузел")
    assert (room["section_title"], room["expl_area_m2"]) == ("Раздел", 3.0)
    assert (room["status"], room["reasons"], room["kind"]) == ("ok", [], "room")
    assert (num(room, "area_mm2"), num(room, "perimeter_mm")) == (3_000_000, 7000)
    assert (room["holes"], room["holes_perimeter_mm"], room["open_edges"]) == ([], 0, [])
    assert room["zone_label_m2"] is None
    assert room["mark_mm"] == [1000.0, 800.0]
    assert gates(room) == [("door", "o1", 900.0)]
    line = cast(list[Obj], room["openings"])[0]["line"]
    assert sorted(cast(list[list[float]], line)) == [[500.0, 0.0], [1400.0, 0.0]]
    # контур без повтора первой точки
    assert sorted(cast(list[list[float]], room["shell"])) == [
        [0, 0],
        [0, 1500],
        [2000, 0],
        [2000, 1500],
    ]
    assert room["wall_ids"] == ["w1"]


def test_door_block_without_opening_closes_by_wall_ends() -> None:
    """Дверь без разрыва стены (`no_data`): проём берётся по торцам стены рядом с блоком."""
    lost = opening("door", None, (950, -500), 1200, "no_data")
    out = rooms(cut(shell(2000, 1500), GAP), text(ONE, ROW), [lost], [door((950, -500))])
    (room,) = items(out)
    assert (room["status"], num(room, "area_mm2")) == ("ok", 3_000_000)
    assert gates(room) == [("door", "o1", 900.0)]


def test_lintel_in_wrong_wall_is_replaced() -> None:
    """Перемычка легла вдоль соседней стены: проём ищется заново у блока двери."""
    wrong = box(0, 1400, 900, 1500)
    side = box(-100, 500, 0, 1400)
    out = rooms(
        cut(shell(2000, 1500), side),
        text(ONE, ROW),
        [opening("door", wrong, (400, 950))],
        [door((400, 950))],
    )
    (room,) = items(out)
    assert (num(room, "area_mm2"), num(room, "perimeter_mm")) == (3_000_000, 7000)
    assert gates(room) == [("door", "o1", 900.0)]


def test_jamb_faces_win_over_lintel() -> None:
    """Грани откосов из блока двери точнее перемычки, взятой в другой стене."""
    block = Door(
        "B1",
        "D1",
        (950, 400),
        900,
        900,
        None,
        (((500.0, -100.0), (500.0, 0.0)), ((1400.0, -100.0), (1400.0, 0.0))),
    )
    far = box(5000, 0, 5900, 100)
    out = rooms(
        cut(shell(2000, 1500), GAP), text(ONE, ROW), [opening("door", far, (950, 400))], [block]
    )
    assert gates(items(out)[0]) == [("door", "o1", 900.0)]


@pytest.mark.parametrize("angle", [0.0, 27.0, 45.0, 90.0, 133.0])
def test_rotated_section(angle: float) -> None:
    """Поворот не меняет ни площадь, ни завод: затвор стоит в плоскости граней стены."""

    def turn(g: BaseGeometry) -> BaseGeometry:
        return affinity.rotate(g, angle, origin=(1000, 750))

    walls = [wall(c.id, turn(c.polygon)) for c in cut(shell(2000, 1500), GAP)]
    lintel = turn(GAP)
    assert isinstance(lintel, Polygon)
    out = rooms(walls, text(ONE, ROW), [opening("door", lintel)])
    (room,) = items(out)
    assert room["status"] == "ok"
    assert num(room, "area_mm2") == pytest.approx(3_000_000, rel=1e-4)
    assert num(room, "perimeter_mm") == pytest.approx(7000, abs=2)
    assert gates(room)[0][2] == pytest.approx(900, abs=1)


def test_column_duct_and_insulation_are_obstacles() -> None:
    """Колонна в углу, короб каркаса и утеплитель вычитаются; колонна посреди — отверстие."""
    corner = wall("k1", box(0, 0, 300, 300), "monolith_column")
    middle = wall("k2", box(1200, 700, 1400, 900), "monolith_column")
    duct = wall("f1", box(1700, 1200, 2000, 1500))
    lining = box(0, 1450, 1700, 1500)
    out = rooms(
        [*cut(shell(2000, 1500)), corner, middle],
        text({"1-1/1": (900.0, 500.0)}),
        frames=[duct],
        insulation=lining,
    )
    (room,) = items(out)
    area = 3_000_000 - 90_000 - 40_000 - 90_000 - 1700 * 50
    assert num(room, "area_mm2") == area
    # габарит контура 2000×1450: потолок опущен утеплителем, вырезы углов периметр не меняют
    assert num(room, "perimeter_mm") == 6900
    assert (len(cast(list[object], room["holes"])), num(room, "holes_perimeter_mm")) == (1, 800)
    assert room["wall_ids"] == ["f1", "k1", "k2", "w1"]


def test_narrow_slot_is_not_floor() -> None:
    """Щель 60 мм между колонной и стеной в площадь и периметр не входит."""
    column = wall("k1", box(60, 0, 360, 300), "monolith_column")
    out = rooms([*cut(shell(2000, 1500)), column], text(ONE))
    (room,) = items(out)
    assert num(room, "area_mm2") == 3_000_000 - 360 * 300
    assert num(room, "perimeter_mm") == 7000


def test_glazing_layer_closes_room_and_window_is_not_opening() -> None:
    """Остекление — препятствие; окно в проёмы помещения не попадает."""
    side = box(2000, 0, 2100, 1500)
    pane = box(2020, 0, 2080, 1500)
    out = rooms(
        cut(shell(2000, 1500), side),
        text(ONE, ("1-1/1", "Санузел", 3.03)),
        [opening("window", side, width=1500, handle=None)],
        glazing=[pane],
    )
    (room,) = items(out)
    assert (num(room, "area_mm2"), room["reasons"]) == (2020 * 1500, ["no_opening"])
    assert room["openings"] == []


def test_facade_from_pdf_strokes() -> None:
    """Витража нет в слоях: помещение закрывают две параллельные обводки PDF; одиночная — нет."""
    side = box(2000, 0, 2100, 1500)
    inner, outer = (stroke((x, -100), (x, 1600)) for x in (2020, 2170))
    walls = cut(shell(2000, 1500), side)
    words = text(ONE, ("1-1/1", "Санузел", 3.03))
    both = rooms(walls, words, ink=[inner, outer])
    (room,) = items(both)
    assert num(room, "area_mm2") == pytest.approx(2019 * 1500, rel=1e-3)
    assert room["reasons"] == ["no_opening"]
    one = rooms(walls, words, ink=[inner])
    assert (items(one), unplaced(one)) == ([], {"1-1/1": "not_closed"})


def test_window_without_glazing_is_a_guess() -> None:
    """Остекления нет нигде: контур закрывает линия окна — `check`, но не проём."""
    side = box(2000, 0, 2100, 1500)
    out = rooms(
        cut(shell(2000, 1500), side),
        text(ONE, ("1-1/1", "Санузел", 3.15)),
        [opening("window", side, width=1500, handle=None)],
    )
    (room,) = items(out)
    assert (room["reasons"], room["openings"]) == (["gap_unknown", "no_opening"], [])
    assert num(room, "area_mm2") == pytest.approx(2100 * 1500, rel=2e-3)


def test_named_gap_is_deducted_and_checked() -> None:
    out = rooms(cut(shell(2000, 1500), GAP), text(ONE, ROW), [opening("gap", GAP, handle=None)])
    (room,) = items(out)
    assert (out["status"], room["status"], room["reasons"]) == ("partial", "check", ["gap_unknown"])
    assert gates(room) == [("gap", "o1", 900.0)]


def test_unnamed_gap_is_closed_with_check() -> None:
    """Проёма нет среди найденных: просвет закрывается безымянным затвором."""
    out = rooms(cut(shell(2000, 1500), GAP), text(ONE, ROW))
    (room,) = items(out)
    assert (room["status"], num(room, "area_mm2")) == ("check", 3_000_000)
    assert gates(room) == [("gap", None, 900.0)]


def test_unnamed_gap_does_not_split_two_marks() -> None:
    """Открытая граница между двумя помещениями (кухня-ниша) просветом не закрывается."""
    walls = cut(shell(4000, 1500))
    walls += [wall("p1", box(2000, 0, 2100, 300)), wall("p2", box(2000, 1200, 2100, 1500))]
    out = rooms(walls, text({"1-1/1": (900, 700), "1-1/2": (3000, 700)}))
    assert (items(out), unplaced(out)) == ([], {"1-1/1": "two_marks", "1-1/2": "two_marks"})


def test_lost_door_beside_room_is_check() -> None:
    """Дверь в остеклении: проём в стене не найден, ширина не вычтена — помещение на проверку.
    Та же дверь за стеной помещения не касается."""
    side = box(2000, 0, 2100, 1500)
    lost = opening("door", None, (2500, 750), 900, "no_data")
    out = rooms(
        cut(shell(2000, 1500), side),
        text(ONE, ROW),
        [lost],
        [door((2500, 750))],
        glazing=[box(2020, 0, 2080, 1500)],
    )
    (room,) = items(out)
    assert (room["reasons"], room["openings"]) == (["gap_unknown", "no_opening"], [])
    behind = rooms(cut(shell(2000, 1500)), text(ONE, ROW), [lost], [door((2500, 750))])
    assert items(behind)[0]["reasons"] == ["no_opening"]


def test_open_room_has_no_area() -> None:
    """Стены нет: марка остаётся без контура, а не с площадью всего листа."""
    out = rooms(cut(shell(2000, 1500), box(-100, -100, 2100, 0)), text(ONE, ROW))
    assert (out["status"], items(out), unplaced(out)) == ("partial", [], {"1-1/1": "not_closed"})
    row = cast(list[Obj], out["marks_unplaced"])[0]
    assert (row["name"], row["expl_area_m2"], row["mark_mm"]) == ("Санузел", 3.0, [1000.0, 800.0])
    assert out["marks_total"] == 1


def test_two_marks_in_one_face() -> None:
    out = rooms(cut(shell(4000, 1500)), text({"1-1/1": (900, 700), "1-1/2": (3000, 700)}))
    assert (items(out), unplaced(out)) == ([], {"1-1/1": "two_marks", "1-1/2": "two_marks"})


def test_same_mark_twice_in_one_face_is_one_room() -> None:
    words = text(ONE, ROW)
    twice = RoomText((*words.marks, RoomMark("1-1/1", 150.0, 920.0)), words.rows)
    out = rooms(cut(shell(2000, 1500)), twice)
    assert (len(items(out)), out["marks_total"], unplaced(out)) == (1, 1, {})


def pair(first: float, second: float) -> tuple[list[Construction], dict[str, Pt]]:
    """Два помещения шириной `first` и `second` мм, высотой 1500, рядом."""
    walls = [
        wall("a", shell(first, 1500)),
        wall("b", shell(second, 1500, x=first + 100)),
    ]
    return walls, {"left": (first / 2, 700.0), "right": (first + 100 + second / 2, 700.0)}


def test_duplicate_mark_is_named_by_area() -> None:
    """Одна марка у двух помещений: название — по площади строки."""
    walls, at = pair(2000, 4000)
    marks = tuple(RoomMark("1-1.1", x / 10, 1000 - y / 10) for x, y in at.values())
    rows = (RoomRow("1-1.1", "Зал", "", 6.0), RoomRow("1-1.1", "Санузел", "", 3.0))
    out = rooms(walls, RoomText(marks, rows))
    # стены в этой фикстуре сплошные: сомнение только в том, что не найден вход
    assert [(r["name"], r["reasons"]) for r in items(out)] == [
        ("Санузел", ["no_opening"]),
        ("Зал", ["no_opening"]),
    ]


def test_duplicate_mark_with_equal_area_is_check() -> None:
    walls, at = pair(2000, 2000)
    marks = tuple(RoomMark("1-1.1", x / 10, 1000 - y / 10) for x, y in at.values())
    rows = (RoomRow("1-1.1", "Душевая", "", 3.0), RoomRow("1-1.1", "Санузел", "", 3.0))
    out = rooms(walls, RoomText(marks, rows))
    assert [r["reasons"] for r in items(out)] == [["mark_duplicate", "no_opening"]] * 2


def test_area_mismatch_does_not_change_geometry() -> None:
    """Площадь экспликации — только сверка."""
    words = text(ONE, ("1-1/1", "Санузел", 9.0))
    (room,) = items(rooms(cut(shell(2000, 1500), GAP), words, [opening("door", GAP)]))
    assert (room["reasons"], num(room, "area_mm2")) == (["area_mismatch"], 3_000_000)
    assert room["expl_area_m2"] == 9.0


@pytest.mark.parametrize("angle", [0.0, 30.0])
@pytest.mark.parametrize(
    ("duct", "expl", "reasons"),
    [
        (box(0, 900, 300, 1350), 3.0, ["wall_cut"]),  # короб посреди стены, экспликация с ним
        (box(0, 0, 300, 450), 3.0, ["wall_cut"]),  # в углу
        (box(0, 900, 300, 1350), 2.87, []),  # экспликация без короба
        (box(0, 900, 300, 1350), 2.95, []),  # недостача в пределах точности обводки
        (box(0, 900, 600, 1350), 2.85, []),  # короб больше недостачи
        (box(0, 900, 200, 1050), 3.09, []),  # короб меньше недостачи
        (box(0, 900, 300, 1350), 2.75, []),  # помещение больше экспликации
        (box(0, 900, 300, 1350), 9.0, ["area_mismatch"]),
    ],
    ids=["wall", "corner", "net", "tiny", "large", "small", "excess", "mismatch"],
)
def test_wall_cut_counted_in_explication(
    duct: Polygon, expl: float, reasons: list[str], angle: float
) -> None:
    """Короб у стены из пола вычтен всегда; экспликация вместе с ним — помещение на проверку."""
    walls = [*cut(shell(2000, 1500), GAP), wall("k1", duct)]
    turned = [wall(c.id, affinity.rotate(c.polygon, angle, origin=(1200, 750))) for c in walls]
    lintel = affinity.rotate(GAP, angle, origin=(1200, 750))
    words = text({"1-1/1": (1200, 750)}, ("1-1/1", "Санузел", expl))
    out = rooms(turned, words, [opening("door", lintel)])
    (room,) = items(out)
    assert room["reasons"] == reasons
    assert num(room, "area_mm2") == pytest.approx(3e6 - duct.area, rel=1e-3)


def test_mark_outside_view() -> None:
    """Марка вне вида со строкой экспликации названа, без строки — образец легенды, пропущена."""
    words = text({**ONE, "1-1/2": (9000, 9000), "0-0": (9500, 9000)}, ROW, ("1-1/2", "Кухня", 9.0))
    out = rooms(cut(shell(2000, 1500)), words, zone=(0, 700, 400, 1000))
    assert (len(items(out)), unplaced(out)) == (1, {"1-1/2": "outside_view"})


def test_legend_sample_with_real_mark_is_skipped() -> None:
    """Образец из условных обозначений с номером настоящего помещения второй маркой не считается."""
    words = text(ONE, ROW)
    sample = RoomText((*words.marks, RoomMark("1-1/1", 900.0, 100.0)), words.rows)
    out = rooms(
        cut(shell(2000, 1500), GAP), sample, [opening("door", GAP)], zone=(0, 700, 400, 1000)
    )
    assert (out["status"], out["marks_total"], unplaced(out)) == ("ok", 1, {})
    assert items(out)[0]["name"] == "Санузел"


def test_order_is_top_down_left_to_right() -> None:
    walls, at = pair(2000, 2000)
    walls.append(wall("c", shell(2000, 1500, y=1600)))
    out = rooms(walls, text({"1-1.3": at["right"], "1-1.2": at["left"], "1-1.1": (900, 2300)}))
    assert [(r["id"], r["mark"]) for r in items(out)] == [
        ("r001", "1-1.1"),
        ("r002", "1-1.2"),
        ("r003", "1-1.3"),
    ]


def test_sheet_without_marks_and_without_walls() -> None:
    assert rooms(cut(shell(2000, 1500)), RoomText())["status"] == "not_floor"
    assert rooms([], text(ONE))["status"] == "missing"


def test_repeat_is_identical() -> None:
    def once() -> Obj:
        return rooms(cut(shell(2000, 1500), GAP), text(ONE, ROW), [opening("door", GAP)])

    assert once() == once()
    assert math.isfinite(num(items(once())[0], "area_mm2"))
