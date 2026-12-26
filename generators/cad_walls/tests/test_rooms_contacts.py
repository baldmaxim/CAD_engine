"""cad_walls v1.38: длина завода — щели от линий остекления, проёмы и открытые стороны (синтетика,
размеры посчитаны руками)."""

from __future__ import annotations

import pytest
from shapely import affinity
from shapely.geometry import LineString, Polygon, box

from cad_walls.room_open import healed
from tests.test_rooms import (
    GAP,
    ONE,
    ROW,
    Obj,
    Pt,
    Stroke,
    cut,
    door,
    gates,
    items,
    num,
    opening,
    rooms,
    shell,
    stroke,
    text,
    unplaced,
    wall,
)
from tests.test_rooms_open import dashes, note, sides, zones

# Санузел 2000×1500 у витража: стены справа нет, её линии — в PDF; дверь 900 внизу.
SIDE = box(2000, 0, 2100, 1500)
GLASS = [stroke((x, -100), (x, 1600)) for x in (2020, 2170)]
AT_GLASS = cut(shell(2000, 1500), SIDE, GAP)


def upstand(item: Obj) -> float:
    """Длина завода, как её считает портал."""
    gone = sum(width for _, _, width in gates(item)) + sum(sides(item))
    return num(item, "perimeter_mm") + num(item, "holes_perimeter_mm") - gone


# --- щели от линий остекления ------------------------------------------------------------------


@pytest.mark.parametrize(
    "inner",
    [
        [],
        # два вертикальных штриха прибора 800 мм: концы не доходят до стены 60 мм
        [stroke((x, 600), (x, 1400)) for x in (900, 1300)],
        # то же посреди помещения: щели целиком внутри грани
        [stroke((x, 400), (x, 1000)) for x in (900, 1300)],
        # от стены вглубь комнаты
        [stroke((x, 700), (x, 1500)) for x in (900, 1300)],
    ],
    ids=["none", "near-wall", "inside", "from-wall"],
)
def test_glazing_lines_inside_room_do_not_lengthen_upstand(inner: list[Stroke]) -> None:
    """Линии прибора у фасада принимаются за остекление и режут грань полосками 2 мм; в контур
    помещения разрез, не дошедший до другой стены, не входит."""
    out = rooms(
        AT_GLASS,
        text({"1-1/1": (300, 300)}, ("1-1/1", "Санузел", 3.03)),
        [opening("door", GAP, (950, 400))],
        ink=[*GLASS, *inner],
    )
    (room,) = items(out)
    assert room["status"] == "ok"
    # внутренняя линия витража x = 2020, полуширина разреза 1 мм: 2019×1500
    assert num(room, "area_mm2") == pytest.approx(2019 * 1500, abs=1)
    assert num(room, "perimeter_mm") == pytest.approx(2 * (2019 + 1500), abs=0.5)
    assert (room["holes"], num(room, "holes_perimeter_mm")) == ([], 0)
    assert upstand(room) == pytest.approx(7038 - 900, abs=0.5)


# Острый угол 10,6°: при смыкании его вершина обрезается по пределу вытягивания.
WEDGE = Polygon([(0, 0), (8000, 0), (8000, 1500)])


@pytest.mark.parametrize("angle", [0.0, 31.0])
@pytest.mark.parametrize("base", [box(0, 0, 4000, 3000), WEDGE], ids=["box", "wedge"])
def test_only_slits_are_healed(base: Polygon, angle: float) -> None:
    def cut_by(width: float) -> Polygon:
        """Щель вдоль x от правой стены на 1500 мм."""
        line = LineString([(base.bounds[2], 700), (base.bounds[2] - 1500, 700)])
        out = base.difference(line.buffer(width / 2, cap_style="flat"))
        turned = affinity.rotate(out, angle, origin=(0, 0))
        assert isinstance(turned, Polygon)
        return turned

    whole = affinity.rotate(base, angle, origin=(0, 0))
    found = healed(cut_by(2))
    assert found.symmetric_difference(whole).area < 0.01
    assert found.length == pytest.approx(whole.length, abs=0.01)
    # 6 мм — перегородка, а не разрез: остаётся с обеих сторон
    thin = cut_by(6)
    assert healed(thin) is thin
    assert thin.length == pytest.approx(whole.length + 2 * 1500, abs=0.01)
    # щелей нет — контур прежний до вершины
    assert healed(whole) is whole


# --- проём на части контура ---------------------------------------------------------------------

DOOR: Pt = (950, 400)


def beside_partition(x: float) -> Obj:
    """Дверь 500…1400 в нижней стене; перегородка 100 мм от `x` делит её между помещениями."""
    walls = [*cut(shell(4000, 1500), GAP), wall("p", box(x, 0, x + 100, 1500))]
    marks: dict[str, Pt] = {"1-1/1": (300, 800), "1-1/2": (3000, 800)}
    rows = (("1-1/1", "Санузел", x * 0.0015), ("1-1/2", "Кладовая", (3900 - x) * 0.0015))
    return rooms(walls, text(marks, *rows), [opening("door", GAP, DOOR)])


@pytest.mark.parametrize(
    ("x", "left", "right"),
    [
        (1500, [900], []),
        (1250, [750], []),  # справа 50 мм: касание угла
        (1100, [600], [200]),
        (800, [300], [500]),
    ],
)
def test_opening_is_deducted_by_contact(x: float, left: list[float], right: list[float]) -> None:
    first, second = items(beside_partition(x))
    assert [[width for _, _, width in gates(room)] for room in (first, second)] == [left, right]
    assert upstand(first) == 2 * (x + 1500) - sum(left)
    assert upstand(second) == 2 * (3900 - x + 1500) - sum(right)
    assert (first["reasons"], second["reasons"]) == ([], [] if right else ["no_opening"])


def test_partition_against_middle_of_door_leaves_marks_unplaced() -> None:
    """Перегородка против середины двери: затвор не ставится, и оба помещения названы открытыми."""
    out = beside_partition(900)
    assert (items(out), unplaced(out)) == ([], {"1-1/1": "not_closed", "1-1/2": "not_closed"})


def test_zone_takes_its_part_of_door() -> None:
    """Пунктир зоны делит дверь 900 пополам: из завода зоны уходит её половина."""
    hole = box(2550, -100, 3450, 0)
    out = rooms(
        cut(shell(5000, 3000), hole),
        text({"1-1/1": (900, 1500)}, ("1-1/1", "Кухня", 15.0), zones=[note(4000, 1500, 6.0)]),
        [opening("door", hole, (3000, -50))],
        ink=dashes((3000, 0), (3000, 3000)),
    )
    (zone,) = zones(out)
    # разрез по пунктиру 3000 ± 1 мм
    assert (gates(zone), sides(zone), zone["status"]) == ([("door", "o1", 449.0)], [3000], "ok")
    assert upstand(zone) == pytest.approx(2 * (1999 + 3000) - 3000 - 449, abs=1)
    (kitchen,) = [x for x in items(out) if x["kind"] == "room"]
    assert gates(kitchen) == [("door", "o1", 900.0)]


def test_gap_on_part_of_zone_is_unknown() -> None:
    """Разрыв без признаков двери, которого зона касается не целиком, — тоже причина проверки."""
    hole = box(2450, -100, 3450, 0)
    out = rooms(
        cut(shell(5000, 3000), hole),
        text({"1-1/1": (900, 1500)}, zones=[note(4000, 1500, 6.0)]),
        [opening("gap", hole, width=1000, handle=None)],
        ink=dashes((3000, 0), (3000, 3000)),
    )
    (zone,) = zones(out)
    assert (gates(zone), zone["reasons"]) == ([("gap", "o1", 449.0)], ["gap_unknown"])


def test_window_line_over_two_rooms_is_unknown_for_both() -> None:
    """Лента окна 4100 на два помещения: каждое закрыто её половиной — это догадка у обоих."""
    side = box(0, 1500, 4100, 1600)
    walls = [*cut(shell(4100, 1500), side), wall("p", box(2000, 0, 2100, 1600))]
    marks: dict[str, Pt] = {"1-1/1": (1000, 800), "1-1/2": (3000, 800)}
    rows = (("1-1/1", "Санузел", 3.1), ("1-1/2", "Кухня", 3.1))
    out = rooms(walls, text(marks, *rows), [opening("window", side, width=4100, handle=None)])
    assert [(x["reasons"], x["openings"]) for x in items(out)] == [
        (["gap_unknown", "no_opening"], [])
    ] * 2


# --- один участок вычитается один раз -----------------------------------------------------------


def test_two_closers_of_one_opening_are_deducted_once() -> None:
    """Два блока двери в одном проёме и разрыв, перекрывший дверь: ширина уходит один раз."""
    walls = cut(shell(2000, 1500), GAP)
    first = opening("door", GAP, DOOR)
    twin = opening("door", GAP, (950, 410), name="o2", handle="D2")
    gap = opening("gap", GAP, (950, 410), name="o2", handle=None)
    for second in (twin, gap):
        for pair in ([first, second], [second, first]):
            (room,) = items(rooms(walls, text(ONE, ROW), pair))
            assert (len(gates(room)), upstand(room), room["status"]) == (1, 7000 - 900, "ok")
            assert gates(room)[0][0] == "door"


def test_open_side_under_closer_is_deducted_once() -> None:
    """Ниша отделена линией в проёме между торцами стен; комната за ней открыта наружу, и просвет
    закрыт догадкой. Тот же метр контура — и линия, и просвет."""
    walls = [
        *cut(shell(5000, 3000), box(-100, 500, 0, 2500)),
        wall("p1", box(3000, 0, 3100, 1000)),
        wall("p2", box(3000, 2000, 3100, 3000)),
    ]
    out = rooms(
        walls,
        text({"1-1/1": (1000, 1500), "1-1/2": (4000, 700)}),
        ink=[stroke((3100, 1000), (3100, 2000))],
    )
    (niche,) = items(out)
    assert unplaced(out) == {"1-1/1": "not_closed"}
    assert (gates(niche), niche["open_edges"]) == ([("gap", None, 1000.0)], [])
    # ниша 1900×3000 без метра проёма
    assert upstand(niche) == pytest.approx(2 * (1900 + 3000) - 1000, abs=3)


# --- проверки затвора ----------------------------------------------------------------------------


def test_closer_of_other_width_is_rejected() -> None:
    """В стене разрыв 2000, а дверь 900: такой затвор — не проём этой двери."""
    hole = box(0, -100, 2000, 0)
    out = rooms(
        cut(shell(2000, 1500), hole), text(ONE, ROW), [opening("door", box(550, -100, 1450, 0))]
    )
    assert (items(out), unplaced(out)) == ([], {"1-1/1": "not_closed"})


def test_closer_on_wall_is_rejected() -> None:
    """Проём 900 в стене 300 на треть занят кладкой: затвор лёг на стену, проёма здесь нет."""
    hole = box(500, -300, 1400, 0)
    filler = wall("f", box(500, -300, 910, -90))
    walls = [*cut(shell(2000, 1500, t=300), hole), filler]
    (open_opening, _) = opening("door", hole, DOOR)
    out = rooms(walls, text(ONE, ROW), [(open_opening, box(500, -80, 1400, 0))])
    assert (items(out), unplaced(out)) == ([], {"1-1/1": "not_closed"})


@pytest.mark.parametrize(("inside", "found"), [(300, True), (500, False)])
def test_mark_on_wall_belongs_to_near_room_only(inside: float, found: bool) -> None:
    """Марка на колонне 1200×1200 в углу: помещение не дальше 400 мм от неё — её, дальше — нет."""
    column = wall("k1", box(0, 0, 1200, 1200), "monolith_column")
    at: dict[str, Pt] = {"1-1/1": (1200 - inside, 1200 - inside)}
    out = rooms([*cut(shell(3000, 3000)), column], text(at))
    assert unplaced(out) == ({} if found else {"1-1/1": "not_closed"})
    assert [num(x, "area_mm2") for x in items(out)] == [9e6 - 1.44e6] * found


def test_door_block_far_from_room_does_not_mark_it() -> None:
    """Блок двери без проёма дальше полотна от помещения на него не влияет."""
    far = [opening("door", None, (950, -1500), 900, "no_data")]
    out = rooms(cut(shell(2000, 1500)), text(ONE, ROW), far, [door((950, -1500))])
    assert items(out)[0]["reasons"] == ["no_opening"]
