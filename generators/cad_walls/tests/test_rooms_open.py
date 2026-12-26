"""cad_walls v1.38: границы помещений без стен — ниши, кухонные зоны, кладка (синтетика)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pymupdf
import pytest
from shapely import affinity
from shapely.geometry import LineString, Polygon, box

from cad_walls.levels import Frame
from cad_walls.room_ink import read_ink
from cad_walls.room_marks import ZoneNote
from tests.test_rooms import (
    FRAME,
    Obj,
    Pt,
    Stroke,
    cut,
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

# Помещение 5000×3000 с двумя марками: комната слева, ниша справа от x = 3000.
WALLS = cut(shell(5000, 3000))
PAIR: dict[str, Pt] = {"1-1/1": (1000, 1500), "1-1/2": (4000, 700)}
BOTH = {"1-1/1": "two_marks", "1-1/2": "two_marks"}
GREY = 0.75


def sides(item: Obj) -> list[float]:
    edges = cast(list[Obj], item["open_edges"])
    return sorted(round(float(cast(float, e["length_mm"]))) for e in edges)


def areas(out: Obj) -> dict[str, float]:
    return {str(x["mark"]): num(x, "area_mm2") for x in items(out) if x["kind"] == "room"}


def ticks(
    a: Pt, along: Pt, sizes: Sequence[float], gap: float = 200, shade: float = GREY
) -> list[Stroke]:
    """Штрихи длиной `sizes` от точки `a` в направлении `along` с просветом `gap`."""
    out, at = [], 0.0
    for size in sizes:
        p, q = ((a[0] + along[0] * s, a[1] + along[1] * s) for s in (at, at + size))
        out.append(stroke(p, q, shade))
        at += size + gap
    return out


def dashes(a: Pt, b: Pt, dash: float = 400, step: float = 650, shade: float = GREY) -> list[Stroke]:
    """Пунктир отдельными штрихами от точки `a`; последний штрих кончается не дальше `b`."""
    line = LineString([a, b])
    count = int((line.length - dash) // step) + 1
    out = []
    for n in range(count):
        p, q = (line.interpolate(n * step + s) for s in (0, dash))
        out.append(stroke((p.x, p.y), (q.x, q.y), shade))
    return out


def note(x: float, y: float, area: float | None, rounding: float = 0.05) -> ZoneNote:
    return ZoneNote(x / FRAME.k, FRAME.oy - y / FRAME.k, area, rounding)


# --- сплошная линия между марками -------------------------------------------------------------


def test_niche_is_cut_by_plain_line() -> None:
    rows = (("1-1/1", "Комната", 9.0), ("1-1/2", "Кухня-ниша", 6.0))
    out = rooms(WALLS, text(PAIR, *rows), ink=[stroke((3000, 0), (3000, 3000))])
    assert (out["status"], out["marks_total"], unplaced(out)) == ("ok", 2, {})
    assert areas(out) == {
        "1-1/1": pytest.approx(9e6, rel=1e-3),
        "1-1/2": pytest.approx(6e6, rel=1e-3),
    }
    for room in items(out):
        assert (sides(room), room["openings"], room["reasons"]) == ([3000], [], [])
    niche = next(x for x in items(out) if x["mark"] == "1-1/2")
    assert num(niche, "perimeter_mm") == pytest.approx(10_000, abs=5)


def test_niche_in_corner_has_two_open_sides() -> None:
    ink = [stroke((3000, 0), (3000, 1500)), stroke((3000, 1500), (5000, 1500))]
    out = rooms(WALLS, text(PAIR), ink=ink)
    assert areas(out)["1-1/2"] == pytest.approx(3e6, rel=2e-3)
    assert [sides(x) for x in items(out)] == [pytest.approx([1500, 2000], abs=2)] * 2


@pytest.mark.parametrize("angle", [26.5, 90.0])
def test_niche_in_rotated_section(angle: float) -> None:
    def turn(p: Pt) -> Pt:
        q = affinity.rotate(LineString([(0, 0), p]), angle, origin=(0, 0)).coords[1]
        return float(q[0]), float(q[1])

    walls = [wall(c.id, affinity.rotate(c.polygon, angle, origin=(0, 0))) for c in WALLS]
    marks = {m: turn(p) for m, p in PAIR.items()}
    out = rooms(walls, text(marks), ink=[stroke(turn((3000, 0)), turn((3000, 3000)))])
    assert areas(out)["1-1/2"] == pytest.approx(6e6, rel=1e-3)
    assert [sides(x) for x in items(out)] == [[3000], [3000]]


@pytest.mark.parametrize(
    "ink",
    [
        [],
        [stroke((3000, -900), (3000, 3900))],  # ось или размер: идёт сквозь стены
        [stroke((3000, 0), (3000, 2800))],  # не доходит до стены
        [stroke((3000, 0), (3000, 3000), dashed=True)],
        [stroke((3000, 0), (3000, 3000), GREY)],  # мебель
        [stroke((x, 0), (x, 3000)) for x in (2900, 3100)],  # между линиями часть без марки
        [stroke((x, 0), (x, 3000), 0.0 if x == 3000 else GREY) for x in range(3000, 4300, 300)],
    ],
    ids=["none", "axis", "short", "dashed", "grey", "unmarked", "steps"],
)
def test_two_marks_are_not_divided_by_guess(ink: Sequence[Stroke]) -> None:
    out = rooms(WALLS, text(PAIR), ink=ink)
    assert (items(out), unplaced(out)) == ([], BOTH)


def test_line_beside_unmarked_part_still_divides() -> None:
    """Рамка внутри комнаты марки не имеет: остаётся частью комнаты."""
    frame = [(500, 2000), (1500, 2000), (1500, 2600), (500, 2600), (500, 2000)]
    ink = [stroke(a, b) for a, b in itertools.pairwise(frame)]
    out = rooms(WALLS, text(PAIR), ink=[*ink, stroke((3000, 0), (3000, 3000))])
    assert areas(out)["1-1/1"] == pytest.approx(9e6, rel=1e-3)


def test_niche_side_partly_taken_for_glazing() -> None:
    """Сторона ниши у фасада идёт рядом с чужой чёрной линией: шаг остекления принял пару за
    витраж и надрезал грань. Граница замкнута и целиком остаётся открытой стороной."""
    walls = cut(shell(5000, 4000), box(-100, 500, 0, 2500))
    ink = [
        stroke((3000, 0), (3000, 2000)),
        stroke((3000, 2000), (5000, 2000)),
        stroke((2000, 2150), (4400, 2150)),
    ]
    out = rooms(walls, text({"1-1/1": (1000, 1500), "1-1/2": (4000, 700)}), ink=ink)
    (niche,) = items(out)
    assert (niche["mark"], sides(niche)) == ("1-1/2", pytest.approx([2000, 2000], abs=2))
    assert num(niche, "area_mm2") == pytest.approx(4e6, rel=2e-3)


def test_glass_line_is_not_open_side() -> None:
    """Комнаты сообщаются через открытый фасад; одну закрывает линия витража. Это окно, а не
    граница без стены: из завода не вычитается."""
    middle = wall("w9", box(2950, 0, 3050, 3000))
    walls = [*cut(shell(5000, 3000), box(-100, 500, 0, 2500), box(5000, 500, 5100, 2500)), middle]
    out = rooms(walls, text(PAIR), ink=[stroke((-50, 500), (-50, 2500))])
    (room,) = items(out)
    assert (room["mark"], room["open_edges"]) == ("1-1/1", [])
    assert num(room, "area_mm2") == pytest.approx(2950 * 3000 + 50 * 2000, rel=2e-3)
    assert unplaced(out) == {"1-1/2": "not_closed"}


def test_closed_room_is_not_divided() -> None:
    """Линия в помещении с одной маркой ничего не делит."""
    out = rooms(WALLS, text({"1-1/1": (1000, 1500)}), ink=[stroke((3000, 0), (3000, 3000))])
    (room,) = items(out)
    assert (num(room, "area_mm2"), room["open_edges"]) == (15e6, [])


# --- кухонная зона ----------------------------------------------------------------------------

KITCHEN: dict[str, Pt] = {"1-1/1": (1000, 1500)}
KITCHEN_ROW = ("1-1/1", "Кухня-столовая", 15.0)
EDGE = dashes((3000, 0), (3000, 3000))
# Дверь 900 в левой стене кухни, вдали от зоны.
ENTRY = box(-100, 1000, 0, 1900)
KITCHEN_DOOR = opening("door", ENTRY, (-50, 1450))


def zones(out: Obj) -> list[Obj]:
    return [x for x in items(out) if x["kind"] == "kitchen_zone"]


def kitchen(ink: Sequence[Stroke], *notes: ZoneNote, column: Polygon | None = None) -> Obj:
    walls = cut(shell(5000, 3000), ENTRY)
    if column is not None:
        walls.append(wall("c1", column, "column"))
    return rooms(walls, text(KITCHEN, KITCHEN_ROW, zones=notes), [KITCHEN_DOOR], ink=ink)


@pytest.mark.parametrize(
    "ink", [EDGE, [stroke((3000, 0), (3000, 3000), GREY, dashed=True)]], ids=["strokes", "style"]
)
def test_kitchen_zone(ink: Sequence[Stroke]) -> None:
    out = kitchen(ink, note(4000, 1500, 6.0))
    (zone,) = zones(out)
    assert (zone["mark"], zone["name"], zone["zone_label_m2"]) == ("1-1/1", "Кухонная зона", 6.0)
    assert (zone["status"], zone["reasons"], zone["expl_area_m2"]) == ("ok", [], None)
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)
    assert sides(zone) == [3000]
    # кухня-столовая остаётся целой, зона её не делит
    assert areas(out) == {"1-1/1": 15e6}
    assert (out["status"], out["marks_total"]) == ("ok", 1)


def test_column_is_deducted_from_zone() -> None:
    out = kitchen(EDGE, note(4000, 1500, 5.8), column=box(4500, 2500, 5000, 3000))
    (zone,) = zones(out)
    assert num(zone, "area_mm2") == pytest.approx(5.75e6, rel=1e-3)
    assert zone["reasons"] == []


def test_zone_label_mismatch_is_check() -> None:
    (zone,) = zones(kitchen(EDGE, note(4000, 1500, 7.0)))
    assert (zone["status"], zone["reasons"]) == ("check", ["area_mismatch"])
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


# Пунктир 400/200, вертикальная сторона зоны высотой 2000: крайние штрихи 300.
SIDE = ticks((3000, 0), (0, 1), (300, 400, 400, 300))


@pytest.mark.parametrize(
    ("short", "x"),
    [
        ([460, 460], 4120),  # два растянутых штриха
        ([450, 400, 450], 4700),  # три, крайние растянуты
        ([350], 3350),  # один отрезок: короче штриха с просветом
    ],
    ids=["two", "three", "one"],
)
def test_short_side_with_stretched_dashes(short: list[float], x: float) -> None:
    """Короткую сторону программа черчения заканчивает в углу: её крайние штрихи длиннее обычных."""
    walls = [*WALLS, wall("w9", box(x, 2000, 5000, 3000))]
    out = rooms(
        walls,
        text(KITCHEN, KITCHEN_ROW, zones=[note(4000, 700, 4.0)]),
        ink=[*SIDE, *ticks((3000, 2000), (1, 0), short)],
    )
    (zone,) = zones(out)
    assert num(zone, "area_mm2") == pytest.approx(4e6, rel=2e-3)
    assert sides(zone) == pytest.approx(sorted([2000, x - 3000]), abs=2)


def test_dashes_joined_in_polyline_vertex() -> None:
    """Сторона из двух звеньев: в вершине сошлись два крайних штриха, вместе 700 мм."""
    ink = ticks((3000, 0), (0, 1), (200, 400, 700, 400, 500))
    (zone,) = zones(kitchen(ink, note(4000, 1500, 6.0)))
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


@pytest.mark.parametrize(
    "ink",
    [
        ticks((3000, 0), (0, 1), (400, 400, 400, 400, 400), gap=250)[
            :3
        ],  # три штриха ритма не дают
        [*ticks((3000, 0), (0, 1), (300, 700, 150, 500, 600, 100))],  # отрезки разной длины
        [
            stroke((3000, a), (3000, b), GREY)
            for a, b in (
                (0, 400),
                (450, 850),
                (1100, 1500),
                (1510, 1910),
                (2200, 2600),
                (2700, 3000),
            )
        ],  # просветы разные
        [stroke((3000, y), (3400, y), GREY) for y in range(0, 3000, 200)],  # не на одной прямой
    ],
    ids=["few", "sizes", "gaps", "slats"],
)
def test_short_furniture_lines_are_not_zone(ink: Sequence[Stroke]) -> None:
    out = kitchen(ink, note(4000, 1500, 6.0))
    assert (zones(out), out["status"]) == ([], "partial")


def test_furniture_of_dash_length_beside_zone() -> None:
    """Короткие серые отрезки мебели внутри зоны пунктир не продолжают и зону не режут."""
    ink = [
        *EDGE,
        *(stroke((x, 600), (x + 400, 600), GREY) for x in (3300, 3750, 4500)),
        stroke((3700, 0), (3700, 400), GREY),
    ]
    (zone,) = zones(kitchen(ink, note(4000, 1500, 6.0)))
    assert (num(zone, "area_mm2"), sides(zone)) == (pytest.approx(6e6, rel=1e-3), [3000])


@pytest.mark.parametrize(("label", "found"), [(2.9, 0), (3.2, 1), (11.8, 1), (12.2, 0)])
def test_zone_far_from_label_is_not_found(label: float, found: int) -> None:
    """Площадь расходится с подписью больше чем вдвое: контур прорвался, это не зона."""
    out = kitchen(EDGE, note(4000, 1500, label))
    assert (len(zones(out)), out["status"]) == (found, "partial")
    assert f"подписей зон без контура: {1 - found}" in str(out["message"])


def test_short_dashes_are_extended_with_mark() -> None:
    """Пунктир кончился в 150 мм от стены: достроен, помещение помечено."""
    (zone,) = zones(kitchen(dashes((3000, 0), (3000, 2850), step=490), note(4000, 1500, 6.0)))
    assert (zone["status"], zone["reasons"]) == ("check", ["open_edge_assumed"])
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


def test_dashes_along_wall_are_not_a_side() -> None:
    """Четвёртая сторона пунктира идёт вдоль стены в 150 мм от неё: зона доходит до стены."""
    ink = [
        *dashes((3000, 0), (3000, 3000)),
        *dashes((3000, 0), (4850, 0), step=483),
        *dashes((4850, 0), (4850, 3000)),
    ]
    (zone,) = zones(kitchen(ink, note(4000, 1500, 6.0)))
    assert (sides(zone), num(zone, "area_mm2")) == ([3000], pytest.approx(6e6, rel=1e-3))
    assert zone["reasons"] == ["open_edge_assumed"]


@pytest.mark.parametrize(
    "ink",
    [
        [],
        dashes((3000, 0), (3000, 2100)),  # недоход больше допустимого
        [stroke((3000, 0), (3000, 3000), GREY)],  # сплошная линия мебели
    ],
    ids=["none", "far", "solid"],
)
def test_label_without_dashes_has_no_zone(ink: Sequence[Stroke]) -> None:
    out = kitchen(ink, note(4000, 1500, 6.0))
    assert (zones(out), out["status"], areas(out)) == ([], "partial", {"1-1/1": 15e6})
    assert "подписей зон без контура: 1" in str(out["message"])


def test_dashes_without_label_have_no_zone() -> None:
    out = kitchen(EDGE)
    assert (zones(out), out["status"], out["message"]) == ([], "ok", "")


@pytest.mark.parametrize(
    ("hole", "found"), [((5000, 500, 5100, 2500), 0), ((-100, 500, 0, 2500), 1)]
)
def test_zone_needs_closed_outline(hole: tuple[float, float, float, float], found: int) -> None:
    """Дыра в стене со стороны зоны — зоны нет; с другой стороны кухни — зона замкнута пунктиром."""
    walls = cut(shell(5000, 3000), box(*hole))
    words = text(KITCHEN, KITCHEN_ROW, zones=[note(4000, 1500, 6.0)])
    out = rooms(walls, words, ink=EDGE)
    assert (len(zones(out)), unplaced(out)) == (found, {"1-1/1": "not_closed"})
    assert all(num(x, "area_mm2") == pytest.approx(6e6, rel=1e-3) for x in zones(out))


def test_furniture_does_not_cut_zone() -> None:
    ink = [*EDGE, stroke((3000, 600), (5000, 600), GREY), stroke((3600, 0), (3600, 600), GREY)]
    (zone,) = zones(kitchen(ink, note(4000, 1500, 6.0)))
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


def test_label_outside_view_is_ignored() -> None:
    words = text(KITCHEN, KITCHEN_ROW, zones=[note(4000, 1500, 6.0), note(9000, 9000, 6.0)])
    walls = cut(shell(5000, 3000), ENTRY)
    out = rooms(walls, words, [KITCHEN_DOOR], ink=EDGE, zone=(-50, 600, 600, 1050))
    assert (len(zones(out)), out["status"]) == (1, "ok")


def test_zone_in_undivided_face_is_check() -> None:
    """Кухня и коридор без границы между ними: площади помещений нет, зона по пунктиру есть."""
    words = text(PAIR, KITCHEN_ROW, zones=[note(4000, 1500, 6.0)])
    out = rooms(WALLS, words, ink=EDGE)
    (zone,) = zones(out)
    assert (zone["mark"], zone["reasons"]) == ("1-1/1", ["two_marks"])
    assert unplaced(out) == BOTH


# --- кухня-ниша с пунктирной границей ----------------------------------------------------------

NICHE_ROW = ("1-1/2", "Кухня-ниша", 6.0)


def test_niche_is_cut_by_dashes_around_its_mark() -> None:
    out = rooms(WALLS, text(PAIR, KITCHEN_ROW, NICHE_ROW), ink=EDGE)
    (niche,) = items(out)
    assert (niche["mark"], niche["kind"], niche["zone_label_m2"]) == ("1-1/2", "room", None)
    assert (niche["status"], niche["reasons"], sides(niche)) == ("ok", [], [3000])
    assert num(niche, "area_mm2") == pytest.approx(6e6, rel=1e-3)
    # остаток грани помещением не становится
    assert (unplaced(out), out["marks_total"]) == ({"1-1/1": "two_marks"}, 2)


@pytest.mark.parametrize(
    ("name", "area", "extra"),
    [
        ("Кухня-ниша", 13.0, {}),  # в разы больше: пунктир не граница ниши
        ("Кухня-ниша", 2.5, {}),
        ("Прихожая", 6.0, {}),  # обычные помещения по пунктиру не строятся
        ("Кухня-столовая", 6.0, {}),
        ("Кухня-ниша", 6.0, {"1-1/3": (4500, 2500)}),  # внутри чужая марка
    ],
    ids=["larger", "smaller", "hall", "kitchen", "foreign-mark"],
)
def test_niche_is_not_guessed(name: str, area: float, extra: dict[str, Pt]) -> None:
    out = rooms(WALLS, text(PAIR | extra, KITCHEN_ROW, ("1-1/2", name, area)), ink=EDGE)
    assert items(out) == []
    assert unplaced(out)["1-1/2"] == "two_marks"


def test_niche_check_reasons() -> None:
    """Расхождение с экспликацией не в разы — причина для проверки; недоведённый пунктир — тоже."""
    short = dashes((3000, 0), (3000, 2850), step=490)
    out = rooms(WALLS, text(PAIR, KITCHEN_ROW, ("1-1/2", "Кухня-ниша", 7.0)), ink=short)
    (niche,) = items(out)
    assert (niche["status"], niche["reasons"]) == ("check", ["area_mismatch", "open_edge_assumed"])


# --- потерянная кладка ------------------------------------------------------------------------


def hatch(area: tuple[float, float, float, float], step: float = 100) -> list[Stroke]:
    """Косая штриховка полосы: штрих на каждый шаг вдоль длинной стороны."""
    x0, y0, x1, y1 = area
    count = int(max(x1 - x0, y1 - y0) // step) - 1
    along = (step, 0.0) if x1 - x0 > y1 - y0 else (0.0, step)
    return [
        stroke((x0 + 20 + a, y0 + 20 + b), (x0 + 80 + a, y0 + 80 + b), 0.41)
        for a, b in ((along[0] * n, along[1] * n) for n in range(count))
    ]


LOST = (2950.0, 0.0, 3050.0, 3000.0)
KNOWN = [
    *hatch((0, -100, 5000, 0)),
    *hatch((0, 3000, 5000, 3100)),
    *hatch((-100, 0, 0, 3000)),
    *hatch((5000, 0, 5100, 3000)),
]
OUTLINE = [stroke((x, 0), (x, 3000)) for x in (2950, 3050)]


def test_lost_masonry_divides_rooms() -> None:
    """Перегородки нет среди конструкций, но штриховка в ней та же, что в остальной кладке."""
    out = rooms(WALLS, text(PAIR), ink=[*KNOWN, *OUTLINE, *hatch(LOST)])
    assert areas(out) == {
        "1-1/1": pytest.approx(2950 * 3000, rel=1e-3),
        "1-1/2": pytest.approx(1950 * 3000, rel=1e-3),
    }
    # это стена, а не открытая сторона
    assert [x["open_edges"] for x in items(out)] == [[], []]


def test_common_hatch_is_not_masonry() -> None:
    """Такими же штрихами на листе начерчено и другое: вид штриха стену не доказывает."""
    floor = [s for y in range(200, 2800, 200) for s in hatch((100, y, 2900, y + 100))]
    out = rooms(WALLS, text(PAIR), ink=[*KNOWN, *OUTLINE, *hatch(LOST), *floor])
    assert unplaced(out) == BOTH


# --- обводки страницы -------------------------------------------------------------------------


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_read_ink(tmp_path: Path, rotate: int) -> None:
    """Обводки читаются в координатах отображаемой страницы, с видом линии, в рамке вида."""
    opener: Any = pymupdf  # у PyMuPDF нет аннотаций
    doc = opener.open()
    page = doc.new_page(width=900, height=600)
    page.draw_line((100, 100), (300, 100), color=(0, 0, 0), width=0.5)
    page.draw_line((100, 200), (300, 200), color=(0.7, 0.75, 0.6), width=0.25, dashes="[4 2] 0")
    page.draw_line((800, 500), (850, 500), color=(0, 0, 0))
    page.set_rotation(rotate)
    path = tmp_path / "ink.pdf"
    doc.save(str(path))
    doc.close()
    with opener.open(str(path)) as saved:
        shown = saved[0]
        corners = [opener.Point(p) * shown.rotation_matrix for p in ((50, 50), (400, 300))]
        xs, ys = sorted(p.x for p in corners), sorted(p.y for p in corners)
        zone = (xs[0], ys[0], xs[1], ys[1])
        ends = opener.Point(100, 100) * shown.rotation_matrix
        got = read_ink(shown, Frame(0.0, 1000.0, 10.0), zone)
    assert got.seg.shape == (2, 4)
    assert got.seg[0, :2] == pytest.approx([ends.x * 10, (1000 - ends.y) * 10], abs=0.1)
    assert got.length() == pytest.approx(np.array([2000.0, 2000.0]), abs=0.1)
    assert got.shade == pytest.approx(np.array([0.0, 0.75]), abs=0.01)
    assert got.dashed.tolist() == [False, True]
    assert got.width == pytest.approx(np.array([0.5, 0.25]), abs=0.01)
