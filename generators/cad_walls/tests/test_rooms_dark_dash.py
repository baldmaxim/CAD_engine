"""cad_walls v1.38: кухонная зона и ниша по тёмному пунктиру; оси и линии разрезов (синтетика)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from shapely.geometry import box

from tests.test_rooms import Pt, Stroke, cut, items, num, rooms, shell, stroke, text, unplaced, wall
from tests.test_rooms_open import (
    EDGE,
    KITCHEN,
    KITCHEN_ROW,
    NICHE_ROW,
    PAIR,
    WALLS,
    dashes,
    kitchen,
    note,
    sides,
    ticks,
    zones,
)

BLACK = 0.0
UP: Pt = (0, 1)
# Сторона зоны высотой 3000 от стены до стены: штрихи 200/200, крайние подогнаны под стены.
FITTED = (300, *[200] * 6, 100)
SIDE = ticks((3000, 0), UP, FITTED, shade=BLACK)


def black(a: Pt, b: Pt) -> list[Stroke]:
    return dashes(a, b, dash=200, step=400, shade=BLACK)


def test_dark_dashes_bound_zone() -> None:
    (zone,) = zones(kitchen(SIDE, note(4000, 1500, 6.0)))
    assert (zone["status"], zone["reasons"], sides(zone)) == ("ok", [], [3000])
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


def test_zone_without_number_is_check() -> None:
    """Площадь сверить не с чем; тёмный пунктир к тому же догадка, серый — нет."""
    (dark,) = zones(kitchen(SIDE, note(4000, 1500, None, 0.0)))
    assert (dark["status"], dark["reasons"]) == ("check", ["area_unverified", "open_edge_assumed"])
    (grey,) = zones(kitchen(EDGE, note(4000, 1500, None, 0.0)))
    assert (grey["status"], grey["reasons"]) == ("check", ["area_unverified"])


@pytest.mark.parametrize(
    "ink",
    [
        black((3000, -900), (3000, 3900)),  # ось тем же ритмом идёт сквозь стены
        black((3000, 0), (3000, 3500)),  # уходит за одну стену
        ticks((3000, 0), UP, (500, 50, 500, 50, 500, 50, 500), 100, BLACK),  # штрихпунктир
        ticks((3000, 0), UP, (700, 200, 700, 200, 700), 125, BLACK),
        [stroke((3000, 0), (3000, 3000), BLACK)],  # сплошная
        [stroke((3000, 0), (3000, 3000), BLACK, dashed=True)],  # ритм стиля неизвестен
        ticks((3000, 0), UP, (300, 700, 250, 400, 550), 200, BLACK),  # отрезки без ритма
    ],
    ids=["axis", "one-wall", "dash-dot", "long-dash-dot", "solid", "style", "uneven"],
)
def test_other_dark_lines_are_not_zone(ink: Sequence[Stroke]) -> None:
    assert zones(kitchen(ink, note(4000, 1500, 6.0))) == []


@pytest.mark.parametrize(
    ("second", "found"),
    [
        (ticks((3000, 1500), (1, 0), (200, 200, 200, 200, 200), 200, BLACK), 1),
        (ticks((3000, 1500), (1, 0), (300, 300, 300, 300), 250, BLACK), 0),  # другой ритм
        ([(*s[:5], 0.6, *s[6:]) for s in black((3000, 1500), (5000, 1500))], 0),  # толщина
    ],
    ids=["same", "rhythm", "width"],
)
def test_sides_are_drawn_alike(second: Sequence[Stroke], found: int) -> None:
    ink = [*ticks((3000, 0), UP, (200, 200, 200, 300), 200, BLACK), *second]
    assert len(zones(kitchen(ink, note(4000, 700, 3.0)))) == found


def test_axis_beside_zone_does_not_cut_it() -> None:
    ink = [*SIDE, *black((4300, -900), (4300, 3900))]
    (zone,) = zones(kitchen(ink, note(4000, 1500, 6.0)))
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


def test_dashes_of_next_room_are_not_an_axis() -> None:
    """Зоны соседних квартир начерчены на одной прямой по разные стороны стены."""
    beyond = ticks((3000, 3100), UP, FITTED[::-1], shade=BLACK)
    assert len(zones(kitchen([*SIDE, *beyond], note(4000, 1500, 6.0)))) == 1


def test_grey_dashes_win() -> None:
    ink = [*EDGE, *ticks((3500, 0), UP, FITTED, shade=BLACK)]
    (zone,) = zones(kitchen(ink, note(4000, 1500, 4.5)))
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=1e-3)


def test_dashes_flush_with_wall_face() -> None:
    """Сторона зоны продолжает грань перегородки и не доходит до её угла."""
    walls = [*cut(shell(5000, 3000)), wall("p1", box(2900, 1500, 3000, 3000))]
    ink = ticks((3000.5, 0), UP, (235, 200, 200, 200), 200, BLACK)
    words = text(KITCHEN, KITCHEN_ROW, zones=[note(4000, 1500, 6.0)])
    (zone,) = zones(rooms(walls, words, ink=ink))
    assert (zone["status"], zone["reasons"]) == ("check", ["open_edge_assumed"])
    assert num(zone, "area_mm2") == pytest.approx(6e6, rel=2e-3)


def test_niche_by_dark_dashes() -> None:
    out = rooms(WALLS, text(PAIR, KITCHEN_ROW, NICHE_ROW), ink=SIDE)
    (niche,) = items(out)
    assert (niche["mark"], niche["status"], sides(niche)) == ("1-1/2", "ok", [3000])
    assert unplaced(out) == {"1-1/1": "two_marks"}
