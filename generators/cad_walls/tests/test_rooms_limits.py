"""cad_walls v1.40: пороги блока `rooms` по обе стороны каждого, числа посчитаны руками."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls import room_items
from cad_walls.dxfin import Door
from cad_walls.params import DEFAULT_PARAMS_PATH, load_params
from cad_walls.room_contacts import contacts
from cad_walls.room_doors import (
    KIND_DOOR,
    Closer,
    Guess,
    Solid,
    _jamb_guess,
    _near_door,
    _paired,
    beside,
    end_gaps,
    facade,
    fit,
    outline,
    windows,
)
from cad_walls.room_ink import Ink, lost_masonry
from cad_walls.room_items import _mismatch, _wall_cut, walls_near
from cad_walls.room_marks import RoomRow
from cad_walls.room_open import (
    Run,
    _borders,
    _core,
    _step,
    field_box,
    free_faces,
    goes_out,
    sealed,
)
from cad_walls.room_work import Work
from cad_walls.room_zone import _along_wall
from tests.test_rooms import Stroke, cut, items, opening, rooms, shell, stroke, text, wall
from tests.test_rooms_open import dashes, note, zones

P = load_params(None)
Floats = npt.NDArray[np.float64]


def vec(*values: float) -> Floats:
    return np.array(values, dtype=np.float64)


def work() -> Work:
    """Счётчик внутри шага: предел взят из params и далёк от этих фикстур."""
    counter = Work(P)
    counter.attempt(lambda: None, None)
    return counter


def lines(*rows: tuple[float, float, float, float]) -> Floats:
    return np.array(rows, dtype=np.float64)


def test_every_limit_is_used_and_explained() -> None:
    """Порог, которого нет в коде, — мёртвая запись; порог без пояснения нечем обосновать."""
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
    known = {name for name in raw if name.startswith("room_")}
    code = "".join(p.read_text("utf-8") for p in Path(room_items.__file__).parent.glob("room*.py"))
    assert set(re.findall(r'\.(?:num|count|nums|text)\(\s*"(room_\w+)"', code)) == known
    assert min(len(str(raw[name]["note"])) for name in known) > 20


# --- свободное место ----------------------------------------------------------------------------


def test_field_goes_one_metre_around() -> None:
    assert field_box(box(0, 0, 100, 200), P).bounds == (-1000, -1000, 1100, 1200)


@pytest.mark.parametrize(("over", "out"), [(499, False), (501, True)])
@pytest.mark.parametrize("side", [0, 1, 2, 3], ids=["left", "down", "right", "up"])
def test_face_goes_out_by_any_side(side: int, over: float, out: bool) -> None:
    """Наружу — дальше 500 мм за препятствия, в любую одну сторону."""
    bounds = [1000.0, 1000.0, 4000.0, 2000.0]
    bounds[side] = (-over, -over, 5000 + over, 3000 + over)[side]
    assert goes_out(box(*bounds), box(0, 0, 5000, 3000), P) == out


@pytest.mark.parametrize(
    ("free", "count"),
    [
        (box(0, 0, 105, 5000), 1),  # щель уже 100 мм — не пол
        (box(0, 0, 95, 5000), 0),
        (box(0, 0, 600, 510), 1),  # 0,306 м²
        (box(0, 0, 600, 490), 0),  # 0,294 м²
    ],
    ids=["passage", "slot", "room", "shaft"],
)
def test_free_place_that_is_a_face(free: Polygon, count: int) -> None:
    assert len(free_faces(free, P)) == count


@pytest.mark.parametrize(("bend", "corners"), [(3, 4), (5, 5)])
def test_small_bend_is_straightened(bend: float, corners: int) -> None:
    (face,) = free_faces(Polygon([(0, 0), (2500, -bend), (5000, 0), (5000, 3000), (0, 3000)]), P)
    assert len(face.exterior.coords) - 1 == corners


@pytest.mark.parametrize(("seam", "parts"), [(5, 1), (7, 2)])
def test_seam_between_walls(seam: float, parts: int) -> None:
    whole = sealed([box(0, 0, 1000, 100), box(1000 + seam, 0, 2000, 100)], P)
    assert len(shapely.get_parts(whole)) == parts


# --- проём --------------------------------------------------------------------------------------


def closed(
    width: float, expected: float = 900, thick: float = 100, extra: Sequence[Polygon] = ()
) -> tuple[int, int] | None:
    """Длина и толщина затвора в просвете `width` между торцами стен; ждали `expected`×100 мм.

    Затвор заходит на стены по 2 мм с каждой стороны.
    """
    ends = [box(-1000, 0, 0, thick), box(width, 0, width + 1000, thick)]
    solid = Solid(shapely.union_all([*ends, *extra]))
    found = fit(solid, Guess(vec(width / 2, thick / 2), vec(1, 0), expected, 100), P)
    if found is None:
        return None
    x0, y0, x1, y1 = found[0].bounds
    return round(x1 - x0), round(y1 - y0)


@pytest.mark.parametrize(
    ("width", "expected", "fits"),
    [
        (1340, 1000, True),  # ждали 1000: отклонение до 35 %, 350 мм
        (1360, 1000, False),
        (540, 400, True),  # ждали 400: 35 % — это 140, но не меньше 150 мм
        (560, 400, False),
        (2990, 2900, True),  # шире 3000 мм затвором не закрывается
        (3010, 2900, False),
    ],
)
def test_width_of_opening(width: float, expected: float, fits: bool) -> None:
    assert closed(width, expected) == ((width + 4, 100) if fits else None)


@pytest.mark.parametrize(
    ("thick", "depth"),
    [
        (40, 40),  # толщина — по откосам
        (20, 100),  # откос короче 30 мм — касание угла, толщина остаётся ожидаемой
        (690, 690),
        (710, 100),  # глубже 700 мм откос не ищется
    ],
)
def test_depth_of_opening(thick: float, depth: int) -> None:
    assert closed(900, thick=thick) == (904, depth)


@pytest.mark.parametrize(("clear", "fits"), [(70, True), (50, False)])
def test_opening_is_free_from_both_sides(clear: float, fits: bool) -> None:
    """Стена вдоль просвета ближе 60 мм: это место вдоль стены, а не проём."""
    along = box(0, 100 + clear, 900, 400)
    assert closed(900, extra=[along]) == ((904, 100) if fits else None)


@pytest.mark.parametrize(("taken", "fits"), [(600, True), (640, False)])
def test_closer_is_not_laid_on_a_wall(taken: float, fits: bool) -> None:
    """Затвор 1004×100 занят на (400 + taken × 40) / 100 400: 24,3 % и 25,9 % при пределе 25 %."""
    inside = box(500 - taken / 2, 0, 500 + taken / 2, 40)
    assert closed(1000, 1000, extra=[inside]) == ((1004, 100) if fits else None)


@pytest.mark.parametrize(
    ("lean", "length", "found"),
    [(8.7, 100, True), (9.4, 100, False), (0, 32, True), (0, 28, False)],
    ids=["5.0deg", "5.4deg", "32mm", "28mm"],
)
def test_jambs_of_door_block(lean: float, length: float, found: bool) -> None:
    """Откосы параллельны до 5,1° (косинус 0,996) и не короче 30 мм; наклон — мм на 100 мм."""
    jambs = (((0.0, 0.0), (0.0, 100.0)), ((900.0, 0.0), (900.0 + lean * length / 100, length)))
    guess = _jamb_guess(Door("B1", "D1", (450, 400), 900, 900, None, jambs), P)
    assert (guess is not None) == found


@pytest.mark.parametrize(
    ("gap", "thick", "lean", "found"),
    [
        (510, 100, 0, True),  # просвет от торца стены до препятствия: 500–1400 мм
        (490, 100, 0, False),
        (1390, 100, 0, True),
        (1410, 100, 0, False),
        (900, 690, 0, True),  # торец до 700 мм
        (900, 710, 0, False),
        (900, 32, 0, True),  # и от 30 мм
        (900, 28, 0, False),
        (900, 100, 95, True),  # угол торца 90° ± 43,5°: синус 0,725
        (900, 100, 110, False),  # 90° ± 47,7°: синус 0,673
    ],
)
def test_gap_from_wall_end(gap: float, thick: float, lean: float, found: bool) -> None:
    """`lean` — на сколько верх торца сдвинут против низа, мм; просвет — от середины торца."""
    end = Polygon([(-2000, 0), (-lean / 2, 0), (lean / 2, thick), (-2000, thick)])
    # грань препятствия — поперёк просвета, который идёт по нормали к торцу
    size = float(np.hypot(lean, thick))
    n, along = vec(thick, -lean) / size, vec(lean, thick) / size
    mid = vec(0, thick / 2) + n * gap
    corners = [mid - along * 3000, mid - along * 3000 + n * 3000]
    corners += [mid + along * 3000 + n * 3000, mid + along * 3000]
    solid = Solid(shapely.union_all([end, Polygon([tuple(c) for c in corners])]))
    assert [round(g.width) for g in end_gaps(solid, P)] == ([gap] if found else [])


DOOR = Door("B1", "D1", (0.0, 0.0), 900, 900, None)


@pytest.mark.parametrize(
    ("far", "width", "near"),
    [(780, 900, True), (795, 900, False), (100, 1040, True), (100, 1060, False)],
)
def test_gap_near_door_block(far: float, width: float, near: bool) -> None:
    """Полотно 900 с запасом 150 — 1050 мм: просвет не шире и не дальше 0,75 от него, 787 мм."""
    gap = Guess(vec(far, 0), vec(1, 0), width, 100)
    assert _near_door(DOOR, [gap], P) == ([gap] if near else [])


@pytest.mark.parametrize(("far", "near"), [(780, True), (795, False)])
def test_room_near_door_block(far: float, near: bool) -> None:
    assert beside(DOOR, box(far, -500, far + 2000, 500), Solid(Polygon()), [], P) == near


@pytest.mark.parametrize(("part", "count"), [(110, 1), (90, 0)])
def test_opening_that_touches_room(part: float, count: int) -> None:
    """Проём лежит на контуре помещения частью; короче 100 мм — касание угла."""
    at = 2000 - part
    gate = Closer(box(at, -100, at + 900, 0), KIND_DOOR, "o1", (at, -50), (at + 900, -50))
    found = contacts(box(0, 0, 2000, 1500), [gate], P)
    assert [round(c.width) for c in found] == [part] * count


# --- остекление ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("other", "found"),
    [
        ((0, 90, 1000, 90), True),  # грани витража в 80–500 мм друг от друга
        ((0, 70, 1000, 70), False),
        ((0, 490, 1000, 490), True),
        ((0, 510, 1000, 510), False),
        ((0, 200, 510, 200), True),  # рядом с двумя из трёх точек: 200, 500, 800 мм
        ((0, 200, 490, 200), False),
        ((490, 200, 1000, 200), True),
        ((510, 200, 1000, 200), False),
        ((190, 200, 510, 200), True),
        ((210, 200, 510, 200), False),
        ((0, 200, 1000, 296), True),  # наклон 5,5°
        ((0, 200, 1000, 314), False),  # 6,5°
    ],
)
def test_pair_of_facade_lines(other: tuple[float, float, float, float], found: bool) -> None:
    line = (0.0, 0.0, 1000.0, 0.0)
    assert (list(line) in _paired(lines(line, other), P, work()).tolist()) == found


@pytest.mark.parametrize(("far", "count"), [(1490, 2), (1510, 0)])
def test_facade_lines_near_building_outline(far: float, count: int) -> None:
    """Дальше 1500 мм от наружного контура здания пары нет: вторая линия осталась одна."""
    pair = lines((0, far, 1000, far), (0, far - 100, 1000, far - 100))
    found = facade(pair, LineString([(-5000, 0), (5000, 0)]), P, work())
    assert len([g for g in shapely.get_parts(found) if not g.is_empty]) == count


@pytest.mark.parametrize(("gap", "rings"), [(7900, 1), (8100, 2)])
def test_building_outline_closes_gaps(gap: float, rings: int) -> None:
    solid = shapely.union_all([box(0, 0, 100, 5000), box(100 + gap, 0, 200 + gap, 5000)])
    assert len(shapely.get_parts(outline(solid, P))) == rings


@pytest.mark.parametrize(
    ("size", "shade", "found"), [(310, 0.24, 1), (290, 0.24, 0), (310, 0.26, 0)]
)
def test_facade_line_is_long_and_dark(size: float, shade: float, found: int) -> None:
    """Просвет 250 мм в стене закрывают две обводки: не короче 300 мм и не светлее 0,25."""
    ink = [stroke((x, 580), (x, 580 + size), shade) for x in (2020, 2170)]
    walls = cut(shell(2000, 1500), box(2000, 600, 2100, 850))
    assert len(items(rooms(walls, text({"1-1/1": (1000, 800)}), ink=ink))) == found


def test_window_line_is_extended_by_40() -> None:
    lintel = box(0, 0, 1500, 100)
    window, _ = opening("window", lintel, width=1500)
    ring: BaseGeometry = LineString([(0, -500), (1500, -500)])
    (line,) = windows([window], {"o1": lintel}, box(0, 0, 1500, 1000), ring, P)
    assert sorted([line.a, line.b]) == [(-40, 0), (1540, 0)]


# --- потерянная кладка --------------------------------------------------------------------------


def lost(
    known: int = 40, more: int = 5, tick: float = 100, thick: float = 200, side: float = 100
) -> int:
    """Сколько потерянных стен найдено: `known` штрихов кладки в распознанной стене и `more` — между
    двумя тёмными линиями в `thick` мм друг от друга, концами упёртыми в стены; крайние штрихи не
    доходят до них на `side` мм."""
    solid = shapely.union_all([box(-100, 0, 0, 3000), box(2000, 0, 2100, 3000)])
    masonry = box(0, 0, 2000, 200)
    mid = 1000 + thick / 2
    ticks: list[Stroke] = [
        stroke((x, 100 - tick / 2), (x, 100 + tick / 2), 0.5, 0.1)
        for x in np.linspace(50, 1950, known).tolist()
    ]
    ticks += [
        stroke((x, mid - tick / 2), (x, mid + tick / 2), 0.5, 0.1)
        for x in np.linspace(side, 2000 - side, more).tolist()
    ]
    dark = [stroke((0, y), (2000, y)) for y in (1000, 1000 + thick)]
    return len(lost_masonry(Ink.of([*ticks, *dark]), masonry, solid.union(masonry), P, work()))


@pytest.mark.parametrize(
    ("case", "found"),
    [
        ({"thick": 290}, 1),  # ячейка до 300 мм
        ({"thick": 310}, 0),
        ({"known": 20, "more": 4}, 1),  # не меньше 20 штрихов внутри стен
        ({"known": 19, "more": 4}, 0),
        ({"known": 80, "more": 19}, 1),  # вне стен 19,2 % таких штрихов при пределе 20 %
        ({"known": 80, "more": 21}, 0),  # 20,8 %
        ({"tick": 41}, 1),  # штрих не короче 40 мм
        ({"tick": 39}, 0),
        ({"side": 390}, 1),  # до угла ячейки √(390² + 50²) = 393 мм при пределе 400
        ({"side": 400}, 0),  # 403 мм: конец ячейки не виден
    ],
    ids=str,
)
def test_lost_masonry_limits(case: dict[str, int], found: int) -> None:
    assert lost(**case) == found


# --- линии и пунктир ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("face", "line", "kept"),
    [
        (box(0, 0, 1000, 1000), (500, 28, 500, 1000), 1),  # конец до 30 мм от стены
        (box(0, 0, 1000, 1000), (500, 32, 500, 1000), 0),
        (box(0, 0, 1000, 1000), (500, -28, 500, 1000), 1),
        (box(0, 0, 1000, 1000), (500, -32, 500, 1000), 0),  # сквозь стену: ось
        (box(0, 0, 1000, 1000), (21, 0, 21, 1000), 1),  # ближе 20 мм — линия самой стены
        (box(0, 0, 1000, 1000), (19, 0, 19, 1000), 0),
        (box(0, 0, 1000, 52), (500, 0, 500, 52), 1),  # не короче 50 мм
        (box(0, 0, 1000, 48), (500, 0, 500, 48), 0),
    ],
)
def test_border_line(face: Polygon, line: tuple[float, float, float, float], kept: int) -> None:
    dark = lines(line)
    assert len(_borders(face, _core(face, P), dark, dark, P, work())) == kept


@pytest.mark.parametrize(
    ("step", "count", "size", "found"),
    [
        (390, 3, 1000, True),  # шаг ступеней до 400 мм
        (410, 3, 1000, False),
        (300, 2, 1000, False),  # кроме самой линии — ещё три
        (300, 3, 810, True),  # каждая перекрывает её на 80 %
        (300, 3, 790, False),
        (22, 3, 1000, True),  # ближе 20 мм — та же линия, начерченная дважды
        (18, 3, 1000, False),
    ],
)
def test_stair_step(step: float, count: int, size: float, found: bool) -> None:
    others = [[[0.0, step * n], [size, step * n]] for n in range(1, count + 1)]
    line = LineString([(0, 0), (1000, 0)])
    assert _step(line, np.array([[[0.0, 0.0], [1000.0, 0.0]], *others]), P) == found


@pytest.mark.parametrize(
    ("dash", "gaps", "found"),
    [
        ((200, 200, 200, 200), (100, 100, 100), True),
        ((300, 300, 300), (100, 100), False),  # штрихов не меньше четырёх
        ((180, 180, 180, 180), (100, 100, 100), True),  # линия 1020 мм
        ((170, 170, 170, 170), (100, 100, 100), False),  # 980 мм при пределе 1000
        ((200, 200, 200, 200), (100, 100, 109), True),  # просветы равны до 10 %
        ((200, 200, 200, 200), (100, 100, 111), False),
        ((200, 200, 200, 219, 200), (100, 100, 100, 100), True),  # и штрихи тоже
        ((200, 200, 200, 221, 200), (100, 100, 100, 100), False),
    ],
)
def test_rhythm_of_dashes(dash: tuple[float, ...], gaps: tuple[float, ...], found: bool) -> None:
    run = Run(LineString([(0, 0), (sum(dash) + sum(gaps), 0)]), dash, gaps)
    assert run.rhythm(P, even=True) == ((dash[0], 100) if found else None)


@pytest.mark.parametrize(("end", "beside_wall"), [(1900, True), (1880, False)])
def test_dashes_along_wall(end: float, beside_wall: bool) -> None:
    """Линия 1000 мм проверяется в 18 точках через 52,6 мм. Стена рядом до x = `end`: у 17 точек
    (94 %) и у 16 (89 %) при пределе 90 %."""
    face = box(0, 0, 3000, 3000).union(box(end, -2000, 3000, 0))
    assert isinstance(face, Polygon)
    assert _along_wall(LineString([(1000, 200), (2000, 200)]), face, P) == beside_wall


@pytest.mark.parametrize(
    ("height", "step", "shade", "found"),
    [
        (2640, 650, 0.75, 1),  # пунктир кончается на 2350 мм: до стены 290 из 300
        (2660, 650, 0.75, 0),
        (2700, 740, 0.75, 1),  # просвет 340 мм при пределе 350, до стены 80
        (2760, 760, 0.75, 0),  # 360
        (3000, 650, 0.89, 1),  # светлее 0,9 — не пунктир зоны
        (3000, 650, 0.91, 0),
    ],
)
def test_dashes_of_kitchen_zone(height: float, step: float, shade: float, found: int) -> None:
    out = rooms(
        cut(shell(5000, height)),
        text({"1-1/1": (900, 1500)}, zones=[note(4000, 1500, 2000 * height / 1e6)]),
        ink=dashes((3000, 0), (3000, height), step=step, shade=shade),
    )
    assert len(zones(out)) == found


# --- сверка с экспликацией ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("area", "row", "off"),
    [(2.14, 2.0, False), (2.16, 2.0, True), (20.9, 20.0, False), (21.1, 20.0, True)],
)
def test_area_check(area: float, row: float, off: bool) -> None:
    """Расхождение до 0,15 м² или 5 % — не замечание."""
    assert _mismatch(area * 1e6, RoomRow("1-1/1", "Зал", "", row), P) == off


L_SHAPE = box(0, 0, 5000, 4000).difference(box(3000, 2000, 5000, 4000))


@pytest.mark.parametrize(
    ("whole", "duct", "row", "cut_out"),
    [
        (box(0, 0, 2000, 1500), box(0, 0, 300, 366), 3.0, True),  # короб 0,11 при пределе 0,1 м²
        (box(0, 0, 2000, 1500), box(0, 0, 300, 300), 3.0, False),  # 0,09
        (box(0, 0, 5000, 4000), box(0, 0, 1000, 420), 20.0, True),  # 0,42 при пределе 2 %, 0,4 м²
        (box(0, 0, 5000, 4000), box(0, 0, 1000, 380), 20.0, False),  # 0,38
        (box(0, 0, 2500, 2000), box(0, 0, 400, 500), 4.97, True),  # 0,20 при недостаче 0,17
        (box(0, 0, 2500, 2000), box(0, 0, 400, 500), 4.95, False),  # при 0,15: больше 25 %
        (L_SHAPE, box(3500, 1600, 4690, 2000), 16.0, True),  # посреди стены до 1200 мм
        (L_SHAPE, box(3500, 1600, 4710, 2000), 16.0, False),
    ],
)
def test_cut_beside_wall(whole: Polygon, duct: Polygon, row: float, cut_out: bool) -> None:
    face = whole.difference(duct)
    assert isinstance(face, Polygon)
    assert _wall_cut(face, RoomRow("1-1/1", "Санузел", "", row), P) == cut_out


@pytest.mark.parametrize(("part", "ids"), [(45, ["w1"]), (35, [])])
def test_wall_of_room(part: float, ids: list[str]) -> None:
    """Стена касается помещения на `part` мм; с допуском 5 мм вокруг угла — на `part` + 10."""
    side = wall("w1", box(2000, 1500 - part, 2100, 3000))
    face = box(0, 0, 2000, 1500)
    assert walls_near(face, [side], STRtree([side.polygon]), P) == ids
