"""cad_walls v1.37: ось подтверждена, только если её линия одна; иначе - центр кружка."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pymupdf
import pytest

from cad_walls.axes import read_axes
from cad_walls.params import load_params
from tests.test_axes import Circle, D, _dashed, _grid, _grid_lines, _polygon
from tests.test_v137 import Line, R, _aside, _by_mark, _slanted

P = load_params(None)
TOP = 500.0 - R - 12  # конец радиального отрезка выноски кружка нижнего ряда
AXIS: Line = ((166.0, 500.0 - R - 24), (166.0, 60.0))
WALL: Line = ((180.0, 380.0), (180.0, 280.0))  # чужая прямая через центр кружка «3.2»


def _rest() -> list[Line]:
    """Линии сетки `_grid` без оси «3.2»."""
    return [line for line in _grid_lines() if line[0][0] != 180.0]


def _read(
    tmp_path: Path,
    circles: Sequence[Circle],
    lines: Sequence[Line],
    solid: Sequence[Line] = (),
    zone: tuple[float, float, float, float] | None = None,
    size: tuple[float, float] = (800.0, 600.0),
) -> dict[str, object]:
    """Оси листа: `lines` - штрихпунктир, `solid` - сплошные отрезки, `size` - размер листа."""
    doc = pymupdf.open()
    page = doc.new_page(width=size[0], height=size[1])
    for cx, cy, d, text in circles:
        ring = _polygon(cx, cy, d)
        page.draw_polyline([*ring, ring[0]], color=(0, 0, 0))
        page.insert_text((cx - 5, cy + 3), text, fontsize=7, fontname="helv")
    for a, b in lines:
        _dashed(page, a, b)
    for a, b in solid:
        page.draw_line(a, b)
    pdf = tmp_path / "s.pdf"
    doc.save(str(pdf))
    doc.close()
    return read_axes(pdf, 0, P, zone)


def _expect(block: dict[str, object], label: str, pos: float, confirmed: bool) -> None:
    item = _by_mark(block)[(label, "vertical")]
    assert (item["pos_pt"], item["confirmed"]) == (pytest.approx(pos, abs=0.05), confirmed)


@pytest.mark.parametrize(
    "leader",
    [
        # два излома
        [((180.0, 500.0 - R), (180.0, TOP)), ((180.0, TOP), (172.0, TOP - 8)),
         ((172.0, TOP - 8), (166.0, TOP - 20)), ((166.0, TOP - 20), (166.0, 60.0))],
        # один наклонный отрезок от окружности
        [((179.0, 500.0 - R), (166.0, TOP - 12)), ((166.0, TOP - 12), (166.0, 60.0))],
        # ось начинается через разрыв 2 пт после выноски
        [*_aside(180.0, 166.0), ((166.0, TOP - 14), (166.0, 60.0))],
        # выноски нет, у оси своего кружка нет
        [((166.0, TOP), (166.0, 60.0))],
    ],
)  # fmt: skip
def test_far_foreign_line_does_not_confirm(tmp_path: Path, leader: list[Line]) -> None:
    # Выноска не распознана, а через центр кружка в шести диаметрах от него проходит грань стены.
    _expect(_read(tmp_path, _grid(), [*_rest(), WALL], leader), "3.2", 180.0, False)


def test_far_slanted_line_does_not_turn_the_axis(tmp_path: Path) -> None:
    # Наклонная прямая через центр длиннее оси, но начинается в десяти диаметрах от кружка.
    u = (math.cos(math.radians(-63.0)), math.sin(math.radians(-63.0)))
    slant: Line = ((180 + u[0] * 170, 500 + u[1] * 170), (180 + u[0] * 520, 500 + u[1] * 520))
    lines = [*_rest(), ((180.0, 480.0), (180.0, 290.0))]
    _expect(_read(tmp_path, _grid(), lines, [slant]), "3.2", 180.0, True)
    # своей линии у кружка нет вовсе: направление - по ряду, без подтверждения
    _expect(_read(tmp_path, _grid(), _rest(), [slant]), "3.2", 180.0, False)


def test_slanted_line_touching_the_bubble_is_a_second_candidate(tmp_path: Path) -> None:
    # Обе прямые подходят к кружку: ось не подтверждена, а направление остаётся как у ряда.
    u = (math.cos(math.radians(-63.0)), math.sin(math.radians(-63.0)))
    slant: Line = ((180 + u[0] * R, 500 + u[1] * R), (180 + u[0] * 500, 500 + u[1] * 500))
    _expect(_read(tmp_path, _grid(), _grid_lines(), [slant]), "3.2", 180.0, False)


def test_short_second_line_at_the_bubble_is_a_candidate(tmp_path: Path) -> None:
    # Своя линия кружка коротка для оси, а наклонная грань рядом длинна: выбирать между ними нельзя.
    u = (math.cos(math.radians(-63.0)), math.sin(math.radians(-63.0)))
    slant: Line = ((180 + u[0] * R, 500 + u[1] * R), (180 + u[0] * 300, 500 + u[1] * 300))
    own: Line = ((180.0, 500.0 - R), (180.0, 460.0 - R))
    item = [
        i for (m, _), i in _by_mark(_read(tmp_path, _grid(), _rest(), [slant, own])).items()
        if m == "3.2"
    ]  # fmt: skip
    assert [i["confirmed"] for i in item] in ([], [False])


def test_fork_with_a_broken_branch_is_ambiguous(tmp_path: Path) -> None:
    # У настоящей ветви разрыв 2 пт, вторая ведёт к чужой целой линии.
    fork: list[Line] = [((180.0, TOP), (194.0, TOP - 12)), ((194.0, TOP - 12), (194.0, 60.0))]
    own: list[Line] = [*_aside(180.0, 166.0), ((166.0, TOP - 14), (166.0, 60.0))]
    _expect(_read(tmp_path, _grid(), _rest(), [*fork, *own]), "3.2", 180.0, False)


@pytest.mark.parametrize("turn", [30, 60, 80])
def test_axis_through_centre_and_slanted_face_are_two_candidates(tmp_path: Path, turn: int) -> None:
    # Штрих оси упёрся в вершину наклонной грани; сама ось идёт дальше через центр кружка.
    y = TOP - 3 / math.tan(math.radians(turn))
    face: list[Line] = [((180.0, TOP), (183.0, y)), ((183.0, y), (183.0, 100.0))]
    own: list[Line] = [((180.0, 500.0 - R), (180.0, TOP)), ((180.0, TOP - 4), (180.0, 60.0))]
    _expect(_read(tmp_path, _grid(), _rest(), [*face, *own]), "3.2", 180.0, False)


@pytest.mark.parametrize(("tail", "ok"), [(9.0, False), (18.0, False), (30.0, True)])
def test_long_leader_does_not_shorten_the_axis(tmp_path: Path, tail: float, ok: bool) -> None:
    # Выноска 12 + 49 пт: короткий хвост осью не становится, какой бы длинной она ни была.
    leader: list[Line] = [
        ((180.0, 500.0 - R), (180.0, TOP)),
        ((180.0, TOP), (145.0, TOP - 35)),
        ((145.0, TOP - 35), (145.0, TOP - 35 - tail)),
    ]
    # ось «3.C» пересекает хвост: он стоит на плане, а не отдельным мелким видом
    circles, lines = (
        [*_grid(), (40.0, 430.0, D, "3.C")],
        [*_rest(), ((60.0, 430.0), (720.0, 430.0))],
    )
    _expect(_read(tmp_path, circles, lines, leader), "3.2", 145.0 if ok else 180.0, ok)


def _crossed(split: bool) -> tuple[list[Circle], list[Line], list[Line]]:
    """Кружки «3.2» (180) и «3.3» (200), чьи выноски перекрещены: ось «3.2» - 200, «3.3» - 180."""
    circles = [(200.0 if t == "3.3" else x, y, d, t) for x, y, d, t in _grid()]
    lines = [ln for ln in _rest() if ln[0][0] != 260.0]
    mid, end = (190.0, TOP - 15), TOP - 30
    solid: list[Line] = []
    for x, to in ((180.0, 200.0), (200.0, 180.0)):
        solid += [((x, 500.0 - R), (x, TOP)), ((to, end), (to, 60.0))]
        solid += [((x, TOP), mid), (mid, (to, end))] if split else [((x, TOP), (to, end))]
    return circles, lines, solid


def test_crossed_leaders_do_not_swap_marks(tmp_path: Path) -> None:
    whole = _read(tmp_path, *_crossed(split=False))
    _expect(whole, "3.2", 200.0, True)
    _expect(whole, "3.3", 180.0, True)
    # наклонные разбиты в точке пересечения: куда ведёт каждая, неизвестно
    broken = _read(tmp_path, *_crossed(split=True))
    _expect(broken, "3.2", 180.0, False)
    _expect(broken, "3.3", 200.0, False)


def test_section_shifted_beyond_tolerance_does_not_confirm_its_own_axis(tmp_path: Path) -> None:
    # Кружок «3.1» сечения стоит в 40 пт от оси плана: марка в конфликте, сетка сечения сдвинута.
    circles = [*_grid(), (140.0, 690.0, D, "3.1"), (420.0, 690.0, D, "3.9")]
    circles = [(x, y - 100, d, t) for x, y, d, t in circles]
    lines = [((a[0], a[1] - 100), (b[0], b[1] - 100)) for a, b in _grid_lines()]
    lines += [((x, 580.0), (x, 430.0)) for x in (140.0, 420.0)]
    block = _read(tmp_path, circles, lines)
    assert block["conflicts"] == ["3.1"]
    _expect(block, "3.9", 420.0, False)
    _expect(block, "3.2", 180.0, True)


@pytest.mark.parametrize("shift", [40.0, 400.0])
def test_axis_of_the_other_plan_is_not_confirmed(tmp_path: Path, shift: float) -> None:
    # Два плана с одной сеткой, нижний сдвинут вправо; вид - нижний, ось «4» есть только у верхнего.
    circles: list[Circle] = []
    lines: list[Line] = []
    for dx, y0, marks in ((0.0, 40.0, 4), (shift, 320.0, 3)):
        for k in range(marks):
            x = 150.0 + 80 * k + dx
            circles.append((x, y0 + 200, D, f"{k + 1}"))
            lines.append(((x, y0 + 185), (x, y0)))
        for name, y in (("A", y0 + 40), ("B", y0 + 140)):
            circles.append((60.0 + dx, y, D, f"{name}{'' if dx == 0 else '.2'}"))
            lines.append(((75.0 + dx, y), (dx + 520, y)))
    zone = (150.0 + shift, 330.0, 310.0 + shift, 500.0)
    block = _read(tmp_path, circles, lines, zone=zone, size=(1000.0, 600.0))
    _expect(block, "4", 390.0, False)
    if shift > 160:  # планы не перекрываются: вид выбирает свои кружки
        _expect(block, "2", 230.0 + shift, True)


def test_one_recognised_leader_of_two_keeps_the_axis(tmp_path: Path) -> None:
    # Оба кружка оси отодвинуты одинаково, выноска распознана у нижнего.
    circles = [*_grid(), *[(100.0 + 80 * k, 30.0, D, f"3.{k + 1}") for k in range(4)]]
    block = _read(tmp_path, circles, [*_rest(), AXIS], _aside(180.0, 166.0))
    assert block["conflicts"] == []
    _expect(block, "3.2", 166.0, True)


def test_two_leaders_to_different_lines_keep_the_centre(tmp_path: Path) -> None:
    # Кружки оси на обоих концах отодвинуты одинаково, а выноски ведут к разным прямым.
    circles = [*_grid(), *[(100.0 + 80 * k, 30.0, D, f"3.{k + 1}") for k in range(4)]]
    up: list[Line] = [
        ((180.0, 30.0 + R), (180.0, 30.0 + R + 12)),
        ((180.0, 30.0 + R + 12), (194.0, 30.0 + R + 24)),
        ((194.0, 30.0 + R + 24), (194.0, 250.0)),
    ]
    low: list[Line] = [*_aside(180.0, 166.0), ((166.0, TOP - 12), (166.0, 300.0))]
    block = _read(tmp_path, circles, _rest(), [*up, *low])
    assert block["conflicts"] == []
    _expect(block, "3.2", 180.0, False)


@pytest.mark.parametrize("wall", [[], [WALL]])
def test_double_bubble_takes_the_leader_of_its_outer_ring(tmp_path: Path, wall: list[Line]) -> None:
    outer = D * 1.15
    circles = [*_grid(), *[(x, y, outer, "") for x, y, _, _ in _grid()]]
    r = outer / 2
    leader: list[Line] = [
        ((180.0, 500.0 - r), (180.0, 488.0 - r)),
        ((180.0, 488.0 - r), (166.0, 476.0 - r)),
        ((166.0, 476.0 - r), (166.0, 60.0)),
    ]
    _expect(_read(tmp_path, circles, [*_rest(), *wall], leader), "3.2", 166.0, True)


def test_double_bubble_with_two_lines_is_ambiguous(tmp_path: Path) -> None:
    # Выноска отходит от внешней окружности, а через центр от внутренней идёт ещё одна прямая.
    outer = D * 1.15
    circles = [*_grid(), *[(x, y, outer, "") for x, y, _, _ in _grid()]]
    r = outer / 2
    leader: list[Line] = [
        ((180.0, 500.0 - r), (180.0, 488.0 - r)),
        ((180.0, 488.0 - r), (166.0, 476.0 - r)),
        ((166.0, 476.0 - r), (166.0, 60.0)),
        ((180.0, 480.0 - r), (180.0, 60.0)),
    ]
    _expect(_read(tmp_path, circles, _rest(), leader), "3.2", 180.0, False)


@pytest.mark.parametrize("times", [2, 3])
def test_overlapping_strokes_count_once(tmp_path: Path, times: int) -> None:
    stroke: Line = ((180.0, 500.0 - R), (180.0, 475.0 - R))
    _expect(_read(tmp_path, _grid(), _rest(), [stroke] * times), "3.2", 180.0, False)


@pytest.mark.parametrize("side", [1, -1])
def test_leader_of_a_slanted_axis(tmp_path: Path, side: int) -> None:
    marks = {"1": (250.0, 300.0), "2": (350.0, 300.0), "3": (450.0, 300.0)}
    circles, lines = _slanted(63.0, marks, 240)
    u = (math.cos(math.radians(63.0)), math.sin(math.radians(63.0)))

    def at(along: float, off: float) -> tuple[float, float]:
        s = along - 240
        return 350 + u[0] * s - u[1] * off * side, 300 + u[1] * s + u[0] * off * side

    circles = [c for c in circles if c[3] != "2"] + [(*at(0, 14), D, "2")]
    solid = [(at(R, 14), at(R + 12, 14)), (at(R + 12, 14), at(R + 24, 0))]
    solid += [(at(R + 24, 0), at(480, 0))]
    item = _by_mark(_read(tmp_path, circles, [lines[0], lines[2]], solid))[("2", "oblique")]
    x, y = cast(list[float], item["point_pt"])
    assert (x - 350) * u[1] - (y - 300) * u[0] == pytest.approx(0.0, abs=0.1)
    assert item["confirmed"] is True


def test_mark_in_two_slanted_families_is_a_conflict(tmp_path: Path) -> None:
    # Одна марка у осей двух близких направлений: которая из них ось листа, неизвестно.
    first, a = _slanted(63.0, {"1": (150.0, 300.0), "2": (250.0, 300.0), "3": (350.0, 300.0)})
    second, b = _slanted(64.5, {"1": (450.0, 300.0), "5": (550.0, 300.0), "6": (650.0, 300.0)})
    block = _read(tmp_path, [*first, *second], [], [*a, *b])
    assert block["conflicts"] == ["1"]
    assert {m for m, _ in _by_mark(block)} == {"2", "3", "5", "6"}


def test_fan_of_close_directions_is_not_lost(tmp_path: Path) -> None:
    # Оси веером через 0,4°: параллельных пар нет, но оси на листе есть.
    circles: list[Circle] = []
    lines: list[Line] = []
    for label, angle, x in (("1", 63.0, 150.0), ("2", 63.4, 250.0), ("3", 63.8, 350.0)):
        c, ln = _slanted(angle, {label: (x, 300.0)})
        circles, lines = [*circles, *c], [*lines, *ln]
    got = _by_mark(_read(tmp_path, circles, [], lines))
    assert {m for m, _ in got} == {"1", "2", "3"}


def test_close_slanted_directions_do_not_make_a_grid(tmp_path: Path) -> None:
    # Два направления в 0,4° друг от друга положение листа не задают: для посадки это одно.
    first, a = _slanted(63.4, {"1": (150.0, 300.0), "2": (250.0, 300.0)})
    second, b = _slanted(63.8, {"3": (450.0, 300.0), "4": (550.0, 300.0)})
    block = _read(tmp_path, [*first, *second], [], [*a, *b])
    assert block["status"] == "partial"
    angles = {i["angle_deg"] for i in _by_mark(block).values()}
    assert len(angles) == 2


def test_slanted_mark_of_two_plans_is_a_conflict(tmp_path: Path) -> None:
    # Два повёрнутых плана с одной сеткой, второй сдвинут на 16 пт поперёк осей. У «1» линия есть
    # на втором плане, у «2» - на первом: оси разных видов вместе не подтверждаются.
    first, a = _slanted(63.0, {"1": (150.0, 200.0), "2": (230.0, 200.0), "3": (310.0, 200.0)})
    step = 16 / math.sin(math.radians(63))
    second, b = _slanted(
        63.0, {m: (150.0 + 80 * k + 200 / math.tan(math.radians(63)) + step, 400.0)
               for k, m in enumerate("123")}
    )  # fmt: skip
    block = _read(tmp_path, [*first, *second], [], [a[1], a[2], b[0], b[2]])
    assert not any(i["confirmed"] for i in _by_mark(block).values())


def test_slanted_mark_of_the_corner_scheme_is_not_an_axis_of_the_plan(tmp_path: Path) -> None:
    # Кружок схемы корпусов в углу листа мельче осей плана в 1,7 раза, а угол линии тот же.
    plan, a = _slanted(63.0, {"1": (500.0, 200.0), "2": (580.0, 200.0)})
    scheme, b = _slanted(63.0, {"9": (740.0, 200.0)})
    small = [(x, y, D / 1.7, t) for x, y, _d, t in scheme]
    got = _by_mark(_read(tmp_path, [*_grid(), *plan, *small], _grid_lines(), [*a, *b]))
    assert {m for m, o in got if o == "oblique"} == {"1", "2"}


def test_slanted_axes_of_a_shifted_plan_are_not_confirmed(tmp_path: Path) -> None:
    # Справа фрагмент другого плана: марка «3.1» у него в 330 пт от той же марки плана.
    slanted, faces = _slanted(63.0, {"7": (560.0, 200.0), "8": (640.0, 200.0)})
    circles = [*_grid(), (430.0, 500.0, D, "3.1"), *slanted]
    lines = [(a, (min(b[0], 420.0), b[1])) for a, b in _grid_lines()]
    lines.append(((430.0, 500.0 - R), (430.0, 400.0)))
    got = _by_mark(_read(tmp_path, circles, lines, faces))
    assert [got[(m, "oblique")]["confirmed"] for m in "78"] == [False, False]


@pytest.mark.parametrize(("x", "ok"), [(100.0, True), (105.0, False)])
def test_unread_mark_of_the_section_shows_the_shift(tmp_path: Path, x: float, ok: bool) -> None:
    # Ось «3.9» есть только у сечения, а у его кружка «3.1» линии нет: сдвиг сетки сечения виден по
    # месту этого кружка.
    circles = [*_grid(), (x, 1100.0, D, "3.1"), (420.0, 1100.0, D, "3.9")]
    lines = [*_grid_lines(), ((420.0, 1090.0), (420.0, 640.0))]
    block = _read(tmp_path, circles, lines, size=(800.0, 1200.0))
    _expect(block, "3.1", 100.0, True)
    _expect(block, "3.9", 420.0, ok)


def test_single_line_on_the_sheet_confirms_nothing(tmp_path: Path) -> None:
    # Узел: номера позиций в кружках стоят в ряд, у одного из них проходит длинный стержень.
    marks: list[Circle] = [(150.0 + 90 * k, 300.0, D, str(k + 8)) for k in range(4)]
    rod: Line = ((240.0, 300.0 - R), (240.0, 60.0))
    got = _by_mark(_read(tmp_path, marks, [], [rod]))
    assert len(got) == 4 and not any(i["confirmed"] for i in got.values())


def test_lone_slanted_line_keeps_the_axis_at_the_bubble(tmp_path: Path) -> None:
    # Своей линии у «3.2» нет, а от окружности идёт одна длинная косая: других осей под этим углом
    # на листе нет, поэтому ось остаётся в своём ряду по центру кружка.
    slope: Line = ((180.0 + R * 0.5, 500.0 - R * 0.87), (180.0 + 200 * 0.5, 500.0 - 200 * 0.87))
    _expect(_read(tmp_path, _grid(), _rest(), [slope]), "3.2", 180.0, False)
