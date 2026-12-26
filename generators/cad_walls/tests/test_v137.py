"""cad_walls v1.37: положение оси - по её линии, признак подтверждения, точный угол, виды листа."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pytest

from cad_walls.axes import read_axes
from cad_walls.params import load_params
from tests.test_axes import Circle, D, _grid, _grid_lines, make_axis_sheet

P = load_params(None)
Line = tuple[tuple[float, float], tuple[float, float]]
R = D / 2


def _by_mark(block: dict[str, object]) -> dict[tuple[str, str], dict[str, object]]:
    items = cast(list[dict[str, object]], block["items"])
    return {(str(i["label"]), str(i["orient"])): i for i in items}


def _aside(x: float, axis_x: float, y: float = 500.0) -> list[Line]:
    """Выноска отодвинутого кружка нижнего ряда: вверх от окружности и наклонно к началу оси.

    Отрезки короче 20 пт: `_dashed` рисует их сплошными, как на листах.
    """
    return [((x, y - R), (x, y - R - 12)), ((x, y - R - 12), (axis_x, y - R - 24))]


def _aside_sheet() -> tuple[list[Circle], list[Line]]:
    """Сетка `_grid`, где ось «3.2» стоит на x = 166, а её кружок отодвинут на x = 180."""
    lines = [line for line in _grid_lines() if line[0][0] != 180.0]
    axis: Line = ((166.0, 500.0 - R - 24), (166.0, 60.0))
    return _grid(), [*lines, axis, *_aside(180.0, 166.0)]


@pytest.mark.parametrize("rotation", [0, 90])
def test_bubble_moved_aside_takes_axis_from_its_leader(tmp_path: Path, rotation: int) -> None:
    circles, lines = _aside_sheet()
    pdf = make_axis_sheet(tmp_path / "a.pdf", circles, lines, rotation=rotation)
    got = _by_mark(read_axes(pdf, 0, P))
    orient = "horizontal" if rotation else "vertical"
    assert got[("3.2", orient)]["pos_pt"] == pytest.approx(166.0, abs=0.05)
    assert got[("3.1", orient)]["pos_pt"] == pytest.approx(100.0, abs=0.05)
    assert all(i["confirmed"] is True for i in got.values())
    # кружок остаётся там, где нарисован
    place = [100.0, 180.0] if rotation else [180.0, 500.0]
    assert got[("3.2", orient)]["bubbles_pt"] == [place]


def test_leader_beats_foreign_line_through_the_bubble(tmp_path: Path) -> None:
    # Через центр отодвинутого кружка проходит чужая прямая (грань стены вдали от кружка).
    circles, lines = _aside_sheet()
    wall: Line = ((180.0, 380.0), (180.0, 200.0))
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "b.pdf", circles, [*lines, wall]), 0, P))
    assert got[("3.2", "vertical")]["pos_pt"] == pytest.approx(166.0, abs=0.05)
    assert got[("3.2", "vertical")]["confirmed"] is True


def test_forked_leader_is_not_guessed(tmp_path: Path) -> None:
    # От выноски отходят два наклонных отрезка к двум прямым: которая из них ось, неизвестно.
    circles, lines = _aside_sheet()
    fork: list[Line] = [
        ((180.0, 500.0 - R - 12), (194.0, 500.0 - R - 24)),
        ((194.0, 500.0 - R - 24), (194.0, 60.0)),
    ]
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "c.pdf", circles, [*lines, *fork]), 0, P))
    assert got[("3.2", "vertical")]["pos_pt"] == pytest.approx(180.0, abs=0.05)
    assert got[("3.2", "vertical")]["confirmed"] is False
    assert got[("3.1", "vertical")]["confirmed"] is True


def test_square_step_of_a_wall_is_not_a_leader(tmp_path: Path) -> None:
    # Штрих оси у кружка упёрся в угол стены: ступень её контура ведёт вдоль грани в 2 пт от оси.
    lines = [line for line in _grid_lines() if line[0][0] != 180.0]
    top = 500.0 - R - 12
    lines += [((180.0, 500.0 - R), (180.0, top)), ((180.0, top - 20), (180.0, 60.0))]
    lines += [((180.0, top), (182.0, top - 0.02)), ((182.0, top - 0.02), (182.0, 100.0))]
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "i.pdf", _grid(), lines), 0, P))
    assert got[("3.2", "vertical")]["pos_pt"] == pytest.approx(180.0, abs=0.05)
    assert got[("3.2", "vertical")]["confirmed"] is True


def test_bubble_without_line_stays_unconfirmed(tmp_path: Path) -> None:
    lines = [line for line in _grid_lines() if line[0][0] != 180.0]
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "d.pdf", _grid(), lines), 0, P))
    assert got[("3.2", "vertical")]["pos_pt"] == pytest.approx(180.0, abs=0.05)
    assert got[("3.2", "vertical")]["confirmed"] is False
    assert got[("3.A", "horizontal")]["confirmed"] is True


def test_bubble_without_line_does_not_move_a_confirmed_axis(tmp_path: Path) -> None:
    # Второй кружок той же оси сверху стоит в 4 пт от линии и сам линии не имеет.
    circles = [*_grid(), (104.0, 30.0, D, "3.1"), (180.0, 30.0, D, "3.2"), (260.0, 30.0, D, "3.3")]
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "e.pdf", circles, _grid_lines()), 0, P))
    assert got[("3.1", "vertical")]["pos_pt"] == pytest.approx(100.0, abs=0.05)
    assert got[("3.1", "vertical")]["confirmed"] is True


def _slanted(
    angle: float, marks: dict[str, tuple[float, float]], half: float = 220.0
) -> tuple[list[Circle], list[Line]]:
    """Оси под углом с кружками на обоих концах: марка -> точка середины оси, `half` - полудлина."""
    u = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    circles: list[Circle] = []
    lines: list[Line] = []
    for label, (x, y) in marks.items():
        a, b = (x - u[0] * half, y - u[1] * half), (x + u[0] * half, y + u[1] * half)
        circles += [(*a, D, label), (*b, D, label)]
        lines.append(((a[0] + u[0] * 12, a[1] + u[1] * 12), (b[0] - u[0] * 12, b[1] - u[1] * 12)))
    return circles, lines


def test_close_directions_stay_separate_and_exact(tmp_path: Path) -> None:
    # Две части здания развёрнуты друг к другу на 1,5 градуса.
    first, first_lines = _slanted(63.0, {"7/1": (150.0, 300.0), "5/1": (250.0, 300.0)}, 240)
    second, second_lines = _slanted(64.5, {"09": (450.0, 300.0), "010": (550.0, 300.0)}, 240)
    pdf = make_axis_sheet(tmp_path / "f.pdf", [*first, *second], [*first_lines, *second_lines])
    block = read_axes(pdf, 0, P)
    assert block["conflicts"] == []
    got = _by_mark(block)
    assert set(got) == {(m, "oblique") for m in ("7/1", "5/1", "09", "010")}
    for mark, angle, x in (("7/1", 63.0, 150.0), ("09", 64.5, 450.0), ("010", 64.5, 550.0)):
        item = got[(mark, "oblique")]
        assert item["angle_deg"] == pytest.approx(angle, abs=0.02)
        assert item["confirmed"] is True
        # точка оси лежит на её линии
        px, py = cast(list[float], item["point_pt"])
        a = math.radians(angle)
        assert -(px - x) * math.sin(a) + (py - 300.0) * math.cos(a) == pytest.approx(0.0, abs=0.1)


def test_section_mark_does_not_shift_the_plan_axis(tmp_path: Path) -> None:
    # Под планом - сечение со своим кружком «3.1» в 5 пт от оси плана: линии обоих через центр.
    circles = [*_grid(), (105.0, 590.0, D, "3.1"), (420.0, 590.0, D, "3.9")]
    lines = [*_grid_lines(), ((105.0, 581.0), (105.0, 511.0)), ((420.0, 581.0), (420.0, 511.0))]
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "g.pdf", circles, lines), 0, P))
    assert got[("3.1", "vertical")]["pos_pt"] == pytest.approx(100.0, abs=0.05)
    assert got[("3.1", "vertical")]["confirmed"] is True
    # ось только сечения к сетке плана не привязана
    assert got[("3.9", "vertical")]["confirmed"] is False


def _two_plans() -> tuple[list[Circle], list[Line]]:
    """Два плана с одной сеткой друг под другом, нижний сдвинут вправо на 4 пт."""
    circles: list[Circle] = []
    lines: list[Line] = []
    for dx, y0, marks in ((0.0, 40.0, 4), (4.0, 320.0, 3)):
        for k in range(marks):
            x = 150.0 + 80 * k + dx
            circles.append((x, y0 + 200, D, f"{k + 1}"))
            lines.append(((x, y0 + 185), (x, y0)))
        for name, y in (("A", y0 + 40), ("B", y0 + 140)):
            circles.append((60.0 + dx, y, D, f"{name}{'' if dx == 0 else '.2'}"))
            lines.append(((75.0 + dx, y), (520.0, y)))
    return circles, lines


@pytest.mark.parametrize(
    ("zone", "shift"),
    [(None, 0.0), ((60.0, 40.0, 470.0, 220.0), 0.0), ((60.0, 330.0, 470.0, 500.0), 4.0)],
)
def test_plans_with_shifted_grids_are_not_averaged(
    tmp_path: Path, zone: tuple[float, float, float, float] | None, shift: float
) -> None:
    circles, lines = _two_plans()
    got = _by_mark(read_axes(make_axis_sheet(tmp_path / "h.pdf", circles, lines), 0, P, zone))
    for k in range(3):
        item = got[(str(k + 1), "vertical")]
        assert item["pos_pt"] == pytest.approx(150.0 + 80 * k + shift, abs=0.05)
        assert item["confirmed"] is True
    # ось «4» есть только на верхнем плане
    assert got[("4", "vertical")]["confirmed"] is (shift == 0.0)
