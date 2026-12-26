"""cad_walls v1.37: виды листа - план, разрез и схема расположения корпусов."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from tests.test_axes import Circle, D
from tests.test_v137 import Line, R, _by_mark
from tests.test_v137_ambiguity import _read

SIZE = (1600.0, 900.0)
SECTION = (90.0, 60.0, 1010.0, 480.0)  # прямоугольник вида разреза


def _plan(
    x0: float, y0: float, step: float, cols: Sequence[str], rows: Sequence[str]
) -> tuple[list[Circle], list[Line]]:
    """План с осями через `step`: кружки снизу и слева, линии пересекают весь план."""
    right, low = x0 + step * (len(cols) - 1) + 20, y0 + step * (len(rows) - 1) + 40
    circles: list[Circle] = [(x0 + step * k, low, D, m) for k, m in enumerate(cols)]
    circles += [(x0 - 40, y0 + step * k, D, m) for k, m in enumerate(rows)]
    lines: list[Line] = [((x, low - R), (x, y0 - 20)) for x, y, _, _ in circles if y == low]
    lines += [((x + R, y), (right, y)) for x, y, _, _ in circles if x == x0 - 40]
    return circles, lines


def _section(
    marks: Sequence[str], x0: float = 100.0, step: float = 300.0
) -> tuple[list[Circle], list[Line]]:
    """Разрез: параллельные оси, друг с другом не пересекаются."""
    circles: list[Circle] = [(x0 + step * k, 470.0, D, m) for k, m in enumerate(marks)]
    return circles, [((x, y - R), (x, 70.0)) for x, y, _, _ in circles]


def _confirmed(block: dict[str, object]) -> set[str]:
    return {m for (m, _), item in _by_mark(block).items() if item["confirmed"]}


@pytest.mark.parametrize(
    ("cols", "rows"),
    [
        (["1", "2", "3", "4", "5"], ["C", "E", "H", "K", "L"]),  # марки без корпуса
        (["7/1", "7/2", "7/3", "7/4", "7/5"], ["7/A", "7/B", "7/C", "7/D", "7/E"]),  # один корпус
        (["1/1", "2/1", "3/1", "4/1", "5/1"], ["1/A", "2/B", "3/C", "4/D", "5/E"]),  # пять
    ],
)
def test_corner_scheme_is_not_confirmed(
    tmp_path: Path, cols: list[str], rows: list[str]
) -> None:  # fmt: skip
    # Кружки схемы того же диаметра, что у плана, и их больше: марки на отбор не влияют.
    plan, a = _plan(100.0, 80.0, 200.0, ["3.1", "3.2", "3.3", "3.4"], ["3.A", "3.B", "3.C"])
    scheme, b = _plan(1200.0, 600.0, 45.0, cols, rows)
    block = _read(tmp_path, [*plan, *scheme], [*a, *b], size=SIZE)
    assert _confirmed(block) == {t for *_, t in plan}


def test_scheme_read_instead_of_the_plan_is_not_confirmed(tmp_path: Path) -> None:
    # Марки плана не читаются, осями листа стала схема: места прежние, подтверждения нет.
    scheme, lines = _plan(1200.0, 600.0, 45.0, ["7/1", "7/2", "7/3"], ["7/A", "7/B", "7/C"])
    block = _read(tmp_path, scheme, lines, size=SIZE)
    got = _by_mark(block)
    assert {m for m, _ in got} == {t for *_, t in scheme}
    assert got[("7/2", "vertical")]["pos_pt"] == pytest.approx(1245.0, abs=0.05)
    assert _confirmed(block) == set()


@pytest.mark.parametrize(("step", "ok"), [(80.0, False), (200.0, True)])
def test_the_only_plan_of_the_sheet_keeps_its_axes(tmp_path: Path, step: float, ok: bool) -> None:
    # Мелкий план неотличим от схемы: оси остаются на месте, теряется только подтверждение.
    plan, lines = _plan(100.0, 80.0, step, ["1", "2", "3", "4"], ["A", "B", "C"])
    block = _read(tmp_path, plan, lines, size=SIZE)
    assert (block["status"], block["conflicts"]) == ("found", [])
    assert {m for m, _ in _by_mark(block)} == {t for *_, t in plan}
    assert _confirmed(block) == ({t for *_, t in plan} if ok else set())


@pytest.mark.parametrize("zone", [None, SECTION])
def test_section_axes_are_one_view_and_beat_the_scheme(
    tmp_path: Path, zone: tuple[float, float, float, float] | None
) -> None:
    # Оси разреза параллельны, а у схемы пересечений много. Марка «7» есть и там, и там: места
    # разошлись, без прямоугольника вида она в конфликте, но остальных осей разреза это не касается.
    section, a = _section(["5", "6", "7", "8"])
    scheme, b = _plan(1200.0, 600.0, 45.0, ["7", "1", "2", "3", "4"], ["A", "B", "C", "E", "H"])
    block = _read(tmp_path, [*section, *scheme], [*a, *b], zone=zone, size=SIZE)
    got = _by_mark(block)
    lost = set() if zone else {"7"}
    assert set(cast(list[str], block["conflicts"])) == lost
    assert got[("6", "vertical")]["pos_pt"] == pytest.approx(400.0, abs=0.05)
    assert _confirmed(block) == {"5", "6", "7", "8"} - lost


def test_two_sections_in_one_row_are_not_one_view(tmp_path: Path) -> None:
    # Разрезы стоят рядом, марки повторяются: чьи «3», «4» и «9», неизвестно, и сетки сдвинуты.
    first, a = _section(["1", "2", "3", "4"], step=200.0)
    second, b = _section(["1", "2", "9"], x0=900.0, step=250.0)
    block = _read(tmp_path, [*first, *second], [*a, *b], size=SIZE)
    assert block["conflicts"] == ["1", "2"]
    assert _by_mark(block)[("9", "vertical")]["pos_pt"] == pytest.approx(1400.0, abs=0.05)
    assert _confirmed(block) == set()


def test_section_marked_at_both_ends_is_one_view(tmp_path: Path) -> None:
    # Каждая ось разреза прервана посередине и подписана сверху и снизу.
    marks = ["1", "2", "3", "4"]
    circles: list[Circle] = []
    lines: list[Line] = []
    for k, m in enumerate(marks):
        x = 100.0 + 300 * k
        circles += [(x, 470.0, D, m), (x, 60.0, D, m)]
        lines += [((x, 470.0 - R), (x, 300.0)), ((x, 60.0 + R), (x, 220.0))]
    block = _read(tmp_path, circles, lines, size=SIZE)
    assert block["conflicts"] == []
    assert _confirmed(block) == set(marks)


@pytest.mark.parametrize("off", [0.0, 0.5])
def test_spread_of_one_mark_costs_only_that_mark(tmp_path: Path, off: float) -> None:
    # У оси «2» верхний и нижний кружки стоят на линиях в 0,5 пт друг от друга - один и тот же план.
    circles, lines = _plan(100.0, 80.0, 200.0, ["1", "2", "3", "4"], ["A", "B", "C"])
    circles += [(100.0 + 200 * k + (off if k == 1 else 0), 40.0, D, str(k + 1)) for k in range(4)]
    lines = [ln for ln in lines if ln[0][0] != 300.0]
    lines += [((300.0, 520.0 - R), (300.0, 250.0)), ((300.0 + off, 40.0 + R), (300.0 + off, 200.0))]
    block = _read(tmp_path, circles, lines, size=SIZE)
    assert block["conflicts"] == []
    lost = {"2"} if off else set()
    assert _confirmed(block) == {"1", "2", "3", "4", "A", "B", "C"} - lost
