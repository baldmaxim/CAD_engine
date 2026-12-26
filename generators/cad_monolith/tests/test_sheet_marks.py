"""Подписи толщины и их выноски, склейка пунктира."""

from __future__ import annotations

import re

import pytest
from shapely.geometry import LineString, Polygon, box

from cad_monolith.sheet_marks import Seg, Thin, dashed, level_m, thickness_notes

T = re.compile(r"t=(\d+)")
WORDS = [(106, 101, 130, 111, "-10,750"), (106, 113, 130, 123, "t=400")]
FRAME = [
    ((100, 100), (136, 100)),
    ((100, 112), (136, 112)),
    ((100, 124), (136, 124)),
    ((100, 100), (100, 124)),
    ((136, 100), (136, 124)),
]


def _thin(*lines: tuple[tuple[float, float], tuple[float, float]]) -> list[Seg]:
    return [Seg(LineString(q), 1.0, True, 0.0) for q in lines]


def _at(*lines: tuple[tuple[float, float], tuple[float, float]]) -> tuple[bool, list[int]]:
    thin = Thin(_thin(*FRAME, *lines), Polygon())
    (note,) = thickness_notes(WORDS, T, thin)
    return note.by_leader, sorted(round(x) for x, _ in note.at)


def test_label_without_a_leader_belongs_to_its_place() -> None:
    (note,) = thickness_notes(WORDS, T, Thin(_thin(*FRAME), Polygon()))
    assert (note.mm, note.top, note.by_leader) == (400, -10.75, False)
    assert list(note.at) == [(118, 112)]
    assert note.frame.bounds == pytest.approx((100, 100, 136, 124))


@pytest.mark.parametrize(
    "lines",
    [
        # От угла рамки; через полку; полка — продолжение средней линии рамки.
        [((136, 112), (180, 150))],
        [((136, 112), (142, 112)), ((142, 112), (180, 150))],
        [((100, 112), (148, 112)), ((148, 112), (180, 150))],
    ],
)
def test_leader_moves_the_label_to_its_far_end(
    lines: list[tuple[tuple[float, float], tuple[float, float]]],
) -> None:
    thin = Thin(_thin(*FRAME, *lines), Polygon())
    (note,) = thickness_notes(WORDS, T, thin)
    assert note.by_leader and list(note.at) == [(180, 150)]


def test_long_line_is_a_leader_only_along_the_row_divider() -> None:
    # Продолжение черты между строками — выноска любой длины, с изломом и без.
    assert _at(((136, 112), (180, 112)), ((180, 112), (180, 150))) == (True, [180])
    assert _at(((136, 112), (180, 112.5))) == (True, [180])
    # Не от черты полка длиннее 20 pt — размерная линия, за ней выноски нет.
    assert _at(((136, 118), (180, 118)), ((180, 118), (180, 150)))[0] is False


def test_dimension_line_and_stair_arrow_are_not_leaders() -> None:
    assert _at(((136, 118), (300, 118)))[0] is False
    assert _at(((112, 126), (116, 134)), ((120, 126), (116, 134)))[0] is False


def test_straight_line_from_the_middle_of_the_frame_is_a_leader() -> None:
    # Вниз и вверх от середины стороны; кончается точкой или в воздухе.
    assert _at(((118, 124.3), (118, 158))) == (True, [118])
    (note,) = thickness_notes(WORDS, T, Thin(_thin(*FRAME, ((118, 66), (118, 100))), Polygon()))
    assert note.by_leader and list(note.at) == [(118, 66)]
    # Не от середины — линия мимо подписи.
    assert _at(((128, 124.3), (128, 158)))[0] is False
    # Ось проходит под рамкой, строка таблицы и размер упираются в другую линию.
    assert _at(((118, 90), (118, 158)))[0] is False
    assert _at(((118, 124.3), (118, 158)), ((90, 158), (150, 158)))[0] is False


def test_straight_line_needs_a_drawn_frame() -> None:
    thin = Thin(_thin(((118, 124), (118, 158))), Polygon())
    assert not thickness_notes(WORDS, T, thin)[0].by_leader


def test_wall_hatch_is_not_a_leader() -> None:
    hatch = ((138, 126), (158, 146))
    assert _at(hatch) == (False, [118])
    wall = box(137, 125, 160, 150)
    thin = Thin(_thin(*FRAME, ((136, 124), (158, 146))), wall.buffer(3))
    assert not thickness_notes(WORDS, T, thin)[0].by_leader


def test_dashes_join_only_along_one_line_and_over_a_small_gap() -> None:
    dashes = [((x, 5.0), (x + 10, 5.0)) for x in (0, 17, 34)] + [((80, 5), (90, 5))]
    segs = [Seg(LineString(q), 2.0, True, 0.0) for q in dashes]
    segs.append(Seg(LineString([(44, 9), (54, 9)]), 2.0, True, 0.0))
    (run,) = dashed(segs)
    assert run.length == pytest.approx(44) and run.bounds == pytest.approx((0, 5, 44, 5))
    # Толстый пунктир склеивается так же, тонкий — размеры и оси — нет.
    assert len(dashed([Seg(s.line, 3.5, True, 0.0) for s in segs])) == 1
    assert dashed([Seg(s.line, 1.0, True, 0.0) for s in segs]) == []


@pytest.mark.parametrize(
    ("text", "value"), [("+3.000", 3.0), ("−10,750", -10.75), ("0,000", 0.0), ("3000", None)]
)
def test_level(text: str, value: float | None) -> None:
    assert level_m(text) == value
