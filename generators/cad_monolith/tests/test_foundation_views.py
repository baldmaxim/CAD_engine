"""Фундамент на виде с заголовком: рамка без марки, линия обрыва и образец из легенды."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import pymupdf
import pytest
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith.break_lines import break_lines
from cad_monolith.contour_plates import ContourPlates, contour_plates, stroke_lines
from cad_monolith.edge_bridges import complete
from cad_monolith.geometry_source import probe
from cad_monolith.label_anchors import labels
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Layers, MaskProfile, extract
from cad_monolith.scale import ScaleInfo
from tests.test_contour_plates import SQUARE, K, path, put, sheet

WIN = (0.0, 0.0, 1000.0, 900.0)
BOLD, THIN = 1.08, 0.24
# Наклон вида: у такого обрыва `_cuts` хорду не строит.
TILT = 5.0
type Points = Sequence[tuple[float, float]]

OPEN = [(500, 100), (100, 100), (100, 500), (500, 500)]


def turned(points: Points, angle: float = TILT) -> list[tuple[float, float]]:
    return [(x, y) for x, y in rotate(LineString(points), angle, origin=(300, 300)).coords]


def zigzag(x: float, y0: float, y1: float, swing: float = 4.9) -> list[tuple[float, float]]:
    """Вертикальная линия обрыва с изломом посередине."""
    m = (y0 + y1) / 2
    return [
        (x, y0),
        (x, m - 3.1),
        (x + 4.9, m - 1.6),
        (x, m),
        (x - swing, m + 1.6),
        (x, m + 3.1),
        (x, y1),
    ]


def frame(page: pymupdf.Page, x: float, y: float, level: str = "-10,750", t: str = "700") -> None:
    """Рамка из двух ячеек: отметка над толщиной, марки над ней нет."""
    put(page, x + 4, y - 4, level)
    path(page, [(x, y - 14), (x + 44, y - 14), (x + 44, y), (x, y), (x, y - 14)], THIN)
    if t:
        put(page, x + 4, y + 10, f"t={t}")
        path(page, [(x, y), (x, y + 14), (x + 44, y + 14), (x + 44, y)], THIN)


def legend(page: pymupdf.Page, x: float, y: float) -> None:
    """Образец рамки в условных обозначениях с пояснением в две строки справа."""
    frame(page, x, y, "+0.000", "1000")
    put(page, x + 56, y - 4, "- Отметка верха и")
    put(page, x + 63, y + 10, "толщина фундаментной плиты")


def read(page: pymupdf.Page, *, foundation: bool = True) -> ContourPlates | None:
    base = contour_plates(page, WIN, box(*WIN), K, titled=True)
    paints = probe(page, WIN).paints
    return complete(page, WIN, box(*WIN), K, paints, base, foundation=foundation)


def slabs(found: ContourPlates | None) -> list[float]:
    return sorted(g.area for g in found.slabs) if found else []


def doubts(found: ContourPlates | None) -> list[float]:
    """Площади внутри спорных краёв; край хранится полосой ±1 pt вокруг линии."""
    return sorted(Polygon(g.exterior).buffer(-1).area for g in found.unsure) if found else []


def broken(x: float) -> list[tuple[float, float]]:
    """Обводка 200 на 200 pt с разрывом, который замыкают встречные концы."""
    return [(x + 90, 100), (x, 100), (x, 300), (x + 200, 300), (x + 200, 100), (x + 110, 100)]


def test_two_row_frame_is_read_and_names_the_plate_only_under_a_foundation_title() -> None:
    page = sheet(legend=False)
    frame(page, 300, 300)
    thin = [g for g, w, _ in stroke_lines(page) if w < 0.45]
    for foundation in (True, False):
        (tag,) = labels(page, thin, box(*WIN), foundation=foundation).plates
        assert (tag.mm, tag.level, tag.own) == (700, "-10.750", foundation)


def test_two_pieces_of_one_foundation_are_two_plates() -> None:
    page = sheet(legend=False)
    for x in (100, 500):
        path(page, broken(x), BOLD)
        frame(page, x + 70, 200)
    assert slabs(read(page)) == pytest.approx([40_000, 40_000], rel=1e-3)


def test_floor_view_still_needs_the_plate_mark() -> None:
    page = sheet(legend=False)
    path(page, broken(100), BOLD)
    frame(page, 170, 200)
    found = read(page, foundation=False)
    assert slabs(found) == []


def test_frame_without_a_thickness_is_not_a_plate_label() -> None:
    # Отметка дна приямка стоит в такой же рамке.
    page = sheet(legend=False)
    path(page, broken(100), BOLD)
    frame(page, 170, 200, "-11,750", "")
    assert read(page) is None


def test_thickness_without_a_level_does_not_name_the_plate() -> None:
    page = sheet(legend=False)
    path(page, broken(100), BOLD)
    put(page, 170, 200, "t=700")
    assert slabs(read(page)) == []


@pytest.mark.parametrize("points", [broken(100), SQUARE])
def test_legend_sample_never_names_a_plate(points: Points) -> None:
    page = sheet(legend=False)
    path(page, points, BOLD)
    legend(page, 150, 200)
    assert read(page) is None


def test_legend_sample_next_to_a_plate_is_not_shown_as_a_lost_one() -> None:
    page = sheet(legend=False)
    path(page, broken(100), BOLD)
    frame(page, 170, 200)
    legend(page, 600, 700)
    found = read(page)
    assert slabs(found) == pytest.approx([40_000], rel=1e-3)
    assert doubts(found) == []


def test_text_far_from_the_frame_does_not_make_it_a_sample() -> None:
    page = sheet(legend=False)
    path(page, broken(100), BOLD)
    frame(page, 170, 200)
    put(page, 420, 196, "- Отметка верха и")
    assert slabs(read(page)) == pytest.approx([40_000], rel=1e-3)


def test_foundation_open_to_the_neighbour_is_shown_up_to_the_break_line() -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    path(page, turned(zigzag(500, 60, 540)), THIN)
    frame(page, 280, 300)
    found = read(page)
    assert slabs(found) == []
    assert doubts(found) == pytest.approx([160_000], rel=2e-3)
    assert found is not None
    # Портал читает спорный край полосой: у неё есть внутреннее кольцо.
    assert [len(g.interiors) for g in found.unsure] == [1]


def test_neighbour_note_inside_the_visible_part_does_not_drop_it() -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    path(page, turned(zigzag(500, 60, 540)), THIN)
    frame(page, 280, 300)
    put(page, 400, 420, "Конструкции паркинга")
    found = read(page)
    assert (slabs(found), doubts(found)) == ([], pytest.approx([160_000], rel=2e-3))


def test_break_lines_meeting_at_a_corner_close_the_visible_part() -> None:
    page = sheet(legend=False)
    path(page, [(600, 100), (100, 100), (100, 500), (450, 500), (450, 600)], BOLD)
    path(page, zigzag(600, 60, 600), THIN)
    path(page, [(y, x) for x, y in zigzag(600, 60, 600)], THIN)
    frame(page, 280, 300)
    found = read(page)
    assert slabs(found) == []
    assert doubts(found) == pytest.approx([500 * 400 + 150 * 100], rel=2e-3)


@pytest.mark.parametrize("closing", ["plain", "nothing"])
def test_only_a_break_line_shows_where_the_drawing_stops(closing: str) -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    if closing == "plain":
        # Линия разреза, ось или размер: тонкая прямая без излома.
        path(page, turned([(500, 60), (500, 540)]), THIN)
    frame(page, 280, 300)
    assert read(page) is None


def section_cut(page: pymupdf.Page, x: float, y0: float, y1: float) -> None:
    """След разреза на наклонном виде: тонкая линия, толстые штрихи и стрелки по концам."""
    path(page, turned([(x, y0), (x, y1)]), THIN)
    for y, side in ((y0, 1), (y1, -1)):
        path(page, turned([(x, y), (x, y + 20 * side)]), 1.42)
        path(page, turned([(x, y), (x + 14, y)]), THIN)


@pytest.mark.parametrize("x", [470, 500, 530])
@pytest.mark.parametrize("gap", [0, 5, 30])
def test_section_cut_does_not_close_the_foundation(x: float, gap: float) -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    frame(page, 280, 300)
    section_cut(page, x, 80 - gap, 520 + gap)
    assert slabs(read(page)) == []


def test_section_cut_does_not_divide_the_foundation() -> None:
    page = sheet(legend=False)
    path(page, turned([*OPEN, OPEN[0]]), BOLD)
    frame(page, 280, 300)
    section_cut(page, 400, 60, 540)
    section_cut(page, 200, 150, 450)
    found = read(page)
    assert slabs(found) == pytest.approx([160_000], rel=0.01) and doubts(found) == []


def test_side_drawn_only_by_dashes_leaves_the_foundation_unconfirmed() -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    # Контур вышележащих конструкций: тем же пером, но пунктиром.
    for y in range(100, 500, 16):
        path(page, turned([(500, y), (500, y + 10)]), BOLD)
    frame(page, 280, 300)
    found = read(page)
    assert (slabs(found), doubts(found)) == ([], pytest.approx([160_000], rel=2e-3))


def test_break_line_is_not_used_on_a_floor_view() -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    path(page, turned(zigzag(500, 60, 540)), THIN)
    frame(page, 280, 300)
    put(page, 284, 280, "Пм1")
    assert read(page, foundation=False) is None


def test_foundation_beyond_a_bold_line_is_not_taken() -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    path(page, turned([(300, 100), (300, 500)]), BOLD)
    path(page, turned(zigzag(500, 60, 540)), THIN)
    frame(page, 380, 300)
    found = read(page)
    assert (slabs(found), doubts(found)) == ([], pytest.approx([80_000], rel=2e-3))


def test_label_without_any_outline_stays_next_to_the_shown_part() -> None:
    page = sheet(legend=False)
    path(page, turned(OPEN), BOLD)
    path(page, turned(zigzag(500, 60, 540)), THIN)
    frame(page, 280, 300)
    frame(page, 700, 300, t="500")
    found = read(page)
    assert found is not None and slabs(found) == []
    assert sum(g.contains(Point(716, 307)) for g in found.unsure) == 1


@pytest.mark.parametrize("angle", [0.0, 5.0, 90.0, 137.0])
def test_break_line_is_straightened_at_any_angle(angle: float) -> None:
    points = turned(zigzag(500, 60, 540), angle)
    found = break_lines([LineString(pair) for pair in pairwise(points)])
    assert sum(g.length for g in found) == pytest.approx(480)
    whole = LineString([points[0], points[-1]])
    assert all(whole.buffer(0.1).contains(g) for g in found)


@pytest.mark.parametrize("swing", [-4.9, 0.0, 12.0])
def test_line_with_another_shape_is_not_a_break(swing: float) -> None:
    # Зубцы в одну сторону, один зубец и неравные зубцы условным знаком обрыва не бывают.
    points = zigzag(500, 60, 540, swing)
    lines = [LineString(pair) for pair in pairwise(points)]
    assert break_lines(lines) == []
    assert break_lines([]) == []


def _layers(kind: str) -> Layers:
    page = sheet(legend=False)
    path(page, broken(100), BOLD)
    frame(page, 170, 200)
    scale = ScaleInfo("confirmed", K, "axis_grid", "dimension_checks_passed", None)
    return extract(
        page.parent,
        page,
        WIN,
        [],
        [(120.0, 120.0, 280.0, 280.0)],
        [scale],
        kind,
        load_params(None),
        MaskProfile(),
        titled=True,
    )


def test_view_title_kind_reaches_the_label_reader() -> None:
    assert [g.area for g in _layers("foundation").slab] == pytest.approx([40_000], rel=1e-2)
    assert _layers("horizontal").slab == []
