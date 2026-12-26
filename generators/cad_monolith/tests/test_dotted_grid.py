import math
from unittest.mock import patch

import pymupdf
from shapely.geometry import box

from cad_monolith import line_plans
from cad_monolith.axes import Word
from cad_monolith.params import load_params
from cad_monolith.pipeline import _filled_plan
from cad_monolith.plan_masks import Layers


def test_roof_heading_with_duplicated_text_conflicts_with_floor_stamp() -> None:
    stamp = "План несущих конструкций 9-го этажа"
    heading = "План\nПлан несущих\nнесущих конструкций\nконструкций кровли\nкровли"
    assert line_plans.roof_floor_conflict(stamp + "\n" + heading)
    assert not line_plans.roof_floor_conflict(stamp + "\nУзел кровли")
    assert not line_plans.roof_floor_conflict(heading)


def test_dotted_plan_needs_unclipped_fill_covering_the_grid() -> None:
    grid = (0., 0., 100., 100.)
    layers = Layers("vector", slab=[box(0, 0, 20, 20)])
    assert not _filled_plan(layers, grid)
    layers.slab = [box(60, 0, 160, 100)]
    assert not _filled_plan(layers, grid)
    layers.slab = [box(0, 0, 95, 90)]
    assert _filled_plan(layers, grid)
    layers.notes.append("edge_cut")
    assert not _filled_plan(layers, grid)


def test_dotted_grid_requires_two_series_and_unambiguous_prefix() -> None:
    labels: list[Word] = [(0., 0., 10., 10., f"7.{c}") for c in "1234АБВГ"]
    assert not line_plans._dot_words(labels[:4])
    assert not line_plans._dot_words([*labels, (0., 0., 10., 10., "8.Б")])
    assert len(line_plans._dot_words(labels)) == 8


def test_polygon_bubbles_keep_original_dotted_labels_and_require_axis_lines() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=600)
        labels: list[Word] = []
        for i, c in enumerate("1234АБВГ"):
            x, y = (100 + 80*i, 500) if i < 4 else (20, 400 - 80*(i-4))
            points = [(x+10*math.cos(j*math.pi/12), y+10*math.sin(j*math.pi/12))
                      for j in range(24)]
            page.draw_polyline([*points, points[0]])
            labels.append((x-6, y-4, x+6, y+4, f"7.{c}"))
        with patch.object(line_plans, "words", return_value=labels), patch.object(
            line_plans.page_cache, "text", return_value="План несущих конструкций 5-го этажа"
        ):
            assert line_plans.is_line_plan(page)
            assert line_plans.locate(page, load_params()) is None
            for i in range(4):
                page.draw_line((100+80*i, 10), (100+80*i, 490), width=0.2, dashes="[12 3 2 3] 0")
                page.draw_line((30, 400-80*i), (500, 400-80*i), width=0.2, dashes="[12 3 2 3] 0")
            plan = line_plans.locate(page, load_params())
            assert plan is not None
            assert plan.axes.digit_label(1) == "7.1"
            assert plan.axes.letter_label("А") == "7.А"


def test_joined_buildings_may_have_a_plate_each() -> None:
    grid = (0., 0., 200., 100.)
    layers = Layers("vector", slab=[box(0, 0, 95, 100), box(105, 0, 200, 100)])
    assert not _filled_plan(layers, grid)
    assert _filled_plan(layers, grid, 2)
    layers.slab = [box(0, 0, 30, 100), box(105, 0, 135, 100)]
    assert not _filled_plan(layers, grid, 2)
