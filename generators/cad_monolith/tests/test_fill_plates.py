"""Плита по заливке: своя подпись только своей части, знак проёма поверх сплошного тона."""

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pymupdf
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from cad_monolith import fill_plates, opening_signs, page_cache, pipeline
from cad_monolith.geometry_source import Paint
from cad_monolith.hatch_family import HatchStyle
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Fragment, Layers, MaskProfile
from cad_monolith.scale import ScaleInfo
from tests.test_joint_plans import _TITLE, _draw, _own
from tests.test_zone_beams import B300, PEN, _ring, _text
from tests.test_zone_beams import _line as _pen

_K = 35.28
_GRAY = (.878,) * 3
type Box = tuple[float, float, float, float]


def _paint(shape: Polygon, gray: int = 224) -> Paint:
    return Paint(gray, shape, shape, False)


def _sign(x0: float, y0: float, x1: float, y1: float, dx: float = 4., dy: float = 4.,
          ) -> list[dict[str, object]]:
    """Излом знака: вершина у левого верхнего угла прямоугольника."""
    a, p, c = pymupdf.Point(x1, y0), pymupdf.Point(x0+dx, y0+dy), pymupdf.Point(x0, y1)
    return [{"type": "s", "items": [("l", a, p), ("l", p, c)]}]


def _line(*points: tuple[float, float]) -> dict[str, object]:
    ends = [pymupdf.Point(*p) for p in points]
    return {"type": "s", "items": [("l", ends[0], ends[1])]}


def _split(layers: Layers, *shapes: Polygon) -> list[Polygon]:
    fill_plates.split(layers, [_paint(s) for s in shapes], MaskProfile(), _K)
    return layers.slab


def test_each_fill_is_its_own_plate_and_area_is_kept() -> None:
    left, middle, right = box(0, 0, 100, 100), box(100, 0, 150, 100), box(150, 0, 300, 100)
    layers = Layers("vector", slab=[box(0, 0, 300, 100)])
    parts = _split(layers, left, middle, right)
    assert sorted(round(g.area) for g in parts) == [5000, 10000, 15000]
    # Подпись в средней части к соседним не относится.
    assert [round(g.area) for g in parts if g.contains(Point(120, 50))] == [5000]
    assert unary_union(parts).area == pytest.approx(30000, abs=1)


def test_wall_bases_and_scraps_stay_with_the_plate() -> None:
    wall = box(100, 0, 110, 80)
    layers = Layers("vector", slab=[box(0, 0, 200, 100)], vertical=[wall])
    # Тон под стеной и клочок у края — не отдельные плиты: контур не меняется.
    main = box(0, 0, 200, 100).difference(unary_union([wall, box(195, 0, 200, 5)]))
    assert _split(layers, main, wall, box(195, 0, 200, 5)) == [box(0, 0, 200, 100)]


def test_place_behind_a_wall_is_another_plate_even_in_the_same_fill() -> None:
    wall = box(100, 0, 110, 100)
    # Одна заливка по обе стороны стены: подпись слева места справа не описывает.
    fill = MultiPolygon([box(0, 0, 100, 100), box(110, 0, 200, 100)])
    layers = Layers("vector", slab=[box(0, 0, 200, 100)], vertical=[wall])
    fill_plates.split(layers, [Paint(224, g, g, False) for g in (fill, wall)], MaskProfile(), _K)
    marked = [g for g in layers.slab if g.contains(Point(50, 50))]
    assert len(layers.slab) == 2 and not marked[0].contains(Point(150, 50))
    assert unary_union(layers.slab).area == pytest.approx(20000, abs=1)


def test_common_fill_is_named_only_across_a_wall() -> None:
    wall, far = box(100, 0, 110, 100), box(200, 0, 210, 100)
    fill = MultiPolygon([box(0, 0, 100, 100), box(110, 0, 200, 100), box(310, 0, 400, 100)])
    other = box(210, 0, 310, 100)
    layers = Layers("vector", slab=[box(0, 0, 400, 100)], vertical=[wall, far])
    fills = fill_plates.split(layers, [Paint(224, g, g, False) for g in (fill, wall, far, other)],
                              MaskProfile(), _K)
    at = {x: fills[next(i for i, g in enumerate(layers.slab) if g.contains(Point(x, 50)))]
          for x in (50, 150, 250, 350)}
    # Между двумя левыми местами только стена; правое отделено чужой заливкой.
    assert at == {50: 1, 150: 1, 250: None, 350: None}


def test_print_gap_and_a_doorway_keep_one_place() -> None:
    # Щель печати внутри заливки и проход в стене плиту не делят.
    gap = MultiPolygon([box(0, 0, 100, 100), box(100.015, 0, 200, 100)])
    layers = Layers("vector", slab=[box(0, 0, 300, 100)])
    fill_plates.split(layers, [Paint(224, g, g, False) for g in (gap, box(200, 0, 300, 100))],
                      MaskProfile(), _K)
    assert sorted(round(g.area) for g in layers.slab) == [10000, 20000]
    wall = box(100, 30, 110, 100)
    layers = Layers("vector", slab=[box(0, 0, 200, 100)], vertical=[wall])
    main = box(0, 0, 200, 100).difference(wall)
    assert _split(layers, main, wall) == [box(0, 0, 200, 100)]


def test_later_fill_owns_the_common_place() -> None:
    layers = Layers("vector", slab=[box(0, 0, 200, 100)])
    parts = _split(layers, box(0, 0, 200, 100), box(50, 20, 100, 80))
    assert sorted(round(g.area) for g in parts) == [3000, 17000]


def test_seam_of_two_fills_is_not_an_opening() -> None:
    seam = [(50, 10), (50, 90), (50.02, 90), (50.02, 10)]
    hole = [(70, 40), (70, 60), (90, 60), (90, 40)]
    layers = Layers("vector", slab=[Polygon(box(0, 0, 100, 100).exterior, [seam, hole])],
                    review=[Fragment("ring", "small_ring", Polygon(seam)),
                            Fragment("ring", "small_ring", Polygon(hole))])
    fill_plates.close_seams(layers)
    (slab,), (ring,) = layers.slab, layers.review
    assert len(slab.interiors) == 1 and slab.area == pytest.approx(9600)
    assert ring.shape.area == pytest.approx(400)


def test_proof_stays_with_its_place_when_a_seam_is_dropped() -> None:
    seam, ring, frame = box(50, 10, 50.02, 90), box(70, 40, 90, 60), box(20, 20, 30, 30)
    layers = Layers("vector", slab=[box(0, 0, 100, 100)],
                    review=[Fragment("vertical", "weak", box(0, 0, 5, 5)),
                            Fragment("ring", "small_ring", seam),
                            Fragment("ring", "small_ring", ring),
                            Fragment("slab", "missing_opening", frame)],
                    evidence={"slab_hole-0": {"of": "hole"}, "review-1": {"of": "seam"},
                              "review-2": {"of": "ring"}, "review-3": {"of": "frame"}})
    fill_plates.close_seams(layers)
    assert [f.shape for f in layers.review][1:] == [ring, frame]
    # Доказательство шва ушло вместе с ним, у остальных мест оно прежнее.
    assert layers.evidence == {"slab_hole-0": {"of": "hole"}, "review-1": {"of": "ring"},
                               "review-2": {"of": "frame"}}


# Шахта 40 × 60 pt между тремя стенами; низ открыт к плите.
_SHAFT = (100., 100., 140., 160.)
_WALLS = [box(94, 94, 100, 160), box(140, 94, 146, 160), box(100, 94, 140, 100)]


def _plate(walls: list[Polygon]) -> Layers:
    return Layers("vector", slab=[box(0, 0, 300, 300)], vertical=walls)


def test_sign_between_walls_cuts_the_opening() -> None:
    layers = _plate(_WALLS)
    assert not opening_signs.apply(layers, _sign(*_SHAFT), [], MaskProfile(), _K)
    assert [g.bounds for g in layers.openings] == [_SHAFT]
    assert sum(g.area for g in layers.slab) == pytest.approx(90000-2400)
    assert not layers.review


def test_drawn_sides_replace_walls_and_small_opening_is_shown() -> None:
    corners = [(100., 100.), (112., 100.), (112., 110.), (100., 110.)]
    outline = [_line(a, b) for a, b in zip(corners, corners[1:]+corners[:1], strict=True)]
    layers = _plate([])
    paths = [*outline, *_sign(100, 100, 112, 110, 2, 2)]
    assert not opening_signs.apply(layers, paths, [], MaskProfile(), _K)
    assert [f.reason for f in layers.review] == ["small_ring"] and not layers.openings
    assert sum(g.area for g in layers.slab) == pytest.approx(90000-120)


def test_rest_of_a_partly_cut_opening_joins_it() -> None:
    layers = _plate(_WALLS)
    layers.openings = [box(110, 100, 140, 160)]
    layers.slab = [layers.slab[0].difference(layers.openings[0])]
    assert not opening_signs.apply(layers, _sign(*_SHAFT), [], MaskProfile(), _K)
    assert [g.bounds for g in layers.openings] == [_SHAFT]


def test_grown_opening_drops_the_proof_of_its_old_contour() -> None:
    layers = _plate(_WALLS)
    layers.openings = [box(10, 10, 30, 30), box(110, 100, 140, 160), box(200, 200, 220, 220)]
    layers.slab = [layers.slab[0].difference(unary_union(layers.openings))]
    layers.evidence = {f"slab_hole-{i}": {"of": i} for i in range(3)}
    assert not opening_signs.apply(layers, _sign(*_SHAFT), [], MaskProfile(), _K)
    assert [g.bounds for g in layers.openings][1] == _SHAFT
    assert layers.evidence == {"slab_hole-0": {"of": 0}, "slab_hole-2": {"of": 2}}


@pytest.mark.parametrize(("sign", "walls"), [
    # Отступы разные, нижняя сторона не начерчена: где кончается проём, неизвестно.
    (_sign(*_SHAFT, 4, 9), _WALLS),
    # Закрыты только две стороны.
    (_sign(*_SHAFT), _WALLS[:2]),
])
def test_unclear_sign_leaves_the_plate_unproved(
    sign: list[dict[str, object]], walls: list[Polygon],
) -> None:
    layers = _plate(walls)
    assert opening_signs.apply(layers, sign, [], MaskProfile(), _K)
    assert [f.reason for f in layers.review] == ["covered_opening"]
    assert not layers.openings and layers.slab[0].area == 90000


def test_drawn_contour_proves_the_opening_whatever_the_sign() -> None:
    bottom = _line((100, 160), (140, 160))
    layers = _plate(_WALLS)
    assert not opening_signs.apply(layers, [*_sign(*_SHAFT, 4, 9), bottom], [], MaskProfile(), _K)
    assert [g.bounds for g in layers.openings] == [_SHAFT]
    # Одна тёмная косынка в начерченном контуре.
    corner = _paint(Polygon([(100, 100), (140, 100), (105, 105), (100, 160)]), 192)
    layers = _plate(_WALLS)
    assert not opening_signs.apply(layers, [bottom], [corner], MaskProfile(), _K)
    assert [g.bounds for g in layers.openings] == [_SHAFT]


def test_l_shaped_shaft_is_cut_along_its_walls() -> None:
    # Угол прямоугольника за стеной шахты остаётся плитой.
    walls = [_WALLS[0], box(140, 94, 146, 134), _WALLS[2], box(120, 130, 124, 166),
             box(124, 130, 146, 134), box(94, 160, 124, 166)]
    layers = _plate(walls)
    assert not opening_signs.apply(layers, _sign(*_SHAFT, 4, 9), [], MaskProfile(), _K)
    assert sum(g.area for g in layers.openings) == pytest.approx(40*30 + 20*30)
    assert any(g.contains(Point(132, 150)) for g in layers.slab)


def test_broken_line_among_the_plate_is_not_a_sign() -> None:
    layers = _plate([])
    assert not opening_signs.apply(layers, _sign(*_SHAFT), [], MaskProfile(), _K)
    assert not layers.review and layers.slab[0].area == 90000


def test_plate_behind_the_wall_of_a_cut_shaft_is_not_under_the_sign() -> None:
    # Г-образная шахта вырезана; угол её прямоугольника за стеной — обычная плита.
    inner = [box(120, 130, 124, 160), box(124, 130, 146, 134)]
    shaft = box(*_SHAFT).difference(box(120, 130, 140, 160))
    layers = _plate([*_WALLS[:1], box(140, 94, 146, 134), _WALLS[2], *inner])
    layers.slab, layers.openings = [layers.slab[0].difference(shaft)], [shaft]
    before = layers.slab[0].area
    assert not opening_signs.apply(layers, _sign(*_SHAFT, 4, 9), [], MaskProfile(), _K)
    assert layers.slab[0].area == before and not layers.review


def test_dark_corner_without_a_broken_line_is_unproved() -> None:
    corner = Polygon([(100, 100), (160, 100), (108, 108), (100, 160)])
    layers = _plate([])
    arrow = _paint(Polygon([(p[0]+100, p[1]) for p in corner.exterior.coords]), 0)
    assert opening_signs.apply(layers, [], [_paint(corner, 192), arrow], MaskProfile(), _K)
    assert [f.shape.bounds for f in layers.review] == [(100, 100, 160, 160)]
    # Та же косынка над вырезанным проёмом ничего не меняет.
    cut = Layers("vector", slab=[box(0, 0, 300, 300).difference(box(100, 100, 160, 160))])
    assert not opening_signs.apply(cut, [], [_paint(corner, 192)], MaskProfile(), _K)


def _page(fills: list[Box], broken: list[tuple[float, float]]) -> dict[str, Any]:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=900, height=900)
        for fill in fills:
            page.draw_rect(fill, color=None, fill=_GRAY)
        ws = _draw(page, _own())
        if broken:
            page.draw_line(broken[0], broken[1])
            page.draw_line(broken[1], broken[2])
        page.insert_text((400, 500), "+3.000", fontsize=8)
        with (patch.object(pipeline.line_plans, "words", return_value=ws),
              patch.object(page_cache, "text", return_value=_TITLE)):
            plan = pipeline.line_plans.locate(page, load_params())
            assert plan is not None
            layers = Layers("vector", slab=[unary_union([box(*f) for f in fills])],
                            vertical=[box(200, 300, 206, 360), box(240, 300, 246, 360)])
            scale = ScaleInfo("confirmed", _K, "axis_grid", "dimension_checks_passed", None)
            with (patch.object(pipeline, "load_scale", return_value=scale),
                  patch.object(pipeline.plan_masks, "extract", return_value=layers),
                  patch.object(pipeline.zone_beams, "extract", return_value=[])):
                found: dict[str, Any] = pipeline.process_page(
                    pdf, 1, Path("scale.json"), load_params(), line_plans_by_page={1: plan})
        return found


def test_page_keeps_fills_apart_and_unproved_plate_has_no_thickness() -> None:
    fills = [(90., 270., 300., 650.), (300., 270., 470., 650.)]
    rec = _page(fills, [])
    assert [e["class"] for e in rec["elements"]].count("slab") == 2
    assert "plates" not in rec["diagnostics"]
    assert all("fill" not in e["details"] for e in rec["elements"])
    # Знак с двумя закрытыми сторонами: каждая плита вида остаётся без толщины и с причиной.
    rec = _page(fills, [(240, 300), (210, 304), (206, 360)])
    plates = rec["diagnostics"]["plates"]
    assert set(plates) == {"s1", "s2"}
    assert all((p["mm"], p["reason"]) == (None, "covered_opening") for p in plates.values())


def test_unproved_plate_keeps_its_printed_thickness_as_a_hint() -> None:
    lines = [("+12.250", (100, 100, 150, 112)), ("тщ. плиты 250 мм", (100, 114, 200, 126)),
             ("+11.000", (410, 100, 460, 112)), ("тщ. плиты 800 мм", (410, 114, 510, 126))]
    blocks = [{"lines": [{"spans": [{"text": t}], "bbox": b} for t, b in lines]}]
    with pymupdf.open() as pdf, patch.object(page_cache, "blocks", return_value=blocks):
        page = pdf.new_page(width=900, height=900)
        plates = [box(400, 50, 600, 300), box(50, 50, 300, 300), box(400, 0, 500, 50)]
        found = fill_plates.unproved(page, plates, "why")
    # Порядок плит — как у элементов листа: каждая получает свою подпись.
    assert [(found[k]["mm"], found[k]["top_mm"], found[k].get("candidate_mm"))
            for k in ("s1", "s2", "s3")] == [(None, 11000, 800), (None, 12250, 250),
                                             (None, None, None)]
    assert {row["reason"] for row in found.values()} == {"why"}


@pytest.mark.parametrize(("labelled", "printed"), [(True, False), (True, True), (False, True)])
def test_beams_and_zones_of_a_filled_plan_are_read_with_a_known_hatch(
    labelled: bool, printed: bool,
) -> None:
    style = HatchStyle(PEN, 45, (0., 0., 0.))
    columns = [box(x, 305, x + 12, 315 + B300) for x in (198, 390)]
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=900, height=900)
        page.draw_rect((90, 270, 470, 650), color=None, fill=_GRAY)
        ws = _draw(page, _own())
        _pen(page, *_ring(90, 270, 470, 650), pen=3.5)
        _pen(page, *_ring(120, 450, 260, 600), pen=3.5)
        _pen(page, (210, 310), (390, 310), pen=3.5)
        _pen(page, (210, 310 + B300), (390, 310 + B300), pen=2, dashes="[10 7] 0")
        if printed:
            _text(page, 380, 500, "тщ. плиты 220 мм")
        if labelled:
            _text(page, 170, 520, "+3,000", "t=500")
            _text(page, 380, 600, "+3,000", "t=200")
            _text(page, 400, 370, "Балка", "300х600(h)")
            _pen(page, (398, 373), (440, 373), pen=1)
            _pen(page, (398, 373), (300, 310 + B300 / 2), pen=1)
        with (patch.object(pipeline.line_plans, "words", return_value=ws),
              patch.object(page_cache, "text", return_value=_TITLE)):
            plan = pipeline.line_plans.locate(page, load_params())
            assert plan is not None
            layers = Layers("vector", slab=[box(90, 270, 470, 650)], vertical=columns)
            scale = ScaleInfo("confirmed", _K, "axis_grid", "dimension_checks_passed", None)
            with (patch.object(pipeline, "load_scale", return_value=scale),
                  patch.object(pipeline.plan_masks, "extract", return_value=layers)):
                rec = pipeline.process_page(pdf, 1, Path("scale.json"), load_params(),
                                            line_plans_by_page={1: replace(plan, style=style)})
    assert rec["sheet"]["mode"] == "vector_fill"
    parts = [(e["id"], e["class"]) for e in rec["elements"] if e["class"] in ("zone", "beam")]
    plates = rec["diagnostics"].get("plates")
    assert parts == ([("z1", "zone"), ("bm1", "beam")] if labelled else [])
    if not labelled:
        # Подписей «t=» нет: толщину плиты по-прежнему называет подпись внутри контура.
        assert plates is None
    elif printed:
        # Два вида подписей сразу: толщину плиты лист не доказывает, причина названа.
        assert (plates["s1"]["mm"], plates["s1"]["reason"]) == (None, "labels_conflict")
    else:
        assert (plates["s1"]["mm"], plates["s1"]["zones"]) == (200, [1])
