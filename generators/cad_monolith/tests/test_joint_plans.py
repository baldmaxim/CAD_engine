"""Планы с марками «корпус.ось»: чужие марки разрезов, общие корпуса, повтор ряда на сечении."""

import math
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from shapely.geometry import box

from cad_monolith import joint_grid, line_plans, pipeline
from cad_monolith.axes import Word
from cad_monolith.axis_markers import Bubble
from cad_monolith.elements import El
from cad_monolith.hatch_family import HatchStyle
from cad_monolith.params import Params, load_params
from cad_monolith.plan_masks import Layers, MaskProfile
from cad_monolith.scale import ScaleInfo

type Mark = tuple[str, float, float]

_X, _Y = [100., 220., 340., 460.], [640., 520., 400., 280.]
_TITLE = "План несущих конструкций 5-го этажа"


def _marks(numbers: Sequence[str], letters: Sequence[str], y: float = 740.) -> list[Mark]:
    return [*((s, 100.+120*i, y) for i, s in enumerate(numbers)),
            *((s, 20., 640.-120*i) for i, s in enumerate(letters))]


def _own(prefix: str = "7") -> list[Mark]:
    return _marks([f"{prefix}.{i}" for i in range(1, 5)], [f"{prefix}.{c}" for c in "АБВГ"])


def _draw(page: pymupdf.Page, marks: Sequence[Mark], *, lines: Sequence[Mark] | None = None,
          shift: float = 0.) -> list[Word]:
    """Кружок с подписью у каждой марки; у `lines` — ещё и штрихпунктир оси."""
    found: list[Word] = []
    for name, x, y in marks:
        points = [(x+10*math.cos(j*math.pi/12), y+10*math.sin(j*math.pi/12)) for j in range(24)]
        page.draw_polyline([*points, points[0]])
        found.append((x-6, y-4, x+6, y+4, name))
    for _, x, y in marks if lines is None else lines:
        start, end = ((x+shift, 10), (x+shift, y-10)) if x > 50 else ((30, y+shift), (720, y+shift))
        page.draw_line(start, end, width=.2, dashes="[12 3 2 3] 0")
    return found


def _locate(marks: Sequence[Mark], *, lines: Sequence[Mark] | None = None, shift: float = 0.,
            bare: Sequence[Mark] = ()) -> line_plans.Plan | None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=900, height=1400)
        ws = _draw(page, marks, lines=lines, shift=shift)
        # Подписи без кружка: марки разрезов.
        ws += [(x-6, y-4, x+6, y+4, name) for name, x, y in bare]
        with (patch.object(line_plans, "words", return_value=ws),
              patch.object(line_plans.page_cache, "text", return_value=_TITLE)):
            return line_plans.locate(page, load_params()) if line_plans.is_line_plan(page) else None


def test_section_marks_with_a_dot_do_not_make_a_second_building() -> None:
    cuts = [("3.1", 600., 90.), ("3.1", 600., 430.), ("3.2", 630., 90.)]
    plan = _locate(_own(), bare=cuts)
    assert plan is not None
    assert set(plan.axes.x_labels.values()) == {"7.1", "7.2", "7.3", "7.4"}
    # Буква второго корпуса — уже не марка разреза.
    assert _locate([*_own(), ("8.Б", 600., 90.)], lines=_own()) is None


@pytest.mark.parametrize("plan", [
    _own(),
    _marks(["10", "10.1", "10.2", "10/9", "9.1", "9.2"], ["9-10.А", "9-10.Б", "9-10.В", "9-10.Г"]),
])
def test_axis_row_of_a_neighbour_without_letters_is_a_second_plan(plan: list[Mark]) -> None:
    neighbour = [(f"8.{i}", 740.+30*i, 740.) for i in range(1, 5)]
    assert _locate(plan) is not None
    assert _locate([*plan, *neighbour]) is None
    # Прочитаны не все марки соседа — корпус всё равно другой.
    assert _locate([*plan, *neighbour[:2]]) is None


def test_joined_buildings_make_one_grid() -> None:
    marks = _marks(["10", "10.1", "10.2", "10/9", "9.1", "9.2"],
                   ["9-10.А", "9-10.Б", "9-10.В", "9-10.Г"])
    plan = _locate(marks)
    assert plan is not None
    assert list(plan.axes.x_labels.values()) == ["10", "10.1", "10.2", "10/9", "9.1", "9.2"]
    assert plan.axes.letter_label("А") == "9-10.А"
    assert plan.axes.building_suffix == "9/10"
    # Ось без линии — план не прочитан.
    assert _locate(marks, lines=marks[:-1]) is None


@pytest.mark.parametrize(("numbers", "letters"), [
    # Соседние корпуса без общей марки — разные планы.
    (["1.1", "1.2", "2.1", "2.2"], ["1.А", "1.Б", "2.В", "2.Г"]),
    # Пропуск номера внутри корпуса: одна ось не прочитана.
    (["1.1", "1.3", "1/2", "2.1", "2.2"], ["1/2.А", "1/2.Б", "1/2.В", "1/2.Г"]),
    # Корпуса ряда цифр не те, что у ряда букв.
    (["1.1", "1.2", "1.3", "1.4"], ["1/2.А", "1/2.Б", "1/2.В", "1/2.Г"]),
    # Номера корпусов перемежаются: в ряд попали марки другого вида.
    (["1.1", "2.1", "1.2", "2.2"], ["1/2.А", "1/2.Б", "1/2.В", "1/2.Г"]),
])
def test_unjoined_rows_are_refused(numbers: list[str], letters: list[str]) -> None:
    assert _locate(_marks(numbers, letters)) is None


def test_joint_marks_are_parsed_without_guessing() -> None:
    mark = joint_grid.parse("8-10.А")
    assert mark is not None and mark.buildings == {8, 9, 10} and mark.letter == "А"
    assert joint_grid.parse("10-8.А") is None and joint_grid.parse("3/3") is None
    assert joint_grid.parse("40/40.1.2") is None
    rings = {"1/2": [Bubble(0, 0, 10)], "1/2.А": [Bubble(0, 50, 10)]}
    assert not joint_grid.grids(rings)


def test_axis_row_repeated_by_a_section_is_taken_at_the_plan() -> None:
    # Сечение ниже плана повторяет весь ряд цифр со своими короткими линиями.
    section = [(name, x+15, 1200.) for name, x, _ in _own()[:4]]
    plan = _locate([*_own(), *section], lines=_own())
    assert plan is not None
    assert list(plan.axes.x_by_num.values()) == pytest.approx(_X, abs=.3)
    assert list(plan.axes.y_by_let.values()) == pytest.approx(_Y, abs=.3)
    # Масштаб, напечатанный у сечения, к плану не относится.
    assert plan.clip[3] < 1190


def test_window_of_a_plan_leaves_a_section_scale_outside() -> None:
    plan = _locate(_own())
    assert plan is not None and plan.clip[3] < 800
    # Со стороны без марок окно идёт до конца осевых линий: там стоят размеры между осями.
    assert plan.clip[1] == 0 and plan.clip[2] > 700


def test_axis_line_of_another_view_does_not_widen_the_window() -> None:
    assert line_plans._reach([(10., 700.), (900., 1300.)], 300., 600.) == (10., 700.)
    assert line_plans._reach([(10., 95.), (110., 290.), (305., 600.)], 300., 600.) == (10., 600.)


def test_axis_line_printed_a_quarter_point_off_still_belongs_to_its_mark() -> None:
    section = [(name, x+15, 1200.) for name, x, _ in _own()[:4]]
    marks = [*_own(), *section]
    assert _locate(marks, lines=_own(), shift=.24) is not None
    assert _locate(marks, lines=_own(), shift=1.5) is None


@pytest.mark.parametrize(("title", "kind"), [
    ("План вертикальных элементов подземной части в осях", "vertical"),
    ("План покрытия стилобата и схема вертикальных", "vertical"),
    ("План покрытия стилобата и схема горизонтальных", "horizontal"),
    ("План покрытия стилобата", "horizontal"),
    # Слово одного листа одного тома видом плана не считается.
    ("План покрытия надстроек", None),
    ("План горизонтальных элементов", "horizontal"),
    ("План покрытия парковки", None),
])
def test_plans_of_elements_and_podium_roof_have_a_kind(title: str, kind: str | None) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        line = {"spans": [{"text": title, "size": 10.}]}
        with (patch.object(pipeline.page_cache, "blocks", return_value=[{"lines": [line]}]),
              patch.object(pipeline.page_cache, "text", return_value=title)):
            assert pipeline.sheet_kind(page, load_params())[0] == kind


@pytest.mark.parametrize("filled", [True, False])
def test_gray_plate_is_used_even_when_hatch_style_is_known(filled: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=900, height=900)
        ws = _draw(page, _own())
        with (patch.object(line_plans, "words", return_value=ws),
              patch.object(line_plans.page_cache, "text", return_value=_TITLE)):
            plan = line_plans.locate(page, load_params())
        assert plan is not None
        styled = line_plans.replace(plan, style=HatchStyle(.2, 45, (0.,)))
        scale = ScaleInfo("confirmed", 35.28, "axis_grid", "dimension_checks_passed", None)
        layers = Layers("vector", slab=[box(90, 270, 470, 650)] if filled else [])
        hatch = [El("s1", "slab", box(95, 275, 465, 645))]
        with (patch.object(pipeline, "load_scale", return_value=scale),
              patch.object(pipeline.plan_masks, "extract", return_value=layers) as masks,
              patch.object(line_plans, "extract", return_value=hatch) as extract,
              patch.object(pipeline.zone_beams, "extract", return_value=[])):
            # Подсказка профиля снята с других листов тома: угол и перо здесь другие.
            base = load_params()
            alien = Params(base.copy_entries(), base.sha256, base.version,
                           {"hatch_target_angle_deg": 135., "hatch_target_pen_pt": .28})
            rec = pipeline.process_page(pdf, 1, Path("scale.json"), alien,
                                        line_plans_by_page={1: styled})
        used = masks.call_args.args[7]
        assert (used.hint("hatch_target_angle_deg"), used.hint("hatch_target_pen_pt")) == (45, .2)
        assert extract.called != filled
        assert rec["sheet"]["mode"] == ("vector_fill" if filled else "vector_hatch")
        assert rec["diagnostics"].get("line_warning") == ("check_plan_fill" if filled else None)
        slab, = (e for e in rec["elements"] if e["class"] == "slab")
        assert slab["polygons_pt"]


def test_fill_window_reaches_a_cantilever_but_not_a_neighbour_view() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=900, height=900)
        ws = _draw(page, _own())
        with (patch.object(line_plans, "words", return_value=ws),
              patch.object(line_plans.page_cache, "text", return_value=_TITLE)):
            plan = line_plans.locate(page, load_params())
        assert plan is not None
        profile = MaskProfile.from_params(load_params())
        assert pipeline._fill_window(page, plan, profile) == plan.window
        gray = (.878,)*3
        page.draw_rect((90, 200, 600, 650), color=None, fill=gray)
        page.draw_rect((700, 200, 850, 650), color=None, fill=gray)
        pipeline.page_cache.invalidate(page)
        x0, y0, x1, y1 = pipeline._fill_window(page, plan, profile)
        assert (x1, y1) == pytest.approx((602, plan.window[3]), abs=.1)
        assert y0 == pytest.approx(198, abs=.1) and x0 == plan.window[0]
