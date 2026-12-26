"""cad_walls v1.21: кладка со штриховкой железобетона по легенде - монолит (объект 346)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pytest
from ezdxf.layouts.layout import Modelspace

from tests import synth
from tests.test_legend import HEADING, Item, make_page

STROKES = "AUX_КЛАДКА_ШТРИХОВКА"
WITH_CONCRETE: list[Item] = [
    (400, 300, HEADING, None),
    (430, 330, "Конструкция из железобетона, см. КР", None),
    (430, 360, "Перегородка из газобетонных блоков D600 - 200 мм", None),
    (430, 390, "Пазогребневые силикатные плиты - 80 мм", None),
]
WITHOUT_CONCRETE: list[Item] = [
    (400, 300, HEADING, None),
    (430, 360, "Перегородка из газобетонных блоков D600 - 200 мм", None),
]


def diagonal(msp: Modelspace, x0: float, x1: float, y0: float, thick: float, step: float) -> None:
    """Диагональная штриховка 45° через всю толщину горизонтальной стены."""
    x = x0
    while x + thick <= x1:
        msp.add_lwpolyline([(x, y0), (x + thick, y0 + thick)], dxfattribs={"layer": STROKES})
        x += step


def dots(msp: Modelspace, x0: float, x1: float, y0: float, thick: float) -> None:
    x = x0 + 50
    while x < x1:
        msp.add_lwpolyline(
            [(x, y0 + thick / 2), (x + 10, y0 + thick / 2)], dxfattribs={"layer": STROKES}
        )
        x += 60


def _doc():  # type: ignore[no-untyped-def]
    doc, msp = synth.new_doc()
    doc.layers.add(STROKES)
    synth.add_rect(msp, synth.MASONRY, 0, 0, 4000, 250)  # железобетон 250: диагональ
    diagonal(msp, 0, 4000, 0, 250, 150)
    synth.add_rect(msp, synth.MASONRY, 0, 3000, 4000, 3200)  # газобетон 200: точки
    dots(msp, 0, 4000, 3000, 200)
    synth.add_rect(msp, synth.MASONRY, 0, 6000, 4000, 6080)  # силикатная плита 80: диагональ
    diagonal(msp, 0, 4000, 6000, 80, 100)
    return doc


def _kinds(doc: dict[str, object]) -> list[tuple[str, float]]:
    items = cast(list[dict[str, object]], doc["constructions"])
    return sorted(
        (str(c["kind"]), round(cast(float, cast(list[float], c["bbox"])[1])))
        for c in items
        if c["kind"] != "floor_slab"
    )


def test_concrete_hatch_of_the_legend_makes_a_thick_wall_monolith(tmp_path: Path) -> None:
    pdf = make_page(tmp_path / "legend.pdf", WITH_CONCRETE)
    doc = synth.run(tmp_path, _doc(), pdf, 0)
    kinds = _kinds(doc)
    assert ("monolith_wall", 0) in kinds
    assert ("masonry", 3000) in kinds  # точки газобетона - кладка
    assert ("masonry", 6000) in kinds  # 80 мм тоньше предела - кладка
    checks = cast(dict[str, object], doc["checks"])
    codes = [w["code"] for w in cast(list[dict[str, str]], checks["warnings"])]
    assert "masonry_concrete_hatch" in codes


def test_without_concrete_in_the_legend_hatch_is_not_judged(tmp_path: Path) -> None:
    pdf = make_page(tmp_path / "legend.pdf", WITHOUT_CONCRETE)
    doc = synth.run(tmp_path, _doc(), pdf, 0)
    assert all(kind == "masonry" for kind, _y in _kinds(doc))
    assert math.isfinite(len(_kinds(doc)))


WITH_BRICK: list[Item] = [
    (400, 300, HEADING, None),
    (430, 330, "Монолитные железобетонные конструкции", None),
    (430, 360, "Кладка из полнотелого кирпича - 250 мм", None),
]


def test_brick_in_the_legend_keeps_diagonal_hatch_as_masonry(tmp_path: Path) -> None:
    # Кирпич штрихуют той же диагональю, что железобетон: по штриховке их не различить (v1.22).
    pdf = make_page(tmp_path / "legend.pdf", WITH_BRICK)
    doc = synth.run(tmp_path, _doc(), pdf, 0)
    assert all(kind == "masonry" for kind, _y in _kinds(doc))


def test_dash_dot_lines_between_the_strokes_do_not_hide_concrete(tmp_path: Path) -> None:
    # Объект 341: между сплошными линиями штрихпунктир; в стене 300 мм кусков больше, чем линий.
    doc, msp = synth.new_doc()
    doc.layers.add(STROKES)
    synth.add_rect(msp, synth.MASONRY, 0, 0, 4000, 300)
    diagonal(msp, 0, 4000, 0, 300, 160)
    x = 80.0
    while x + 300 <= 4000:
        for start, end in ((0, 60), (90, 93), (120, 180), (210, 213), (240, 300)):
            msp.add_lwpolyline([(x + start, start), (x + end, end)], dxfattribs={"layer": STROKES})
        x += 160
    pdf = make_page(tmp_path / "legend.pdf", WITH_CONCRETE)
    assert ("monolith_wall", 0) in _kinds(synth.run(tmp_path, doc, pdf, 0))


@pytest.mark.parametrize(
    ("starts", "pieces", "kind"),
    [
        ((600,), 1, "masonry"),  # одна черта через стену среди кусков по 30 мм
        ((600, 760), 1, "masonry"),
        ((600, 760, 920), 1, "monolith_wall"),
        ((600,), 3, "masonry"),  # та же черта, начерченная трижды, - одна линия
    ],
)
def test_strokes_through_the_wall_are_a_hatch_from_three_lines(
    tmp_path: Path, starts: tuple[int, ...], pieces: int, kind: str
) -> None:
    doc, msp = synth.new_doc()
    doc.layers.add(STROKES)
    synth.add_rect(msp, synth.MASONRY, 0, 0, 1500, 200)
    for i in range(15):
        x, y = 40 + i * 93, 30 + (i % 3) * 50
        msp.add_lwpolyline([(x, y), (x + 21, y + 21)], dxfattribs={"layer": STROKES})
    for start in starts * pieces:
        msp.add_lwpolyline([(start, 0), (start + 200, 200)], dxfattribs={"layer": STROKES})
    pdf = make_page(tmp_path / "legend.pdf", WITH_CONCRETE)
    assert _kinds(synth.run(tmp_path, doc, pdf, 0)) == [(kind, 0)]
