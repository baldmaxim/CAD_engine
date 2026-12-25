"""cad_walls v1.36: газоблок и список толщин в легенде; образец монолита решает смысл диагонали."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pymupdf

from cad_walls.legend import LegendLine, parse_legend, read_legend
from tests import synth
from tests.test_legend import HEADING, Item, make_page
from tests.test_v121 import _doc, _kinds

ROWS: list[Item] = [
    (400, 300, HEADING, None),
    (480, 330, "Стены из монолитного железобетона", None),
    (480, 360, "Стены из газоблока 100/200/250мм", None),
]


def _lines(*texts: str) -> list[LegendLine]:
    return [LegendLine(t, 0, (10.0, 20.0 * n, 200.0, 20.0 * n + 9), n) for n, t in enumerate(texts)]


def _swatch(source: Path, out: Path, fill: float, diagonals: int) -> Path:
    """Образец у строки монолита: рамка 40 x 14 с заливкой и наклонными штрихами."""
    doc = pymupdf.open(str(source))
    page = doc[0]
    page.draw_rect(pymupdf.Rect(425, 320, 465, 334), color=(0, 0, 0), fill=(fill,) * 3, width=0.24)
    for n in range(diagonals):
        x = 428 + 5 * n
        page.draw_line((x, 334), (x + 8, 320), color=(0.5,) * 3, width=0.24)
    doc.save(str(out))
    doc.close()
    return out


def test_gas_block_row_with_a_list_of_thicknesses() -> None:
    legend = parse_legend(_lines("- Стены из газоблока 100/200/250мм"), 800, 600)
    assert legend.masonry_thicknesses() == (100.0, 200.0, 250.0)
    assert {e.code for e in legend.masonry.values()} == {"aerated_concrete"}


def test_single_thickness_and_foreign_numbers_are_as_before() -> None:
    legend = parse_legend(
        _lines("Перегородки из ПГП 80мм", "Стены из блока керамзитобетонного 1200/1700 190 мм"),
        800,
        600,
    )
    assert legend.masonry_thicknesses() == (80.0, 190.0)


def test_list_with_an_impossible_thickness_is_not_a_list() -> None:
    legend = parse_legend(_lines("Стены из газобетона 10/200 мм"), 800, 600)
    assert legend.masonry_thicknesses() == (200.0,)


def test_solid_monolith_swatch_keeps_hatched_walls_masonry(tmp_path: Path) -> None:
    pdf = _swatch(make_page(tmp_path / "a.pdf", ROWS), tmp_path / "b.pdf", 0.5, 0)
    assert read_legend(pdf, 0).monolith_solid_fill
    doc = synth.run(tmp_path, _doc(), pdf, 0)
    assert all(kind == "masonry" for kind, _y in _kinds(doc))
    assert cast(dict[str, object], doc["legend"])["monolith_solid_fill"] is True


def test_hatched_or_white_swatch_keeps_the_concrete_rule(tmp_path: Path) -> None:
    source = make_page(tmp_path / "a.pdf", ROWS)
    for name, fill, strokes in (("hatched", 0.5, 6), ("white", 1.0, 6), ("empty", 1.0, 0)):
        pdf = _swatch(source, tmp_path / f"{name}.pdf", fill, strokes)
        assert not read_legend(pdf, 0).monolith_solid_fill, name
        doc = synth.run(tmp_path, _doc(), pdf, 0)
        assert ("monolith_wall", 0) in _kinds(doc), name


def test_no_swatch_keeps_the_concrete_rule(tmp_path: Path) -> None:
    legend = read_legend(make_page(tmp_path / "a.pdf", ROWS), 0)
    assert legend.monolith is not None
    assert not legend.monolith_solid_fill


def test_hatch_drawn_as_one_long_path_is_still_a_hatch(tmp_path: Path) -> None:
    source = _swatch(make_page(tmp_path / "a.pdf", ROWS), tmp_path / "b.pdf", 0.5, 0)
    doc = pymupdf.open(str(source))
    shape = doc[0].new_shape()
    for n in range(12):  # путь шире окна образца: 60 пт влево от него
        shape.draw_line((368 + 8 * n, 334), (376 + 8 * n, 320))
    shape.finish(color=(0.5,) * 3, width=0.24)
    shape.commit()
    doc.save(str(tmp_path / "c.pdf"))
    doc.close()
    assert not read_legend(tmp_path / "c.pdf", 0).monolith_solid_fill
