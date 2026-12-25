"""cad_walls v1.36: образцы строк монолита, поворот страницы, плотная легенда, размеры блока."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import pymupdf
import pytest

from cad_walls.legend import LegendLine, parse_legend, read_legend
from tests import synth
from tests.test_legend import HEADING, Item, make_page
from tests.test_v121 import WITH_BRICK, WITHOUT_CONCRETE, _doc, _kinds

RULE_OFF = "concrete_hatch_rule_off"
WALLS = "Стены из монолитного железобетона"
COLUMNS = "Колонны монолитные железобетонные"
GAS = "Стены из газоблока 100/200/250мм"
SOLID, HATCH, FILLED_HATCH, STEEP_HATCH, WHITE, NONE = "solid", "hatch", "strips", "steep", "w", ""
Row = tuple[str, str]  # текст строки, вид образца


def _swatch(page: pymupdf.Page, kind: str, top: float, height: float) -> None:
    """Образец 40 x height у строки: рамка, заливка и штрихи."""
    x0, x1, bottom = 425.0, 465.0, top + height
    level = {SOLID: 0.5, FILLED_HATCH: 0.9, STEEP_HATCH: 0.8}.get(kind, 1.0)
    frame = pymupdf.Rect(x0, top, x1, bottom)
    page.draw_rect(frame, color=(0, 0, 0), fill=(level,) * 3, width=0.24)
    for n in range(7):
        x = x0 + 2 + 4 * n
        if kind == HATCH:
            page.draw_line((x, bottom), (x + height * 0.7, top), color=(0.5,) * 3, width=0.24)
        elif kind == STEEP_HATCH:
            page.draw_line((x, bottom), (x + height * 0.25, top), color=(0.5,) * 3, width=0.24)
        elif kind == FILLED_HATCH:
            strip = [(x, bottom), (x + 1, bottom), (x + 9, top), (x + 8, top)]
            page.draw_polyline(strip, color=None, fill=(0.3,) * 3, closePath=True)


def _sheet(
    path: Path,
    rows: list[Row],
    step: float = 30.0,
    shift: float = 0.0,
    height: float = 10.0,
    draw: Callable[[pymupdf.Page], None] | None = None,
) -> Path:
    """Лист с легендой: строки через `step` пт, образцы смещены от середины строки на `shift`."""
    items: list[Item] = [(400, 300, HEADING, None)]
    items += [(480, 330 + step * n, text, None) for n, (text, _kind) in enumerate(rows)]
    source = make_page(path.with_suffix(".src.pdf"), items)
    doc = pymupdf.open(str(source))
    for n, (_text, kind) in enumerate(rows):
        if kind != NONE:
            _swatch(doc[0], kind, 326.7 + step * n - height / 2 + shift, height)
    if draw is not None:
        draw(doc[0])
    doc.save(str(path))
    doc.close()
    return path


def _turned(source: Path, out: Path, rotate: int) -> Path:
    """Тот же лист с /Rotate: содержимое в PDF повёрнуто, на экране стоит прямо."""
    shown = pymupdf.open(str(source))
    width, height = shown[0].rect.width, shown[0].rect.height
    doc = pymupdf.open()
    sides = (height, width) if rotate % 180 else (width, height)
    page = doc.new_page(width=sides[0], height=sides[1])
    page.show_pdf_page(page.rect, shown, 0, rotate=rotate)
    page.set_rotation(rotate)
    doc.save(str(out))
    doc.close()
    return out


def _result(tmp_path: Path, pdf: Path) -> tuple[bool, bool, list[str]]:
    """Образцы сплошные; диагональная стена 250 осталась кладкой; коды предупреждений."""
    doc = synth.run(tmp_path, _doc(), pdf, 0)
    checks = cast(dict[str, object], doc["checks"])
    codes = [w["code"] for w in cast(list[dict[str, str]], checks["warnings"])]
    return read_legend(pdf, 0).monolith_solid_fill, ("masonry", 0) in _kinds(doc), codes


@pytest.mark.parametrize(
    "rows",
    [
        [(WALLS, SOLID), (GAS, HATCH)],
        [(WALLS, SOLID), ("Пилоны монолитные", SOLID), (GAS, HATCH)],
        # правило — о стенах: штриховка колонн и плиты стену железобетонной не делает
        [(COLUMNS, HATCH), (WALLS, SOLID), (GAS, HATCH)],
        [(WALLS, SOLID), ("Монолитная плита перекрытия", HATCH), (GAS, HATCH)],
        [(WALLS, SOLID), ("Утеплитель монолитных стен", HATCH), (GAS, HATCH)],
    ],
)
def test_rule_is_off_when_every_monolith_wall_row_is_solid(tmp_path: Path, rows: list[Row]) -> None:
    solid, masonry, codes = _result(tmp_path, _sheet(tmp_path / "a.pdf", rows))
    assert solid and masonry
    assert codes.count(RULE_OFF) == 1
    assert "masonry_concrete_hatch" not in codes


@pytest.mark.parametrize(
    "rows",
    [
        [(COLUMNS, SOLID), (WALLS, HATCH), (GAS, HATCH)],
        [(WALLS, HATCH), (COLUMNS, SOLID), (GAS, HATCH)],
        [(WALLS, SOLID), ("Монолитные железобетонные конструкции", HATCH), (GAS, HATCH)],
        [(WALLS, SOLID), ("Стены монолитные подвала", WHITE), (GAS, HATCH)],
        [(WALLS, SOLID), ("Стены монолитные подвала", NONE), (GAS, HATCH)],
        [(COLUMNS, SOLID), (GAS, HATCH)],  # о стенах легенда не говорит
        [(WALLS, FILLED_HATCH), (GAS, HATCH)],
        [(WALLS, STEEP_HATCH), (GAS, HATCH)],
    ],
)
def test_rule_stays_when_some_monolith_wall_row_is_not_solid(
    tmp_path: Path, rows: list[Row]
) -> None:
    solid, masonry, codes = _result(tmp_path, _sheet(tmp_path / "a.pdf", rows))
    assert not solid and not masonry
    assert RULE_OFF not in codes
    assert "masonry_concrete_hatch" in codes


def test_rule_switched_by_other_means_writes_no_new_warning(tmp_path: Path) -> None:
    """Кирпич (v1.22) и легенда без монолита (v1.21) — прежний выход."""
    for name, items in (("brick", WITH_BRICK), ("none", WITHOUT_CONCRETE)):
        solid, masonry, codes = _result(tmp_path, make_page(tmp_path / f"{name}.pdf", items))
        assert not solid and masonry and RULE_OFF not in codes, name


def _plate(level: float, x0: float, x1: float, number: bool) -> Callable[[pymupdf.Page], None]:
    """Залитая плашка у первой строки, внутри — номер белым текстом."""

    def draw(page: pymupdf.Page) -> None:
        rect = pymupdf.Rect(x0, 322, x1, 331)
        page.draw_rect(rect, color=(0, 0, 0), fill=(level,) * 3, width=0.24)
        if number:
            page.insert_text((x0 + 1, 329.5), "12", fontsize=7, color=(1, 1, 1))

    return draw


@pytest.mark.parametrize(
    "plate", [(0.0, 467, 476, False), (0.0, 404, 422, True), (0.4, 467, 476, True)]
)
def test_row_number_plate_is_not_a_swatch(
    tmp_path: Path, plate: tuple[float, float, float, bool]
) -> None:
    """Плашка номера — не образец; рядом с настоящим сплошным образцом ничего не меняет."""
    draw = _plate(*plate)
    for kind, expected in ((NONE, False), (WHITE, False), (HATCH, False), (SOLID, True)):
        rows = [(WALLS, kind), (GAS, HATCH)]
        pdf = _sheet(tmp_path / f"{kind or 'no'}.pdf", rows, draw=draw)
        assert read_legend(pdf, 0).monolith_solid_fill is expected, kind


def test_long_black_fill_is_a_swatch(tmp_path: Path) -> None:
    """Монолит, залитый чёрным во весь образец, — сплошной образец."""
    draw = _plate(0.0, 425, 465, False)
    pdf = _sheet(tmp_path / "a.pdf", [(WALLS, NONE), (GAS, HATCH)], draw=draw)
    assert read_legend(pdf, 0).monolith_solid_fill


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_swatches_are_found_on_a_rotated_page(tmp_path: Path, rotate: int) -> None:
    for name, rows, solid in (
        ("solid", [(WALLS, SOLID), (GAS, HATCH)], True),
        ("hatch", [(WALLS, HATCH), ("Шахты инженерные", SOLID), (GAS, HATCH)], False),
        ("mixed", [(COLUMNS, SOLID), (WALLS, HATCH), (GAS, HATCH)], False),
    ):
        for step in (12.0, 30.0):
            flat = _sheet(tmp_path / f"{name}.pdf", rows, step)
            pdf = _turned(flat, tmp_path / f"{name}{rotate}.pdf", rotate)
            found, masonry, codes = _result(tmp_path, pdf)
            assert (found, masonry, RULE_OFF in codes) == (solid,) * 3, (name, step)


@pytest.mark.parametrize("shift", [-3.0, 0.0, 3.0])
@pytest.mark.parametrize("step", [12.0, 14.0, 16.0, 26.0])
def test_dense_legend_reads_the_swatch_of_its_own_row(
    tmp_path: Path, step: float, shift: float
) -> None:
    """Соседние образцы сверху и снизу не влияют; образцы стоят чуть выше или ниже строк."""
    for own, other in ((SOLID, HATCH), (HATCH, SOLID), (WHITE, SOLID), (NONE, SOLID)):
        rows = [("Шахты инженерные", other), (WALLS, own), (GAS, other)]
        pdf = _sheet(tmp_path / "a.pdf", rows, step, shift)
        assert read_legend(pdf, 0).monolith_solid_fill is (own == SOLID), (own, other)


@pytest.mark.parametrize(
    ("text", "lines", "solid"),
    [
        (WALLS, ["Стены из монолитного", "железобетона"], True),
        (f"Наружные {WALLS.lower()}", ["Наружные стены из", "монолитного железобетона"], True),
        # перенос относится к колоннам, о стенах легенда не говорит
        (
            "Круглые колонны первого этажа из монолитного железобетона",
            ["Круглые колонны первого", "этажа из монолитного", "железобетона"],
            False,
        ),
    ],
)
def test_wrapped_monolith_row_is_one_row(
    tmp_path: Path, text: str, lines: list[str], solid: bool
) -> None:
    """Вторая строка переноса — не отдельная строка легенды без образца."""
    items: list[Item] = [(400, 300, HEADING, None), (480, 320, text, 130), (480, 370, GAS, None)]
    source = make_page(tmp_path / "src.pdf", items)
    doc = pymupdf.open(str(source))
    _swatch(doc[0], SOLID, 326, 10)
    doc.save(str(tmp_path / "a.pdf"))
    doc.close()
    shown = [ln for block in synth.text_blocks(source) for ln in block.split("\n")]
    assert [ln.strip() for ln in shown if ln.strip() in lines] == lines
    assert read_legend(tmp_path / "a.pdf", 0).monolith_solid_fill is solid


def _thicknesses(text: str) -> tuple[float, ...]:
    line = LegendLine(text, 0, (10.0, 20.0, 200.0, 29.0), 0)
    return parse_legend([line], 800, 600).masonry_thicknesses()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # размеры блока — как у одиночной толщины до v1.36
        ("Стены из керамзитобетонных блоков 390/190/188 мм", (188,)),
        ("Перегородки из пазогребневых плит 667/500/80 мм", (80,)),
        ("Стены из газобетонных блоков 600/200/300 мм", (300,)),
        ("Стены из газоблока размером 200/300/600 мм", (600,)),
        ("Стены толщиной 200 мм из газоблока 200/300/600 мм", (200,)),
        # список толщин
        ("- Стены из газоблока 100/200/250мм", (100, 200, 250)),
        ("Стены из газоблока 100 / 200 мм", (100, 200)),
        ("Стены из газоблока толщиной 250/200/100 мм", (100, 200, 250)),
    ],
)
def test_block_size_is_not_a_list_of_thicknesses(text: str, expected: tuple[float, ...]) -> None:
    assert _thicknesses(text) == expected
