"""Одна рамка распознавания на несколько планов: деление по полосе между сетками."""

from __future__ import annotations

from typing import Any

import pymupdf
import pytest

from cad_monolith.params import load_params
from cad_monolith.pipeline import _region_page
from tests.test_contour_plates import _font_file

FONT = pymupdf.Font(fontfile=_font_file())
R = 11.0
FRAME = (0.02, 0.02, 0.98, 0.98)
DIGITS = {"1п": 0.0, "2п": 120.0, "3п": 260.0}
LETTERS = {"Ап": 220.0, "Бп": 400.0, "Вп": 640.0}
PLATE = "Схема расположения фундаментной плиты"
UPRIGHTS = "Схема расположения вертикальных несущих конструкций"


class Sheet:
    """Лист в видимых координатах; у повёрнутой страницы исходные pt другие, как в томах КР."""

    def __init__(self, rotation: int) -> None:
        size = (900, 1300) if rotation else (1300, 900)
        self.page = pymupdf.open().new_page(width=size[0], height=size[1])
        self.page.set_rotation(rotation)
        self.rotation = rotation

    def point(self, x: float, y: float) -> pymupdf.Point:
        return pymupdf.Point(x, y) * self.page.derotation_matrix

    def line(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.page.draw_line(self.point(x0, y0), self.point(x1, y1), color=(0, 0, 0), width=0.24)

    def text(self, x: float, y: float, text: str, size: float = 9.0) -> None:
        self.page.insert_text(self.point(x, y), text, fontname="F0", fontsize=size,
                              fontfile=_font_file(), rotate=self.rotation)

    def mark(self, x: float, y: float, label: str) -> None:
        self.page.draw_circle(self.point(x, y), R, color=(0, 0, 0), width=0.24)
        self.text(x - FONT.text_length(label, 9) / 2, y + 3, label)

    def plan(self, left: float, title: str, digits: dict[str, float] | None = None) -> None:
        """Марки с двух сторон плана, как на листах пристроев: у букв они повторяются."""
        self.text(left + 40, 60, title, 16)
        for label, x in (DIGITS if digits is None else digits).items():
            self.mark(left + 60 + x, 800, label)
            self.line(left + 60 + x, 800 - R, left + 60 + x, 180)
        for label, y in LETTERS.items():
            for x, side in ((left, 1), (left + 400, -1)):
                self.mark(x, y, label)
                self.line(x + side * R, y, x + side * 380, y)

    def views(self) -> list[dict[str, Any]]:
        record = _region_page(self.page, 1, load_params(None), [FRAME])
        views = record["diagnostics"]["region_candidates"]
        assert isinstance(views, list)
        return views


@pytest.mark.parametrize("rotation", [0, 90])
def test_each_plan_of_a_common_frame_gets_its_own_grid(rotation: int) -> None:
    sheet = Sheet(rotation)
    sheet.plan(60, PLATE)
    sheet.plan(700, UPRIGHTS)
    first, second = sheet.views()
    assert (first["roi"], second["roi"]) == (1, 2)
    # Колонки закрывают прежнюю рамку целиком, разрез — между марками планов (471 и 689 pt).
    cut = first["bounds_norm"][2]
    assert first["bounds_norm"] == [*FRAME[:2], cut, FRAME[3]]
    assert second["bounds_norm"] == [cut, *FRAME[1:]]
    assert 471 < cut * 1300 < 689
    for view in (first, second):
        names = {*view["axes"]["x_pt"], *view["axes"]["y_pt"]}
        assert names == {*DIGITS, *LETTERS} == set(view["line_confirmed_marks"])


@pytest.mark.parametrize("titles", [("", ""), (PLATE, ""), ("План на отм. -10,650",) * 2])
def test_frame_without_a_title_for_each_plan_stays_whole(titles: tuple[str, str]) -> None:
    # Так выглядит СТ 36: те же оси, но это планировка автостоянки, а не схема конструкций.
    sheet = Sheet(0)
    sheet.plan(60, titles[0])
    sheet.plan(700, titles[1])
    (view,) = sheet.views()
    assert view["axes"] is None and view["bounds_norm"] == list(FRAME)
    assert view["ray_grid_refusal"]["reason"] == "mark_repeated"


def test_repeated_mark_inside_one_plan_does_not_divide_it() -> None:
    sheet = Sheet(0)
    sheet.plan(60, PLATE)
    sheet.mark(60 + 60 + 330, 800, "2п")
    sheet.line(60 + 60 + 330, 800 - R, 60 + 60 + 330, 180)
    (view,) = sheet.views()
    assert view["axes"] is None and view["ray_grid_refusal"]["details"] == ["2п"]


def test_frame_stays_whole_when_a_plan_has_no_grid_of_its_own() -> None:
    sheet = Sheet(0)
    sheet.plan(60, PLATE)
    sheet.plan(700, UPRIGHTS, {"1п": 0.0, "2п": 120.0})
    (view,) = sheet.views()
    assert view["axes"] is None and view["bounds_norm"] == list(FRAME)


@pytest.mark.parametrize(("digits", "names"), [
    # Без длинных подписей осей мало: они дополняют сетку.
    ({"1п": 0.0, "100п/2": 120.0, "100п/3": 260.0}, {"1п", "100п/2", "100п/3"}),
    # Осей хватает: сетка прежняя, длинная подпись её не меняет.
    ({**DIGITS, "100п/4": 330.0}, {*DIGITS}),
])
def test_long_captions_are_read_only_when_axes_are_few(
    digits: dict[str, float], names: set[str],
) -> None:
    sheet = Sheet(0)
    sheet.plan(60, PLATE, digits)
    (view,) = sheet.views()
    assert set(view["axes"]["x_pt"]) == names and set(view["axes"]["y_pt"]) == {*LETTERS}
