"""cad_walls v1.35: точка знака отметки — конец выноски (синтетические PDF)."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import pymupdf
import pytest

from cad_walls.levels import read_marks
from cad_walls.params import load_params
from cad_walls.roof_marks import MarkTip, read_tips
from tests import synth

P = load_params(None)
Pt = tuple[float, float]
Rect = tuple[float, float, float, float]
SIZE = 10.0
PEN = 0.24


class Sheet:
    """Страница 900×500: надписи, рамки, линии и кружки."""

    def __init__(self) -> None:
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=900, height=500)

    def text(self, x: float, y: float, text: str) -> tuple[Pt, float]:
        """Надпись с центром около точки; возвращает центр фрагмента и половину ширины."""
        width = synth.FONT.text_length(text, fontsize=SIZE)
        tw = pymupdf.TextWriter(self.page.rect)
        tw.append((x - width / 2, y + SIZE * 0.35), text, font=synth.FONT, fontsize=SIZE)
        tw.write_text(self.page)
        return (x, y), width / 2

    def line(self, *points: Pt, width: float = PEN, gray: float = 0.0, one: bool = False) -> None:
        """Ломаная: отдельными путями или одним (`one`)."""
        shape = self.page.new_shape()
        chains = [points] if one else [points[i : i + 2] for i in range(len(points) - 1)]
        for part in chains:
            shape.draw_polyline(list(part))
            shape.finish(color=(gray,) * 3, width=width, closePath=False)
        shape.commit()

    def rect(self, r: Rect, four: bool = False) -> None:
        if four:
            x0, y0, x1, y1 = r
            self.line((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))
            return
        shape = self.page.new_shape()
        shape.draw_rect(pymupdf.Rect(*r))
        shape.finish(color=(0, 0, 0), width=PEN)
        shape.commit()

    def dot(self, at: Pt, r: float = 1.4) -> None:
        shape = self.page.new_shape()
        shape.draw_circle(at, r)
        shape.finish(color=(0, 0, 0), width=PEN)
        shape.commit()

    def framed(self, x: float, y: float, text: str, four: bool = False) -> Rect:
        """Отметка в рамке; возвращает рамку."""
        self.text(x, y, text)
        frame = (x - 20, y - 8, x + 20, y + 8)
        self.rect(frame, four)
        return frame

    def tips(self, zone: Rect | None = None) -> list[MarkTip]:
        marks, _ = read_marks(self.page, P, None)
        found = read_tips(self.page, marks, zone, P)
        assert [t.value_mm for t in found] == [m.value_mm for m in marks]
        for tip, mark in zip(found, marks, strict=True):
            if tip.source == "text":
                assert (tip.x_pt, tip.y_pt) == (mark.x_pt, mark.y_pt)
        return found


@contextmanager
def _sheet() -> Iterator[Sheet]:
    sheet = Sheet()
    try:
        yield sheet
    finally:
        sheet.doc.close()


def _is_leader(tip: MarkTip, at: Pt) -> None:
    assert tip.source == "leader"
    assert (tip.x_pt, tip.y_pt) == pytest.approx(at, abs=0.05)


@pytest.mark.parametrize("four", [False, True])
@pytest.mark.parametrize(
    "points",
    [
        [(200, 108), (200, 150)],  # вниз от середины
        [(200, 92), (200, 60)],  # вверх
        [(200, 108), (290, 108)],  # вдоль стороны
        [(200, 108), (188, 160)],  # наклонно
    ],
)
def test_one_link(points: Sequence[Pt], four: bool) -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550", four)
        s.line(*points)
        s.dot(points[-1])
        (tip,) = s.tips()
        _is_leader(tip, points[-1])


@pytest.mark.parametrize("one", [False, True])
@pytest.mark.parametrize("leader_first", [False, True])
def test_two_links_in_any_order(one: bool, leader_first: bool) -> None:
    with _sheet() as s:
        points = [(200.0, 108.0), (230.0, 108.0), (260.0, 150.0)]
        if leader_first:
            s.dot(points[-1])
            s.line(*reversed(points), one=one)
            s.framed(200, 100, "+7,550")
        else:
            s.framed(200, 100, "+7,550")
            s.line(*points, one=one)
            s.dot(points[-1])
        _is_leader(s.tips()[0], points[-1])


def test_shelf_folded_back_along_side() -> None:
    # полка от середины идёт вправо, выноска — от её конца влево
    with _sheet() as s:
        s.framed(200, 100, "+7,550", four=True)
        s.line((200, 108), (208, 108))
        s.line((208, 108), (120, 108))
        s.dot((120, 108))
        _is_leader(s.tips()[0], (120, 108))


@pytest.mark.parametrize(("sides", "found"), [(8, True), (4, False)])
def test_dot_drawn_with_segments(sides: int, found: bool) -> None:
    # перо выноски другое: без кружка на конце она не принимается; квадрат — не кружок
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line((200, 108), (240, 150), width=0.5)
        turns = [2 * math.pi * i / sides for i in range(sides + 1)]
        ring = [(240 + 1.42 * math.cos(t), 150 + 1.42 * math.sin(t)) for t in turns]
        s.line(*ring, one=True)
        assert s.tips()[0].source == ("leader" if found else "text")


def test_doubled_line_is_not_a_fork() -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line((200, 108), (230, 108), (260, 150))
        s.line((260, 150), (230, 108), (200, 108))
        s.dot((260, 150))
        _is_leader(s.tips()[0], (260, 150))


def test_leader_without_dot() -> None:
    with _sheet() as s:
        # от середины стороны и продолжением стороны из угла
        s.framed(200, 100, "+7,550")
        s.line((200, 108), (240, 150))
        s.framed(400, 100, "+7,700")
        s.line((420, 92), (420, 70))
        by_value = {t.value_mm: t for t in s.tips()}
        _is_leader(by_value[7550], (240, 150))
        _is_leader(by_value[7700], (420, 70))


def test_stack_with_own_leaders() -> None:
    # выноска верхней рамки лежит на общей стороне и касается обеих
    with _sheet() as s:
        s.framed(200, 100, "+7,550", four=True)
        s.framed(200, 116.1, "+9,050", four=True)
        for y, x in ((108.0, 270.0), (124.1, 262.0)):
            s.line((200, y), (x, y))
            s.dot((x, y))
        by_value = {t.value_mm: t for t in s.tips()}
        _is_leader(by_value[7550], (270, 108))
        _is_leader(by_value[9050], (262, 124.1))


@pytest.mark.parametrize("y", [92.0, 108.0, 124.0])
def test_stack_shares_single_leader(y: float) -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.framed(200, 116, "+9,050")
        s.line((200, y), (270, y))
        s.dot((270, y))
        for tip in s.tips():
            _is_leader(tip, (270, y))


@pytest.mark.parametrize("down", [1, -1])
@pytest.mark.parametrize("closed", [True, False])
def test_triangle_sign(down: int, closed: bool) -> None:
    with _sheet() as s:
        s.text(200, 100, "+7,550")
        y = 100 + 8 * down
        apex = (178.0, y + 6 * down)
        s.line((172 if closed else 184, y), (225, y))
        s.line((172, y), apex)
        s.line(apex, (184, y))
        _is_leader(s.tips()[0], apex)


def test_shelf_without_frame() -> None:
    with _sheet() as s:
        s.text(200, 100, "+7,550")
        s.line((186, 107), (217, 107), (240, 130))
        # точка выноски — на углу стены того же пера
        s.line((240, 180), (240, 130), (300, 130))
        s.text(400, 100, "+7,700")
        s.line((420, 100), (450, 100), (470, 85))
        by_value = {t.value_mm: t for t in s.tips()}
        _is_leader(by_value[7550], (240, 130))
        _is_leader(by_value[7700], (470, 85))


def test_shelf_and_leader_on_one_line() -> None:
    with _sheet() as s:
        s.text(200, 100, "+7,550")
        s.line((186, 107), (217, 107), (260, 107))
        _is_leader(s.tips()[0], (260, 107))


@pytest.mark.parametrize(
    "points",
    [
        [(100, 100), (300, 100)],  # сквозь рамку
        [(100, 108), (300, 108)],  # по стороне рамки
        [(150, 60), (240, 140)],
        [(200, 20), (200, 180)],  # через середины сторон
    ],
)
def test_foreign_line_is_not_a_leader(points: Sequence[Pt]) -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line(*points)
        s.dot(points[-1])
        assert s.tips()[0].source == "text"


def test_foreign_line_does_not_hide_leader() -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line((100, 108), (300, 108))
        s.line((200, 20), (200, 180), width=0.7)
        s.line((200, 108), (240, 150))
        s.dot((240, 150))
        _is_leader(s.tips()[0], (240, 150))


def test_no_leader() -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line((200, 108), (200, 108.05))  # остаток полки нулевой длины
        s.text(400, 100, "+7,700")
        assert [t.source for t in s.tips()] == ["text", "text"]


def test_table_and_neighbour_frame_are_not_leaders() -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550", four=True)
        s.text(200, 116, "пояснение")
        s.rect((180, 108, 220, 124), four=True)
        # строка таблицы: линия под текстом и прямой угол на её конце
        s.text(400, 100, "+7,700")
        s.line((385, 108), (420, 108), (420, 140))
        assert [t.source for t in s.tips()] == ["text", "text"]


def test_two_leaders_are_ambiguous() -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        for end in ((160.0, 150.0), (240.0, 150.0)):
            s.line((200, 108), end)
            s.dot(end)
        assert s.tips()[0].source == "text"


def test_tip_outside_zone() -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line((200, 108), (200, 150))
        s.dot((200, 150))
        assert s.tips((0, 0, 400, 140))[0].source == "text"
        assert s.tips((0, 0, 400, 160))[0].source == "leader"


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_page(rotation: int) -> None:
    with _sheet() as s:
        s.framed(200, 100, "+7,550")
        s.line((200, 108), (230, 108), (260, 150))
        s.dot((260, 150))
        s.text(400, 100, "+7,700")
        s.line((386, 107), (417, 107), (440, 130))
        s.framed(600, 100, "+7,900")
        s.page.set_rotation(rotation)
        by_value = {t.value_mm: t for t in s.tips()}
        for value, at in ((7550, (260, 150)), (7700, (440, 130))):
            shown = pymupdf.Point(*at) * s.page.rotation_matrix
            _is_leader(by_value[value], (shown.x, shown.y))
        assert by_value[7900].source == "text"


def test_page_without_marks_or_paths() -> None:
    with _sheet() as s:
        assert s.tips() == []
        s.text(200, 100, "+7,550")
        assert [t.source for t in s.tips()] == ["text"]
