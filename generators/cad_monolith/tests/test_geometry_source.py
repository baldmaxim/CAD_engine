"""Контроль геометрии заливок непосредственно на операторах PDF."""

import pymupdf
import pytest

from cad_monolith.geometry_source import probe


def _page(doc: pymupdf.Document, commands: bytes) -> pymupdf.Page:
    page = doc.new_page(width=400, height=400)
    stream = doc.get_new_xref()
    doc.update_object(stream, "<<>>")
    doc.update_stream(stream, commands)
    page.set_contents(stream)
    return page


def test_nested_clip_hole_and_restore() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf, b"""
            .88 g q 10 10 200 200 re 50 50 20 20 re W* n
            q 0 0 100 300 re W n 0 0 300 300 re f Q
            0 0 300 300 re f Q 310 0 40 400 re f
        """)
        page.set_rotation(90)
        info = probe(page, (0,0,320,400))
        assert info.source == "vector" and not info.unsupported
        first, second, third = info.paints
        assert first.shape.area == 90*200-400
        assert second.shape.area == 200*200-400
        assert not third.clipped and third.shape.area == 10*400


def test_disjoint_subpaths_no_bridge_or_bbox_fallback() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf, b"""
            .88 g q 10 10 m 30 10 l 10 30 l h 100 10 m 120 10 l 100 30 l h W* n
            0 0 200 200 re f Q
            q 0 0 m 50 0 50 100 0 100 c h W* n 0 0 200 200 re f Q
        """)
        info = probe(page, (0,0,400,400))
        assert info.unsupported == 1
        one, = info.paints
        assert one.shape.area == 400
        assert info.source == "unknown"


def test_duplicate_image_does_not_double_coverage() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400,height=400)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,20,20), False)
        pix.clear_with(180)
        area = pymupdf.Rect(0,0,160,160)
        xref = page.insert_image(area, pixmap=pix)
        page.insert_image(area, xref=xref)
        info = probe(page,(0,0,400,400))
        assert info.source == "unknown"
        assert info.tile_coverage == pytest.approx(.16)
        page.insert_image(pymupdf.Rect(160,0,320,160), xref=xref)
        assert probe(page,(0,0,400,400)).source == "tiles"
        with pytest.raises(ValueError,match="empty_window"):
            probe(page,(0,0,0,400))


@pytest.mark.parametrize(("outline", "rule", "area"), [
    # Две части контура сходятся в вершине 50 50.
    ("10 10 m 50 10 l 50 50 l 90 50 l 90 90 l 50 90 l 50 50 l 10 50 l h", "W", 3200),
    ("10 10 m 50 10 l 50 50 l 90 50 l 90 90 l 50 90 l 50 50 l 10 50 l h", "W*", 3200),
    # Вложенная петля: вырез это или заливка, без W* решает направление обхода.
    ("10 10 m 90 10 l 90 90 l 70 60 l 60 70 l 90 90 l 10 90 l h", "W*", 6400-250),
    ("10 10 m 90 10 l 90 90 l 70 60 l 60 70 l 90 90 l 10 90 l h", "W", None),
    # Пересечение не в вершине: чёт-нечет задаёт и его, ненулевое правило — нет.
    ("10 10 m 90 90 l 90 10 l 10 90 l h", "W*", 3200),
    ("10 10 m 90 90 l 90 10 l 10 90 l h", "W", None),
    # Сложенная линия рядом с контуром площади не добавляет.
    ("10 10 40 40 re 60 60 m 90 60 l 60 60 l h", "W*", 1600),
])
def test_clip_touching_itself_is_read_by_the_pdf_rule(
    outline: str, rule: str, area: float | None,
) -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf, f".88 g q {outline} {rule} n 0 0 200 200 re f Q".encode())
        info = probe(page, (0, 0, 400, 400))
        assert info.unsupported == (area is None)
        assert [paint.shape.area for paint in info.paints] == (
            [] if area is None else [pytest.approx(area)])


@pytest.mark.parametrize(("gray", "unsupported"), [(.88, 0), (.4, 1), (.95, 1)])
def test_only_a_plate_tone_fill_is_mended(gray: float, unsupported: int) -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf, f"{gray} g 10 10 m 90 90 l 90 10 l 10 90 l h f*".encode())
        info = probe(page, (0, 0, 400, 400))
        assert info.unsupported == unsupported
        assert info.invalid_light_fills == (gray > .9)
