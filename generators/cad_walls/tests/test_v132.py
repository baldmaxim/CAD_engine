"""cad_walls v1.32: участки кровли по залитым поверхностям PDF (блок `roof`)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import cast

import pymupdf
import pytest
from shapely.errors import GEOSException

from cad_walls import levels, roof, roof_record
from cad_walls.heights import resolve_heights
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from cad_walls.slab import SlabData
from tests import synth

P = load_params(None)
# Кадр синтетики: страница 900×500 пт, 1 пт = 100 мм.
K = 100.0
FRAME = (0.0, 500.0, K)
TITLE_ROOF = "Корпус 9. Секция 3. План кровли на отм. +99,300"
TITLE_FLOOR = "Секции 1-6. План 1 этажа на отм. +1.250"

Obj = dict[str, object]
Rect = tuple[float, float, float, float]
Text = tuple[float, float, str]


def _write(page: pymupdf.Page, x: float, y: float, text: str) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append((x, y), text, font=synth.FONT, fontsize=8)
    tw.write_text(page)


def _pdf(
    path: Path,
    fills: Sequence[Rect],
    texts: Sequence[Text],
    title: str = TITLE_ROOF,
    rotation: int = 0,
    holes: Sequence[Rect] = (),
) -> Path:
    """Страница 900×500: белые заливки (`holes` — отверстия первой), надписи и заголовок."""
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    for n, rect in enumerate(fills):
        shape.draw_rect(pymupdf.Rect(*rect))
        if n == 0:
            for hole in holes:
                shape.draw_rect(pymupdf.Rect(*hole))
        shape.finish(fill=(1, 1, 1), color=None, even_odd=True)
    shape.commit()
    _write(page, 100, 450, title)
    for x, y, text in texts:
        _write(page, x, y, text)
    page.set_rotation(rotation)
    doc.save(str(path))
    doc.close()
    return path


def _dxf(tmp_path: Path) -> Path:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 200)
    path = tmp_path / "plan.dxf"
    doc.saveas(str(path))
    return path


def _build(tmp_path: Path, pdf: Path, frame: tuple[float, float, float] | None = FRAME) -> Obj:
    args = Args(
        dxf=_dxf(tmp_path),
        params=None,
        out=tmp_path / "walls.json",
        pdf=pdf,
        page=0,
        frame=frame,
    )
    return build(args).document


def _roof(
    tmp_path: Path,
    fills: Sequence[Rect],
    texts: Sequence[Text],
    title: str = TITLE_ROOF,
    holes: Sequence[Rect] = (),
) -> Obj:
    pdf = _pdf(tmp_path / "roof.pdf", fills, texts, title=title, holes=holes)
    return cast(Obj, _build(tmp_path, pdf)["roof"])


def _areas(out: Obj) -> list[Obj]:
    return cast(list[Obj], out["areas"])


def _rejected(out: Obj) -> list[Obj]:
    return cast(list[Obj], out["rejected"])


def _codes(doc: Obj) -> list[str]:
    checks = cast(Obj, doc["checks"])
    return [str(w["code"]) for w in cast(list[Obj], checks["warnings"])]


def test_two_slopes_with_common_side_are_one_area(tmp_path: Path) -> None:
    out = _roof(
        tmp_path,
        [(100, 100, 200, 250), (200, 100, 300, 250)],
        [(130, 150, "1,5%"), (230, 150, "1,8 %"), (130, 200, "+99,050"), (230, 200, "+99,300")],
    )
    assert (out["status"], out["source"]) == ("ok", "facets")
    (area,) = _areas(out)
    assert area["id"] == "r1"
    assert area["area_mm2"] == out["area_mm2"] == 20000 * 15000
    assert area["perimeter_mm"] == 70000
    assert (area["holes"], area["holes_perimeter_mm"], area["facets"]) == ([], 0, 2)
    assert (area["low_mm"], area["high_mm"]) == (99050, 99300)
    assert area["slopes_permille"] == [15, 18]
    assert (out["slopes_total"], out["slopes_unplaced"], out["rejected"]) == (2, 0, [])
    assert sorted(cast(list[list[int]], area["shell"])) == [
        [10000, 25000],
        [10000, 40000],
        [30000, 25000],
        [30000, 40000],
    ]


def test_seam_is_closed_but_hatch_is_subtracted(tmp_path: Path) -> None:
    # шов 0,2 пт = 20 мм между скатами, люк 10×10 пт = 1×1 м в первом
    out = _roof(
        tmp_path,
        [(100, 100, 200, 250), (200.2, 100, 300, 250)],
        [(130, 120, "1,5%")],
        holes=[(150, 180, 160, 190)],
    )
    (area,) = _areas(out)
    assert cast(int, area["area_mm2"]) == pytest.approx(20000 * 15000 - 1000**2, abs=20000)
    assert area["facets"] == 2
    assert len(cast(list[object], area["holes"])) == 1
    assert area["holes_perimeter_mm"] == 4000
    assert (area["low_mm"], area["high_mm"]) == (None, None)


def test_slope_without_label_is_rejected(tmp_path: Path) -> None:
    out = _roof(tmp_path, [(100, 100, 300, 250), (500, 100, 560, 160)], [(130, 150, "1.5%")])
    assert out["status"] == "ok"
    assert len(_areas(out)) == 1
    (other,) = _rejected(out)
    assert (other["reason"], other["area_mm2"]) == ("no_slope", 6000 * 6000)
    assert out["area_mm2"] == 20000 * 15000


def test_parapet_keeps_areas_apart(tmp_path: Path) -> None:
    # парапет 2 пт = 200 мм
    fills = [(100, 100, 200, 250), (202, 100, 282, 250)]
    out = _roof(tmp_path, fills, [(130, 150, "1,5%"), (230, 150, "1,5%")])
    assert [a["area_mm2"] for a in _areas(out)] == [10000 * 15000, 8000 * 15000]
    assert [a["id"] for a in _areas(out)] == ["r1", "r2"]


def test_corner_contact_and_short_side_do_not_join(tmp_path: Path) -> None:
    # касание углом; общая сторона 2 пт = 200 мм меньше roof_join_min_mm
    fills = [(100, 100, 200, 200), (200, 200, 300, 300), (300, 298, 380, 400)]
    out = _roof(tmp_path, fills, [(130, 150, "1,5%")])
    assert len(_areas(out)) == 1
    assert len(_rejected(out)) == 2


def test_label_outside_areas_gives_partial(tmp_path: Path) -> None:
    out = _roof(tmp_path, [(100, 100, 300, 250)], [(130, 150, "1,5%"), (600, 150, "2%")])
    assert out["status"] == "partial"
    assert (out["slopes_total"], out["slopes_unplaced"]) == (2, 1)
    assert "1 из 2" in str(out["message"])


def test_label_within_reach_places_area(tmp_path: Path) -> None:
    # центр подписи в 2 пт = 200 мм левее ската
    pdf = _pdf(tmp_path / "r.pdf", [(100, 100, 300, 250)], [(90, 150, "1,5%")])
    doc = pymupdf.open(str(pdf))
    (label,) = roof.read_slopes(doc[0], None, P)
    doc.close()
    assert 0 < 100 - label.x_pt <= 3
    assert cast(Obj, _build(tmp_path, pdf)["roof"])["status"] == "ok"


def test_roof_without_fills_or_labels_is_missing(tmp_path: Path) -> None:
    out = _roof(tmp_path, [], [(130, 150, "1,5%")])
    assert (out["status"], out["source"], out["area_mm2"]) == ("missing", None, 0)
    assert (out["slopes_total"], out["slopes_unplaced"]) == (1, 1)
    assert out["message"]
    out = _roof(tmp_path, [(100, 100, 300, 250)], [])
    assert (out["status"], out["source"], out["areas"]) == ("missing", "facets", [])
    assert len(_rejected(out)) == 1
    assert out["message"]


def test_without_frame_roof_is_missing(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "r.pdf", [(100, 100, 300, 250)], [(130, 150, "1,5%")])
    out = cast(Obj, _build(tmp_path, pdf, None)["roof"])
    assert out["status"] == "missing"
    assert "кадр" in str(out["message"])


def test_not_roof_sheet(tmp_path: Path) -> None:
    out = _roof(tmp_path, [(100, 100, 300, 250)], [(130, 150, "1,5%")], title=TITLE_FLOOR)
    assert (out["status"], out["areas"], out["source"]) == ("not_roof", [], None)
    assert out["message"]


def test_rotated_page_gives_same_areas(tmp_path: Path) -> None:
    fills = [(100, 100, 200, 250), (200, 100, 300, 250), (500, 100, 560, 160)]
    texts = [(130.0, 150.0, "1,5%"), (130.0, 200.0, "+99,050")]
    plain = cast(Obj, _build(tmp_path, _pdf(tmp_path / "a.pdf", fills, texts))["roof"])
    # отображаемая страница 500×900: начало кадра — её левый нижний угол
    pdf = _pdf(tmp_path / "b.pdf", fills, texts, rotation=90)
    turned = cast(Obj, _build(tmp_path, pdf, (0.0, 900.0, K))["roof"])
    assert turned["status"] == plain["status"] == "ok"
    assert turned["slopes_unplaced"] == 0
    assert [a["area_mm2"] for a in _areas(turned)] == [a["area_mm2"] for a in _areas(plain)]
    assert [a["area_mm2"] for a in _rejected(turned)] == [a["area_mm2"] for a in _rejected(plain)]
    assert _areas(turned)[0]["low_mm"] == _areas(plain)[0]["low_mm"] == 99050


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (["1,5%"], ["1,5%"]),
        (["1.5 %"], ["1.5 %"]),
        (["18,0%"], ["18,0%"]),
        (["1,5", "%"], ["1,5%"]),
        (["1,", "5%"], ["1,5%"]),
        (["3", "5%"], ["5%"]),
        (["i=1,5%"], []),
        (["уклон", "%"], []),
    ],
)
def test_line_labels(parts: list[str], expected: list[str]) -> None:
    spans = [
        roof._Span(text, 10.0 * i, 0.0, 10.0 * i + 9.0, 8.0, 8.0) for i, text in enumerate(parts)
    ]
    assert [text for text, _ in roof._line_labels(spans)] == expected


def test_far_number_is_not_glued_to_percent() -> None:
    spans = [
        roof._Span("12", 0.0, 0.0, 9.0, 8.0, 8.0),
        roof._Span("%", 40.0, 0.0, 47.0, 8.0, 8.0),
    ]
    assert roof._line_labels(spans) == []


def test_read_slopes_zone_and_duplicates() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    _write(page, 100, 100, "1,5%")
    _write(page, 101, 101, "1,5%")
    _write(page, 800, 100, "2%")
    found = roof.read_slopes(page, (0.0, 0.0, 400.0, 500.0), P)
    doc.close()
    assert [(s.text, s.permille) for s in found] == [("1,5%", 15)]


def test_levels_block_is_the_same_as_build_levels(tmp_path: Path) -> None:
    pdf = _pdf(
        tmp_path / "r.pdf",
        [(100, 100, 300, 250)],
        [(130, 150, "1,5%"), (150, 200, "+99,050"), (250, 220, "+99,300")],
    )
    # в DXF пусто: прямой вызов получает те же входы, что и конвейер (плиты и стен нет)
    dxf, _ = synth.new_doc()
    dxf.saveas(str(tmp_path / "empty.dxf"))
    args = Args(
        dxf=tmp_path / "empty.dxf",
        params=None,
        out=tmp_path / "walls.json",
        pdf=pdf,
        page=0,
        frame=FRAME,
    )
    document = build(args).document
    doc = pymupdf.open(str(pdf))
    marks, zero = levels.read_marks(doc[0], P, None)
    facets = levels.read_facets(doc[0], None, P)
    doc.close()
    heights = resolve_heights(pdf, 0, P)
    direct = levels.build_levels(
        SlabData(None, [], 0.0, []),
        [],
        [],
        marks,
        facets,
        zero,
        levels.Frame(*FRAME),
        cast(int, heights["floor_elevation_mm"]),
        cast(int, heights["floor_finish_mm"]),
        P,
    )
    assert document["levels"] == direct
    assert cast(Obj, document["roof"])["status"] == "ok"


def test_geos_failure_is_a_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> dict[str, object]:
        raise GEOSException("сбой")

    monkeypatch.setattr(roof, "build_roof", broken)
    texts = [(130.0, 150.0, "1,5%"), (150.0, 200.0, "+99,050")]
    pdf = _pdf(tmp_path / "r.pdf", [(100, 100, 300, 250)], texts)
    document = _build(tmp_path, pdf)
    assert cast(Obj, document["roof"])["status"] == "missing"
    assert "roof_failed" in _codes(document)
    assert cast(Obj, document["levels"])["status"] == "found"


def _hips(path: Path, around: bool = False) -> Path:
    """Четыре треугольных ската, сходящихся в точке, и рядом шахта из четырёх прямоугольников.

    `around` — вокруг скатов идёт рамка большей кровли с подписью уклона.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    c, ring = (200, 200), [(160, 160), (240, 160), (240, 240), (160, 240), (160, 160)]
    for a, b in pairwise(ring):
        shape.draw_polyline([a, b, c, a])
        shape.finish(fill=(1, 1, 1), color=None)
    if around:
        shape.draw_rect(pymupdf.Rect(60, 60, 340, 340))
        shape.draw_rect(pymupdf.Rect(140, 140, 260, 260))
        shape.finish(fill=(1, 1, 1), color=None, even_odd=True)
        _write(page, 80, 100, "1,5%")
    for x, y in ((400, 160), (420, 160), (400, 180), (420, 180)):
        shape.draw_rect(pymupdf.Rect(x, y, x + 20, y + 20))
        shape.finish(fill=(1, 1, 1), color=None)
    shape.commit()
    _write(page, 100, 450, TITLE_ROOF)
    doc.save(str(path))
    doc.close()
    return path


def test_hipped_facets_without_label_are_roof(tmp_path: Path) -> None:
    out = cast(Obj, _build(tmp_path, _hips(tmp_path / "hips.pdf"))["roof"])
    (area,) = _areas(out)
    assert (area["evidence"], area["facets"], area["area_mm2"]) == ("hipped_facets", 4, 8000 * 8000)
    assert area["slopes_permille"] == []
    assert [r["area_mm2"] for r in _rejected(out)] == [4000 * 4000]


def test_hips_inside_bigger_roof_need_a_label(tmp_path: Path) -> None:
    out = cast(Obj, _build(tmp_path, _hips(tmp_path / "in.pdf", around=True))["roof"])
    (area,) = _areas(out)
    assert area["area_mm2"] == 28000 * 28000 - 12000 * 12000
    assert sorted(cast(int, r["area_mm2"]) for r in _rejected(out)) == [4000 * 4000, 8000 * 8000]


def test_foreign_marks_do_not_change_area_level(tmp_path: Path) -> None:
    texts = [
        (150, 150, "1,5%"),
        (150, 180, "+100,950"),
        (150, 200, "+101,150"),
        (150, 220, "+93,550"),
    ]
    (area,) = _areas(_roof(tmp_path, [(100, 100, 300, 300)], texts))
    assert (area["low_mm"], area["high_mm"]) == (100950, 101150)
    assert area["other_marks_mm"] == [93550]
    assert area["evidence"] == "slope_label"


def test_equal_mark_groups_take_the_upper_one() -> None:
    assert roof_record._split_marks([93550, 100950], 300) == ([100950], [93550])
    assert roof_record._split_marks([], 300) == ([], [])
