"""cad_walls v1.38: блок `rooms` в walls.json — полный проход и изоляция сбоя (синтетика)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pymupdf
import pytest

from cad_walls import rooms as rooms_mod
from cad_walls.pipeline import Args, build
from tests import synth

Obj = dict[str, object]
# Кадр: 1 пт = 10 мм, начало DXF — левый нижний угол страницы 900×600.
FRAME = (0.0, 600.0, 10.0)
MARKS = (("1-1/1", 1300.0, 1000.0), ("1-1/2", 3800.0, 1000.0))
ROWS = (("1-1/1", "Санузел", "3,00"), ("1-1/2", "Кладовая", "4,50"), ("1-1/3", "Лоджия", "2,00"))


def plan(tmp_path: Path) -> tuple[Path, Path]:
    """Два помещения 2000×1500 и 3000×1500 мм, двери 900 в нижних стенах, прибор и ось на плане."""
    doc, msp = synth.new_doc()
    synth.add_union(
        msp,
        synth.MASONRY,
        (200, 100, 800, 200),
        (1700, 100, 3100, 200),
        (4000, 100, 5500, 200),
        (200, 1700, 5500, 1800),
        (200, 200, 300, 1700),
        (2300, 200, 2400, 1700),
        (5400, 200, 5500, 1700),
    )
    for n, x in enumerate((800, 3100), start=1):
        void = [(x, 100), (x + 900, 100), (x + 900, 200), (x, 200)]
        synth.add_engine_door(doc, msp, f"DOOR_{n}", (x, 100, x + 900, 1100), void)
    # сантехприбор и ось: на контур помещения не влияют
    doc.layers.add("06_САНТЕХНИКА")
    msp.add_lwpolyline(
        [(300, 1200), (700, 1200), (700, 1700)], dxfattribs={"layer": "06_САНТЕХНИКА"}
    )
    msp.add_line((1300, 0), (1300, 5000), dxfattribs={"layer": "06_САНТЕХНИКА"})
    dxf, pdf = tmp_path / "plan.dxf", tmp_path / "plan.pdf"
    doc.saveas(str(dxf))
    opener: Any = pymupdf  # у PyMuPDF нет аннотаций
    sheet = opener.open()
    page = sheet.new_page(width=900, height=600)
    writer = opener.TextWriter(page.rect)

    def put(x: float, y: float, value: str) -> None:
        writer.append((x, y), value, font=synth.FONT, fontsize=8)

    for mark, x_mm, y_mm in MARKS:
        put(x_mm / 10 - 8, 600 - y_mm / 10, mark)
    for n, row in enumerate(ROWS):
        for column, value in zip((700.0, 740.0, 840.0), row, strict=True):
            put(column, 100 + 16 * n, value)
    writer.write_text(page)
    sheet.save(str(pdf))
    sheet.close()
    return dxf, pdf


def walls(
    tmp_path: Path, with_pdf: bool = True, frame: tuple[float, float, float] | None = FRAME
) -> Obj:
    dxf, pdf = plan(tmp_path)
    page = 0 if with_pdf else None
    source = pdf if with_pdf else None
    return build(
        Args(dxf, None, tmp_path / "w.json", source, page, frame=frame, sole_view=True)
    ).document


def block(document: Obj) -> Obj:
    return cast(Obj, document["rooms"])


def test_rooms_in_walls_json(tmp_path: Path) -> None:
    document = walls(tmp_path)
    out = block(document)
    assert (out["version"], out["status"], out["message"]) == (1, "ok", "")
    got = [
        (r["mark"], r["name"], r["area_mm2"], r["perimeter_mm"])
        for r in cast(list[Obj], out["items"])
    ]
    assert got == [
        ("1-1/1", "Санузел", 3_000_000, 7000),
        ("1-1/2", "Кладовая", 4_500_000, 9000),
    ]
    known = {o["id"] for o in cast(list[Obj], document["openings"])}
    for room in cast(list[Obj], out["items"]):
        (gate,) = cast(list[Obj], room["openings"])
        assert (gate["kind"], gate["width_mm"]) == ("door", 900)
        assert gate["opening_id"] in known
        ids = {c["id"] for c in cast(list[Obj], document["constructions"])}
        assert set(cast(list[str], room["wall_ids"])) <= ids
    assert json.loads(json.dumps(out)) == out


def test_no_scale_or_pdf_is_missing(tmp_path: Path) -> None:
    for document in (walls(tmp_path, frame=None), walls(tmp_path, with_pdf=False)):
        out = block(document)
        assert (out["status"], out["items"], out["marks_unplaced"]) == ("missing", [], [])
        assert out["message"]


@pytest.mark.parametrize("error", [ValueError("x"), RuntimeError("x"), KeyError("x")])
def test_failure_stays_inside_the_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Сбой блока: лист посчитан, остальные ключи побайтно прежние."""
    before = walls(tmp_path)

    def broken(*_: object) -> None:
        raise error

    monkeypatch.setattr(rooms_mod, "build_rooms", broken)
    after = walls(tmp_path)
    out = block(after)
    assert (out["status"], out["items"]) == ("missing", [])
    assert type(error).__name__ in str(out["message"])
    for key in before:
        if key not in ("rooms", "dxf_sha256"):
            assert json.dumps(after[key]) == json.dumps(before[key]), key
