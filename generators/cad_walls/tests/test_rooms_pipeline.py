"""cad_walls v1.38: блок `rooms` в walls.json — полный проход и изоляция сбоя (синтетика)."""

from __future__ import annotations

import hashlib
import json
import sys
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


# Прочие ключи walls.json этого плана, снятые с cad_walls v1.37, где блока `rooms` не было. Меняется
# только вместе с намеренной правкой других ключей.
WITHOUT_ROOMS = "375f39641e82b9e54c0efc386486acd891231c8d6b161d91136a3ad54de090f4"
# Отличаются всегда: версия, хеш параметров, хеш DXF (в файле время записи) и сам блок.
OWN = ("generator", "params_sha256", "dxf_sha256", "rooms")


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


def rest_sha256(document: Obj) -> str:
    rest = {key: value for key, value in document.items() if key not in OWN}
    return hashlib.sha256(json.dumps(rest, ensure_ascii=False).encode()).hexdigest()


def test_rooms_in_walls_json(tmp_path: Path) -> None:
    document = walls(tmp_path)
    out = block(document)
    # марки «1-1/3 Лоджия» на плане нет: оба помещения в порядке, но блок неполон
    assert (out["version"], out["status"]) == (1, "partial")
    assert str(out["message"]).endswith("строк экспликации без марки на плане: 1")
    assert out["expl_unplaced"] == [
        {"mark": "1-1/3", "name": "Лоджия", "section_title": "", "expl_area_m2": 2.0}
    ]
    assert (out["expl_absent_rows"], out["faces_unmarked"], out["steps_skipped"]) == (0, 0, 0)
    assert [r["status"] for r in cast(list[Obj], out["items"])] == ["ok", "ok"]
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
        assert out["steps_skipped"] is None


def test_explication_without_marks_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Экспликация в PDF есть, марок на плане нет: лист не посчитан, а не «считать нечего»."""
    monkeypatch.setattr(sys.modules[__name__], "MARKS", ())
    out = block(walls(tmp_path))
    assert (out["status"], out["items"], out["steps_skipped"]) == ("missing", [], None)
    assert "экспликация (строк 3)" in str(out["message"])
    monkeypatch.setattr(sys.modules[__name__], "ROWS", ())
    assert block(walls(tmp_path))["status"] == "not_floor"


def test_block_does_not_change_the_rest(tmp_path: Path) -> None:
    assert rest_sha256(walls(tmp_path)) == WITHOUT_ROOMS


@pytest.mark.parametrize("error", [ValueError, RuntimeError, KeyError])
def test_failure_stays_inside_the_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[Exception],
) -> None:
    """Сбой блока: остальные ключи — как у движка без блока; место сбоя видно в stderr, а в
    walls.json путей машины нет."""
    secret = str(tmp_path / "plan.pdf")

    def broken(*_: object) -> None:
        raise error(secret)

    monkeypatch.setattr(rooms_mod, "build_rooms", broken)
    document = walls(tmp_path)
    assert rest_sha256(document) == WITHOUT_ROOMS
    out = block(document)
    assert out == rooms_mod.empty("missing", f"помещения не построены: сбой {error.__name__}")
    assert out["steps_skipped"] is None
    assert str(tmp_path) not in json.dumps(document, ensure_ascii=False)
    log = capsys.readouterr().err
    assert "Traceback" in log
    assert (f"in {broken.__name__}" in log, secret in log) == (True, True)
