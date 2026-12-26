"""Разрезы АР по тексту PDF и приём чистой высоты в уровнях (синтетический PDF)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytest

from cad_mep import levels
from cad_mep.errors import MepError
from cad_mep.params import load_params
from cad_mep.sections import extract_sections

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "run_sections.py"
TITLE = "Корпус 1. Секция 2. Разрез 1-1"
PLANS = [
    "Корпус 1. Секция 2. План 3 этажа на отм. +6,600",
    "Корпус 1. Секция 2. План 4 этажа на отм. +9,900",
]
FONT = pymupdf.Font("helv")
MARKS_X, CHAIN_X, MARK_STEP = 900.0, 800.0, 100.0
Y_TOP = 250.0  # y линии уровня верхней отметки
MARK_RISE = 5.0  # базовая линия текста отметки над линией уровня (текст на полке)
TYPICAL = [
    3400,
    840,
    *([300, 3000] * 4),
]  # сверху вниз: лишние звенья и четыре этажа (плита, чистая)
TYPICAL_MARKS = [19800, 16500, 13200, 9900, 6600]  # сверху вниз, шаг 3300


def _mark(mm: int) -> str:
    sign = "±" if mm == 0 else "+" if mm > 0 else "-"
    return f"{sign}{abs(mm) // 1000},{abs(mm) % 1000:03d}"


def _dim(mm: int) -> str:
    return f"{mm:,}".replace(",", " ")


def _text(page: pymupdf.Page, at: tuple[float, float], text: str, rotated: bool = False) -> None:
    """Строка текста; повёрнутая читается снизу вверх (направление строки (0, -1), как размеры)."""
    tw = pymupdf.TextWriter(page.rect)
    tw.append(at, text, font=FONT, fontsize=8)
    tw.write_text(page, morph=(pymupdf.Point(*at), pymupdf.Matrix(90)) if rotated else None)


def _level_y(mm: float, top: int, k: float) -> float:
    """y линии уровня отметки mm: верхняя отметка top — на Y_TOP, k pt на мм."""
    return Y_TOP + (top - mm) * k


def _put_marks(page: pymupdf.Page, marks: list[int], x: float, k: float) -> None:
    """Отметки: текст на полке над линией своего уровня."""
    for mm in marks:
        _text(page, (x, _level_y(mm, marks[0], k) - MARK_RISE), _mark(mm))


def _put_chain(
    page: pymupdf.Page,
    links: list[int],
    x: float,
    bottom: int,
    top: int,
    k: float,
    minor_dx: float = 0.0,
) -> None:
    """Размерная цепочка сверху вниз, нижний край — отметка bottom; текст — посередине звена.

    Мелкий размер (меньше 1000 мм) смещён вбок на minor_dx, как на листе.
    """
    edge = bottom + sum(links)
    for mm in links:
        y = _level_y(edge - mm / 2, top, k) + FONT.text_length(_dim(mm), 8) / 2
        _text(page, (x + (minor_dx if mm < 1000 else 0), y), _dim(mm), rotated=True)
        edge -= mm


def _pdf(
    path: Path,
    marks: list[int],
    links: list[int],
    *,
    marks_x: float = MARKS_X,
    plans: list[str] | None = None,
    title: str | None = TITLE,
    chain_x: float = CHAIN_X,
    minor_dx: float = 14,
) -> Path:
    """Листы планов, лист разреза (повёрнутые размеры, горизонтальные отметки) и пустой лист.

    Геометрия как на листе: шаг 3300 мм = MARK_STEP pt, цепочка кончается на нижней отметке.
    """
    k = MARK_STEP / 3300
    doc = pymupdf.open()
    for text in PLANS if plans is None else plans:
        _text(doc.new_page(width=1200, height=1000), (50, 950), text)
    page = doc.new_page(width=1200, height=1000)
    if title:
        _text(page, (50, 950), title)
    _put_marks(page, marks, marks_x, k)
    _put_chain(page, links, chain_x, marks[-1], marks[0], k, minor_dx)
    _text(doc.new_page(width=1200, height=1000), (50, 500), "Пояснительная записка")
    doc.save(str(path))
    doc.close()
    return path


def _codes(data: dict[str, object]) -> list[str]:
    issues = data["issues"]
    assert isinstance(issues, list)
    return [str(i["code"]) for i in issues]


def _section(data: dict[str, object]) -> dict[str, object]:
    sections = data["sections"]
    assert isinstance(sections, list) and len(sections) == 1
    assert isinstance(sections[0], dict)
    return sections[0]


def _issues(data: dict[str, object]) -> list[dict[str, object]]:
    issues = data["issues"]
    assert isinstance(issues, list)
    return [i for i in issues if isinstance(i, dict)]


def _rect(value: object) -> list[float]:
    assert isinstance(value, list) and len(value) == 4
    return [float(v) for v in value]


def _markup(level: dict[str, object]) -> dict[str, object]:
    markup = level["markup"]
    assert isinstance(markup, dict)
    return markup


def _levels(data: dict[str, object]) -> list[dict[str, object]]:
    found = _section(data)["levels"]
    assert isinstance(found, list)
    return [lv for lv in found if isinstance(lv, dict)]


def test_typical_chain_gives_levels_with_floors(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    assert data["schema"] == "cad_sections.v3" and data["generator_version"] == "cad_mep.v16.13"
    section = _section(data)
    assert (section["page_index"], section["corps"], section["section"]) == (2, "1", "2")
    assert section["title"] == TITLE and section["cuts"] == ["1-1"]
    found = _levels(data)
    assert [lv["elevation_mm"] for lv in found] == [6600, 9900, 13200, 16500]
    assert [lv["upper_elevation_mm"] for lv in found] == [9900, 13200, 16500, 19800]
    assert [(lv["clear_height_mm"], lv["structure_mm"]) for lv in found] == [(3000, 300)] * 4
    assert [lv["floor"] for lv in found] == [3, 4, None, None]  # этаж — по заголовкам планов
    assert all(lv["source"] == "observed" for lv in found)
    assert "стр. 3: звенья" in str(found[0]["evidence"]) and "+9,900" in str(found[0]["evidence"])
    assert data["issues"] == []
    source = data["source"]
    assert isinstance(source, dict) and source["pages"] == [2]


def test_minor_dimension_in_neighbour_column_merges(tmp_path: Path) -> None:
    """«300» в столбце правее «3000» (в пределах допуска) — та же цепочка; дальше — отдельные."""
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    assert len(_levels(data)) == 4
    far = _pdf(tmp_path / "b.pdf", TYPICAL_MARKS, TYPICAL, minor_dx=60)
    far_data = extract_sections(far, None, None)
    assert "section_chain_mismatch" in _codes(far_data) and _levels(far_data) == []


def test_sign_marks_and_zero(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", [3300, 0, -3300], [3000, 300, 3000, 300], plans=[])
    found = _levels(extract_sections(pdf, None, None))
    assert [lv["elevation_mm"] for lv in found] == [-3300, 0]
    assert [lv["floor"] for lv in found] == [None, None]


def test_chain_mismatch_is_issue_without_level(tmp_path: Path) -> None:
    links = [3400, 840, 3000, 300, 3100, 300, 3000, 300, 3000, 300]  # «3100» не сходится
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, links), None, None)
    assert _codes(data).count("section_chain_mismatch") == 1
    issue = _issues(data)[0]
    assert "3300" in str(issue["message"]) and issue["page_index"] == 2
    bbox = _rect(issue["bbox"])  # место на листе: интервал, не вся страница
    assert 0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1
    assert bbox[3] - bbox[1] < 0.2
    assert len(_levels(data)) == 3


def test_chain_without_marks_is_issue(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL, marks_x=MARKS_X + 600)
    data = extract_sections(pdf, None, None)
    assert "section_chain_without_marks" in _codes(data)
    assert _levels(data) == []


def test_single_link_has_no_clear_height(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", [6600, 3300], [3300, 3300]), None, None)
    (level,) = _levels(data)
    assert (level["clear_height_mm"], level["structure_mm"]) == (None, None)
    assert _codes(data) == ["section_no_slab_split"]


def test_suspicious_and_complex_intervals_give_no_level(tmp_path: Path) -> None:
    equal = extract_sections(_pdf(tmp_path / "a.pdf", [6600, 3300], [1650, 1650]), None, None)
    assert _codes(equal) == ["section_structure_suspicious", "section_levels_not_found"]
    thick = extract_sections(_pdf(tmp_path / "b.pdf", [6600, 3300], [2000, 1300]), None, None)
    assert "section_structure_suspicious" in _codes(thick)  # плита 1300 мм при чистой 2000 мм
    three = extract_sections(_pdf(tmp_path / "c.pdf", [6600, 3300], [1000, 1000, 1300]), None, None)
    assert _codes(three)[0] == "section_chain_complex" and _levels(three) == []


def test_clear_height_out_of_range_gives_no_level(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", [20000, 3300], [300, 16400]), None, None)
    assert "section_clear_out_of_range" in _codes(data) and _levels(data) == []


def test_no_sections_is_error(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL, title=None)
    with pytest.raises(MepError) as info:
        extract_sections(pdf, None, None)
    assert info.value.code == "sections_not_found" and info.value.exit_code == 2
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [sys.executable, "-I", str(RUN), "--pdf", str(pdf), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 2 and not out.exists()
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "sections_not_found"


def test_cli_writes_schema_and_respects_pages(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL)
    out = tmp_path / "out.json"
    cmd = [sys.executable, "-I", str(RUN), "--pdf", str(pdf), "--out", str(out)]
    proc = subprocess.run([*cmd, "--pages", "2"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (summary["ok"], summary["sections"], summary["levels"]) == (True, 1, 4)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "cad_sections.v3" and len(data["source"]["pdf_sha256"]) == 64
    # страница без заголовка разреза — замечание и пропуск, не молчаливый разбор
    bad = subprocess.run([*cmd, "--pages", "0"], capture_output=True, text=True, check=False)
    assert bad.returncode == 2
    assert json.loads(bad.stderr.strip().splitlines()[-1])["code"] == "sections_not_found"
    wrong = subprocess.run([*cmd, "--pages", "99"], capture_output=True, text=True, check=False)
    assert json.loads(wrong.stderr.strip().splitlines()[-1])["code"] == "page_invalid"


def test_levels_clear_height_equals_slab_plus_finish() -> None:
    """Чистая высота 3000 при высоте этажа 3300 даёт те же ярусы, что плита 200 и пол 100."""
    params = load_params(None)
    by_slab = levels.compute(params, 47600, 3300, 200)
    by_clear = levels.compute(params, 47600, 3300, None, 3000)
    assert (by_clear.slab_bottom_mm, by_clear.tier1_mm, by_clear.tier2_mm) == (
        by_slab.slab_bottom_mm,
        by_slab.tier1_mm,
        by_slab.tier2_mm,
    )
    assert by_clear.slab_source == "section" and by_clear.slab_thickness_mm is None
    assert by_clear.floor_finish_mm is None and by_clear.clear_height_mm == 3000
    assert "slab_thickness_assumed" not in [i.code for i in by_clear.issues()]
    assert by_slab.clear_height_source == "derived" and by_clear.clear_height_source == "section"


def test_validate_clear() -> None:
    levels.validate_clear(None, 200)
    levels.validate_clear(3000, None)
    for bad in (1499, 6001):
        with pytest.raises(MepError) as info:
            levels.validate_clear(bad, None)
        assert info.value.code == "clear_height_invalid"
    with pytest.raises(MepError) as info:
        levels.validate_clear(3000, 200)
    assert info.value.code == "levels_conflict"


def _page_with_two_cuts(path: Path) -> Path:
    """Лист с двумя разрезами: «Разрез 5-5» слева, «Разрез 6-6» справа, у каждого своя цепочка."""
    doc = pymupdf.open()
    page = doc.new_page(width=1200, height=1000)
    _text(page, (50, 950), "Корпус 1. Секция 2. Разрез 5-5. Разрез 6-6")  # штамп: положения не даёт
    _text(page, (250, 40), "Разрез 5-5")
    _text(page, (850, 40), "Разрез 6-6")
    for x_marks, x_chain, marks in (
        (400.0, 300.0, [9900, 6600, 3300]),
        (1000.0, 900.0, [10200, 6900, 3600]),
    ):
        k = MARK_STEP * 3 / 3300
        _put_marks(page, marks, x_marks, k)
        _put_chain(page, [300, 3000, 300, 3000], x_chain, marks[-1], marks[0], k, 14)
    doc.save(str(path))
    doc.close()
    return path


def test_markup_is_normalized_and_band_covers_marks_and_dims(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    section = _section(data)
    assert section["page_size_pt"] == [1200.0, 1000.0] and section["rotation"] == 0
    for level in _levels(data):
        markup = _markup(level)
        band = _rect(markup["band"])
        upper, lower = _rect(markup["upper_mark"]), _rect(markup["lower_mark"])
        dims = markup["dims"]
        assert isinstance(dims, list) and [d["role"] for d in dims] == ["structure", "clear"]
        assert [d["value_mm"] for d in dims] == [300, 3000]  # сверху вниз: плита, чистая
        boxes = [upper, lower, *(_rect(d["bbox"]) for d in dims)]
        for box in [band, *boxes]:
            assert all(0 <= v <= 1 for v in box) and box[0] < box[2] and box[1] < box[3]
        # по x охватывает звенья и отметки; по y — от линии верхнего уровня до линии нижнего
        # (текст отметки стоит на полке выше линии и в полосу этажа не сдвигает её)
        assert band[0] <= min(b[0] for b in boxes) and band[2] >= max(b[2] for b in boxes)
        k = MARK_STEP / 3300
        top = TYPICAL_MARKS[0]
        y_up = _level_y(int(str(level["upper_elevation_mm"])), top, k) / 1000
        y_low = _level_y(int(str(level["elevation_mm"])), top, k) / 1000
        assert band[1] == pytest.approx(y_up, abs=0.003)
        assert band[3] == pytest.approx(y_low, abs=0.003)
        assert band[1] > upper[3] and band[3] > lower[3]  # линия уровня ниже текста отметки
    first = _rect(_markup(_levels(data)[0])["upper_mark"])  # «+9,900»: полка над y = 250 + 300
    assert first[0] == pytest.approx(900 / 1200, abs=0.01) and first[1] == pytest.approx(
        0.54, abs=0.02
    )


def test_markup_of_rotated_page_follows_displayed_view(tmp_path: Path) -> None:
    """При /Rotate 90 разметка — в отображаемом виде (1000 × 1200): (x, y) → (H − y, x)."""
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL)
    plain = extract_sections(pdf, None, None)
    with pymupdf.open(str(pdf)) as doc:
        page = doc[2]
        raw = next(
            ln["bbox"]
            for b in page.get_text("dict")["blocks"]
            for ln in b.get("lines", [])
            if "".join(sp["text"] for sp in ln["spans"]).strip() == "+9,900"
        )
        page.set_rotation(90)
        matrix = page.rotation_matrix
        shown = [pymupdf.Point(x, y) * matrix for x in (raw[0], raw[2]) for y in (raw[1], raw[3])]
        w, h = page.rect.width, page.rect.height
        expected = [
            min(p.x for p in shown) / w,
            min(p.y for p in shown) / h,
            max(p.x for p in shown) / w,
            max(p.y for p in shown) / h,
        ]
        doc.save(str(tmp_path / "r.pdf"))
    data = extract_sections(tmp_path / "r.pdf", None, None)
    section = _section(data)
    assert section["page_size_pt"] == [1000.0, 1200.0] and section["rotation"] == 90
    assert [lv["elevation_mm"] for lv in _levels(data)] == [6600, 9900, 13200, 16500]
    level = next(lv for lv in _levels(data) if lv["upper_elevation_mm"] == 9900 + 3300 - 3300)
    got = _rect(_markup(level)["upper_mark"])
    assert got == pytest.approx(expected, abs=1e-6)
    # независимая проверка формулой поворота на 90°: (x, y) → (H_raw − y, x)
    analytic = [(1000 - raw[3]) / 1000, raw[0] / 1200, (1000 - raw[1]) / 1000, raw[2] / 1200]
    assert got == pytest.approx(analytic, abs=1e-5)
    # без поворота те же уровни, но разметка другая
    plain_level = next(lv for lv in _levels(plain) if lv["upper_elevation_mm"] == 9900)
    assert _rect(_markup(plain_level)["upper_mark"]) != got


def test_cut_is_nearest_heading_by_x(tmp_path: Path) -> None:
    data = extract_sections(_page_with_two_cuts(tmp_path / "a.pdf"), None, None)
    assert _section(data)["cuts"] == ["5-5", "6-6"]
    by_top = {lv["upper_elevation_mm"]: lv["cut"] for lv in _levels(data)}
    assert by_top == {6600: "5-5", 9900: "5-5", 6900: "6-6", 10200: "6-6"}
    single = extract_sections(_pdf(tmp_path / "b.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    assert all(lv["cut"] == "1-1" for lv in _levels(single))  # единственный разрез страницы


def test_issues_have_bbox_only_when_tied_to_a_place(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL, marks_x=MARKS_X + 600)
    (issue,) = [
        i
        for i in _issues(extract_sections(pdf, None, None))
        if i["code"] == "section_chain_without_marks"
    ]
    assert 0 <= _rect(issue["bbox"])[0] < _rect(issue["bbox"])[2] <= 1
    single = extract_sections(_pdf(tmp_path / "b.pdf", [6600, 3300], [3300, 3300]), None, None)
    (no_split,) = _issues(single)
    assert (
        no_split["code"] == "section_no_slab_split"
        and _rect(no_split["bbox"])[1] < _rect(no_split["bbox"])[3]
    )
    empty = extract_sections(_pdf(tmp_path / "c.pdf", [6600, 3300], [1650, 1650]), None, None)
    by_code = {i["code"]: i["bbox"] for i in _issues(empty)}
    assert (
        by_code["section_structure_suspicious"] is not None
        and by_code["section_levels_not_found"] is None
    )


def _window_data(tmp_path: Path, links: list[int], name: str = "w.pdf") -> dict[str, object]:
    """Один этаж 3300 между отметками +9,900 и +6,600; звенья сверху вниз."""
    return extract_sections(_pdf(tmp_path / name, [9900, 6600], links, minor_dx=0), None, None)


def _dims(level: dict[str, object]) -> list[dict[str, object]]:
    dims = _markup(level)["dims"]
    assert isinstance(dims, list)
    return [d for d in dims if isinstance(d, dict)]


def _idx(window: dict[str, object]) -> list[int]:
    raw = window["dims"]
    assert isinstance(raw, list)
    return [int(i) for i in raw]


def _windows(level: dict[str, object]) -> list[dict[str, object]]:
    windows = level["windows"]
    assert isinstance(windows, list)
    return [w for w in windows if isinstance(w, dict)]


@pytest.mark.parametrize("links", [[300, 600, 1500, 900], [600, 1500, 900, 300]])
def test_window_chain_with_slab(tmp_path: Path, links: list[int]) -> None:
    """Плита — наименьшее звено, где бы ни стояло; снизу вверх — подоконник, окно, остаток."""
    data = _window_data(tmp_path, links)
    (level,) = _levels(data)
    assert (level["clear_height_mm"], level["structure_mm"]) == (3000, 300)
    assert data["issues"] == []
    roles = {d["value_mm"]: d["role"] for d in _dims(level)}
    assert roles == {300: "structure", 600: "above_window", 1500: "window", 900: "sill"}
    (window,) = _windows(level)
    assert (window["sill_mm"], window["height_mm"], window["head_mm"]) == (900, 1500, 2400)
    assert window["source"] == "observed" and window["cut"] == level["cut"] == "1-1"
    dims = _dims(level)
    assert [dims[i]["role"] for i in _idx(window)] == ["sill", "window", "above_window"]
    box = _rect(window["bbox"])
    assert all(0 <= v <= 1 for v in box) and box[0] < box[2] and box[1] < box[3]
    members = [_rect(dims[i]["bbox"]) for i in _idx(window)]
    assert box == [
        min(m[0] for m in members),
        min(m[1] for m in members),
        max(m[2] for m in members),
        max(m[3] for m in members),
    ]


@pytest.mark.parametrize("links", [[600, 1500, 1200], [100, 2900, 300]])
def test_chain_of_three_links_has_no_windows(tmp_path: Path, links: list[int]) -> None:
    """Три звена окном не считаются (в т. ч. пирог пола + чистая + плита): поведение v2."""
    data = _window_data(tmp_path, links)
    assert _levels(data) == []
    assert _codes(data)[0] == "section_chain_complex"
    assert "section_window_chain_unclear" not in _codes(data)


def test_window_chain_sum_mismatch_is_unclear(tmp_path: Path) -> None:
    data = _window_data(tmp_path, [600, 1500, 900, 400])  # сумма 3400 при этаже 3300
    assert _levels(data) == []
    assert _codes(data).count("section_window_chain_unclear") == 1
    issue = next(i for i in _issues(data) if i["code"] == "section_window_chain_unclear")
    assert 0 <= _rect(issue["bbox"])[0] < _rect(issue["bbox"])[2] <= 1


def test_window_chain_without_clear_slab_is_other(tmp_path: Path) -> None:
    """Три равных наименьших звена: плиту не найти — роли other, окон нет, замечание."""
    data = _window_data(tmp_path, [800, 800, 900, 800])
    (level,) = _levels(data)
    assert [d["role"] for d in _dims(level)] == ["other"] * 4
    assert _windows(level) == [] and level["clear_height_mm"] is None
    assert _codes(data) == ["section_window_chain_unclear"]
    (issue,) = _issues(data)
    bbox = _rect(issue["bbox"])
    assert bbox[0] < bbox[2] and bbox[1] < bbox[3]


def test_window_chain_merges_into_main_chain_level(tmp_path: Path) -> None:
    """Основная и оконная цепочки одного интервала — один уровень, индексы dims верны."""
    pdf = _pdf(tmp_path / "m.pdf", [9900, 6600], [300, 3000])
    with pymupdf.open(str(pdf)) as doc:
        page = doc[2]
        k = MARK_STEP / 3300
        _put_chain(page, [300, 600, 1500, 900], 400.0, 6600, 9900, k)
        _put_marks(page, [9900, 6600], 500.0, k)
        doc.save(str(tmp_path / "m2.pdf"))
    data = extract_sections(tmp_path / "m2.pdf", None, None)
    (level,) = _levels(data)
    (window,) = _windows(level)
    dims = _dims(level)
    assert [d["value_mm"] for d in dims[:2]] == [300, 3000]
    assert [dims[i]["role"] for i in _idx(window)] == ["sill", "window", "above_window"]
    assert [dims[i]["value_mm"] for i in _idx(window)] == [900, 1500, 600]


def test_levels_without_window_chains_have_empty_windows(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    found = _levels(data)
    assert len(found) == 4 and all(lv["windows"] == [] for lv in found)
    assert data["issues"] == []


def _sheet(path: Path, draw: Callable[[pymupdf.Page], None]) -> Path:
    """Лист разреза без планов: заголовок и то, что рисует draw."""
    doc = pymupdf.open()
    page = doc.new_page(width=1200, height=1000)
    _text(page, (50, 950), TITLE)
    draw(page)
    doc.save(str(path))
    doc.close()
    return path


def test_parallel_dimension_lines_in_one_column(tmp_path: Path) -> None:
    """Высота этажа, «плита + чистая» и окна — три размерные линии в одном столбце, вперемешку.

    Порядок звеньев по y перемешан, раскладка по сумме подряд не сходится; по положению — сходится.
    """
    k = MARK_STEP / 3300
    marks = [16500, 13200, 9900, 6600]

    def draw(page: pymupdf.Page) -> None:
        _put_marks(page, marks, MARKS_X, k)
        _put_chain(page, [3300] * 3, CHAIN_X, 6600, marks[0], k)
        _put_chain(page, [300, 3000] * 3, CHAIN_X + 8, 6600, marks[0], k)
        _put_chain(page, [300, 600, 1500, 900] * 3, CHAIN_X + 16, 6600, marks[0], k)

    data = extract_sections(_sheet(tmp_path / "a.pdf", draw), None, None)
    found = _levels(data)
    assert [lv["elevation_mm"] for lv in found] == [6600, 9900, 13200]
    assert [(lv["clear_height_mm"], lv["structure_mm"]) for lv in found] == [(3000, 300)] * 3
    assert all(len(_windows(lv)) == 1 for lv in found)
    assert _codes(data) == []


def test_slab_text_moved_beside_clear_text(tmp_path: Path) -> None:
    """Текст «300» вынесен к середине этажа рядом с «3000» (как часто на листе) — уровень есть."""
    k = MARK_STEP / 3300
    marks = [13200, 9900, 6600]

    def draw(page: pymupdf.Page) -> None:
        _put_marks(page, marks, MARKS_X, k)
        _put_chain(page, [3000, 3000], CHAIN_X, 6600, marks[0], k)  # чистые без плиты
        for low in (6600, 9900):  # «300» рядом с центром «3000», а не у плиты
            y = _level_y(low + 1300, marks[0], k) + FONT.text_length("300", 8) / 2
            _text(page, (CHAIN_X + 12, y), "300", rotated=True)

    found = _levels(extract_sections(_sheet(tmp_path / "a.pdf", draw), None, None))
    assert [(lv["clear_height_mm"], lv["structure_mm"]) for lv in found] == [(3000, 300)] * 2


def test_absolute_mark_in_column_is_ignored(tmp_path: Path) -> None:
    """Абсолютная отметка в столбце относительных не даёт интервала: выпадает с замечанием."""
    k = MARK_STEP / 3300

    def draw(page: pymupdf.Page) -> None:
        _put_marks(page, TYPICAL_MARKS, MARKS_X, k)
        _text(page, (MARKS_X, 150), "+185,200")  # над верхней отметкой, не на шкале
        _put_chain(page, TYPICAL, CHAIN_X, 6600, TYPICAL_MARKS[0], k, 14)

    data = extract_sections(_sheet(tmp_path / "a.pdf", draw), None, None)
    assert [lv["elevation_mm"] for lv in _levels(data)] == [6600, 9900, 13200, 16500]
    assert _codes(data) == ["section_mark_ignored"]
    assert "+185,200" in str(_issues(data)[0]["message"])


def test_chain_takes_column_it_fits_not_nearest(tmp_path: Path) -> None:
    """Ближе к цепочке — отметки площадок (сдвиг на полэтажа); цепочка ложится на дальние."""
    k = MARK_STEP / 3300
    landings = [m - 1650 for m in TYPICAL_MARKS]

    def draw(page: pymupdf.Page) -> None:
        _put_marks(page, TYPICAL_MARKS, CHAIN_X + 300, k)
        for mm in landings:
            _text(page, (CHAIN_X + 60, _level_y(mm, TYPICAL_MARKS[0], k) - MARK_RISE), _mark(mm))
        _put_chain(page, TYPICAL, CHAIN_X, 6600, TYPICAL_MARKS[0], k, 14)

    found = _levels(extract_sections(_sheet(tmp_path / "a.pdf", draw), None, None))
    assert [lv["elevation_mm"] for lv in found] == [6600, 9900, 13200, 16500]


def test_band_follows_level_lines_when_mark_text_is_high(tmp_path: Path) -> None:
    """Текст отметки высоко над линией уровня (четверть этажа, три высоты текста): полоса — между
    линиями уровня, а не от середины этажа до середины следующего."""
    k = MARK_STEP / 3300
    rise = 25.0  # pt

    def draw(page: pymupdf.Page) -> None:
        for mm in TYPICAL_MARKS:
            _text(page, (MARKS_X, _level_y(mm, TYPICAL_MARKS[0], k) - rise), _mark(mm))
        _put_chain(page, TYPICAL, CHAIN_X, 6600, TYPICAL_MARKS[0], k, 14)

    found = _levels(extract_sections(_sheet(tmp_path / "a.pdf", draw), None, None))
    assert [(lv["clear_height_mm"], lv["structure_mm"]) for lv in found] == [(3000, 300)] * 4
    for level in found:
        band = _rect(_markup(level)["band"])
        y_up = _level_y(int(str(level["upper_elevation_mm"])), TYPICAL_MARKS[0], k) / 1000
        y_low = _level_y(int(str(level["elevation_mm"])), TYPICAL_MARKS[0], k) / 1000
        assert band[1] == pytest.approx(y_up, abs=0.003)
        assert band[3] == pytest.approx(y_low, abs=0.003)
