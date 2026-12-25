"""cad_walls v1.35: `ok` только у проверенной поверхности — случаи независимого ревью подъёма."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Point, Polygon, box

from cad_walls import roof_marks
from cad_walls.levels import Frame
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from cad_walls.roof_lines import Strokes
from cad_walls.roof_planes import Rise, solve_rise
from cad_walls.roof_rise import line_rise
from cad_walls.roof_system import TooComplexError
from cad_walls.roof_valleys import split_area
from tests import synth
from tests.test_v135 import TWO, Obj, _page, areas, block, label, tip
from tests.test_v135 import envelope as sheet_envelope
from tests.test_v135 import rise as rise_of
from tests.test_v135_planes import ALONG_Y, A, C, Pt, check, envelope, four, hint

P = load_params(None)
M3 = 1e9
Height = Callable[[float, float], float]


def volume(area: Polygon, height: Height) -> float:
    """Объём под заданной поверхностью, м³ — численно, сеткой 50 мм."""
    x0, y0, x1, y1 = area.bounds
    xs, ys = np.meshgrid(np.arange(x0 + 25, x1, 50.0), np.arange(y0 + 25, y1, 50.0))
    inside = shapely.contains_xy(area, xs.ravel(), ys.ravel())
    total = sum(height(x, y) for x, y in zip(xs.ravel()[inside], ys.ravel()[inside], strict=True))
    return total * 2500.0 / M3


def bowls(columns: int, rows: int = 1) -> tuple[Polygon, list[Polygon]]:
    """Одинаковые конверты 12×12 м рядами: воронка в середине каждого, 20 ‰ — 11,52 м³."""
    parts = [
        Polygon([(x + i * A, y + j * A) for x, y in facet.exterior.coords])
        for j in range(rows)
        for i in range(columns)
        for facet in envelope()
    ]
    return box(0, 0, columns * A, rows * A), parts


BOWL_M3 = 0.02 * A**3 / 3 / M3


# --- накладки -----------------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [500, 1000, 1500, 2000, 2500])
def test_crickets_are_not_a_walkway(depth: float) -> None:
    # два низких ската-разуклонки у парапета под главным скатом: по форме похожи на накладку
    long, wide, main = 20000.0, 12000.0, 0.015
    small = main * depth / (long / 2)
    facets = [
        Polygon([(0, 0), (long / 2, depth), (long, 0), (long, wide), (0, wide)]),
        Polygon([(0, 0), (long / 2, 0), (long / 2, depth)]),
        Polygon([(long / 2, 0), (long, 0), (long / 2, depth)]),
    ]

    def height(x: float, y: float) -> float:
        return max(main * y, small * min(x, long - x))

    points: list[Pt] = [(0, 0), (long, 0), (long / 2, 0), (long / 2, depth), (0, wide)]
    marks = [(Point(q), 99000 + round(height(*q))) for q in [*points, (long, wide)]]
    area = box(0, 0, long, wide)
    rise = solve_rise(area, facets, [hint(long / 2, 8000, 15, ALONG_Y)], marks, P)
    assert rise.volume_mm3 is not None
    assert rise.volume_mm3 / M3 == pytest.approx(volume(area, height), rel=5e-3)
    assert rise.status == "ok"


def sawtooth(band: Polygon | None) -> Rise:
    """Главный скат 40×12 м, у низа — пила из четырёх скатов; `band` — дорожка поперёк них."""
    small = 0.004
    top = small * 10000 / 0.015
    main = [(0, 12000), (0, top), (10000, 0), (20000, top), (30000, 0), (40000, top)]
    facets = [Polygon([*main, (40000, 12000)])]
    facets += [
        Polygon([(d, 0), (r, 0), (r, top)])
        for d, r in ((10000, 0), (10000, 20000), (30000, 20000), (30000, 40000))
    ]
    marks = [
        (Point(x, y), 99000 + round(max(0.015 * y, small * min(abs(x - 10000), abs(x - 30000)))))
        for x in (0, 10000, 20000, 30000, 40000)
        for y in (0.0, 12000.0)
    ]
    parts: list[Polygon] = []
    planes: list[int] = []
    for n, facet in enumerate(facets):
        left = facet if band is None else facet.difference(band)
        for part in shapely.get_parts(left):
            parts.append(part)
            planes.append(n)
    if band is not None:
        parts.append(band)
        planes.append(len(facets))
    return solve_rise(box(0, 0, 40000, 12000), parts, [], marks, P, planes=planes)


@pytest.mark.parametrize("band", [box(0, 500, 40000, 1700), box(0, 300, 40000, 2300)])
def test_only_neighbours_continue_under_walkway(band: Polygon) -> None:
    # плоскость ската с дальнего конца дорожки у этой воронки ушла бы ниже неё
    plain, covered = sawtooth(None), sawtooth(band)
    assert plain.volume_mm3 is not None and covered.volume_mm3 is not None
    assert (plain.status, covered.status) == ("ok", "ok")
    assert covered.volume_mm3 == pytest.approx(plain.volume_mm3, rel=2e-3)
    assert covered.max_mm == plain.max_mm


def test_walkway_around_shaft_does_not_sink_below_drain() -> None:
    # дорожка обходит шахту у жёлоба между воронками: со стороны шахты соседа нет, и верхний скат,
    # продолженный под дорожку один, ушёл бы ниже воронок
    long, short, slope = 10000.0, 8000.0, 0.02
    one, two = (4000.0, 4000.0), (6000.0, 4000.0)
    facets = [
        Polygon([(0, 0), (long, 0), two, one]),
        Polygon([(long, 0), (long, short), two]),
        Polygon([(long, short), (0, short), one, two]),
        Polygon([(0, short), (0, 0), one]),
    ]
    shaft = box(3500, 1500, 6500, 3000)
    band = box(3000, 1000, 7000, 4250).difference(shaft)
    parts: list[Polygon] = []
    planes: list[int] = []
    for n, facet in enumerate(facets):
        for part in shapely.get_parts(facet.difference(band).difference(shaft)):
            parts.append(part)
            planes.append(n)
    area = box(0, 0, long, short).difference(shaft)
    marks = [(Point(one), 99000), (Point(two), 99000), (Point(0, 0), 99080)]
    rise = solve_rise(area, [*parts, band], [], marks, P, planes=[*planes, 4])
    height = volume(area, lambda x, y: slope * max(abs(y - 4000), abs(x - long / 2) - 1000, 0.0))
    check(rise, height, 80)
    assert (rise.status, rise.drains) == ("ok", 2)


# --- отметки ------------------------------------------------------------------------------------


def test_dropped_mark_is_checked_against_surface() -> None:
    # поверхность по двум отметкам, третья — на участке, но на 300 мм выше: это уже не `ok`
    marks = [(Point(C, C), 99000), (Point(0, 0), 99120)]
    area = box(0, 0, A, A)
    fine = solve_rise(area, envelope(), [], marks, P, spare=[(Point(C, 0), 99120)])
    assert (fine.status, fine.residual_mm) == ("ok", 0)
    rise = solve_rise(area, envelope(), [], marks, P, spare=[(Point(C, 0), 99420)])
    assert (rise.status, rise.reason, rise.residual_mm) == ("partial", "residual", 300)
    assert rise.volume_mm3 == fine.volume_mm3
    # отметка парапета, отсеянная при подборе плоскостей: в 5,7 м от воронки подъём 114 мм
    parapet = solve_rise(area, envelope(), [], [*marks, (Point(2000, 300), 99900)], P)
    assert (parapet.status, parapet.residual_mm) == ("partial", 786)
    assert parapet.volume_mm3 == fine.volume_mm3


def test_parapet_mark_does_not_tilt_facet() -> None:
    # отметка парапета (+0,8 м) у края правого ската: по уклону до 50 ‰ сюда не попасть
    tips = [tip(190, 110, 1000), tip(190, 240, 1000), tip(299, 110, 1800)]
    out = block(TWO, [label(130, 150, 15), label(270, 150, 15)], tips)
    assert out["area_mm2"] == 300_000_000
    for area in areas(out):
        assert rise_of(area)["status"] == "partial"
        assert rise_of(area)["max_mm"] == 150


def test_marks_far_apart_may_differ_more_than_step() -> None:
    # 400 мм на 28 м — 20 ‰, обычный скат, а не две группы отметок
    size = 40000.0
    middle = size / 2
    marks = [(Point(middle, middle), 99000)]
    marks += [(Point(q), 99400) for q in ((0, 0), (size, 0), (size, size), (0, size))]
    rise = solve_rise(box(0, 0, size, size), envelope(size), [], marks, P)
    check(rise, 400 * 2 / 3 * size * size / M3, 400)


@pytest.mark.parametrize("corners", [1, 4])
def test_equal_marks_with_slope_labels_are_not_zero(corners: int) -> None:
    ring: list[Pt] = [(0, 0), (A, 0), (A, A), (0, A)]
    marks = [(Point(q), 99000) for q in [(C, C), *ring[:corners]]]
    rise = solve_rise(box(0, 0, A, A), envelope(), four([20, 25, 30, 35]), marks, P)
    assert (rise.status, rise.reason, rise.volume_mm3) == ("missing", "undetermined", None)


@pytest.mark.parametrize(("permille", "conflicts"), [(23, 0), (24, 1)])
def test_label_tolerance_includes_rounding(permille: int, conflicts: int) -> None:
    marks = [(Point(C, C), 99000), (Point(0, 0), 99120)]
    rise = solve_rise(box(0, 0, A, A), envelope(), [hint(2000, C, permille)], marks, P)
    assert (rise.status, rise.label_conflicts) == ("ok", conflicts)


# --- направление стока --------------------------------------------------------------------------


@pytest.mark.parametrize(("columns", "rows"), [(2, 1), (3, 1), (5, 1), (12, 1), (4, 4)])
@pytest.mark.parametrize("every", [False, True])
def test_bowls_are_chosen_independently(columns: int, rows: int, every: bool) -> None:
    area, facets = bowls(columns, rows)
    slopes = [
        hint(i * A + 2000 + side, j * A + C, 20)
        for i in range(columns)
        for j in range(rows)
        for side in ((0, 8000) if every else (0,))
    ]
    rise = solve_rise(area, facets, slopes, [], P)
    check(rise, columns * rows * BOWL_M3, 120)
    assert (rise.status, rise.reason) == ("partial", "assumed_levels")
    assert rise.drains == columns * rows


def test_answer_does_not_depend_on_facet_order() -> None:
    area, facets = bowls(6)
    slopes = [hint(i * A + C, y, 20, ALONG_Y) for i in range(6) for y in (2000, 10000)]
    first = solve_rise(area, facets, slopes, [], P)
    check(first, 6 * BOWL_M3, 120)
    for step in (5, 7, 11):  # взаимно просты с 24 и 12: каждый номер встречается один раз
        mixed = [facets[n * step % 24] for n in range(24)]
        labels = [slopes[n * step % 12] for n in range(12)]
        assert solve_rise(area, mixed, labels, [], P) == first


def test_equal_variants_with_different_volume_are_missing() -> None:
    # четыре полосы с подписями без отметок: где ендова, а где водораздел, чертёж не говорит
    facets = [box(0, y, 30000, y + 6000) for y in range(0, 24000, 6000)]
    slopes = [hint(15000, y, 15, ALONG_Y) for y in range(3000, 24000, 6000)]
    area = box(0, 0, 30000, 24000)
    rise = solve_rise(area, facets, slopes, [], P)
    assert (rise.status, rise.reason, rise.volume_mm3) == ("missing", "direction", None)
    # отметки на стыках выбирают вариант
    marks = [(Point(15000, y), 99000 + y % 12000 // 6000 * 90) for y in range(0, 24001, 6000)]
    check(solve_rise(area, facets, slopes, marks, P), 45 * 30 * 24 / 1000, 90)


@pytest.mark.parametrize("axis", [(1.0, 0.0), ALONG_Y])
def test_valley_line_outranks_text_direction(axis: Pt) -> None:
    # два ската 10×15 м с общей ендовой: сток поперёк неё, как бы ни шёл текст
    facets = [box(0, 0, 10000, 15000), box(0, 15000, 10000, 30000)]
    slopes = [hint(5000, 7000, 15, axis), hint(5000, 22000, 15, axis)]
    rise = solve_rise(box(0, 0, 10000, 30000), facets, slopes, [], P)
    check(rise, 225 / 2 * 300 / 1000, 225)
    assert (rise.status, rise.reason) == ("partial", "assumed_levels")


@pytest.mark.parametrize(("axis", "top"), [((1.0, 0.0), 300), (ALONG_Y, 90)])
def test_lone_facet_follows_text(axis: Pt, top: int) -> None:
    # один скат без соседей и отметок: направление стока знает только текст
    area = box(0, 0, 20000, 6000)
    rise = solve_rise(area, [area], [hint(10000, 3000, 15, axis)], [], P)
    check(rise, top / 2 * 120 / 1000, top)
    assert (rise.status, rise.reason) == ("partial", "assumed_levels,axis_by_text")


@pytest.mark.parametrize(("count", "status"), [(1, "ok"), (4, "partial")])
def test_small_assumptions_add_up(count: int, status: str) -> None:
    # каждый пристроенный скат меньше доли, которой пренебрегают, а четыре вместе — больше
    facets = [box(0, 0, 20000, 10000)]
    facets += [box(4500 * i, 10000, 4500 * i + 3000, 11000) for i in range(count)]
    slopes = [hint(4500 * i + 1500, 10500, 15, ALONG_Y) for i in range(count)]
    marks = [(Point(0, 0), 99000), (Point(20000, 0), 99000), (Point(0, 10000), 99150)]
    marks += [(Point(20000, 10000), 99150)]
    area = shapely.union_all(facets)
    assert isinstance(area, Polygon)
    rise = solve_rise(area, facets, slopes, marks, P)
    assert rise.volume_mm3 is not None
    assert rise.status == status


# --- участки листа ------------------------------------------------------------------------------


def test_ramp_label_at_border_is_not_a_roof_slope() -> None:
    # подпись рампы стоит в 150 мм от кровли: ближе допуска подписи, но на чужой заливке
    facets = [*sheet_envelope(), box(220, 100, 300, 220)]
    near = block(facets, [label(120, 160, 20), label(221.5, 160, 180)])
    far = block(facets, [label(120, 160, 20), label(260, 160, 180)])
    assert rise_of(areas(near)[0]) == rise_of(areas(far)[0])
    assert rise_of(areas(near)[0])["max_mm"] == 120


def test_part_behind_step_keeps_its_area() -> None:
    # правая половина отрезана ступенью, подписи на ней нет: площадь остаётся, объёма нет
    tips = [tip(190, 110, 1000), tip(190, 240, 1000), tip(210, 110, 1700), tip(210, 240, 1700)]
    out = block(TWO, [label(130, 150, 15)], tips)
    left, right = areas(out)
    assert (out["area_mm2"], out["rejected"]) == (300_000_000, [])
    assert (left["evidence"], right["evidence"]) == ("slope_label", "step_part")
    assert rise_of(left)["volume_mm3"] == pytest.approx(150 / 2 * 150e6, rel=1e-3)
    assert (rise_of(right)["status"], rise_of(right)["reason"]) == ("missing", "no_slopes")


def test_message_names_marks_only_when_they_were_used() -> None:
    slopes = [label(160, 120, 20), label(200, 160, 20), label(160, 200, 40), label(120, 160, 20)]
    out = block(sheet_envelope(), slopes)
    (area,) = areas(out)
    assert rise_of(area)["basis"] == "labels"
    assert rise_of(area)["label_conflicts"] != 0
    assert "по отметкам" not in str(out["message"])
    assert "не сходящихся между собой" in str(out["message"])


# --- сбои и предел работы -----------------------------------------------------------------------


@pytest.mark.parametrize("error", [np.linalg.LinAlgError("svd"), GEOSException("overlay")])
def test_failed_rise_keeps_area(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr("cad_walls.roof_rise.solve_rise", broken)
    out = block(sheet_envelope(), [label(120, 160, 20)])
    (area,) = areas(out)
    assert (out["status"], out["area_mm2"]) == ("ok", 144_000_000)
    assert (rise_of(area)["status"], rise_of(area)["reason"]) == ("missing", "failed")


def test_program_error_is_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise KeyError("facet")

    monkeypatch.setattr("cad_walls.roof_rise.solve_rise", broken)
    with pytest.raises(KeyError):
        block(sheet_envelope(), [label(120, 160, 20)])


def test_failed_leaders_do_not_lose_sheet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object) -> None:
        raise GEOSException("leader")

    monkeypatch.setattr(roof_marks, "read_tips", broken)
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 200)
    dxf = tmp_path / "plan.dxf"
    doc.saveas(str(dxf))
    pdf = _page(tmp_path / "plan.pdf")
    out = tmp_path / "walls.json"
    built = build(Args(dxf=dxf, params=None, out=out, pdf=pdf, page=0, frame=(0.0, 500.0, 100.0)))
    roof = built.document["roof"]
    assert isinstance(roof, dict)
    (area,) = areas(roof)
    # центр текста высоту точки не доказывает: подъём только по подписи
    assert (area["area_mm2"], rise_of(area)["basis"]) == (144_000_000, "labels")
    checks = built.document["checks"]
    assert isinstance(checks, dict)
    assert "roof_tips_failed" in {w["code"] for w in checks["warnings"]}


def test_too_many_facets_is_missing() -> None:
    area, facets = bowls(11, 10)
    slopes = [hint(2000, C, 20)]
    assert solve_rise(area, facets, slopes, [], P).reason == "too_complex"
    shifted = [Polygon([(x / 100, y / 100) for x, y in f.exterior.coords]) for f in facets]
    out: Obj = block(shifted, [label(20, 60, 20)])
    assert out["area_mm2"] == 110 * 144_000_000
    assert rise_of(areas(out)[0])["reason"] == "too_complex"


# Кадр вида М1:100: точность чертежа в мм зависит от масштаба.
SCALE = Frame(0.0, 2000.0, 100 * 25.4 / 72)


def _strokes(lines: Sequence[tuple[float, float, float, float]]) -> Strokes:
    k, top = SCALE.k, SCALE.oy
    rows = [(x0 / k, top - y0 / k, x1 / k, top - y1 / k) for x0, y0, x1, y1 in lines]
    return np.array(rows, dtype=np.float64)


def test_endless_zigzag_stops_line_split() -> None:
    # зигзаг утеплителя: тысячи совпадающих косых концов, каждый — кандидат в воронки
    xs = [100 + 198.67 * i for i in range(151)]
    lines = [
        (xs[i], row * 480 + 200 + i % 2 * 120, xs[i + 1], row * 480 + 200 + (i + 1) % 2 * 120)
        for row in range(40)
        for i in range(150)
    ]
    area = box(0, 0, 30000, 20000)
    with pytest.raises(TooComplexError):
        split_area(area, _strokes(lines), SCALE, P)
    assert line_rise(area, [], _strokes(lines), SCALE, [], [], P).reason == "too_complex"


def test_hatch_does_not_change_split() -> None:
    # пятно косой штриховки у стены ендовам не мешает
    ends: list[Pt] = [(0, 0), (20000, 0), (20000, 12000), (0, 12000)]
    valleys = [(10000.0, 6000.0, x, y) for x, y in ends]
    hatch = [(6000.0 + 50 * i, 11000.0, 6300.0 + 50 * i, 11300.0) for i in range(150)]
    roof = box(0, 0, 20000, 12000)
    plain = split_area(roof, _strokes(valleys), SCALE, P)
    assert len(plain) == 4
    assert split_area(roof, _strokes([*valleys, *hatch]), SCALE, P) == plain
