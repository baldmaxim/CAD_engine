"""cad_walls v1.35: рампы, ступени плиты и подъём `rise` в блоке `roof`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

import pymupdf
import pytest
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls import roof_marks
from cad_walls.levels import Frame, PlanMark
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from cad_walls.roof import SlopeLabel, build_roof, read_slopes
from cad_walls.roof_marks import MarkTip
from cad_walls.roof_steps import Tip, ramps, split
from tests import synth

P = load_params(None)
# Кадр синтетики: 1 пт = 100 мм, лист 900×500 пт.
FRAME = Frame(0.0, 500.0, 100.0)
Obj = dict[str, object]
Pt = tuple[float, float]


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return box(x0, y0, x1, y1)


def label(x: float, y: float, permille: int, axis: Pt = (1.0, 0.0)) -> SlopeLabel:
    return SlopeLabel(f"{permille / 10}%", permille, x, y, axis)


def tip(x: float, y: float, value: int, source: Literal["leader", "text"] = "leader") -> MarkTip:
    return MarkTip(value, x, y, source)


def block(
    facets: Sequence[BaseGeometry], slopes: Sequence[SlopeLabel], tips: Sequence[MarkTip] = ()
) -> Obj:
    marks = [PlanMark(str(t.value_mm), t.value_mm, False, t.x_pt, t.y_pt) for t in tips]
    return build_roof(facets, slopes, marks, FRAME, P, None, None, tips)


def areas(out: Obj) -> list[Obj]:
    return cast(list[Obj], out["areas"])


def rise(area: Obj) -> Obj:
    return cast(Obj, area["rise"])


def envelope() -> list[Polygon]:
    """Квадрат 12×12 м (120 пт) с воронкой в середине."""
    ring = [(100.0, 100.0), (220.0, 100.0), (220.0, 220.0), (100.0, 220.0)]
    return [Polygon([ring[i], ring[(i + 1) % 4], (160, 160)]) for i in range(4)]


def test_ramp_is_separate_area() -> None:
    # тот же лист, что в test_v132: общая сторона 15 м, но уклон второго ската 18,0 %
    out = block(
        [rect(100, 100, 200, 250), rect(200, 100, 300, 250)],
        [label(130, 150, 15), label(230, 150, 180)],
    )
    roof, ramp = areas(out)
    assert (out["status"], out["source"], out["slopes_unplaced"]) == ("ok", "facets", 0)
    assert (roof["id"], roof["kind"], ramp["id"], ramp["kind"]) == ("r1", "roof", "r2", "ramp")
    assert roof["area_mm2"] == roof["slope_area_mm2"] == out["area_mm2"] == 150_000_000
    assert ramp["area_mm2"] == out["ramps_area_mm2"] == 150_000_000
    assert ramp["slope_area_mm2"] == round(150e6 * math.hypot(1, 0.18))
    assert (rise(ramp)["status"], rise(ramp)["reason"]) == ("missing", "ramp")
    assert rise(ramp)["volume_mm3"] is None


def test_only_ramps_on_sheet() -> None:
    # план рампы: кровли на листе нет, и это ответ, а не пропуск
    out = block([rect(100, 100, 200, 250)], [label(130, 150, 180)])
    assert (out["status"], out["area_mm2"], out["ramps_area_mm2"]) == ("ok", 0, 150_000_000)
    assert "на листе только рампы" in str(out["message"])


def test_roof_label_without_area_beside_ramp_is_missing() -> None:
    # подпись 1,5 % есть, а участка под ней не нашлось: рампа отдаётся, кровля — нет
    out = block([rect(100, 100, 200, 250)], [label(130, 150, 180), label(700, 400, 15)])
    assert (out["status"], out["area_mm2"], out["ramps_area_mm2"]) == ("missing", 0, 150_000_000)
    assert [a["kind"] for a in areas(out)] == ["ramp"]


def test_facet_without_label_joins_ramp_only_between_ramps() -> None:
    facets = [
        rect(0, 0, 100, 60),  # кровля
        rect(100, 0, 150, 60),  # между кровлей и рампой — остаётся кровлей
        rect(150, 0, 250, 60),  # рампа
        rect(250, 0, 300, 60),  # граничит только с рампой
    ]
    slopes = [(Point(50, 30), 15), (Point(200, 30), 180)]
    mm = [Polygon([(x * 100, y * 100) for x, y in f.exterior.coords]) for f in facets]
    points = [(Point(q.x * 100, q.y * 100), v) for q, v in slopes]
    pairs = {(0, 1): 6000.0, (1, 2): 6000.0, (2, 3): 6000.0}
    assert ramps(mm, points, pairs, P) == {2: 180, 3: 180}
    groups = split(mm, points, [], P).groups
    assert [(g.facets, g.kind) for g in groups] == [([0, 1], "roof"), ([2, 3], "ramp")]


# Два ската 10×15 м с общей стороной x = 200 пт; правый на 700 мм выше.
TWO = [rect(100, 100, 200, 250), rect(200, 100, 300, 250)]
TWO_SLOPES = [label(130, 150, 15), label(230, 150, 15)]


def test_step_splits_area() -> None:
    tips = [tip(190, 110, 1000), tip(190, 240, 1000), tip(210, 110, 1700), tip(210, 240, 1700)]
    out = block(TWO, TWO_SLOPES, tips)
    assert [a["area_mm2"] for a in areas(out)] == [150_000_000, 150_000_000]
    assert [a["low_mm"] for a in areas(out)] == [1000, 1700]
    assert out["status"] == "ok"


@pytest.mark.parametrize(
    "tips",
    [
        [tip(190, 110, 1000, "text"), tip(210, 110, 1700, "text")],  # текст ступень не определяет
        [tip(190, 110, 1000), tip(190, 240, 1000)],  # отметки с одной стороны
        [tip(190, 110, 1000), tip(210, 110, 1090)],  # 90 мм — меньше ступени
        [tip(110, 110, 1000), tip(290, 110, 1700)],  # 18 м при уклоне до 50 ‰: может быть скатом
    ],
)
def test_no_false_step(tips: list[MarkTip]) -> None:
    assert len(areas(block(TWO, TWO_SLOPES, tips))) == 1


def test_step_around_continuous_facets_is_reported_not_cut() -> None:
    # левый и правый скаты спорят на общей стороне, но оба непрерывны с нижним
    facets = [rect(0, 0, 10000, 10000), rect(10000, 0, 20000, 10000), rect(0, 10000, 20000, 30000)]
    tips = [
        Tip(Point(9000, 1000), 1000, True),
        Tip(Point(11000, 1000), 1700, True),
        Tip(Point(1000, 11000), 1200, True),
        Tip(Point(19000, 11000), 1500, True),
    ]
    out = split(facets, [], tips, P)
    groups, owners = out.groups, out.tips
    assert [(g.facets, g.torn) for g in groups] == [([0, 1, 2], True)]
    assert owners == [{0}, {1}, {2}, {2}]


def test_rise_by_marks_reports_label_conflict() -> None:
    out = block(envelope(), [label(120, 160, 15)], [tip(160, 160, 99000), tip(100, 100, 99200)])
    (area,) = areas(out)
    assert (rise(area)["status"], rise(area)["basis"]) == ("ok", "marks")
    # край +200 мм при 6 м до воронки: V = 200 · 2/3 · 144 м²
    assert rise(area)["volume_mm3"] == pytest.approx(200 * 2 / 3 * 144e6, rel=1e-3)
    assert (rise(area)["label_conflicts"], rise(area)["drains"]) == (1, 1)
    assert "расходящихся с поверхностью участка: 1" in str(out["message"])
    assert out["status"] == "ok"


def test_rise_by_labels_only() -> None:
    out = block(envelope(), [label(120, 160, 20)])
    (area,) = areas(out)
    assert (rise(area)["status"], rise(area)["reason"]) == ("partial", "assumed_levels")
    assert rise(area)["basis"] == "labels"
    assert rise(area)["volume_mm3"] == pytest.approx(0.02 * 12000**3 / 3, rel=1e-3)
    assert "расходящихся" not in str(out["message"])


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_label_axis_follows_page_rotation(rotation: int) -> None:
    # строка под 30° к горизонтали вверх на неповёрнутой странице
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    at = pymupdf.Point(300, 200)
    writer = pymupdf.TextWriter(page.rect)
    writer.append(at, "1,5%", font=synth.FONT, fontsize=8)
    writer.write_text(page, morph=(at, pymupdf.Matrix(1, 1).prerotate(30)))
    page.set_rotation(rotation)
    (found,) = read_slopes(page, None, P)
    turn = math.degrees(math.atan2(found.axis[1], found.axis[0]))
    # лист показан повёрнутым по часовой стрелке
    miss = (turn - (30 - rotation) + 180) % 360 - 180
    assert miss == pytest.approx(0, abs=0.2)


def _page(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    for facet in envelope():
        shape.draw_polyline([pymupdf.Point(x, y) for x, y in facet.exterior.coords])
        shape.finish(fill=(1, 1, 1), color=None)
    shape.commit()
    for x, y, text in (
        (100, 450, "Корпус 9. Секция 3. План кровли на отм. +99,300"),
        (112, 162, "1,5%"),
        (150, 190, "+99,000"),
        (150, 130, "+99,200"),
    ):
        writer = pymupdf.TextWriter(page.rect)
        writer.append((x, y), text, font=synth.FONT, fontsize=8)
        writer.write_text(page)
    doc.save(str(path))
    doc.close()
    return path


def test_pipeline_passes_leader_tips_to_roof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def leaders(
        page: object, marks: Sequence[PlanMark], zone: object, params: object
    ) -> list[MarkTip]:
        at = {99000: (160.0, 160.0), 99200: (100.0, 100.0)}
        return [MarkTip(m.value_mm, *at[m.value_mm], "leader") for m in marks]

    monkeypatch.setattr(roof_marks, "read_tips", leaders)
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 200)
    dxf = tmp_path / "plan.dxf"
    doc.saveas(str(dxf))
    args = Args(
        dxf=dxf,
        params=None,
        out=tmp_path / "walls.json",
        pdf=_page(tmp_path / "plan.pdf"),
        page=0,
        frame=(0.0, 500.0, 100.0),
    )
    (area,) = areas(cast(Obj, build(args).document["roof"]))
    assert (rise(area)["basis"], rise(area)["max_mm"]) == ("marks", 200)
