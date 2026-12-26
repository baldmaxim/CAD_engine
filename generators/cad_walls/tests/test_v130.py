"""cad_walls v1.30: отбраковка кладки по классу ИИ и утеплитель со слоя движка."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from ezdxf.document import Drawing
from shapely.geometry import box

from cad_walls.constructions import Construction
from cad_walls.control import class_area_issues
from tests import synth

AI_LAYER = "01_КЛАДКА_ПО_КЛАССУ_ИИ"
INSULATION_LAYER = "05_УТЕПЛИТЕЛЬ"

Item = dict[str, object]


def _doc_with_strips() -> Drawing:
    """Настоящая стена 200 мм и полосы на слое класса ИИ; 30x800 - на обычном слое."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 200)  # настоящая стена
    # (a) изолированная 230 x 2000 (радиатор): без номинала, далеко от всего -> isolated
    synth.add_rect(msp, AI_LAYER, 10000, 0, 10230, 2000)
    # тонкая 20 x 2000 (кромка мебели), далеко -> thin
    synth.add_rect(msp, AI_LAYER, 14000, 0, 14020, 2000)
    # (b) та же полоса 230 x 2000 впритык (зазор 10 мм) к стене -> остаётся
    synth.add_rect(msp, AI_LAYER, 0, 210, 230, 2210)
    # (c) 190 x 625 изолированная, но с номиналом 200 -> остаётся
    synth.add_rect(msp, AI_LAYER, 18000, 0, 18190, 625)
    # (d) 30 x 800 на обычном слое, без номинала, изолированная -> остаётся
    synth.add_rect(msp, synth.MASONRY, 22000, 0, 22030, 800)
    return doc


def _items(doc: dict[str, object], key: str) -> list[Item]:
    return cast(list[Item], doc[key])


def _short_sides(items: list[Item]) -> list[float]:
    return sorted(round(float(cast(float, i["thickness_measured_mm"]))) for i in items)


def test_ai_class_rejects_thin_and_isolated(tmp_path: Path) -> None:
    doc = synth.run(tmp_path, _doc_with_strips())
    assert doc["generator"] == "cad_walls.v1.38"
    rejected = _items(doc, "ai_rejected")
    reasons = {round(float(cast(float, r["thickness_measured_mm"]))): r["reason"] for r in rejected}
    assert reasons == {20: "thin", 230: "isolated"}
    kept = _items(doc, "constructions")
    # остались: стена 200, полоса 230 впритык, 190 с номиналом, 30x800 на обычном слое
    assert _short_sides(kept) == [30, 190, 200, 230]
    by_t = {round(float(cast(float, c["thickness_measured_mm"]))): c for c in kept}
    assert by_t[190]["thickness_nominal_mm"] == 200
    assert by_t[30]["thickness_nominal_mm"] is None
    assert AI_LAYER in cast(list[str], by_t[230]["source_layers"])
    # отбракованное не в итогах, невязка площадей нулевая
    totals_area = sum(float(cast(float, t["area_plan_mm2"])) for t in _items(doc, "totals"))
    kept_area = sum(float(cast(float, c["area_plan_mm2"])) for c in kept)
    assert abs(totals_area - kept_area) < 1.0
    checks = cast(dict[str, object], doc["checks"])
    assert checks["residue_ratio"] == 0.0
    codes = [w["code"] for w in cast(list[Item], checks["warnings"])]
    assert "ai_class_masonry_rejected" in codes


def test_ai_rejected_polygons_not_in_slab(tmp_path: Path) -> None:
    doc = synth.run(tmp_path, _doc_with_strips())
    slab = cast(dict[str, object] | None, doc["slab"])
    rejected_ids = {r["id"] for r in _items(doc, "ai_rejected")}
    assert rejected_ids
    area_union = float(cast(float, cast(dict[str, object], doc["checks"])["area_union_mm2"]))
    area_cons = float(cast(float, cast(dict[str, object], doc["checks"])["area_constructions_mm2"]))
    assert abs(area_union - area_cons) < 1.0
    if slab is not None:
        for part in cast(list[Item], slab["parts"]):
            xs = [p[0] for p in cast(list[list[float]], part["shell"])]
            # изолированные полосы x 10000..14020 в плиту не попали
            assert max(xs) < 9000 or min(xs) > 15000


def test_without_ai_layer_nothing_rejected(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 200)
    synth.add_rect(msp, synth.MASONRY, 10000, 0, 10230, 2000)  # такая же полоса, но не от класса ИИ
    synth.add_rect(msp, synth.MASONRY, 14000, 0, 14020, 2000)
    out = synth.run(tmp_path, doc)
    assert out["ai_rejected"] == []
    assert out["insulation"] == []
    assert _short_sides(_items(out, "constructions")) == [20, 200, 230]
    codes = [
        w["code"] for w in cast(list[Item], cast(dict[str, object], out["checks"])["warnings"])
    ]
    assert "ai_class_masonry_rejected" not in codes


def test_insulation_layer_goes_to_separate_array(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 200)
    synth.add_rect(msp, INSULATION_LAYER, 0, 300, 1500, 420)  # полоса 120 x 1500
    out = synth.run(tmp_path, doc)
    insulation = _items(out, "insulation")
    assert len(insulation) == 1
    item = insulation[0]
    assert item["kind"] == "insulation"
    assert abs(float(cast(float, item["area_plan_mm2"])) - 1500 * 120) < 1.0
    assert abs(float(cast(float, item["thickness_measured_mm"])) - 120) < 0.5
    assert abs(float(cast(float, item["length_axis_mm"])) - 1500) < 5
    # не конструкция кладки: в constructions и totals её нет
    assert _short_sides(_items(out, "constructions")) == [200]
    assert [t["kind"] for t in _items(out, "totals")] == ["masonry"]


def test_class_area_check_ignores_part_on_ai_layer(tmp_path: Path) -> None:
    """Контроль движка считает классы толщины без слоя класса ИИ: сверка вычитает его площадь."""
    control = tmp_path / "cad_checks.json"
    classes = {
        "80": {"area_m2": 0.0, "nominal_thickness_mm": 80},
        "100": {"area_m2": 0.7, "nominal_thickness_mm": 100},
        "200": {"area_m2": 0.0, "nominal_thickness_mm": 200},
        "undetermined": {"area_m2": 0.0, "nominal_thickness_mm": None},
    }
    control.write_text(
        json.dumps({"masonry_by_thickness": {"open_radii_mm": [45, 75, 125], "classes": classes}}),
        encoding="utf-8",
    )
    wall = Construction(
        id="a",
        kind="masonry",
        family="masonry",
        polygon=box(0, 0, 10000, 100),  # 1.0 м², толщина 100 мм
        axis=[],
        thickness_measured=100.0,
        thickness_nominal=100.0,
        length_axis=10000.0,
    )
    on_ai = box(7000, 0, 10000, 100)  # 0.3 м² лежат на слое класса ИИ
    assert class_area_issues([wall], control, 0.02, 0.0)
    assert class_area_issues([wall], control, 0.02, 0.0, 0.0, on_ai) == []
