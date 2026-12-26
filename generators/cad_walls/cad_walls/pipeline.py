"""Сборка walls.json: DXF -> заливка -> конструкции -> проёмы -> итоги и проверки."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from cad_walls import levels as levels_mod
from cad_walls import roof as roof_mod
from cad_walls import roof_lines, roof_marks
from cad_walls.axes import read_axes
from cad_walls.cat import min_rect_sides
from cad_walls.constructions import (
    HINT_REJECT_NOT_IN_LEGEND,
    Construction,
    build_constructions,
    rect_thickness,
    split_ai_rejected,
)
from cad_walls.control import class_area_issues
from cad_walls.dxfin import DxfInput, read_dxf
from cad_walls.errors import Issue, WallsError
from cad_walls.fill import build_fill
from cad_walls.framed import extract_frame_partitions
from cad_walls.heights import KIND_ROOF, KIND_ROOF_EXIT, resolve_heights
from cad_walls.hints import (
    apply_door_hints,
    apply_wall_hints,
    load_hints,
    new_results,
)
from cad_walls.legend import Legend, MaterialHint, material_hints, read_legend
from cad_walls.openings import (
    Opening,
    apply_windows,
    build_openings,
    drop_column_gaps,
    lintel_issues,
    lintel_material,
)
from cad_walls.params import Params, load_params
from cad_walls.roof_marks import MarkTip
from cad_walls.roof_rise import FAILURES as RISE_FAILURES
from cad_walls.rooms import RoomSheet, sheet_rooms
from cad_walls.slab import BASIS_ZONES, SlabData, build_slab, lintel_shell, rect_along
from cad_walls.version import GENERATOR_VERSION, SCHEMA
from cad_walls.zones import ZoneSet, read_zone_set

KIND_ORDER = ("masonry", "monolith_wall", "monolith_pylon", "monolith_column")
# Сетка координат выхода, мм: контуры пишутся с одним знаком после запятой.
OUT_GRID_MM = 0.1


@dataclass(frozen=True)
class Built:
    """Готовый документ walls.json и сводка для stdout."""

    document: dict[str, object]
    constructions: int
    openings: int
    residue_ratio: float
    warnings: int


@dataclass(frozen=True)
class Args:
    dxf: Path
    params: Path | None
    out: Path
    pdf: Path | None = None
    page: int | None = None
    zones: Path | None = None
    view_zone: tuple[float, float, float, float] | None = None
    control: Path | None = None
    # кадр вида (ox, oy, мм на пт): знаки отметок плана -> мм DXF для блока `levels` (v1.15)
    frame: tuple[float, float, float] | None = None
    # замечания проверяющего к виду (quantor.cad_walls_hints.v1, v1.26); None — результат прежний
    hints: Path | None = None
    # вид на листе единственный: кровля читается по всей странице, а не по виду (v1.33)
    sole_view: bool = False


def _r(x: float) -> float:
    return round(x, 1) + 0.0  # +0.0 убирает «-0.0»


def _ring(coords: Sequence[tuple[float, float]]) -> list[list[float]]:
    """Кольцо без повторного замыкающего узла."""
    return [[_r(x), _r(y)] for x, y in list(coords)[:-1]]


def _rounded(poly: Polygon) -> Polygon:
    """Контур таким, каким он уйдёт в JSON: координаты округлены до 0,1 мм."""
    return Polygon(
        [(_r(x), _r(y)) for x, y in poly.exterior.coords],
        [[(_r(x), _r(y)) for x, y in hole.coords] for hole in poly.interiors],
    )


def _out_shape(poly: Polygon) -> Polygon | None:
    """Контур конструкции для выхода: после округления до 0,1 мм валиден; схлопнулся — None.

    Округление координат само даёт самопересечения колец у острых углов и узких шеек. Такой
    контур чинится: `make_valid`, затем сетка 0,1 мм через `set_precision` (GEOS оставляет
    результат валидным). Распался на части — берётся наибольшая: теряются перемычки тоньше сетки.
    Площадь конструкции (`area_plan_mm2`) считается по исходному контуру.
    """
    oriented = orient(poly, 1.0)
    clean = oriented.simplify(0.05, preserve_topology=True)
    if isinstance(clean, Polygon) and clean.is_valid and not clean.is_empty:
        oriented = orient(clean, 1.0)
    rounded = _rounded(oriented)
    if rounded.is_valid and not rounded.is_empty:
        return oriented
    parts = [
        snapped
        for part in _polygons(shapely.make_valid(rounded))
        for snapped in _polygons(shapely.set_precision(part, OUT_GRID_MM))
    ]
    if not parts:
        return None
    return orient(max(parts, key=lambda g: g.area), 1.0)


def _polygons(geom: BaseGeometry) -> list[Polygon]:
    """Непустые полигоны геометрии любого вида (коллекции раскрываются)."""
    if isinstance(geom, Polygon):
        return [] if geom.is_empty else [geom]
    out: list[Polygon] = []
    for part in getattr(geom, "geoms", ()):
        out.extend(_polygons(part))
    return out


def _polygon(shape: Polygon) -> dict[str, object]:
    return {
        "shell": _ring(shape.exterior.coords),
        "holes": [_ring(h.coords) for h in shape.interiors],
    }


def _construction(
    c: Construction, shape: Polygon, hint: MaterialHint | None = None
) -> dict[str, object]:
    cx, cy = c.polygon.centroid.x, c.polygon.centroid.y
    x0, y0, x1, y1 = c.polygon.bounds
    item: dict[str, object] = {
        "id": c.id,
        "kind": c.kind,
        "source_layers": c.source_layers,
        "polygon": _polygon(shape),
        "area_plan_mm2": _r(c.polygon.area),
        "thickness_measured_mm": _r(c.thickness_measured),
        "thickness_nominal_mm": c.thickness_nominal,
        "thickness_status": "matched" if c.thickness_nominal is not None else "check",
        "length_axis_mm": _r(c.length_axis),
        "axis": [[[_r(x), _r(y)] for x, y in line] for line in c.axis],
        "centroid": [_r(cx), _r(cy)],
        "bbox": [_r(x0), _r(y0), _r(x1), _r(y1)],
    }
    if c.section is not None:
        # габарит сечения монолита (v1.17): объём такой конструкции — площадь в плане на высоту
        item["section_mm"] = [_r(c.section[0]), _r(c.section[1])]
    if hint is not None:
        item["material_hint"] = hint.to_json()
    return item


def _ring_pts(shell: Sequence[tuple[float, float]] | None) -> list[list[float]] | None:
    return None if shell is None else [[_r(x), _r(y)] for x, y in shell]


def _lintel(o: Opening) -> list[list[float]] | None:
    """Перемычка: прямоугольник по сечениям, без них — по оси; двери без разрыва — нет."""
    if o.kind == "door" and o.status == "no_data":
        return None
    shell = o.lintel or lintel_shell(o.axis_point or o.center, o.direction, o.width, o.thickness)
    return _ring_pts(shell)


def _leaf(o: Opening, thickness: float) -> list[list[float]] | None:
    """Полотно двери в разрыве; у безымянных разрывов и дверей без разрыва его нет."""
    if o.kind != "door" or o.status == "no_data":
        return None
    shell = None if o.leaf_axis is None else rect_along(o.leaf_axis[0], o.leaf_axis[1], thickness)
    if shell is None and o.axis_point is not None and o.direction is not None:
        half = o.width / 2
        ax, ay = o.axis_point
        dx, dy = o.direction
        shell = rect_along(
            (ax - dx * half, ay - dy * half), (ax + dx * half, ay + dy * half), thickness
        )
    return _ring_pts(shell)


def _slab(data: SlabData) -> dict[str, object] | None:
    if data.shell is None:
        return None
    # Плита — конструкция листа: адрес `slab`, вид `floor_slab` (объём считает API конструкций).
    return {
        "id": "slab",
        "kind": "floor_slab",
        "shell": _ring(data.shell.exterior.coords),
        "area_mm2": _r(data.area_mm2),
        # все принятые части по убыванию площади, первая = shell (v1.27)
        "parts": [
            {"shell": _ring(part.exterior.coords), "area_mm2": _r(part.area)} for part in data.parts
        ],
        "close_radius_mm": _r(data.close_radius),
        "basis": data.basis,
        "needs_review": data.basis != BASIS_ZONES,
    }


def _lintel_polygons(openings: list[Opening]) -> list[Polygon]:
    """Перемычки проёмов как полигоны: замыкают кольца стен при поиске шахт."""
    out: list[Polygon] = []
    for o in openings:
        ring = _lintel(o)
        if ring is None or len(ring) < 3:
            continue
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if isinstance(poly, Polygon) and not poly.is_empty:
            out.append(poly)
    return out


def _slab_holes(data: SlabData) -> list[dict[str, object]]:
    items: list[dict[str, object]] = [
        {
            "id": f"h{i}",
            "shell": _ring(h.exterior.coords),
            "area_mm2": _r(h.area),
            "status": "candidate",
            "reason": "enclosed_no_door",
        }
        for i, h in enumerate(data.holes, start=1)
    ]
    # Кольца union(стены, перемычки): номера продолжают нумерацию, прежние h<N> не сдвигаются
    for i, h in enumerate(data.lintel_holes, start=len(items) + 1):
        items.append(
            {
                "id": f"h{i}",
                "shell": _ring(h.exterior.coords),
                "area_mm2": _r(h.area),
                "status": "candidate",
                "reason": "enclosed_by_lintels",
                "source": "lintel_closed",
            }
        )
    return items


def _opening(o: Opening, leaf_mm: float, kinds: dict[str, str]) -> dict[str, object]:
    lintel = _lintel(o)
    item: dict[str, object] = {
        "id": o.id,
        "kind": o.kind,
        "status": o.status,
        "host_id": o.host_id,
        "adjacent_ids": o.adjacent_ids,
        "width_mm": _r(o.width),
        "width_source": o.width_source,
        "thickness_mm": None if o.thickness is None else _r(o.thickness),
        "block_name": o.block_name,
        "handle": o.handle,
        "center": [_r(o.center[0]), _r(o.center[1])],
        "direction": None if o.direction is None else [o.direction[0], o.direction[1]],
        "lintel": lintel,
        "lintel_material": None if lintel is None else lintel_material(o.adjacent_ids, kinds),
        "leaf": _leaf(o, leaf_mm),
    }
    if o.kind == "window":
        # Окно плана АР: высота проёма по плану не определяется — unknown, без допущений
        item["window"] = {"bay_id": o.bay_id}
        item["opening_height_mm"] = None
        item["opening_height_status"] = "unknown"
    return item


def _totals(cons: list[Construction]) -> list[dict[str, object]]:
    groups: dict[tuple[str, float | None], list[Construction]] = defaultdict(list)
    for c in cons:
        groups[(c.kind, c.thickness_nominal)].append(c)

    def order(key: tuple[str, float | None]) -> tuple[int, int, float]:
        kind, nominal = key
        return (KIND_ORDER.index(kind), 1 if nominal is None else 0, nominal or 0.0)

    return [
        {
            "kind": kind,
            "thickness_nominal_mm": nominal,
            "count": len(items),
            "area_plan_mm2": _r(sum(c.polygon.area for c in items)),
            "length_axis_mm": _r(sum(c.length_axis for c in items)),
        }
        for (kind, nominal), items in sorted(groups.items(), key=lambda kv: order(kv[0]))
    ]


def _legend(pdf: Path | None, page: int | None) -> Legend:
    """Легенда листа; без PDF или без текстового слоя — пустая (подсказки `no_legend`)."""
    if pdf is None or page is None:
        return Legend()
    return read_legend(pdf, page)


def _with_shapes(
    cons: list[Construction], issues: list[Issue]
) -> tuple[list[Construction], dict[str, Polygon]]:
    """Контуры выхода по id; конструкция, чей контур схлопнулся на сетке, выбрасывается."""
    kept: list[Construction] = []
    shapes: dict[str, Polygon] = {}
    for c in cons:
        shape = _out_shape(c.polygon)
        if shape is None:
            issues.append(
                Issue(
                    "construction_degenerate",
                    f"конструкция {c.id} ({c.polygon.area:.0f} мм²) вырождена на сетке "
                    f"{OUT_GRID_MM} мм и в результат не вошла",
                )
            )
            continue
        kept.append(c)
        shapes[c.id] = shape
    return kept, shapes


def _ai_rejected_items(
    rejected: list[tuple[Construction, str]], shapes: dict[str, Polygon]
) -> list[dict[str, object]]:
    """Отбракованная кладка по классу ИИ (v1.30): те же поля, что у конструкции, и причина."""
    return [{**_construction(c, shapes[c.id]), "reason": reason} for c, reason in rejected]


def _insulation(geom: BaseGeometry, p: Params) -> list[dict[str, object]]:
    """Утеплитель со слоя движка (v1.30): контур, площадь, толщина и длина по оси.

    Не конструкция кладки или монолита: в `constructions`, итоги, плиту и площади не входит.
    Толщина - по площади и периметру контура, длина - площадь на толщину (как у кладки).
    """
    if geom.is_empty:
        return []
    min_area = p.num("min_construction_area_mm2")
    parts = sorted(
        (g for g in _polygons(geom) if g.area >= min_area),
        key=lambda g: (round(g.bounds[0], 1), round(g.bounds[1], 1), round(g.area, 1)),
    )
    out: list[dict[str, object]] = []
    for n, part in enumerate(parts, start=1):
        shape = _out_shape(part)
        if shape is None:
            continue
        t = rect_thickness(part.area, part.length)
        x0, y0, x1, y1 = part.bounds
        out.append(
            {
                "id": f"ins{n}",
                "kind": "insulation",
                "source_layers": list(p.texts("layers_insulation")),
                "polygon": _polygon(shape),
                "area_plan_mm2": _r(part.area),
                "thickness_measured_mm": _r(t),
                "length_axis_mm": _r(part.area / t) if t > 0 else 0.0,
                "centroid": [_r(part.centroid.x), _r(part.centroid.y)],
                "bbox": [_r(x0), _r(y0), _r(x1), _r(y1)],
            }
        )
    return out


INSULATION_AS_MASONRY_LAYER = "05_УТЕПЛИТЕЛЬ_КАК_КЛАДКА"


def _engine_separate_masonry(dxf: DxfInput) -> BaseGeometry:
    """Кладка вне классов толщины движка: слой класса ИИ, слой подсказки, утеплитель-кладка."""
    parts = [dxf.masonry_ai, dxf.masonry_hint]
    extra = dxf.masonry_layers.get(INSULATION_AS_MASONRY_LAYER)
    if extra is not None:
        parts.append(extra)
    return (
        shapely.union_all([g for g in parts if not g.is_empty])
        if any(not g.is_empty for g in parts)
        else Polygon()
    )


def _insulation_as_masonry(
    dxf: DxfInput, legend_nominals: tuple[float, ...], p: Params
) -> tuple[int, float]:
    """Утеплитель по классу ИИ толщиной кладки легенды (v1.31): части слоя уходят в кладку.

    ИИ называет штриховку кладки (ПСКЦ-190) утеплителем. Правило касается только слоя утеплителя
    по классу ИИ (`layers_insulation_ai`, `05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ`); собственный утеплитель
    движка (`05_УТЕПЛИТЕЛЬ`) не переклассифицируется никогда: фасадные полосы 190 мм - утеплитель.
    Часть слоя ИИ с толщиной по площади и периметру не меньше `insulation_as_masonry_min_mm` и в
    допуске `legend_tolerance_mm` от толщины кладки легенды листа - кладка: её заливка добавляется
    в `dxf.masonry_layers` под слоем `05_УТЕПЛИТЕЛЬ_КАК_КЛАДКА`; остальные части слоя ИИ остаются
    утеплителем (`dxf.insulation`). Без легенды ничего не меняется. Возвращает число перенесённых
    частей и длину по оси, м.
    """
    kept: list[BaseGeometry] = []
    moved: list[Polygon] = []
    length = 0.0
    if not dxf.insulation_ai.is_empty:
        min_thickness = p.num("insulation_as_masonry_min_mm")
        tol = p.num("legend_tolerance_mm")
        for part in _polygons(dxf.insulation_ai):
            t = rect_thickness(part.area, part.length)
            if (
                legend_nominals
                and t >= min_thickness
                and any(abs(t - n) <= tol for n in legend_nominals)
            ):
                moved.append(part)
                length += part.area / t
            else:
                kept.append(part)
    own = [] if dxf.insulation.is_empty else [dxf.insulation]
    if moved:
        dxf.masonry_layers[INSULATION_AS_MASONRY_LAYER] = shapely.union_all(moved)
    rest = [*own, *kept]
    if len(rest) == 1:
        dxf.insulation = rest[0]
    else:
        dxf.insulation = shapely.union_all(rest) if rest else Polygon()
    dxf.insulation_ai = Polygon()
    return len(moved), length / 1000


def _glazing_polygons(geom: BaseGeometry, p: Params) -> list[Polygon]:
    """Полосы остекления со слоя движка (v1.31): части не меньше `min_construction_area_mm2`."""
    min_area = p.num("min_construction_area_mm2")
    parts = sorted(
        (g for g in _polygons(geom) if g.area >= min_area),
        key=lambda g: (round(g.bounds[0], 1), round(g.bounds[1], 1), round(g.area, 1)),
    )
    return parts


def _glazing(parts: list[Polygon], p: Params) -> list[dict[str, object]]:
    """Остекление со слоя движка (v1.31): контур, длина по длинной стороне мин. прямоугольника.

    Не конструкция и не проём: в `constructions`, итоги и площади не входит, окна из него не
    строятся; служит источником контура плиты (угловые окна у фасада).
    """
    out: list[dict[str, object]] = []
    for n, part in enumerate(parts, start=1):
        shape = _out_shape(part)
        if shape is None:
            continue
        short, long_side, _ = min_rect_sides(part)
        x0, y0, x1, y1 = part.bounds
        out.append(
            {
                "id": f"gl{n}",
                "kind": "glazing",
                "source_layers": list(p.texts("layers_glazing")),
                "polygon": _polygon(shape),
                "area_plan_mm2": _r(part.area),
                "thickness_measured_mm": _r(short),
                "length_mm": _r(long_side),
                "centroid": [_r(part.centroid.x), _r(part.centroid.y)],
                "bbox": [_r(x0), _r(y0), _r(x1), _r(y1)],
            }
        )
    return out


def build(args: Args) -> Built:
    params: Params = load_params(args.params)
    hint_list = load_hints(args.hints) if args.hints is not None else None
    hint_results = new_results(hint_list) if hint_list is not None else {}
    dxf = read_dxf(args.dxf, params)
    # Легенда читается до заливки и конструкций: её толщины кладки сужают список номиналов листа
    # и решают, чем считать утеплитель толщиной кладки (v1.31).
    legend = _legend(args.pdf, args.page)
    reclassified, reclassified_m = _insulation_as_masonry(dxf, legend.masonry_thicknesses(), params)
    fill = build_fill(dxf, params)
    mesh_issues: list[Issue] = []
    cons = build_constructions(
        fill,
        {"masonry": dxf.masonry_layers, "monolith": dxf.monolith_layers},
        params,
        mesh_issues,
        legend.masonry_thicknesses(),
        # штриховку железобетона узнаём, только если легенда листа его называет (v1.21) и не
        # называет кирпич: кирпич штрихуют той же диагональю (v1.22). Образцы монолита стен —
        # сплошная заливка: диагональ на листе у кладки, правило выключено (v1.36)
        dxf.hatch_strokes
        if legend.monolith is not None
        and not legend.mentions_brick()
        and not legend.monolith_solid_fill
        else None,
    )
    cons, shapes = _with_shapes(cons, mesh_issues)
    frames, frame_shapes = _with_shapes(
        extract_frame_partitions(
            args.dxf,
            params,
            params.texts("frame_partition_layers"),
            params.nums("frame_partition_nominals_mm"),
        ),
        mesh_issues,
    )
    fill_polys = [p for polys in fill.polygons.values() for p in polys]
    if hint_list:
        # v1.26: false_wall и missing_wall; плита и площадь заливки — по тем же конструкциям
        outcome = apply_wall_hints(
            hint_list, hint_results, cons, frames, fill, dxf, params, legend.masonry_thicknesses()
        )
        mesh_issues.extend(outcome.issues)
        if outcome.removed_ids or outcome.added:
            _, added_shapes = _with_shapes(outcome.added, mesh_issues)
            shapes.update(added_shapes)
            cons = [c for c in outcome.cons if c.id in shapes]
            frames = outcome.frames
            fill_polys = [c.polygon for c in cons]
    # v1.30: кладка по классу ИИ без номинала, тонкая или изолированная, - не кладка;
    # v1.31: стена из подсказки правщика без номинала легенды - тоже
    ai = split_ai_rejected(
        cons, frames, dxf.masonry_ai, params, dxf.masonry_hint, legend.masonry_thicknesses()
    )
    ai_rejected = _ai_rejected_items(ai.rejected, shapes)
    if ai.rejected:
        cons = ai.kept
        # отбракованные заливки не должны попасть в плиту и площадь
        fill_polys = [c.polygon for c in cons]
    openings = build_openings(cons, dxf.doors, params)
    if hint_list:
        openings = apply_door_hints(hint_list, hint_results, cons, dxf.doors, openings, params)
    openings, window_issues = apply_windows(cons, openings, dxf.windows, params)
    openings = drop_column_gaps(openings)
    heights = resolve_heights(args.pdf, args.page, params, args.view_zone)
    hints = material_hints(cons, legend, params.num("legend_tolerance_mm"))

    glazing_parts = _glazing_polygons(dxf.glazing, params)
    area_union = sum(p.area for p in fill_polys)
    area_cons = sum(c.polygon.area for c in cons)
    residue = abs(area_union - area_cons) / area_union if area_union > 0 else 0.0
    zone_set = read_zone_set(args.zones) if args.zones is not None else ZoneSet()
    slab = build_slab(
        fill_polys,
        params,
        zone_set.rooms,
        _lintel_polygons(openings),
        zone_set.stairs,
    )
    axes = read_axes(args.pdf, args.page, params, args.view_zone)
    level_issues: list[Issue] = []
    plan = _read_plan(args, params, heights, axes)
    levels = _levels(
        args, params, heights, plan, slab, cons, _lintel_polygons(openings), level_issues
    )
    roof = _roof(args, params, plan, level_issues)
    rooms = sheet_rooms(
        RoomSheet(args.pdf, args.page, args.view_zone, args.frame),
        cons,
        frames,
        dxf,
        glazing_parts,
        openings,
        {o.id: ring for o in openings if (ring := _lintel(o)) is not None},
        params,
    )
    issues: list[Issue] = [
        *fill.issues,
        *mesh_issues,
        *slab.issues,
        *window_issues,
        *lintel_issues(openings, params),
        *level_issues,
    ]
    issues += [
        Issue(
            "door_without_gap",
            f"дверь {o.id}: разрыв стены не найден, перемычка и полотно не построены",
        )
        for o in openings
        if o.kind == "door" and o.status == "no_data"
    ]
    ai_class = [(c, r) for c, r in ai.rejected if r != HINT_REJECT_NOT_IN_LEGEND]
    hint_class = [(c, r) for c, r in ai.rejected if r == HINT_REJECT_NOT_IN_LEGEND]
    if ai_class:
        length_m = sum(c.length_axis for c, _ in ai_class) / 1000
        issues.append(
            Issue(
                "ai_class_masonry_rejected",
                f"кладка по классу ИИ: {len(ai_class)} шт., {length_m:.1f} м оси - не кладка "
                "по правилам толщины и изоляции (ai_rejected), в итоги не входит: проверить класс",
            )
        )
    if hint_class:
        length_m = sum(c.length_axis for c, _ in hint_class) / 1000
        issues.append(
            Issue(
                "hint_wall_not_in_legend",
                f"стены из подсказки правщика без номинала легенды: {len(hint_class)} шт., "
                f"{length_m:.1f} м оси - не кладка (ai_rejected, hint_not_in_legend), в итоги "
                "не входит: проверить подсказку",
            )
        )
    if legend.monolith_solid_fill:
        issues.append(
            Issue(
                "concrete_hatch_rule_off",
                "монолит стен в условных обозначениях показан сплошной заливкой: диагональная "
                "штриховка на листе железобетоном не считается, такие стены остаются кладкой - "
                "проверить",
            )
        )
    if reclassified:
        issues.append(
            Issue(
                "insulation_reclassified_masonry",
                f"утеплитель толщиной кладки легенды: {reclassified} шт., {reclassified_m:.1f} м "
                "оси переведено в кладку (слой 05_УТЕПЛИТЕЛЬ_КАК_КЛАДКА): проверить штриховку",
            )
        )
    issues += class_area_issues(
        cons,
        args.control,
        params.num("class_area_tol"),
        params.num("class_area_boundary_mm"),
        fill.overlap_mm2,
        _engine_separate_masonry(dxf),
    )
    if residue > params.num("residue_tol"):
        issues.append(
            Issue(
                "area_residue",
                f"сумма площадей конструкций расходится с объединением на {residue:.4%}",
            )
        )
    kinds = {c.id: c.kind for c in cons}
    document: dict[str, object] = {
        "schema": SCHEMA,
        "generator": GENERATOR_VERSION,
        "params_version": params.version,
        "params_sha256": params.sha256,
        "dxf_sha256": dxf.dxf_sha256,
        "units": "mm",
        "heights": heights,
        "axes": axes,
        "legend": legend.to_json(),
        "constructions": [_construction(c, shapes[c.id], hints.get(c.id)) for c in cons],
        "frame_partitions": [_construction(c, frame_shapes[c.id]) for c in frames],
        "ai_rejected": ai_rejected,
        "insulation": _insulation(dxf.insulation, params),
        "glazing": _glazing(glazing_parts, params),
        "openings": [_opening(o, params.num("door_leaf_thickness_mm"), kinds) for o in openings],
        "slab": _slab(slab),
        "slab_holes": _slab_holes(slab),
        "levels": levels,
        "roof": roof,
        "rooms": rooms,
        "totals": _totals(cons),
        "checks": {
            "area_union_mm2": _r(area_union),
            "area_constructions_mm2": _r(area_cons),
            "residue_ratio": round(residue, 6),
            "warnings": [{"code": i.code, "message": i.message} for i in issues],
        },
    }
    if hint_list is not None:
        document["hints_applied"] = [hint_results[h.id].to_json() for h in hint_list]
    return Built(document, len(cons), len(openings), round(residue, 6), len(issues))


# Планы, где поверхность кровли выгружена белыми заливками PDF (скаты, `levels.read_facets`).
# Запас вокруг сетки осей для зоны плана: доля её размера и пт (`_plan_zone`).
AXES_ZONE_MARGIN = 0.25
AXES_ZONE_PAD_PT = 20.0
ROOF_KINDS = (KIND_ROOF, KIND_ROOF_EXIT)


def _title_kind(heights: dict[str, object]) -> str | None:
    title = heights.get("title")
    kind = title.get("kind") if isinstance(title, dict) else None
    return kind if isinstance(kind, str) else None


def _plan_zone(
    view_zone: tuple[float, float, float, float] | None, axes: dict[str, object]
) -> tuple[float, float, float, float] | None:
    """Где искать знаки отметок и скаты: вид, расширенный сеткой осей листа.

    Прямоугольник вида Quantor строит по содержимому DXF, а на плане кровли в DXF почти ничего нет
    (кровля К13 объекта 342 — две колонны): сам план — внутри сетки осей с запасом
    `AXES_ZONE_MARGIN` её размера. Нет обоих направлений осей — только вид.
    """
    items = axes.get("items")
    rows = items if isinstance(items, list) else []
    xs = [float(r["pos_pt"]) for r in rows if isinstance(r, dict) and r.get("orient") == "vertical"]
    ys = [
        float(r["pos_pt"]) for r in rows if isinstance(r, dict) and r.get("orient") == "horizontal"
    ]
    if not xs or not ys:
        return view_zone
    mx = AXES_ZONE_MARGIN * (max(xs) - min(xs)) + AXES_ZONE_PAD_PT
    my = AXES_ZONE_MARGIN * (max(ys) - min(ys)) + AXES_ZONE_PAD_PT
    zone = (min(xs) - mx, min(ys) - my, max(xs) + mx, max(ys) + my)
    if view_zone is None:
        return zone
    return (
        min(zone[0], view_zone[0]),
        min(zone[1], view_zone[1]),
        max(zone[2], view_zone[2]),
        max(zone[3], view_zone[3]),
    )


@dataclass(frozen=True)
class _Plan:
    """Прочитанное со страницы PDF для блоков `levels` и `roof`."""

    marks: list[levels_mod.PlanMark]
    zero: int | None
    facets: list[BaseGeometry]
    roof_sheet: bool
    # для кровли: при единственном виде — со всей страницы, иначе те же, что у `levels`
    roof_marks: list[levels_mod.PlanMark]
    # точки этих знаков — концы выносок (v1.35)
    roof_tips: list[MarkTip]
    # почему выноски не прочитаны; точки отметок тогда — центры текста
    tips_error: str | None
    roof_facets: list[BaseGeometry]
    slopes: list[roof_mod.SlopeLabel]
    # подписи уклона страницы вне вида: при нескольких видах участок мог остаться непрочитанным
    slopes_outside: int
    # обводки и прямоугольник вида для участков кровли по линиям; читаются, когда есть что искать
    strokes: roof_lines.Strokes | None
    bounds: roof_lines.Bounds | None


def _read_plan(
    args: Args, params: Params, heights: dict[str, object], axes: dict[str, object]
) -> _Plan | None:
    """Знаки отметок, скаты и подписи уклона вида; без PDF — None.

    Рамка вида строится по содержимому DXF, а сетка осей её расширяет только прямыми осями:
    повёрнутое крыло кровли остаётся за зоной. Поэтому при `args.sole_view` блок `roof` читает всю
    страницу; `levels` остаётся на зоне вида.
    """
    if args.pdf is None or args.page is None:
        return None
    try:
        doc = pymupdf.open(str(args.pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise WallsError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if not 0 <= args.page < doc.page_count:
            raise WallsError("bad_page", f"в PDF нет страницы с индексом {args.page}")
        page = doc[args.page]
        zone = _plan_zone(args.view_zone, axes)
        marks, zero = levels_mod.read_marks(page, params, zone)
        roof_sheet = _title_kind(heights) in ROOF_KINDS
        facets = levels_mod.read_facets(page, zone, params) if roof_sheet else []
        roof_zone = None if args.sole_view else zone
        plan_marks, roof_facets = marks, facets
        if roof_sheet and roof_zone != zone:
            plan_marks, _ = levels_mod.read_marks(page, params, roof_zone)
            roof_facets = levels_mod.read_facets(page, roof_zone, params)
        tips, tips_error = [], None
        if roof_sheet:
            try:
                tips = roof_marks.read_tips(page, plan_marks, roof_zone, params)
            except RISE_FAILURES as exc:
                tips = [MarkTip(m.value_mm, m.x_pt, m.y_pt, "text") for m in plan_marks]
                tips_error = str(exc) or type(exc).__name__
        slopes = roof_mod.read_slopes(page, roof_zone, params) if roof_sheet else []
        outside = roof_mod.slopes_outside(page, roof_zone, params) if roof_sheet else 0
        strokes, bounds = None, None
        if slopes and args.frame is not None:
            strokes = roof_lines.read_strokes(page, roof_zone, params)
            bounds = roof_lines.view_bounds(page, roof_zone)
    finally:
        doc.close()
    return _Plan(
        marks,
        zero,
        facets,
        roof_sheet,
        plan_marks,
        tips,
        tips_error,
        roof_facets,
        slopes,
        outside,
        strokes,
        bounds,
    )


def _roof(args: Args, params: Params, plan: _Plan | None, issues: list[Issue]) -> dict[str, object]:
    """Блок `roof`; сбой геометрии GEOS — предупреждение `roof_failed`, лист не падает."""
    if plan is None:
        return roof_mod.empty(
            roof_mod.STATUS_NOT_ROOF, "PDF плана не передан: лист кровли не определён"
        )
    if not plan.roof_sheet:
        return roof_mod.empty(
            roof_mod.STATUS_NOT_ROOF, "по заголовку лист не является планом кровли"
        )
    if plan.tips_error is not None:
        issues.append(
            Issue(
                "roof_tips_failed",
                f"выноски отметок кровли не прочитаны (сбой геометрии: {plan.tips_error}): "
                "подъём посчитан без них",
            )
        )
    frame = None if args.frame is None else levels_mod.Frame(*args.frame)
    try:
        out = roof_mod.build_roof(
            plan.roof_facets,
            plan.slopes,
            plan.roof_marks,
            frame,
            params,
            plan.strokes,
            plan.bounds,
            plan.roof_tips,
        )
    except GEOSException as exc:
        issues.append(Issue("roof_failed", f"участки кровли не построены (сбой геометрии: {exc})"))
        out = roof_mod.empty(roof_mod.STATUS_MISSING, "сбой геометрии: участки кровли не построены")
        out["slopes_total"] = out["slopes_unplaced"] = len(plan.slopes)
    if plan.slopes_outside:
        out["slopes_outside_view"] = plan.slopes_outside
        out["message"] = (
            f"{out['message']}; подписей уклона вне рамки вида: {plan.slopes_outside} — "
            "проверьте, что они относятся к другому виду"
        )
    return out


def _levels(
    args: Args,
    params: Params,
    heights: dict[str, object],
    plan: _Plan | None,
    slab: SlabData,
    cons: list[Construction],
    lintels: list[Polygon],
    issues: list[Issue],
) -> dict[str, object]:
    """Блок `levels`; отметки листа нет в заголовке — основной уровень по знакам плана.

    Тогда `heights` получает отметку наибольшего участка со знаками (статус `observed`).
    Сбой геометрии GEOS при раскладке (и на сетке запасного пути) — предупреждение
    `levels_failed` в `issues` и уровень по заголовку: лист не падает из-за блока уровней.
    """
    if plan is None:
        return levels_mod.missing("PDF плана не передан: уровни не определены")
    title = heights.get("floor_elevation_mm")
    finish = heights.get("floor_finish_mm")
    frame = None if args.frame is None else levels_mod.Frame(*args.frame)
    title_mm = title if isinstance(title, int) else None
    try:
        out = levels_mod.build_levels(
            slab,
            cons,
            lintels,
            plan.marks,
            plan.facets,
            plan.zero,
            frame,
            title_mm,
            finish if isinstance(finish, int) else 0,
            params,
        )
    except GEOSException as exc:
        # Наложение не прошло и на сетке: лист остаётся с уровнем по заголовку, задание не падает.
        issues.append(
            Issue(
                "levels_failed",
                f"уровни плиты не построены (сбой геометрии: {exc}); уровень листа — по заголовку",
            )
        )
        out = levels_mod.missing(
            "сбой геометрии при раскладке знаков отметок: уровень по заголовку",
            "title_only" if title_mm is not None else "missing",
        )
        out["base_mm"], out["base_source"] = title_mm, "title" if title_mm is not None else None
        return out
    base = out.get("base_mm")
    if title is None and isinstance(base, int) and out.get("base_source") == "marks":
        heights["floor_elevation_mm"] = base
        heights["slab_top_elevation_mm"] = base - (finish if isinstance(finish, int) else 0)
        heights["elevation_status"] = "observed"
        heights["evidence"] = (
            f"отметка заголовка не найдена; уровень наибольшего участка плиты по знакам отметок "
            f"плана ({len(plan.marks)} знаков)"
        )
    return out


def generate(args: Args) -> dict[str, object]:
    """Строит walls.json и пишет его; возвращает краткую сводку для stdout."""
    built = build(args)
    text = json.dumps(built.document, ensure_ascii=False, separators=(",", ":")) + "\n"
    args.out.write_text(text, encoding="utf-8")
    return {
        "generator": GENERATOR_VERSION,
        "constructions": built.constructions,
        "openings": built.openings,
        "residue_ratio": built.residue_ratio,
        "warnings": built.warnings,
    }
