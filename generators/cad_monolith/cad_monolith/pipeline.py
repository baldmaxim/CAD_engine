"""Сборка monolith_pages.json: страницы → тип листа → оси и окно плана → элементы монолита.

Номера страниц в файле и в аргументах — с единицы. Размеры в мм и м² появляются только при
масштабе, подтверждённом движком (файл `Масштаб.json` или координатная база `axis_grid`
по ADR-0057): без него страница получает `scale_unconfirmed`, геометрия остаётся в пунктах PDF,
мм и м² в записи нет (не 0, а отсутствие). Результат — кандидат, в расчёт после проверки человеком.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import pymupdf
from shapely.errors import ShapelyError
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union

from cad_monolith import (
    axis_markers,
    fill_plates,
    geometry_source,
    line_plans,
    line_views,
    mark_grid,
    opening_signs,
    page_cache,
    plan_masks,
    ray_grid,
    second_grid,
    view_columns,
    zone_beams,
)
from cad_monolith.axes import (
    Axes,
    DashTracks,
    Frame,
    PlanNotFoundError,
    Window,
    locate_plan,
    locate_region_axes,
    make_frame,
    plan_words,
    snap_axes,
)
from cad_monolith.context import Ctx
from cad_monolith.coord_base import CoordinateBase, load_coord_base
from cad_monolith.elements import FOUNDATION, SLAB, SLAB_HOLE, El
from cad_monolith.errors import MonolithError
from cad_monolith.foundation import run_foundation
from cad_monolith.geom import poly_rings, polygons_of
from cad_monolith.hints import SheetHints, load_hints, render_sheet_overlay
from cad_monolith.params import Params, load_params
from cad_monolith.plan_regions import MAX_REGIONS, Region, load_plan_regions
from cad_monolith.profile import apply_profile
from cad_monolith.raster_tiles import extract_raster_tiles, has_revit_raster_tiles
from cad_monolith.scale import STATUS_UNCONFIRMED, ScaleInfo, load_scale, printed_scale_check
from cad_monolith.slab import run_slab
from cad_monolith.version import GENERATOR_VERSION, SCHEMA
from cad_monolith.vertical import extract_vertical, find_legend

OUT_NAME = "monolith_pages.json"
STATUS_OK = "ok"
STATUS_SCALE_UNCONFIRMED = "scale_unconfirmed"
STATUS_NO_PLAN = "no_plan"
STATUS_KIND_UNKNOWN = "sheet_kind_unknown"
STATUS_ERROR = "error"

_COMBINED_TITLE_RE: Final = re.compile(
    r"План\s+пл[иа]ты\s+и\s+(?:схема\s+)?вертикальных\s+элементов", re.IGNORECASE
)
_SCHEME_TITLE_RE: Final = re.compile(
    r"Схема\s+расположения\s+несущих\s+конструкций\b(?!\s+(?:покрыт|перекрыт))", re.IGNORECASE
)
# Перед названием допустима только часть здания: «Корпус 4. », «Подземная автостоянка - ».
# «см.», номер примечания, «Лист 5.» или кавычка означают ссылку на другой лист.
_BUILDING_PART: Final = re.compile(
    r"(?:(?:(?:жил|подземн|надземн)\w+\s+)?"
    r"(?:корпус|секци|пристро|блок|здани|дом|строени|стилобат|автостоянк|парковк|паркинг)\w{0,3}"
    r"(?:(?:\s+и\s+|\s*№\s*|\s*,\s*|\s+)(?:\d[\w/-]{0,5}|[А-ЯA-Z]\b)){0,4}"
    r"\s*[.,:–—-]?\s*){0,2}",
    re.IGNORECASE,
)
_SAME_SIZE: Final = 0.9  # разброс кегля заголовков одного уровня на листе
_LARGER: Final = 1.1  # следующий уровень: название против строки перечня или штампа
_FALLBACK_TITLES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"План\s+фундамент?ной\s+плиты", re.IGNORECASE), "foundation"),
    (re.compile(r"План\s+фундаметной\s+плиты", re.IGNORECASE), "foundation"),
    (
        re.compile(r"Схема\s+(?:расположения\s+)?вертикальных\s+элементов", re.IGNORECASE),
        "vertical",
    ),
    (
        re.compile(
            r"План\s+пл[иа]ты\s+(?:перекрытия|покрытия|антресольного|кровли)", re.IGNORECASE
        ),
        "horizontal",
    ),
    (
        re.compile(
            r"План\s+(?:покрытия\s+[\w\s]{1,40}?\s+и\s+схема\s+)?вертикальных(?:\s+элементов|$)",
            re.IGNORECASE,
        ),
        "vertical",
    ),
    (
        re.compile(
            r"План\s+(?:горизонтальных\s+элементов|покрытия\s+стилобата\b)",
            re.IGNORECASE,
        ),
        "horizontal",
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_FRAGMENT_TITLES = (
    (re.compile(r"^Фрагмент\s+фундаментной\s+плиты\s+в\s+осях\b", re.I), "foundation"),
    (
        re.compile(
            r"^Фрагмент\s+схемы\s+расположения\s+вертикальных\s+несущих\s+конструкций\b",
            re.I,
        ),
        "vertical",
    ),
    (
        re.compile(
            r"^(?:Фрагмент\s+плиты\s+покрытия|Плита\s+перекрытия\s+в\s+осях"
            r"|Схема\s+расположения\s+плиты\s+покрытия\s+и\s+парапетов)\b",
            re.I,
        ),
        "horizontal",
    ),
)
_INDEX_TITLE = re.compile(r"^Ведомость\s+(?:графической\s+части|рабочих\s+чертежей)\b", re.I)

# Лист содержания перечисляет названия схем всего тома: такое название плана не доказывает.
_CONTINUED = r"(?:\s*\((?:начало|продолжение|окончание)\))"
_CONTENTS_TITLE = re.compile(
    r"^Содержание(?:\s+(?:тома|раздела|подраздела|части|книги|альбома|комплекта)"
    rf"(?:\s+№?\s*[\w.-]{{1,12}}){{0,2}}{_CONTINUED}?|{_CONTINUED})$",
    re.I,
)
# Те же перечни бывают на листе с чертежом, а «Содержание» — графой таблицы изменений.
_LISTING_TITLE = re.compile(
    r"^(?:Содержание|Общие\s+данные|Состав\s+(?:проектной|рабочей)\s+документации"
    r"|Ведомость\s+(?:графической\s+части|рабочих\s+чертежей|основных\s+комплектов)"
    rf"(?:\s+(?:основного|рабочих)\s+[\w\s.-]{{1,40}})?){_CONTINUED}?$",
    re.I,
)


def _listed(sizes: Sequence[float], heading: float) -> bool:
    """Названия схем — строки перечня: мельче его заголовка либо вровень с ним и между собой."""
    largest = max(sizes)
    if largest > _LARGER * heading:
        return False
    return largest < _SAME_SIZE * heading or largest <= _LARGER * min(sizes)


def sheet_kind(page: pymupdf.Page, p: Params) -> tuple[str | None, str | None]:
    """Тип листа по названию: vertical / horizontal / foundation / combined / None."""
    rx = re.compile(p.text("title_regex"))
    kinds = p.mapping("title_kind")
    cands: list[tuple[float, str, str]] = []
    combined_cands: list[tuple[float, str]] = []
    fallback_cands: list[tuple[float, str, str]] = []
    fragments: list[tuple[float, str, str]] = []
    index = False
    listing = 0.0
    references = 0
    contents = any(_CONTENTS_TITLE.match(t.strip()) for t in page_cache.text(page).splitlines())

    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for b in page_cache.blocks(page, flags=flags):
        for line in b.get("lines", []):
            spans = line["spans"]
            if not spans:
                continue
            t = "".join(s["text"] for s in spans).strip()
            size = max(s["size"] for s in spans)
            if _INDEX_TITLE.match(t):
                index = True
            if _LISTING_TITLE.match(t):
                listing = max(listing, size)
            for pattern, kind in _FRAGMENT_TITLES:
                if pattern.match(t):
                    fragments.append((size, t, kind))
                    break
            named = _COMBINED_TITLE_RE.search(t)
            if named is None and not contents:
                named = _SCHEME_TITLE_RE.search(t)
            if named is not None:
                if _BUILDING_PART.fullmatch(t, 0, named.start()):
                    combined_cands.append((size, t))
                else:
                    references += 1
                continue
            m = rx.search(t)
            if m:
                cands.append((size, t, m.group(1)))
                continue
            for frx, fkind in _FALLBACK_TITLES:
                if frx.search(t):
                    fallback_cands.append((size, t, fkind))
                    break

    others = [size for size, *_ in (*cands, *fallback_cands, *fragments)]
    if index and len(combined_cands) + references + len(others) >= 3:
        return None, None
    if combined_cands and listing and _listed([size for size, _ in combined_cands], listing):
        combined_cands = []
    least = _SAME_SIZE * max(others, default=0.0)
    combined_cands = [found for found in combined_cands if found[0] >= least]
    if combined_cands:
        _, title = max(combined_cands)
        return "combined", title
    if cands:
        _, title, word = max(cands)
        return kinds.get(word), title
    if fallback_cands:
        _, title, fkind = max(fallback_cands)
        return fkind, title
    if fragments:
        _, title, kind = max(fragments)
        return kind, title
    if line_plans.is_line_plan(page):
        return "combined", next((t for t in page_cache.text(page).splitlines()
                                 if line_plans.TITLE.search(t)), None)
    return None, None


def _filled_plan(layers: plan_masks.Layers, net: Window, buildings: int = 1) -> bool:
    """Мелкие разрозненные заливки на плане не доказывают контур перекрытия.

    У общего плана сблокированных корпусов плит не больше, чем корпусов: их делит шов.
    """
    if layers.source != "vector" or layers.notes or not 0 < len(layers.slab) <= buildings:
        return False
    grid = shapely_box(*net)
    return grid.area > 0 and unary_union(layers.slab).intersection(grid).area >= 0.45 * grid.area


# Поле вокруг заливки: контур не должен касаться границы области.
_FILL_MARGIN_PT: Final = 2.0


def _fill_window(page: pymupdf.Page, plan: line_plans.Plan, profile: plan_masks.MaskProfile,
                 ) -> Window:
    """Окно плана вместе с консолями его плиты: они выходят за поле вокруг осей.

    Берутся только заливки, лежащие на сетке плана: соседний вид с ней не соприкасается.
    """
    net = shapely_box(*plan.net)
    rect = page.rect * page.derotation_matrix
    plate = unary_union([
        paint.shape for paint in geometry_source.probe(page, tuple(rect)).paints
        if profile.gray_min <= paint.gray <= profile.gray_max
    ])
    own = [plan.window, *(g.buffer(_FILL_MARGIN_PT).bounds
                          for g in polygons_of(plate) if g.intersects(net))]
    return (
        max(rect.x0, min(b[0] for b in own)), max(rect.y0, min(b[1] for b in own)),
        min(rect.x1, max(b[2] for b in own)), min(rect.y1, max(b[3] for b in own)),
    )


def _layer_items(layers: plan_masks.Layers, kind: str) -> list[El]:
    cls = FOUNDATION if kind == "foundation" else SLAB
    items = [El(f"s{i}", cls, shape) for i, shape in enumerate(layers.slab, 1)]
    off_grid = {id(g) for g in layers.off_grid}
    items.extend(
        El(f"v{i}", "vertical", g, {"outside_grid": True} if id(g) in off_grid else {})
        for i, g in enumerate(layers.vertical, 1)
    )
    openings = [El(f"h{i}", SLAB_HOLE, g) for i, g in enumerate(layers.openings, 1)]
    reviews = [
        El(f"r{i}", "review", f.shape, {"origin": f.origin, "reason": f.reason}
           | ({} if f.applied is None else {"applied": f.applied}))
        for i, f in enumerate(layers.review, 1)
    ]
    for group in (openings, reviews):
        for index, item in enumerate(group):
            proof = layers.evidence.get(f"{item.cls}-{index}")
            if proof:
                item.details["primitive_review"] = proof
                item.details["primitive_suggestion"] = proof["suggestion"]
        items.extend(group)
    return items


def _mask_items(items: Sequence[El]) -> list[dict[str, object]]:
    # Не округлять узкие перешейки до 0.001 pt: это меняет топологию.
    return [
        {
            "id": e.id,
            "class": e.cls,
            "details": e.details,
            "area_pt2": e.area_pt2,
            "polygons_pt": [poly_rings(e.geom)],
        }
        for e in items
    ]


def title_elevations(title: str | None, p: Params) -> list[dict[str, Any]]:
    """Отметки из названия листа («на отм. +3.000»): текст и значение в метрах."""
    found = re.findall(p.text("title_elev_regex"), title or "")
    out: list[dict[str, Any]] = []
    for text in dict.fromkeys(found):
        out.append({"text": text, "value_m": float(text.replace(",", "."))})
    return out


def _totals(elements: list[El], k: float | None) -> dict[str, dict[str, Any]]:
    acc: dict[str, dict[str, Any]] = {}
    for e in elements:
        s = acc.setdefault(e.cls, {"n": 0, "area_pt2": 0.0})
        s["n"] += 1
        s["area_pt2"] += e.area_pt2
    out: dict[str, dict[str, Any]] = {}
    for cls in sorted(acc):
        rec: dict[str, Any] = {"n": acc[cls]["n"], "area_pt2": round(acc[cls]["area_pt2"], 2)}
        if k is not None:
            rec["area_m2"] = round(acc[cls]["area_pt2"] * k * k / 1e6, 3)
        out[cls] = rec
    return out


def _assumptions(ctx: Ctx, elements: list[El], holes: list[El]) -> list[dict[str, Any]]:
    """Правила, подобранные на одном объекте и применённые на странице: допущения со статусом."""
    log = ctx.log
    counts = {
        "class_by_mark": log.get("class_changed_by_mark", 0),
        "wall_stub_by_collinear_rule": log.get("wall_stubs_by_collinear_rule", 0),
        "core_by_geometry": log.get("core_elements", 0),
        "post_split_from_wall_by_marks": log.get("post_split_from_wall_by_marks", 0),
        "legend_piece_thickness_split": log.get("thick_pieces", 0),
        "unhatched_walls_recovered": log.get("unhatched_walls_recovered", 0),
        "unfilled_foundation_zones": log.get("unfilled_foundation_zones", 0),
        "slab_zone_unlabeled_faces_flood": sum(
            max(0, int(e.details.get("faces_in_zone", 1)) - 1) for e in elements if e.cls == "slab"
        ),
        "slab_face_claimed_twice_to_larger_zone": len(log.get("faces_claimed_twice_pt", [])),
        "slab_local_thickening_from_dashes": sum(
            len(e.details.get("local_thickenings", [])) for e in elements if e.cls == "slab"
        ),
        "beam_edge_pending_vertical_check": sum(1 for e in elements if e.cls == "beam"),
        "slab_hole_class_undetermined": sum(
            1 for h in holes if h.details.get("sheet_class") == "undetermined"
        ),
        "slab_gap_bridged": len(log.get("outline_gap_bridges", [])),
    }
    return [
        {"code": code, "status": "assumption", "count": n}
        for code, n in sorted(counts.items())
        if n
    ]


def _pt_axes(
    ax_x: Mapping[int, float],
    ax_y: Mapping[str, float],
    frame: Frame | None,
    k: float | None,
    ax: Axes | None = None,
) -> dict[str, Any]:
    def _xlbl(n: int) -> str:
        return ax.digit_label(n) if ax is not None else str(n)

    def _ylbl(lt: str) -> str:
        return ax.letter_label(lt) if ax is not None else lt

    out: dict[str, Any] = {
        "x_pt": {_xlbl(n): round(v, 3) for n, v in sorted(ax_x.items())},
        "y_pt": {_ylbl(lt): round(v, 3) for lt, v in sorted(ax_y.items())},
    }
    if frame is not None:
        out["origin"] = {"x_axis": frame.x_label, "y_axis": frame.y_label}
        if frame.rotation_deg:
            out["rotation_deg"] = frame.rotation_deg
        if k is not None:
            out["x_mm"] = {
                _xlbl(n): round(frame.sx * (v - frame.x0) * k, 1) for n, v in sorted(ax_x.items())
            }
            out["y_mm"] = {
                _ylbl(lt): round(frame.sy * (v - frame.y0) * k, 1) for lt, v in sorted(ax_y.items())
            }
    return out


def process_page(
    doc: pymupdf.Document,
    number: int,
    scale_path: Path | None,
    p: Params,
    *,
    coord_base: CoordinateBase | None = None,
    coord_volume: str | None = None,
    hints: SheetHints | None = None,
    axes_only: bool = False,
    line_plans_by_page: Mapping[int, line_plans.Plan | None] | None = None,
) -> dict[str, Any]:
    """Разбор одной страницы (`number` с единицы)."""
    page = doc[number - 1]
    cb_bind = (
        coord_base.bind_page(page, coord_volume, number, require_grid_axes=axes_only)
        if coord_base is not None and coord_volume is not None
        else None
    )
    if scale_path is not None:
        scale: ScaleInfo = load_scale(scale_path, p)
    elif cb_bind is not None:
        scale = cb_bind.scale
    else:
        scale = load_scale(None, p)

    rec: dict[str, Any] = {
        "page": number,
        "status": STATUS_OK,
        "sheet": {"kind": None, "mode": None, "title": None, "title_elevations": []},
        "scale": scale.out() | {"printed_scale_check": printed_scale_check(page, scale, p)},
        "axes": None,
        "elements": [],
        "totals": {},
        "assumptions": [],
        "diagnostics": {},
    }
    kind, title = sheet_kind(page, p)
    rec["sheet"] = {
        "kind": kind,
        "mode": None,
        "title": title,
        "title_elevations": title_elevations(title, p),
    }
    page_diag: dict[str, object] = {
        "rotation": page.rotation,
        "page_size_pt": [round(page.rect.width, 2), round(page.rect.height, 2)],
    }
    mode: str | None = None
    v_mode = "hatch"
    if axes_only:
        rec["sheet"]["mode"] = "axes_only"
        rec["diagnostics"].update(page_diag)
    elif not line_plans_by_page or number not in line_plans_by_page:
        if kind is None:
            rec["status"] = STATUS_KIND_UNKNOWN
            return rec
        drawings = page_cache.drawings(page, extended=True)
        mode = {
            "vertical": None,
            "horizontal": "slab",
            "foundation": "fillzones",
            "combined": "combined",
        }[kind]
        if kind in ("vertical", "combined"):
            ctx_probe = Ctx(page, p, drawings, (0.0, 0.0, 0.0, 0.0), None, None)
            v_mode = "legend" if find_legend(ctx_probe) else "hatch"
            if kind == "vertical":
                mode = v_mode
        if mode != "legend" and v_mode != "legend":
            drawings = [d for d in drawings if d["type"] != "clip"]
        rec["sheet"]["mode"] = mode

    k = scale.mm_per_pt if scale.confirmed else None
    if line_plans_by_page and number in line_plans_by_page:
        plan = line_plans_by_page[number]
        rec["diagnostics"] = page_diag
        if plan is None:
            rec["status"] = STATUS_NO_PLAN
            return rec
        axes = plan.axes
        conflict = line_plans.roof_floor_conflict(page_cache.text(page))
        if conflict:
            rec["sheet"].update(title=None, title_elevations=[])
            page_diag["line_warning"] = "roof_floor_conflict"
        rec["axes"] = _pt_axes(axes.x_by_num, axes.y_by_let, None, None, axes)
        rec["axes"]["rotation_deg"] = axes.rotation_deg
        page_diag["window_pt"] = list(plan.window)
        if k is None:
            rec["status"] = STATUS_SCALE_UNCONFIRMED
        elif not axes_only:
            items: list[El] = []
            fill = any("." in name for name in axes.x_labels.values())
            if fill:
                rec["sheet"]["mode"] = "vector_fill"
                lines = (list(axes.x_by_num.values()), list(axes.y_by_let.values()))
                if axes.rotation_deg == 90:
                    lines = lines[::-1]
                own = p
                if plan.style:
                    # Штриховка — по листам того же корпуса: профиль тома снят с других листов,
                    # а у повёрнутого листа её угол в координатах PDF другой.
                    own = Params(p.copy_entries(), p.sha256, p.version, plan.style.hints())
                profile = plan_masks.MaskProfile.from_params(own)
                window = _fill_window(page, plan, profile)
                layers = plan_masks.extract(
                    doc, page, window, [], [plan.net], [scale], "combined", own,
                    profile, axis_lines=[lines],
                )
                page_diag["mask_notes"] = layers.notes
                if layers.review_truncated:
                    page_diag["review_truncated"] = True
                buildings = len((axes.building_suffix or "").split("/"))
                filled = _filled_plan(layers, plan.net, buildings)
                fills: list[int | None] = []
                if filled:
                    paints = geometry_source.probe(page, window).paints
                    fill_plates.close_seams(layers)
                    unproved = opening_signs.apply(
                        layers, page_cache.drawings(page), paints, profile, k,
                    )
                    fills = fill_plates.split(layers, paints, profile, k)
                    if unproved:
                        # Сколько плиты под знаком, неизвестно: вся плита вида — без толщины.
                        page_diag["plates"] = fill_plates.unproved(
                            page, layers.slab, "covered_opening",
                        )
                items = _layer_items(layers, "combined") if filled else []
                for item, fill_no in zip(items, fills, strict=False):
                    # Место за стеной залито тем же путём, что и другая плита листа.
                    if fill_no is not None:
                        item.details["fill"] = fill_no
                page_diag["line_warning"] = "check_plan_fill" if items else "incomplete_plan_fill"
                if plan.style and items and not conflict:
                    part_ctx = Ctx(page, p, page_cache.drawings(page), plan.window, k, None)
                    items = [*items, *zone_beams.extract(part_ctx, items, plan.style.pen, k)]
                    log = part_ctx.log
                    if "plates" not in page_diag and any(
                        row.get("mm") for row in log.get("plates", {}).values()
                    ):
                        # Толщины подписаны как «t=»: участки и плиты читаются по одним подписям.
                        # Рядом есть и «тщ. плиты»: чья подпись главная, лист не говорит.
                        mixed = fill_plates.unproved(page, layers.slab, "labels_conflict")
                        page_diag |= (
                            {"plates": mixed} if any(row["labels_mm"] for row in mixed.values())
                            else {name: log[name] for name in ("plates", "thickness")}
                        )
                    page_diag |= {name: log[name] for name in ("beams", "zone_beams_failed")
                                  if name in log}
            if not fill or (not items and plan.style):
                # Плиты заливкой нет: перекрытие обводится от штриховки вертикалей.
                rec["sheet"]["mode"] = "vector_hatch"
                for name in ("mask_notes", "review_truncated", "line_warning"):
                    page_diag.pop(name, None)
                line_ctx = Ctx(page, p, page_cache.drawings(page), plan.window, k, None)
                items = line_plans.extract(line_ctx, plan, k)
                if plan.style and items and not conflict:
                    items = [*items, *zone_beams.extract(line_ctx, items, plan.style.pen, k)]
                page_diag.update(line_ctx.log)
            if conflict:
                # Полоса по краю кровли может оказаться парапетом. Сохраняем
                # геометрию, но не считаем её вертикалями очередного этажа.
                page_diag["line_warning"] = "roof_floor_conflict"
                items = [
                    El(el.id, "review", el.geom, {**el.details, "reason": "roof_floor_conflict"})
                    if el.cls == "vertical" else el for el in items
                ]
            rec["elements"] = _mask_items(items)
            rec["totals"] = _totals(items, None)
            if not items:
                rec["status"] = "no_elements"
        return rec
    frame: Frame | None
    if cb_bind is not None:
        ax = cb_bind.axes
        win = cb_bind.window
        ax_x = dict(ax.x_by_num)
        ax_y = dict(ax.y_by_let)
        frame = (
            cb_bind.frame
            if scale_path is None
            else Frame(
                x_label=cb_bind.frame.x_label,
                y_label=cb_bind.frame.y_label,
                x0=cb_bind.frame.x0,
                y0=cb_bind.frame.y0,
                k=k,
                rotation_deg=cb_bind.frame.rotation_deg,
                sx=cb_bind.frame.sx,
                sy=cb_bind.frame.sy,
            )
        )
        if axes_only and not (frame.x_label and frame.y_label):
            frame = make_frame(
                ax_x, ax_y, k, p, rotation_deg=ax.rotation_deg,
                x_labels=ax.x_labels, y_labels=ax.y_labels,
            )
        plan_info: dict[str, Any] = {
            "plans": 1,
            "source": "coord_base",
            "volume": cb_bind.volume,
            "primary_building": cb_bind.primary_building,
            "buildings": list(cb_bind.buildings),
            "rotation_deg": cb_bind.rotation_deg,
        }
    else:
        try:
            ax, win, plan_info = locate_plan(page, p)
        except PlanNotFoundError as exc:
            rec["status"] = STATUS_NO_PLAN
            rec["diagnostics"].update(page_diag)
            rec["diagnostics"]["reason"] = str(exc)
            return rec
        if axes_only:
            drawings = page_cache.drawings(page, extended=True)
        ax_x, ax_y = snap_axes(ax, drawings, p)
        frame = make_frame(
            ax_x,
            ax_y,
            k,
            p,
            rotation_deg=ax.rotation_deg,
            x_labels=ax.x_labels or None,
            y_labels=ax.y_labels or None,
        )

    axes_out = _pt_axes(ax_x, ax_y, frame, k, ax)
    if cb_bind is not None:
        axes_out["coord_base"] = {
            "primary_building": cb_bind.primary_building,
            "buildings": cb_bind.buildings_meta,
        }
    rec["axes"] = axes_out
    page_diag.update({"window_pt": [round(v, 1) for v in win], "plan": plan_info})
    if axes_only or kind is None:
        rec["diagnostics"] = page_diag
        if not scale.confirmed:
            rec["status"] = STATUS_SCALE_UNCONFIRMED
            rec["diagnostics"]["scale_note"] = scale.reason
        return rec

    fragment = bool(title and any(pattern.match(title) for pattern, _ in _FRAGMENT_TITLES))
    bounds = win
    if fragment:
        # На фрагментах ряд марок нередко сверху, а граница плиты выходит за
        # последнюю ось. Окно поиска осей не должно становиться срезом плиты.
        rec["diagnostics"] = page_diag
        page_diag["line_warning"] = "fragment_plan"
        if k is None:
            rec["status"] = STATUS_SCALE_UNCONFIRMED
            return rec
        rect = page.rect * page.derotation_matrix
        bounds = (rect.x0, rect.y0, rect.x1, rect.y1)

    # Штриховка и одиночная векторная заливка могут не дать двух Paint.
    # Без растра их по-прежнему проверяют профильные векторные алгоритмы.
    source = None
    if not fragment and k is not None and page_cache.images(page):
        probe = geometry_source.probe(page, bounds)
        if probe.tile_count:
            source = probe.source
    if fragment or source in {"mixed", "single_raster", "unknown"}:
        rec["diagnostics"] = page_diag
        rec["sheet"]["mode"] = source
        x, y = list(ax_x.values()), list(ax_y.values())
        if ax.rotation_deg == 90:
            x, y = y, x
        grid = (min(x), min(y), max(x), max(y))
        if fragment:
            page_diag["window_pt"] = list(grid)
        profile = plan_masks.MaskProfile.from_params(p)
        page_diag.update(source=source, profile=asdict(profile))
        notes_key = "fragment_notes" if fragment else "mask_notes"
        try:
            layers = plan_masks.extract(
                doc, page, bounds, hints.exclude_bboxes_pt if hints else [],
                [grid], [scale], kind, p, profile, axis_lines=[(x, y)],
            )
        except ValueError as exc:
            rec["status"] = "no_elements"
            page_diag[notes_key] = [str(exc)]
            return rec
        rec["sheet"]["mode"] = {"vector": "vector_fill", "tiles": "revit_raster_tiles"}.get(
            layers.source, layers.source
        )
        page_diag.update(source=layers.source, raster=layers.raster_stats)
        page_diag[notes_key] = layers.notes
        if layers.review_truncated:
            page_diag["review_truncated"] = True
        if layers.notes:
            rec["status"] = "no_elements"
            return rec
        items = _layer_items(layers, kind)
        rec["elements"] = _mask_items(items)
        rec["totals"] = _totals(items, None)
        return rec

    ctx = Ctx(page, p, drawings, win, k, frame, {}, title)
    ctx.log.update(page_diag)
    holes: list[El] = []
    if k is not None and source == "tiles" and has_revit_raster_tiles(page, win):
        elements, holes, r_diag = extract_raster_tiles(
            doc, page, kind, win, k, p, rot90=(ax.rotation_deg == 90), hints=hints
        )
        rec["sheet"]["mode"] = "revit_raster_tiles"
        ctx.log.update(r_diag)
    elif kind == "vertical":
        elements = extract_vertical(ctx, mode or "hatch")
    elif kind == "horizontal":
        elements, holes, pending = run_slab(ctx)
        ctx.log["deferred"] = pending
    elif kind == "combined":
        drawings_no_clip = [d for d in drawings if d["type"] != "clip"]
        ctx_v = Ctx(
            page,
            p,
            drawings if v_mode == "legend" else drawings_no_clip,
            win,
            k,
            frame,
            {},
            title,
        )
        ctx_s = Ctx(page, p, drawings_no_clip, win, k, frame, {}, title)
        v_els = extract_vertical(ctx_v, v_mode)
        s_els, holes, pending = run_slab(ctx_s)
        elements = v_els + s_els
        ctx.log["vertical"] = ctx_v.log
        ctx.log["slab"] = ctx_s.log
        ctx.log["deferred"] = pending
        # Пробрасываем ключевые счётчики допущений наверх для `_assumptions`
        for key in (
            "class_changed_by_mark",
            "wall_stubs_by_collinear_rule",
            "core_elements",
            "post_split_from_wall_by_marks",
            "thick_pieces",
            "unhatched_walls_recovered",
        ):
            if key in ctx_v.log:
                ctx.log[key] = ctx_v.log[key]
        for key in ("faces_claimed_twice_pt", "outline_gap_bridges"):
            if key in ctx_s.log:
                ctx.log[key] = ctx_s.log[key]
    else:
        elements = run_foundation(ctx)

    if hints is not None and hints.exclude_bboxes_pt:
        excl = [shapely_box(*b) for b in hints.exclude_bboxes_pt]
        def _kept(el: El) -> bool:
            if el.geom.is_empty or el.geom.area <= 0:
                return True
            return not any(
                el.geom.intersection(eb).area / el.geom.area > 0.5 for eb in excl
            )
        elements = [el for el in elements if _kept(el)]
    to_mm = frame.to_mm if frame is not None and k is not None else None
    rec["elements"] = [e.out(to_mm, k) for e in elements] + [
        h.out(to_mm, k) for h in holes if h.cls == SLAB_HOLE
    ]
    rec["totals"] = _totals(elements + holes, k)
    # Одни спорные контуры — ещё не разобранный лист.
    if k is not None and source != "tiles" and all(e.cls == "review" for e in elements):
        rec["status"] = "no_elements"
        ctx.log["reason"] = "no_elements"
    rec["assumptions"] = _assumptions(ctx, elements, holes)
    rec["diagnostics"] = ctx.log
    if not scale.confirmed:
        rec["status"] = STATUS_SCALE_UNCONFIRMED
        rec["diagnostics"]["scale_note"] = (
            "масштаб не подтверждён движком: геометрия в пунктах PDF, классы по форме, толщины и "
            "площади в м² не определяются"
        )
    return rec


def _region_page(
    page: pymupdf.Page, number: int, p: Params, regions: Sequence[Region],
) -> dict[str, Any]:
    drawings = page_cache.drawings(page, extended=True)
    rings = axis_markers.circles(drawings)

    def snapped(grid: Axes, clip_pt: Region, evidence: axis_markers.Evidence) -> dict[str, object]:
        matched: set[str] = set()
        tracks: DashTracks = {}
        x, y = snap_axes(grid, drawings, p, clip_pt=clip_pt, matched=matched, tracks=tracks)
        axis_markers.refine(grid, evidence, x, y, p, matched, tracks)
        return _pt_axes(x, y, None, None, grid) | {"rotation_deg": grid.rotation_deg}

    candidates: list[dict[str, object]] = []
    for i, bounds in enumerate(regions, 1):
        candidate: dict[str, object] = {
            "roi": i, "bounds_norm": list(bounds), "axes": None, "building_axes": {},
        }
        left, top, right, bottom = bounds
        rect = page.rect
        visual = pymupdf.Rect(left * rect.width, top * rect.height,
                              right * rect.width, bottom * rect.height)
        clip = visual * page.derotation_matrix
        clip_pt = (clip.x0, clip.y0, clip.x1, clip.y1)
        ws = plan_words(page, bounds)
        marks = axis_markers.region_marks(ws, rings, clip_pt)
        evidence = axis_markers.Evidence(marks)
        try:
            ax, buildings = locate_region_axes(page, p, region_norm=bounds, ws=ws)
        except PlanNotFoundError as exc:
            rescued = axis_markers.recover(marks, p)
            if rescued is None or rescued.building_suffix is None:
                candidate["reason"] = str(exc)
                candidates.append(candidate)
                continue
            ax = rescued
            buildings = {rescued.building_suffix: rescued}
            evidence.restored.extend(ax.y_labels.values())
            candidate["recovered_grid"] = True
        else:
            for suffix, old in buildings.items():
                grid = axis_markers.recover(marks, p, old)
                if grid is not None and grid is not old:
                    buildings[suffix] = grid
                    evidence.restored.extend(grid.letter_label(k) for k in grid.y_by_let
                                             if k not in old.y_by_let)
        building_axes = {sfx: snapped(grid, clip_pt, evidence)
                         for sfx, grid in buildings.items()}
        if candidate.get("recovered_grid") and not evidence.confirmed.issuperset(evidence.restored):
            del candidate["recovered_grid"]
            candidate["reason"] = "Ступенчатый ряд букв не подтверждён линиями"
            candidates.append(candidate)
            continue
        candidate["building_axes"] = building_axes
        candidate["axes"] = (building_axes[ax.building_suffix] if ax.building_suffix is not None
                             else snapped(ax, clip_pt, evidence))
        candidate.update(evidence.diagnostics(ws))
        if len(buildings) >= 2:
            candidate.update(
                multi_building=True,
                primary_building=ax.building_suffix,
                building_suffixes=list(buildings),
                axes_scope="primary_building_only",
            )
        candidates.append(candidate)

    mark_rings: list[mark_grid.Ring] | None = None
    regular = True
    for i, solo in [(i, solo) for solo in (False, True) for i in range(len(regions))]:
        bounds = regions[i]
        if solo and i == 0:
            regular = any(c["axes"] is not None for c in candidates)
        # Короткие оси маленьких планов — только на листе, где сетки нет ни у одного вида.
        if solo and regular:
            break
        # Запасной путь только после отказа штатного чтения: марки местных осей со своей линией.
        if mark_grid.confirmed(candidates[i]):
            continue
        if mark_rings is None:
            mark_rings = mark_grid.rings(drawings)
        rect = page.rect
        visual = pymupdf.Rect(bounds[0] * rect.width, bounds[1] * rect.height,
                              bounds[2] * rect.width, bounds[3] * rect.height)
        clip = visual * page.derotation_matrix
        area = (clip.x0, clip.y0, clip.x1, clip.y1)
        for found_marks in mark_grid.readings(plan_words(page, bounds), mark_rings, area):
            local = mark_grid.locate(found_marks, drawings, area, p, solo=solo)
            if isinstance(local, mark_grid.MarkGrid) or local.reason != "few_marks":
                break
        if isinstance(local, mark_grid.MarkGrid):
            candidates[i] = mark_grid.replace_candidate(candidates[i], local)
        elif local.reason not in ("no_local_marks", "few_marks"):
            candidates[i]["mark_grid_refusal"] = {"reason": local.reason, "details": local.details}
    parts: dict[int, list[Region]] = {}
    for i, bounds in enumerate(regions):
        # Последний путь: у каждой марки своя линия, но она короткая или наклонная.
        partial = candidates[i].get("mark_grid") or {}
        if mark_rings is not None and (candidates[i]["axes"] is None or partial.get("loose_marks")):
            clip = pymupdf.Rect(
                bounds[0] * page.rect.width, bounds[1] * page.rect.height,
                bounds[2] * page.rect.width, bounds[3] * page.rect.height,
            ) * page.derotation_matrix
            for found_marks in mark_grid.readings(plan_words(page, bounds), mark_rings,
                                                  (clip.x0, clip.y0, clip.x1, clip.y1)):
                rays = ray_grid.locate(found_marks, drawings)
                if isinstance(rays, ray_grid.RayGrid) or rays.reason != "few_rays":
                    break
            if isinstance(rays, ray_grid.RayGrid):
                # Неполную сетку заменяет только та, что содержит все её оси.
                if not set(candidates[i].get("line_confirmed_marks", [])) <= rays.labels:
                    continue
                candidates[i] = ray_grid.replace_candidate(candidates[i], rays)
            elif rays.reason != "few_rays":
                candidates[i]["ray_grid_refusal"] = {
                    "reason": rays.reason, "details": rays.details}
                if rays.reason == "mark_repeated" and candidates[i]["axes"] is None:
                    parts[i] = view_columns.split(
                        page, bounds, found_marks, second_grid.segments(drawings))
    if any(parts.values()):
        # Повтор марок — несколько планов в одной рамке: у каждого плана своя рамка и своя сетка.
        owners = [(i, part) for i, bounds in enumerate(regions)
                  for part in parts.get(i) or [bounds]]
        divided = _region_page(page, number, p, [part for _, part in owners])
        views = divided["diagnostics"]["region_candidates"]
        if len(views) == len(owners) <= MAX_REGIONS and all(
                view["axes"] is not None
                for (i, _), view in zip(owners, views, strict=True) if parts.get(i)):
            return divided

    kind, title = sheet_kind(page, p)
    found = any(c["axes"] is not None for c in candidates)
    # Сетка по маркам одна на вид, сколько бы корпусов ни насчитало штатное чтение.
    single_grid = len(candidates) == 1 and (
        not candidates[0].get("multi_building") or "mark_grid" in candidates[0])
    return {
        "page": number,
        "status": STATUS_SCALE_UNCONFIRMED if found else STATUS_NO_PLAN,
        "sheet": {"kind": kind, "mode": "axes_only", "title": title,
                  "title_elevations": title_elevations(title, p)},
        "scale": load_scale(None, p).out(),
        "axes": candidates[0]["axes"] if single_grid else None,
        "elements": [], "totals": {}, "assumptions": [],
        "diagnostics": {
            "rotation": page.rotation,
            "page_size_pt": [round(page.rect.width, 2), round(page.rect.height, 2)],
            "region_candidates": candidates,
        },
    }


def _safe_page(
    doc: pymupdf.Document,
    number: int,
    scale_path: Path | None,
    p: Params,
    *,
    coord_base: CoordinateBase | None = None,
    coord_volume: str | None = None,
    hints: SheetHints | None = None,
    axes_only: bool = False,
    regions: Sequence[Region] | None = None,
    line_plans_by_page: Mapping[int, line_plans.Plan | None] | None = None,
    partial_views: bool = False,
) -> dict[str, Any]:
    """Ошибка разбора листа — статус страницы `error`, остальные страницы разбираются."""
    try:
        if regions is not None:
            rec = _region_page(doc[number - 1], number, p, regions)
            views = line_views.region_views(doc[number - 1], p, regions, partial=partial_views)
            if views is not None:
                # Лист с несколькими линейными планами: сетку рамки даёт её план.
                rec["diagnostics"] = {**rec["diagnostics"], **views}
                if "region_candidates" in views:
                    rec.update(status=STATUS_SCALE_UNCONFIRMED, axes=None)
            return rec
        return process_page(
            doc,
            number,
            scale_path,
            p,
            coord_base=coord_base,
            coord_volume=coord_volume,
            hints=hints,
            axes_only=axes_only,
            line_plans_by_page=line_plans_by_page,
        )
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError, ShapelyError) as exc:
        return {
            "page": number,
            "status": STATUS_ERROR,
            "sheet": {"kind": None, "mode": None, "title": None, "title_elevations": []},
            "scale": None,
            "axes": None,
            "elements": [],
            "totals": {},
            "assumptions": [],
            "diagnostics": {"error": f"{type(exc).__name__}: {exc}"},
        }


def extract_pages(
    pdf: Path,
    pages: Sequence[int] | None,
    scale_files: Mapping[int, Path],
    params_path: Path | None,
    profile_path: Path | None = None,
    coord_base_path: Path | None = None,
    hints_path: Path | None = None,
    render_overlay_dir: Path | None = None,
    *,
    axes_only: bool = False,
    plan_regions_path: Path | None = None,
    partial_views: bool = False,
) -> dict[str, Any]:
    regions = None
    if plan_regions_path is not None:
        if not axes_only or not pages or scale_files or coord_base_path is not None:
            raise MonolithError(
                "bad_arguments",
                "--plan-regions требует --axes-only --pages без --scale/--coord-base",
            )
        regions = load_plan_regions(plan_regions_path, pages)
    if axes_only and (render_overlay_dir is not None or hints_path is not None):
        raise MonolithError("bad_arguments", "режим осей не использует overlay и hints")
    base_params = load_params(params_path)
    p, profile_meta = apply_profile(base_params, profile_path)
    cb = load_coord_base(coord_base_path)
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MonolithError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    coord_vol = cb.match_volume(pdf, doc.page_count) if cb is not None else None
    try:
        if pages is None:
            wanted = [
                n for n in range(1, doc.page_count + 1) if sheet_kind(doc[n - 1], p)[0] is not None
            ]
        else:
            bad = [n for n in pages if not 1 <= n <= doc.page_count]
            if bad:
                raise MonolithError(
                    "bad_page", f"в PDF нет страниц с номерами {bad} (нумерация с 1)"
                )
            wanted = list(dict.fromkeys(pages))
        stray = sorted(set(scale_files) - set(wanted))
        if stray:
            raise MonolithError(
                "bad_scale_page", f"масштаб передан для страниц вне разбора: {stray}"
            )
        hints = load_hints(hints_path)
        linear: dict[int, line_plans.Plan | None] = {}
        if regions is None and cb is None and hints_path is None:
            linear = line_plans.prepare(doc, wanted, base_params, {} if axes_only else scale_files)
        out_pages = [
            _safe_page(
                doc,
                n,
                scale_files.get(n),
                p,
                coord_base=cb,
                coord_volume=coord_vol,
                hints=hints,
                axes_only=axes_only,
                regions=regions[n] if regions is not None else None,
                line_plans_by_page=linear,
                partial_views=partial_views,
            )
            for n in wanted
        ]
        if known := line_views.families(doc, linear):
            # Лист без единственного плана: штриховку его видов сверяют с листами тома.
            for rec in out_pages:
                if rec["page"] in linear and linear[rec["page"]] is None:
                    rec["diagnostics"]["line_hatch"] = [f.out() for f in known]
        if render_overlay_dir is not None:
            for rec in out_pages:
                render_sheet_overlay(doc, rec, render_overlay_dir)
    finally:
        doc.close()
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "params": {"version": p.version, "sha256": p.sha256},
        "params_assumptions": [a["param"] for a in p.assumptions()],
        "source": {"pdf_sha256": sha256_file(pdf), "pages": wanted},
        "pages": out_pages,
    }
    if profile_meta is not None:
        result["volume_profile"] = profile_meta.out()
    if cb is not None:
        result["coord_base"] = {
            "schema": cb.schema,
            "project": cb.project,
            "project_id": cb.project_id,
            "volume": coord_vol,
        }
    return result


def extract_plan_windows(
    pdf: Path,
    pages: Sequence[int] | None,
    params_path: Path | None = None,
    profile_path: Path | None = None,
    coord_base_path: Path | None = None,
) -> dict[str, Any]:
    """Быстрая выгрузка окон планов и печатных масштабов для подачи в `axis_scale` / `convert`."""
    base_params = load_params(params_path)
    p, profile_meta = apply_profile(base_params, profile_path)
    cb = load_coord_base(coord_base_path)
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MonolithError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    coord_vol = cb.match_volume(pdf, doc.page_count) if cb is not None else None
    windows: dict[str, dict[str, Any]] = {}
    try:
        if pages is None:
            wanted = [
                n for n in range(1, doc.page_count + 1) if sheet_kind(doc[n - 1], p)[0] is not None
            ]
        else:
            bad = [n for n in pages if not 1 <= n <= doc.page_count]
            if bad:
                raise MonolithError(
                    "bad_page", f"в PDF нет страниц с номерами {bad} (нумерация с 1)"
                )
            wanted = list(dict.fromkeys(pages))
        dummy_scale = ScaleInfo(STATUS_UNCONFIRMED, None, None, None, "probe")
        for n in wanted:
            page = doc[n - 1]
            kind, title = sheet_kind(page, p)
            printed = printed_scale_check(page, dummy_scale, p)
            bind = cb.bind_page(page, coord_vol, n) if cb is not None and coord_vol else None
            if bind is not None:
                windows[str(n)] = {
                    "kind": kind,
                    "title": title,
                    "window_pt": [round(v, 2) for v in bind.window],
                    "printed_denominators": printed["printed_denominators"],
                    "plan": {
                        "source": "coord_base",
                        "primary_building": bind.primary_building,
                        "buildings": list(bind.buildings),
                        "rotation_deg": bind.rotation_deg,
                    },
                }
                continue
            try:
                _, win, info = locate_plan(page, p)
                windows[str(n)] = {
                    "kind": kind,
                    "title": title,
                    "window_pt": [round(v, 2) for v in win],
                    "printed_denominators": printed["printed_denominators"],
                    "plan": info,
                }
            except PlanNotFoundError as exc:
                windows[str(n)] = {
                    "kind": kind,
                    "title": title,
                    "window_pt": None,
                    "printed_denominators": printed["printed_denominators"],
                    "reason": str(exc),
                }
    finally:
        doc.close()
    out: dict[str, Any] = {
        "schema": "cad_monolith.windows.v1",
        "pdf_sha256": sha256_file(pdf),
        "windows": windows,
    }
    if profile_meta is not None:
        out["volume_profile"] = profile_meta.out()
    return out


def write_pages(out: Path, data: dict[str, Any]) -> None:
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
