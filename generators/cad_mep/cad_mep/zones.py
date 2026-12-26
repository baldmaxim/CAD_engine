"""Зоны помещений квартир по плану этажа: PDF + DXF вида + калибровка -> zones.json.

Каждой марке экспликации «секция-квартира/комната» ставится в соответствие замкнутый
многоугольник на плане. Основа — помещения детектора (cad_mep.rooms) на сетке 25 мм; они
уточняются на тонком растре с учётом реальных препятствий (заливки и тёмные штрихи PDF), слитые
помещения делятся тонкими чёрными линиями плана, затем области растут до препятствий.
Результат — кандидат: площадь многоугольника только сверяется с экспликацией.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from cad_mep import pdfsrc
from cad_mep import zones_const as zc
from cad_mep.errors import EXIT_NO_ROUTES, MepError
from cad_mep.labels import ExplRow, RoomLabel, is_apartment_word_mark
from cad_mep.params import Params
from cad_mep.parking import find_parking
from cad_mep.parking_legend import Zone
from cad_mep.plan import (
    PlanInput,
    PlanModel,
    build_plan_model,
    has_apartment_marks,
    open_plan,
    read_plan_labels,
    read_scale,
)
from cad_mep.version import GENERATOR_VERSION
from cad_mep.zones_gaps import gap_notes
from cad_mep.zones_grow import (
    Pocket,
    absorb_enclosed,
    absorb_residual,
    assign_pockets,
    collect_pockets,
    enclosed_notes,
    grow,
    residual_notes,
)
from cad_mep.zones_lines import (
    axis_mask,
    boundary_lines,
    door_arc_mask,
    label_frame_mask,
    localize,
)
from cad_mep.zones_poly import (
    densify_arcs,
    fix_invalid,
    norm_area_m2,
    remove_overlaps,
    seed_polygons,
    simplify_all,
    simplify_poly,
    to_norm,
)
from cad_mep.zones_raster import Field, build_obstacles, start_field
from cad_mep.zones_split import Splitter

SCHEMA = "quantor.cad_mep.zones.v1"
KIND_APARTMENT = "room_apartment"
KIND_MOP = "room_mop"


@dataclass(frozen=True)
class ZoneArgs:
    pdf: Path
    page_index: int
    view_dxf: Path
    scale: Path
    preview: Path
    params: Path | None
    out: Path
    cad_checks: Path | None = None  # cad_checks.json вида: точное начало DXF на листе


@dataclass
class _Zone:
    apartment_no: str | None  # у помещения МОП (kind = room_mop) номера квартиры нет
    room_mark: str
    name: str
    expl_area_m2: float
    poly_area_m2: float
    points: list[list[float]]
    notes: list[str]
    kind: str = KIND_APARTMENT

    def as_json(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "apartment_no": self.apartment_no,
            "room_mark": self.room_mark,
            "name": self.name,
            "expl_area_m2": self.expl_area_m2,
            "poly_area_m2": self.poly_area_m2,
            "points": self.points,
            "notes": self.notes,
        }


@dataclass
class _Mark:
    """Марка помещения из экспликации: комната квартиры («/») или помещение МОП («.»)."""

    room_id: str
    section: str
    k: int
    order: tuple[int, int, int]
    row: ExplRow
    mop: bool = False


# Отказы модели помещений «на листе нет квартир»: при найденных машино-местах — не ошибка.
_NO_ROOMS_CODES = ("no_apartments", "plan_not_found")


def _plan_model(plan: PlanInput) -> PlanModel:
    """Модель помещений; лист без марок квартир отказывает сразу, без растра помещений.

    Отказ тот же, что даёт `build_plan_model` в конце (`no_apartments`), но до `rooms.build`:
    на листе первого этажа или автостоянки растр и граф дверей занимают минуты.
    """
    labels = read_plan_labels(plan)
    if not has_apartment_marks(labels[1]):
        raise MepError(
            "no_apartments", "квартиры на плане не найдены (нет марок помещений)", EXIT_NO_ROUTES
        )
    return build_plan_model(plan, labels)


def _validate(args: ZoneArgs) -> None:
    for p, code in ((args.pdf, "pdf_unreadable"), (args.view_dxf, "dxf_unreadable")):
        if not p.is_file():
            raise MepError(code, f"нет файла {p.name}")


def _expl_marks(pm: PlanModel, params: Params, mop: bool) -> list[_Mark]:
    """Марки экспликации одного вида: квартиры (разделитель «/») или МОП («.»)."""
    if pm.lab.fallback:
        return _expl_marks_fallback(pm, mop)
    room_re = re.compile(params.text("room_id_regex"))
    marks: list[_Mark] = []
    for rid, row in pm.lab.expl.items():
        m = room_re.match(rid)
        if m is None or (m.group(3) == ".") != mop:
            continue
        order = (int(m.group(1)), int(m.group(2)), int(m.group(4)))
        marks.append(_Mark(rid, m.group(1), int(m.group(2)), order, row, mop))
    marks.sort(key=lambda mk: mk.order)
    return marks


def _expl_marks_fallback(pm: PlanModel, mop: bool) -> list[_Mark]:
    """Резервный режим: комнаты квартир — ключи «14/3» или «1.1/3», МОП — «2501» или «02.1»."""
    marks: list[_Mark] = []
    for rid, row in pm.lab.expl.items():
        if mop and rid.isdigit():
            marks.append(_Mark(rid, "", int(rid), (0, int(rid), 0), row, True))
        elif mop and re.fullmatch(r"\d{2}\.\d{1,2}", rid):
            fl, num = rid.split(".")
            marks.append(_Mark(rid, "", int(fl) * 100 + int(num), (int(fl), int(num), 0), row, True))
        elif not mop and re.fullmatch(r"\d+/\d+", rid):
            apt, room = rid.split("/")
            marks.append(_Mark(rid, "", int(apt), (0, int(apt), int(room)), row, False))
        elif not mop and re.fullmatch(r"\d+\.\d+/\d+", rid):
            apt_s, room = rid.split("/")
            sec, num = apt_s.split(".")
            marks.append(
                _Mark(
                    rid,
                    "",
                    int(sec) * 100 + int(num),
                    (int(sec), int(num), int(room)),
                    row,
                    False,
                )
            )
    marks.sort(key=lambda mk: mk.order)
    return marks


def _plan_area_notes(pm: PlanModel, members: list[str], params: Params) -> list[str]:
    """Резервный режим: площадь в кружке плана и в строке экспликации разошлись."""
    tol = params.num("room_area_check_tol_m2")
    out: list[str] = []
    for rid in members:
        on_plan, row = pm.lab.plan_areas.get(rid), pm.lab.expl.get(rid)
        if on_plan is not None and row is not None and abs(on_plan - row.area_m2) > tol:
            out.append(
                f"площадь на плане {on_plan:.2f} м² не совпадает с экспликацией "
                f"{row.area_m2:.2f} м² ({rid})".replace(".", ",")
            )
    return out


def _apartment_marks(pm: PlanModel, params: Params) -> tuple[list[_Mark], list[str]]:
    """Марки квартир (разделитель «/») из экспликации и марки плана, которых в ней нет."""
    marks = _expl_marks(pm, params, mop=False)
    return marks, _marks_not_in_expl(pm, marks, mop=False)


def _marks_not_in_expl(pm: PlanModel, marks: list[_Mark], mop: bool) -> list[str]:
    """Марки плана нужного вида (квартира или МОП), которых нет в экспликации."""
    known = {mk.room_id for mk in marks}
    return sorted(
        {
            rl.room_id
            for rl in pm.lab.rooms
            if rl.mop == mop and rl.room_id not in known and not is_apartment_word_mark(rl)
        },
        key=lambda r: [int(x) for x in re.findall(r"\d+", r)],
    )


def _build_field(
    plan: PlanInput, pm: PlanModel, args: ZoneArgs
) -> tuple[Field, Splitter, dict[int, str], list[Pocket]]:
    """Тонкий растр: препятствия, маски, разделение слитых помещений, рост и добор карманов.

    Третий элемент — замечания о присоединённых карманах по меткам областей, четвёртый — проёмы
    дверей (стороны по меткам областей до роста).
    """
    model = pm.model
    strokes = pdfsrc.read_strokes(args.pdf, args.page_index, plan.zone, zc.DARK_MAX_CHANNEL)
    seg = localize(strokes, plan.frame)
    boxes = [rl.word.pt for rl in pm.lab.rooms if rl.word.pt != (0.0, 0.0, 0.0, 0.0)]
    in_frame = label_frame_mask(strokes.seg, boxes)
    axes = axis_mask(seg)
    arcs = door_arc_mask(seg, pm.doors)
    lines = boundary_lines(seg, in_frame | axes, pm.lab.fallback)

    step = model.gr.step
    k = max(1, round(step / zc.RASTER_MM))
    f = step / k
    ny, nx = model.lab.shape[0] * k, model.lab.shape[1] * k
    fill_pts = [pts for pts, col in strokes.fills if col != (1.0, 1.0, 1.0)]
    fill_local = [[plan.frame.pt_to_local(x, y) for x, y in pts] for pts in fill_pts]
    obst, fill = build_obstacles(f, nx, ny, pm.wall_polys, fill_local, seg, arcs | in_frame | axes)
    fld = start_field(f, k, model.lab, obst, fill)
    comp_marks: dict[int, list[RoomLabel]] = {
        c.id: list(c.room_labels)
        for c in model.comps.values()
        if c.kind in ("room", "mop") and c.room_labels
    }
    sp = Splitter(fld, model, pm.lab.expl, lines, pm.doors, comp_marks)
    sp.run()
    pockets = collect_pockets(fld, pm.doors, sp.label_zoned)
    grow(fld, zc.GROW_LIMIT_MM)
    assign_pockets(fld, pockets)
    notes = residual_notes(absorb_residual(fld))
    for sid, text in enclosed_notes(absorb_enclosed(fld, sp.mop_labels)).items():
        notes[sid] = f"{notes[sid]}; {text}" if sid in notes else text
    return fld, sp, notes, pockets


def _resolve_duplicate_marks(sp: Splitter, fld: Field, by_id: dict[str, _Mark]) -> dict[str, str]:
    """Дубль марки на листе: марка остаётся за областью, чья площадь ближе к экспликации.

    Одна и та же марка на двух помещениях — опечатка чертежа («3-2/2» на гостиной и у санузла):
    раньше побеждала последняя по порядку обхода. Возвращает заметки по маркам.
    """
    cell_m2 = fld.f * fld.f / 1e6
    notes: dict[str, str] = {}
    for mark in sorted(sp.mark_alts):
        seeds = sp.mark_alts[mark]
        if len(seeds) < 2 or mark not in by_id:
            continue
        expl = by_id[mark].row.area_m2
        areas = {sid: float(np.count_nonzero(fld.gi == sid)) * cell_m2 for sid in seeds}
        best = min(seeds, key=lambda sid: (abs(areas[sid] - expl), sid))
        sp.mark_seed[mark] = best
        other = ", ".join(f"{areas[sid]:.2f}" for sid in seeds if sid != best)
        notes[mark] = (
            f"дубль марки {mark} на листе: выбрана область {areas[best]:.2f} м² (ближе к "
            f"экспликации {expl:.2f} м²), не выбраны области {other} м²"
        )
    return notes


def _owner(mk: _Mark) -> tuple[str, int] | None:
    """Владелец помещения: квартира (секция, номер в секции); у помещения МОП — None."""
    return None if mk.mop else (mk.section, mk.k)


def _split_owners(
    seed_marks: dict[int, list[str]], by_id: dict[str, _Mark], polys: dict[int, Polygon]
) -> tuple[dict[int, list[str]], dict[str, str]]:
    """Одна область — одна зона одного владельца (квартиры или МОП).

    Область, в которую попали марки разных квартир или квартиры и МОП, остаётся за тем
    владельцем, чья сумма площадей экспликации ближе к площади области; марки остальных — в
    `unmatched_marks` с причиной. Возвращает марки зоны по областям и причины по маркам.
    """
    keep: dict[int, list[str]] = {}
    lost: dict[str, str] = {}
    for sid, group in seed_marks.items():
        owners: dict[tuple[str, int] | None, list[str]] = {}
        for g in sorted(group):
            if g in by_id:
                owners.setdefault(_owner(by_id[g]), []).append(g)
        pools = list(owners.values())
        if len(pools) < 2 or sid not in polys:
            keep[sid] = [g for pool in pools for g in pool]
            continue
        area = polys[sid].area / 1e6
        best = min(
            pools, key=lambda pool: (abs(sum(by_id[g].row.area_m2 for g in pool) - area), pool[0])
        )
        keep[sid] = best
        for pool in pools:
            if pool is not best:
                for g in pool:
                    lost[g] = (
                        f"область {area:.2f} м² общая с зоной {'+'.join(best)} другой квартиры "
                        "или МОП: зоны разных владельцев не объединяются"
                    )
    return keep, lost


def _apartment_number(plan_model: PlanModel, mark: _Mark) -> str:
    for ap in plan_model.model.apts.values():
        if ap.section == mark.section and ap.k == mark.k:
            return ap.number.removeprefix("Кв ")
    return f"{mark.section}-{mark.k}"


def _point_limit(
    poly: Polygon, plan: PlanInput, width_pt: float, height_pt: float
) -> tuple[Polygon, list[list[float]]]:
    """Контур с числом вершин не больше MAX_POINTS (допуск упрощения растёт)."""
    norm = to_norm(poly, plan.frame, width_pt, height_pt)
    tol = zc.SIMPLIFY_MM
    while len(norm) > zc.MAX_POINTS:
        tol *= zc.SIMPLIFY_GROWTH
        poly = simplify_poly(poly, tol)
        norm = to_norm(poly, plan.frame, width_pt, height_pt)
    return poly, norm


@dataclass
class _Shapes:
    polys: dict[int, Polygon]
    region_notes: dict[int, list[str]]
    arc_notes: dict[int, str]
    absorbed_notes: dict[int, str]


def _shapes(sp: Splitter, fld: Field, absorbed_notes: dict[int, str]) -> _Shapes:
    """Многоугольники областей: контур, упрощение, дуги остекления, без перекрытий."""
    raw, notes = seed_polygons(fld, sorted(set(sp.mark_seed.values())))
    final = simplify_all(raw, notes)
    arc_notes: dict[int, str] = {}
    for sid in list(final):
        q, added = densify_arcs(final[sid])
        if added:
            final[sid] = q
            arc_notes[sid] = (
                f"дуга остекления: добавлено вершин {added} (шаг <= {zc.ARC_STEP_MM:.0f} мм)"
            )
    remove_overlaps(final)
    return _Shapes(final, notes, arc_notes, absorbed_notes)


def _zone_notes(sp: Splitter, sid: int, mk: _Mark, group: list[str], shapes: _Shapes) -> list[str]:
    notes = list(shapes.region_notes.get(sid, []))
    if sid in shapes.arc_notes:
        notes.append(shapes.arc_notes[sid])
    if sid in shapes.absorbed_notes:
        notes.append(shapes.absorbed_notes[sid])
    cid = next(
        (c for c, rls in sp.comp_marks.items() if any(r.room_id == mk.room_id for r in rls)), None
    )
    comp_notes = sp.comp_notes.get(cid, []) if cid is not None else []
    return notes + (comp_notes if len(group) > 1 else [n for n in comp_notes if mk.room_id in n])


def extract_zones(args: ZoneArgs) -> dict[str, object]:
    """Строит zones.json (словарь) по плану страницы."""
    _validate(args)
    try:
        plan = open_plan(
            args.pdf,
            args.page_index,
            args.view_dxf,
            args.scale,
            args.preview,
            args.params,
            args.cad_checks,
        )
    except MepError as exc:
        if exc.code != "frame_mismatch":
            raise
        # контуры PDF и DXF не совпали: квартиры без привязки рамки не строим, места — по странице
        scale = read_scale(args.scale)
        parking, warnings = _parking_or_empty(args.pdf, args.page_index, None, scale)
        if not parking["parking_spaces"]:
            raise  # сбой поиска мест не маскирует исходную ошибку frame_mismatch
        return _output(args, scale, [], [], parking, warnings)
    # Машино-места — до модели помещений: лист автостоянки без квартир даёт «только места».
    # Поиск мест читает пути до поворота листа, а рамка плана — в отображаемом виде.
    park_zone = pdfsrc.zone_to_page(plan.page.rotation, plan.zone)
    parking, warnings = _parking_or_empty(args.pdf, args.page_index, park_zone, plan.frame.scale)
    try:
        pm = _plan_model(plan)
    except MepError as exc:
        if exc.code not in _NO_ROOMS_CODES or not parking["parking_spaces"]:
            raise
        return _output(args, plan.frame.scale, [], [], parking, warnings)
    marks, extra = _apartment_marks(pm, plan.params)
    mop_marks = _expl_marks(pm, plan.params, mop=True)
    if not marks:
        if parking["parking_spaces"]:
            # автостоянка: только места
            return _output(args, plan.frame.scale, [], [], parking, warnings)
        if not mop_marks:
            raise MepError(
                "no_explication",
                "в экспликации листа нет комнат квартир и помещений МОП: зоны сопоставить не с чем",
                EXIT_NO_ROUTES,
            )
    fld, sp, absorbed_notes, pockets = _build_field(plan, pm, args)
    by_id = {mk.room_id: mk for mk in [*marks, *mop_marks]}
    dup_notes = _resolve_duplicate_marks(sp, fld, by_id)
    shapes = _shapes(sp, fld, absorbed_notes)
    polys = shapes.polys
    width_pt, height_pt, scale = plan.page.width, plan.page.height, plan.frame.scale
    extra_mop = _marks_not_in_expl(pm, mop_marks, mop=True)
    seed_marks: dict[int, list[str]] = {}
    for m, seed in sp.mark_seed.items():
        seed_marks.setdefault(seed, []).append(m)
    gaps = gap_notes(pockets, polys, sp.mop_labels, lambda sid: "+".join(sorted(seed_marks[sid])))
    keep, lost = _split_owners(seed_marks, by_id, polys)

    zones: list[_Zone] = []
    unmatched: list[dict[str, object]] = []
    for mk in [*marks, *mop_marks]:
        sid = sp.mark_seed.get(mk.room_id)
        if sid is None or sid not in polys:
            unmatched.append(_unmatched(mk, "полигон не построен"))
            continue
        if mk.room_id in lost:
            unmatched.append(_unmatched(mk, lost[mk.room_id]))
            continue
        group = sorted(seed_marks[sid])
        members = keep[sid]
        if members[0] != mk.room_id:
            continue  # одна запись на объединённый полигон
        poly, fixed = fix_invalid(polys[sid])
        poly, norm = _point_limit(poly, plan, width_pt, height_pt)
        if len(norm) < 3 or not Polygon([(x * width_pt, y * height_pt) for x, y in norm]).is_valid:
            unmatched.append(_unmatched(mk, "полигон невалиден"))
            continue
        area = round(norm_area_m2(norm, width_pt, height_pt, scale), 3)
        expl_area = round(sum(by_id[g].row.area_m2 for g in members), 2)
        notes = _zone_notes(sp, sid, mk, group, shapes)
        if pm.lab.fallback:
            notes += _plan_area_notes(pm, members, plan.params)
        if mk.mop:
            notes += gaps.get(sid, [])
        if fixed:
            notes.append("исправлена невалидность buffer(0)")
        if len(members) > 1:
            notes.append(f"НЕ РАЗДЕЛЕНО: одна область на марки {', '.join(members)}")
        notes += [dup_notes[g] for g in members if g in dup_notes]
        foreign = [g for g in group if g in lost]
        if foreign:
            notes.append(
                f"в области стоят марки другой квартиры или МОП ({', '.join(foreign)}): "
                "зона оставлена за этой маркой, остальные — без зоны"
            )
        delta = (area - expl_area) / expl_area * 100 if expl_area else 0.0
        if abs(delta) > zc.MARK_AREA_NOTE_PCT:
            notes.append(f"площадь отличается от экспликации на {delta:+.1f} %")
        zones.append(
            _Zone(
                None if mk.mop else _apartment_number(pm, mk),
                "+".join(members),
                " | ".join(by_id[g].row.name for g in members),
                expl_area,
                area,
                norm,
                list(dict.fromkeys(notes)),
                KIND_MOP if mk.mop else KIND_APARTMENT,
            )
        )
    for room_id in [*extra, *extra_mop]:
        unmatched.append(
            {
                "room_mark": room_id,
                "name": None,
                "expl_area_m2": None,
                "reason": "нет в экспликации",
            }
        )
    return _output(args, scale, zones, unmatched, parking, warnings)


def _parking_or_empty(
    pdf: Path, page_index: int, zone: Zone | None, scale: float
) -> tuple[dict[str, object], list[str]]:
    """Поиск машино-мест, не роняющий задание: сбой -> пустой результат и предупреждение.

    MepError (ошибка входа) идёт дальше как есть; прочие исключения — это сбой самого поиска,
    квартиры и МОП строятся без мест.
    """
    try:
        return find_parking(pdf, page_index, zone, scale), []
    except MepError:
        raise
    except Exception as exc:  # сбой поиска мест не должен ронять зоны
        empty: dict[str, object] = {
            "parking_spaces": [],
            "parking_legend": [],
            "parking_summary": [],
        }
        return empty, [f"поиск машино-мест не выполнен: {type(exc).__name__}: {exc}"]


def _output(
    args: ZoneArgs,
    scale: float,
    zones: list[_Zone],
    unmatched: list[dict[str, object]],
    parking: dict[str, object],
    warnings: list[str],
) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "page_index": args.page_index,
        "scale_mm_per_pt": scale,
        "zones": [z.as_json() for z in zones],
        "unmatched_marks": unmatched,
        "summary": _summary(zones),
        "summary_mop": _mop_summary(zones),
        "warnings": warnings,
        **parking,
    }


def _unmatched(mk: _Mark, reason: str) -> dict[str, object]:
    return {
        "room_mark": mk.room_id,
        "name": mk.row.name,
        "expl_area_m2": mk.row.area_m2,
        "reason": reason,
    }


def _summary(zones: list[_Zone]) -> list[dict[str, object]]:
    """По квартирам: число зон, сумма площадей многоугольников и комнат экспликации.

    Помещения МОП (нет номера квартиры) сюда не входят: их счётчики — в `_mop_summary`.
    """
    acc: dict[str, list[float]] = {}
    for z in zones:
        if z.apartment_no is None:
            continue
        row = acc.setdefault(z.apartment_no, [0.0, 0.0, 0.0])
        row[0] += 1
        row[1] += z.poly_area_m2
        row[2] += z.expl_area_m2
    return [
        {
            "apartment_no": apt,
            "zones": int(v[0]),
            "poly_area_m2": round(v[1], 2),
            "expl_area_m2": round(v[2], 2),
            "delta_pct": round((v[1] - v[2]) / v[2] * 100, 1) if v[2] else None,
        }
        for apt, v in sorted(acc.items())
    ]


def _mop_summary(zones: list[_Zone]) -> dict[str, object]:
    """Помещения МОП: число зон, сумма площадей многоугольников и экспликации."""
    mop = [z for z in zones if z.kind == KIND_MOP]
    poly = sum(z.poly_area_m2 for z in mop)
    expl = sum(z.expl_area_m2 for z in mop)
    return {
        "zones": len(mop),
        "poly_area_m2": round(poly, 2),
        "expl_area_m2": round(expl, 2),
        "delta_pct": round((poly - expl) / expl * 100, 1) if expl else None,
    }


def write_zones(args: ZoneArgs, data: dict[str, object]) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
