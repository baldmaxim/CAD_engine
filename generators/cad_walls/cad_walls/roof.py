"""Участки кровли листа (v1.32, подъём — v1.35): залитые поверхности PDF -> блок `roof` walls.json.

Блок самостоятельный: `levels` (на нём строится 3D) он не меняет и его участки не использует.

1. Скаты — видимые белые заливки вида (`levels.read_facets`), переведённые в мм кадром вида.
2. Подписи уклона — фрагменты текста «1,5%», «1.5%», «18,0 %» внутри вида.
3. Скаты с общей стороной не короче `roof_join_min_mm` при зазоре не больше `roof_join_gap_mm`
   образуют участок; швы внутри участка закрываются, отверстия и люки остаются.
4. Участок — кровля, если подпись уклона лежит внутри него или не дальше `roof_slope_reach_mm`;
   подпись относится к одному участку — ближайшему. Без подписи кровля — только участок из
   `roof_min_hipped_facets` и более сходящихся скатов (с косыми сторонами),
   не лежащий внутри контура другого участка. Остальные (крыши выходов, лестницы, шахты,
   навесы) уходят в `rejected` и в сумму не входят.
5. Отметки участка — самая многочисленная группа знаков внутри него (шаг `level_cluster_gap_mm`,
   поровну — верхняя): нижняя и верхняя; знаков нет — null. Знаки других групп (лестница,
   парапет) — в `other_marks_mm`.
6. Подписи уклона, оставшиеся вне участков по заливкам, ищутся на участках по линиям
   (`roof_lines`): из них вычитаются участки по заливкам; участок, накрывший такой участок больше
   чем наполовину, — протечка. Источник участка — `source`.
7. Рампы и участки по разные стороны ступени плиты разделяются (`roof_steps`); подъём
   уклонообразующего слоя участка `rise` считает `roof_planes`. Рампа в сумму кровли не входит.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import pymupdf
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import (
    DUPLICATE_PT,
    MAX_MARKS,
    MITRE,
    Frame,
    PlanMark,
    _diff,
    _display,
    _facets_mm,
    _in_zone,
    _inter,
    _parts,
    _polygonal,
    _union_all,
)
from cad_walls.params import Params
from cad_walls.roof_contacts import edges
from cad_walls.roof_lines import (
    SIMPLIFY_MM,
    Bounds,
    Strokes,
    clip_areas,
    line_areas,
    order,
)
from cad_walls.roof_marks import MarkTip
from cad_walls.roof_record import (
    EVIDENCE_HIPPED,
    EVIDENCE_STEP,
    SOURCE_FACETS,
    SOURCE_LINES,
    SOURCE_MIXED,
    empty,
    record,
    reject,
)
from cad_walls.roof_report import (
    STATUS_MISSING,
    STATUS_NOT_ROOF,
    STATUS_OK,
    STATUS_PARTIAL,
    Tally,
    conflicts_note,
    verdict,
)
from cad_walls.roof_result import SlopeHint
from cad_walls.roof_rise import Found, Sheet, line_rise
from cad_walls.roof_steps import KIND_RAMP, KIND_ROOF, NOISE_MM, Tip, split

__all__ = [
    "STATUS_MISSING",
    "STATUS_NOT_ROOF",
    "STATUS_OK",
    "STATUS_PARTIAL",
    "SlopeLabel",
    "build_roof",
    "empty",
    "read_slopes",
    "slopes_outside",
]

REASON_NO_SLOPE = "no_slope"
# Контур по линиям только с крутыми уклонами — открытая рампа, а не кровля.
REASON_RAMP = "ramp"
# Подпись уклона — весь фрагмент: «1,5%», «1.5%», «1,5 %», «18,0%».
SLOPE = re.compile(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*%")
# Начало числа, разнесённого с «%» по соседним фрагментам строки.
SLOPE_HEAD = re.compile(r"[\d.,]+")
# Соседние фрагменты строки: просвет между рамками не больше этой доли кегля.
ADJACENT_GAP = 0.5
# Сторона ската косая, если отклонена от сторон участка не меньше, градусы.
HIP_ANGLE = 10.0


@dataclass(frozen=True)
class SlopeLabel:
    """Подпись уклона: текст, уклон в промилле и положение в пт отображаемой страницы.

    `axis` — единичный вектор вдоль текста в осях вида (мм, Y вверх).
    """

    text: str
    permille: int
    x_pt: float
    y_pt: float
    axis: tuple[float, float] = (1.0, 0.0)


@dataclass(frozen=True)
class _Span:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float


def _adjacent(a: _Span, b: _Span) -> bool:
    dx = max(b.x0 - a.x1, a.x0 - b.x1, 0.0)
    dy = max(b.y0 - a.y1, a.y0 - b.y1, 0.0)
    return math.hypot(dx, dy) <= ADJACENT_GAP * min(a.size, b.size)


def _line_labels(spans: Sequence[_Span]) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Подписи уклона одной строки: текст и рамка (пт неповёрнутой страницы).

    Фрагмент с «%», который сам подписью не является («%», «,5%»), дополняется соседними
    числовыми фрагментами слева; полный («5%») — только если число разорвано по разделителю.
    """
    out: list[tuple[str, tuple[float, float, float, float]]] = []
    for i, span in enumerate(spans):
        if "%" not in span.text:
            continue
        text = span.text
        complete = SLOPE.fullmatch(text) is not None
        j = i
        while j > 0:
            prev = spans[j - 1]
            if SLOPE_HEAD.fullmatch(prev.text) is None or not _adjacent(prev, spans[j]):
                break
            if complete and not (prev.text.endswith((".", ",")) or text.startswith((".", ","))):
                break
            text = prev.text + text
            j -= 1
        if SLOPE.fullmatch(text) is None:
            continue
        used = spans[j : i + 1]
        frame = (
            min(s.x0 for s in used),
            min(s.y0 for s in used),
            max(s.x1 for s in used),
            max(s.y1 for s in used),
        )
        out.append((text, frame))
    return out


def _axis(page: pymupdf.Page, direction: Sequence[float]) -> tuple[float, float]:
    """Направление строки (страница без поворота, Y вниз) -> оси вида: поворот и Y вверх."""
    x0, y0 = _display(page, 0.0, 0.0)
    x1, y1 = _display(page, float(direction[0]), float(direction[1]))
    size = math.hypot(x1 - x0, y1 - y0) or 1.0
    return (x1 - x0) / size, (y0 - y1) / size


def read_slopes(
    page: pymupdf.Page, view_zone: tuple[float, float, float, float] | None, p: Params
) -> list[SlopeLabel]:
    """Подписи уклона страницы внутри вида (положение — центр подписи, как у знаков отметок)."""
    found: list[SlopeLabel] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans: list[_Span] = []
            for raw in line.get("spans", []):
                text = str(raw.get("text", "")).strip()
                if text:
                    x0, y0, x1, y1 = (float(v) for v in raw["bbox"])
                    spans.append(_Span(text, x0, y0, x1, y1, float(raw.get("size", y1 - y0))))
            for text, (x0, y0, x1, y1) in _line_labels(spans):
                match = SLOPE.fullmatch(text)
                if match is None:
                    continue
                permille = round(float(match.group(1).replace(",", ".")) * 10)
                x, y = _display(page, (x0 + x1) / 2, (y0 + y1) / 2)
                if _in_zone(x, y, view_zone):
                    axis = _axis(page, line.get("dir", (1.0, 0.0)))
                    found.append(SlopeLabel(text, permille, x, y, axis))
    out: list[SlopeLabel] = []
    for s in sorted(found, key=lambda s: (s.y_pt, s.x_pt, s.permille)):
        if any(
            o.permille == s.permille
            and math.hypot(o.x_pt - s.x_pt, o.y_pt - s.y_pt) <= DUPLICATE_PT
            for o in out
        ):
            continue
        out.append(s)
    return out[:MAX_MARKS]


def slopes_outside(
    page: pymupdf.Page, view_zone: tuple[float, float, float, float] | None, p: Params
) -> int:
    """Сколько подписей уклона страницы лежит вне вида (v1.33); вид — вся страница — 0."""
    if view_zone is None:
        return 0
    return sum(not _in_zone(s.x_pt, s.y_pt, view_zone) for s in read_slopes(page, None, p))


def _merge(facets: Sequence[BaseGeometry], p: Params) -> list[Polygon]:
    """Площадь участка: объединение скатов с закрытыми швами; отверстия и люки остаются."""
    gap = p.num("roof_join_gap_mm")
    half = (gap + NOISE_MM) / 2
    raw = _union_all(facets)
    closed = _polygonal(
        shapely.make_valid(raw.buffer(half, join_style=MITRE).buffer(-half, join_style=MITRE))
    )
    # отверстия скатов, не занятые соседними скатами и шире шва, закрытие не заполняет
    rings = [Polygon(r) for f in facets for part in _parts(f) for r in part.interiors]
    holes = [
        piece
        for ring in rings
        for piece in _parts(_diff(shapely.make_valid(ring), raw))
        if not piece.buffer(-half, join_style=MITRE).is_empty
    ]
    if holes:
        closed = _polygonal(_diff(closed, _union_all(holes)))
    return _parts(shapely.normalize(closed.simplify(SIMPLIFY_MM, preserve_topology=True)))


def _is_hip(facet: BaseGeometry, area: Polygon, need: float) -> bool:
    """Скат сходящейся кровли: есть сторона не короче `need`, косая к сторонам участка."""
    rect = area.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return False
    (ax, ay), (bx, by) = rect.exterior.coords[0], rect.exterior.coords[1]
    base = math.degrees(math.atan2(by - ay, bx - ax))
    for x0, y0, x1, y1 in edges(facet):
        turn = (math.degrees(math.atan2(y1 - y0, x1 - x0)) - base) % 90
        if math.hypot(x1 - x0, y1 - y0) >= need and HIP_ANGLE <= turn <= 90 - HIP_ANGLE:
            return True
    return False


def _place(
    polys: Sequence[Polygon],
    slopes: Sequence[tuple[Point, int]],
    reach: float,
) -> tuple[list[list[int]], list[int]]:
    """Номера подписей по участкам (ближайшему не дальше `reach`) и оставшихся подписей."""
    labels: list[list[int]] = [[] for _ in polys]
    left: list[int] = []
    for n, (here, _) in enumerate(slopes):
        near = min(((poly.distance(here), i) for i, poly in enumerate(polys)), default=None)
        if near is None or near[0] > reach:
            left.append(n)
        else:
            labels[near[1]].append(n)
    return labels, left


def build_roof(
    facets_pt: Sequence[BaseGeometry],
    slopes: Sequence[SlopeLabel],
    marks: Sequence[PlanMark],
    frame: Frame | None,
    p: Params,
    strokes: Strokes | None = None,
    bounds: Bounds | None = None,
    tips: Sequence[MarkTip] | None = None,
) -> dict[str, object]:
    """Блок `roof` листа кровли (см. описание модуля).

    `strokes` и `bounds` — отрезки обводок и прямоугольник вида (пт) для участков по линиям,
    `tips` — точки знаков отметок в порядке `marks`; без них точка знака — центр текста.
    """

    def failed(message: str) -> dict[str, object]:
        out = empty(STATUS_MISSING, message)
        out["slopes_total"] = out["slopes_unplaced"] = len(slopes)
        return out

    if frame is None:
        return failed("кадр вида не передан: заливки кровли не переведены в миллиметры")
    facets = [g for g in (_polygonal(f) for f in _facets_mm(facets_pt, frame)) if not g.is_empty]
    points = [(Point(frame.to_mm(s.x_pt, s.y_pt)), s.permille) for s in slopes]
    targets = tips or [MarkTip(m.value_mm, m.x_pt, m.y_pt, "text") for m in marks]
    spots = [
        Tip(Point(frame.to_mm(t.x_pt, t.y_pt)), t.value_mm, t.source == "leader") for t in targets
    ]
    parts = split(facets, points, spots, p)
    hints = [SlopeHint(at, v, s.axis) for (at, v), s in zip(points, slopes, strict=True)]
    sheet = Sheet(facets, hints, spots, parts, p)
    found = [
        Found(poly, [i for i in group.facets if facets[i].intersection(poly).area > 0], group)
        for group in parts.groups
        for poly in _merge([facets[i] for i in group.facets], p)
    ]
    # рампы — после кровель: номера участков кровли от них не зависят
    found.sort(key=lambda item: (item.group.kind == KIND_RAMP, order(item.poly)))

    reach = p.num("roof_slope_reach_mm")
    placed, unplaced = _place([item.poly for item in found], points, reach)
    labels = [[points[n][1] for n in ids] for ids in placed]

    hipped = p.num("roof_min_hipped_facets")
    heights = [(Point(frame.to_mm(m.x_pt, m.y_pt)), m.value_mm) for m in marks]
    areas: list[dict[str, object]] = []
    ramp_areas: list[tuple[Found, list[int]]] = []
    accepted: list[Polygon] = []
    rejected: list[dict[str, object]] = []
    total = 0
    need = p.num("roof_join_min_mm")
    # участок внутри контура большего — надстройка или шахта: без подписи уклона не кровля
    outer = [(item.poly, Polygon(item.poly.exterior)) for item in found]
    # сначала — чем участок признан кровлей, затем части тех же кровель за ступенью плиты
    hips = [
        0
        if any(o is not item.poly and shell.covers(item.poly) for o, shell in outer)
        else sum(_is_hip(_inter(facets[i], item.poly), item.poly, need) for i in item.parts)
        for item in found
    ]
    roofed = {
        (item.group.whole, item.group.facets[0])
        for item, permille, count in zip(found, labels, hips, strict=True)
        if item.group.kind == KIND_ROOF and (permille or count >= hipped)
    }
    for item, permille, count in zip(found, labels, hips, strict=True):
        poly = item.poly
        if item.group.kind == KIND_RAMP:
            accepted.append(poly)
            if poly.area < p.num("roof_line_min_area_m2") * 1e6:
                rejected.append(reject(poly, REASON_RAMP))  # обрезок заливки у стены
                continue
            ramp_areas.append((item, permille))
            continue
        group = item.group
        torn_off = any(w == group.whole and k != group.facets[0] for w, k in roofed)
        # обрезок у ступени кровлей не считается, как и обрезок у стены
        torn_off &= poly.area >= p.num("roof_line_min_area_m2") * 1e6
        if not permille and count < hipped and not torn_off:
            rejected.append(reject(poly, REASON_NO_SLOPE))
            continue
        total += round(poly.area)
        accepted.append(poly)
        areas.append(
            record(
                len(areas) + 1,
                poly,
                permille,
                len(item.parts),
                SOURCE_FACETS,
                heights,
                sheet.rise(item),
                p,
                evidence=EVIDENCE_HIPPED if count >= hipped else EVIDENCE_STEP,
            )
        )

    by_lines = 0
    steep = p.num("roof_line_max_slope_permille")
    # заливки накрыли большинство подписей — источник полный: остаток (рампы, планы этажей под
    # кровлей) по линиям не достраивается и остаётся `unplaced`
    filled = len(slopes) - len(unplaced) > p.num("roof_line_max_filled_share") * len(slopes)
    if unplaced and not filled and strokes is not None and bounds is not None:
        raw = line_areas(strokes, [slopes[n] for n in unplaced], frame, bounds, p)
        extra = clip_areas(raw, accepted, [points[n][0] for n in unplaced], frame, p)
        lost = unplaced
        placed, left = _place(extra, [points[n] for n in lost], reach)
        unplaced = [lost[k] for k in left]
        for poly, ids in zip(extra, placed, strict=True):
            own = [hints[lost[k]] for k in ids]
            permille = [hint.permille for hint in own]
            if min(permille, default=0) >= steep:
                rejected.append(reject(poly, REASON_RAMP))
                continue
            by_lines += 1
            total += round(poly.area)
            others = [q for q in (*accepted, *extra) if q is not poly]
            rise = line_rise(poly, others, strokes, frame, own, spots, p)
            number = len(areas) + 1
            areas.append(record(number, poly, permille, 0, SOURCE_LINES, heights, rise, p))

    roofs = len(areas)
    for item, permille in ramp_areas:
        ramp = record(
            len(areas) + 1,
            item.poly,
            permille,
            len(item.parts),
            SOURCE_FACETS,
            heights,
            sheet.rise(item),
            p,
            sheet.ramp_mm2(item),
        )
        areas.append(ramp)

    if not facets and not areas and not rejected:
        return failed("залитых поверхностей кровли на листе не найдено: участки не определены")
    tally = Tally(
        slopes=[s.permille for s in slopes],
        unplaced=[points[i][1] for i in unplaced],
        steep=steep,
        roofs=roofs,
        by_lines=by_lines,
        ramps=len(ramp_areas),
        rejected_ramps=sum(q["reason"] == REASON_RAMP for q in rejected),
        rejected_plain=sum(q["reason"] == REASON_NO_SLOPE for q in rejected),
    )
    status, message = verdict(tally)
    message += conflicts_note(areas)
    source: str | None = SOURCE_FACETS if facets else None
    if by_lines:
        source = SOURCE_LINES if by_lines == roofs else SOURCE_MIXED
    return {
        "status": status,
        "message": message,
        "source": source,
        "areas": areas,
        "rejected": rejected,
        "slopes_total": len(slopes),
        "slopes_unplaced": len(unplaced),
        "slopes_outside_view": 0,
        "area_mm2": total,
        "ramps_area_mm2": sum(round(item.poly.area) for item, _ in ramp_areas),
    }
