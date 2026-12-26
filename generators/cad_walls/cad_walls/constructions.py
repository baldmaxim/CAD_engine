"""Конструкции: участки одной толщины с номиналом, видом (колонна, пилон, стена), id."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from itertools import pairwise

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from cad_walls.cat import Blockers, MeshError, Pt, RawPiece, decompose, min_rect_sides
from cad_walls.errors import Issue
from cad_walls.fill import Fill
from cad_walls.params import Params

MIN_AXIS_POINTS = 2
# Толщина по площади и периметру совпала с короткой стороной описанного прямоугольника с такой
# точностью — прямоугольник точный
RECT_EXACT_TOL_MM = 0.5
# Обрубок (`_end_contact`): контур самого куска вычитается из заливки с этим запасом, чтобы шов
# разбиения (расхождение координат в доли мм) не читался как примыкание по всем сторонам
STUB_SELF_MARGIN_MM = 0.5
# Вырожденная игла во входе (перемычка нулевой ширины после вычитания в движке): части куска
# уже 2·OUTLINE_EPS_MM не участвуют в габарите, если без них теряется не больше
# OUTLINE_AREA_SHARE площади
OUTLINE_EPS_MM = 0.5
OUTLINE_AREA_SHARE = 0.001
# Полоска монолита (`_attach_slivers`) касается соседней заливки, если зазор не больше этого
SLIVER_CONTACT_TOL_MM = 1.0
# Куски одной линии штриховки: смещение поперёк неё не больше (округление координат PDF)
SAME_LINE_MM = 5.0


@dataclass
class Construction:
    id: str
    kind: str  # masonry | monolith_wall | monolith_pylon | monolith_column
    family: str  # masonry | monolith
    polygon: Polygon
    axis: list[list[Pt]]
    thickness_measured: float
    thickness_nominal: float | None
    length_axis: float
    source_layers: list[str] = field(default_factory=list)
    # параллельно axis: полигон участка линии до склейки одной толщины; в выходной JSON не выводится
    axis_parts: list[Polygon] = field(default_factory=list)
    # габарит сечения монолита в плане: стороны описанного прямоугольника (короткая, длинная), мм
    section: tuple[float, float] | None = None
    # номинал кладки принят по измерению: толщины нет в легенде листа (`thickness_not_in_legend`)
    off_legend: bool = False

    @property
    def thickness(self) -> float:
        """Толщина для сопоставления: номинал, если он найден, иначе измеренная."""
        return (
            self.thickness_nominal
            if self.thickness_nominal is not None
            else self.thickness_measured
        )


def rect_thickness(area: float, perimeter: float) -> float:
    """Толщина прямоугольника по площади и периметру: t = (P/2 - sqrt((P/2)^2 - 4A)) / 2."""
    half = perimeter / 2
    return (half - math.sqrt(max(half * half - 4 * area, 0.0))) / 2


def match_nominal(t: float, nominals: tuple[float, ...], tol: float) -> float | None:
    best: float | None = None
    best_d = tol + 1e-9
    for nom in nominals:
        d = abs(t - nom)
        if d < best_d:
            best, best_d = nom, d
    return best


def _rect_piece(poly: Polygon) -> RawPiece:
    """Одна конструкция без разбиения: ось — средняя линия повёрнутого прямоугольника."""
    rect = poly.minimum_rotated_rectangle
    c = list(rect.exterior.coords) if isinstance(rect, Polygon) else []
    if len(c) < 4:
        return RawPiece(poly, [], [], [])
    a = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
    b = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
    if a >= b:  # длинная сторона c0-c1: ось между серединами коротких сторон
        p0 = ((c[0][0] + c[3][0]) / 2, (c[0][1] + c[3][1]) / 2)
        p1 = ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2)
    else:
        p0 = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)
        p1 = ((c[3][0] + c[2][0]) / 2, (c[3][1] + c[2][1]) / 2)
    return RawPiece(poly, [[p0, p1]], [], [poly])


def _outline(raw: RawPiece, p: Params) -> RawPiece:
    """Участок без вырожденных игл: по нему меряются стороны, вид, толщина и bbox.

    Игла нулевой ширины (остаток вычитания в движке) уводит описанный прямоугольник на метры:
    выступ 300 x 200 мерился как монолит со стороной 8413 мм (`column_too_large`). Участок, у
    которого открытие на `OUTLINE_EPS_MM` меняет габарит, а площадь — не больше
    `OUTLINE_AREA_SHARE`, заменяется открытым контуром одной конструкцией; иначе — без изменений.
    """
    poly = raw.polygon
    opened = poly.buffer(-OUTLINE_EPS_MM, join_style="mitre").buffer(
        OUTLINE_EPS_MM, join_style="mitre"
    )
    parts = [g for g in shapely.get_parts(opened.intersection(poly)) if isinstance(g, Polygon)]
    if not parts:
        return raw
    best = max(parts, key=lambda g: g.area)
    moved = max(abs(a - b) for a, b in zip(best.bounds, poly.bounds, strict=True))
    if moved <= 2 * OUTLINE_EPS_MM or best.area < poly.area * (1 - OUTLINE_AREA_SHARE):
        return raw
    _, _, rect_area = min_rect_sides(best)
    if rect_area > 0 and best.area / rect_area >= p.num("rect_fill_ratio"):
        return _rect_piece(best)  # ось и ширины куска шли по игле: блок — одна конструкция
    return RawPiece(best, raw.axis, raw.widths, raw.axis_parts)


def _attach_slivers(parts: list[Polygon], p: Params) -> list[Polygon]:
    """Полоска монолита не шире `sliver_max_width_mm`, касающаяся другой заливки монолита.

    Это край соседа (щепка между гранью и заливкой), а не колонна: присоединяется к соседу,
    площадь сохраняется (зазор до `SLIVER_CONTACT_TOL_MM` закрывается перемычкой по пересечению
    окрестностей).
    """
    limit = p.num("sliver_max_width_mm")
    cur: list[Polygon | None] = list(parts)
    tree = shapely.STRtree(parts)
    for i, sliver in enumerate(parts):
        if min_rect_sides(sliver)[0] > limit:
            continue
        near = [
            int(j)
            for j in tree.query(sliver, predicate="dwithin", distance=SLIVER_CONTACT_TOL_MM)
            if int(j) != i and cur[int(j)] is not None and min_rect_sides(parts[int(j)])[0] > limit
        ]
        if not near:
            continue
        j = max(near, key=lambda k: parts[k].area)
        host = cur[j]
        if host is None:
            continue
        merged = shapely.union_all([host, sliver])
        if not isinstance(merged, Polygon):
            reach = SLIVER_CONTACT_TOL_MM
            bridge = sliver.buffer(reach, join_style="mitre").intersection(
                host.buffer(reach, join_style="mitre")
            )
            whole = shapely.union_all([merged, bridge])
            # окрестности пересекаются и в стороне от зазора: такие кусочки моста — не заливка
            keep = [
                g
                for g in shapely.get_parts(whole)
                if isinstance(g, Polygon) and g.intersection(merged).area > 0
            ]
            merged = keep[0] if len(keep) == 1 else whole
        if isinstance(merged, Polygon):
            cur[j], cur[i] = merged, None
    return [g for g in cur if g is not None]


def _axis(raw: RawPiece) -> tuple[list[list[Pt]], list[Polygon]]:
    """Оси конструкции и полигоны их участков; нет оси — средняя линия описанного прямоугольника."""
    parts = (
        raw.axis_parts if len(raw.axis_parts) == len(raw.axis) else [raw.polygon] * len(raw.axis)
    )
    kept = [
        (line, part)
        for line, part in zip(raw.axis, parts, strict=True)
        if len(line) >= MIN_AXIS_POINTS
    ]
    if not kept:
        rect = _rect_piece(raw.polygon)
        return rect.axis, rect.axis_parts
    return [line for line, _ in kept], [part for _, part in kept]


def _measure(raw: RawPiece, p: Params) -> float:
    poly = raw.polygon
    short, _, rect_area = min_rect_sides(poly)
    t_rect = rect_thickness(poly.area, poly.length)
    if rect_area > 0 and poly.area / rect_area >= p.num("rect_fill_ratio"):
        return t_rect
    if raw.widths:
        return float(np.median(raw.widths))
    return t_rect if t_rect > 0 else short


def _rect_side(
    poly: Polygon,
    t: float,
    nominals: tuple[float, ...],
    tol: float,
    p: Params,
    family: str,
    others: Blockers,
) -> float:
    """Толщина почти-прямоугольника по сторонам описанного прямоугольника.

    Толщина по площади и периметру занижена у зубчатого или надрезанного контура (периметр
    завышен) и может случайно лечь на чужой номинал (колонна 400 x 600 с надрезом — «350»): когда
    она расходится с короткой стороной описанного прямоугольника, сторона важнее. Номинала нет —
    измеренной считается сторона. Толщина по длинной стороне — только у обрубка (`_is_stub`).
    Не почти-прямоугольник — `t` как есть, кроме зубчатого (`_jagged_side`).
    """
    short, long_side, rect_area = min_rect_sides(poly)
    if short <= 0 or rect_area <= 0:
        return t
    fill = poly.area / rect_area
    if fill < p.num("rect_fill_ratio"):
        return _jagged_side(poly, t, (short, long_side), fill, nominals, tol, p)
    if abs(t - short) <= RECT_EXACT_TOL_MM:
        # точный прямоугольник: обе оценки совпадают, спорить не о чем
        if match_nominal(t, nominals, tol) is not None:
            return t
    elif match_nominal(short, nominals, tol) is not None:
        return short  # надрез или зубцы: сторона надёжнее площади и периметра
    elif match_nominal(t, nominals, tol) is not None:
        return t
    if _is_stub(poly, (short, long_side), nominals, tol, p, family, others):
        return long_side
    return short


def _is_stub(
    poly: Polygon,
    sides: tuple[float, float],
    nominals: tuple[float, ...],
    tol: float,
    p: Params,
    family: str,
    others: Blockers,
) -> bool:
    """Почти-прямоугольник короче своей толщины: толщина — длинная сторона.

    Длинная сторона совпадает с номиналом и не длиннее `stub_max_aspect` коротких, а короткая не
    похожа ни на один номинал общего списка (`off_legend_tolerance_mm`): кусок 100 x 200 при
    легенде 80/200 — перегородка 100, а не «стена 200». Дальше по виду:
    - монолит — колонна при любом прочтении сторон (длинная не больше `column_max_aspect`
      коротких): 500 x 412 — колонна с номиналом 500; 235 x 600 остаётся пилоном на проверке;
    - кладка — торец стены: одна длинная сторона прижата к другой конструкции не меньше чем на
      `stub_contact_share` своей длины, а короткие стороны (грани стены) свободны (обрубок стены
      200 длиной 156 мм между колонной и фасадом). Отдельно стоящий короткий кусок — не обрубок.
    """
    short, long_side = sides
    if match_nominal(long_side, nominals, tol) is None:
        return False
    if long_side > p.num("stub_max_aspect") * short:
        return False
    general = p.nums(f"nominals_{family}_mm")
    if match_nominal(short, general, p.num("off_legend_tolerance_mm")) is not None:
        return False
    if family == "monolith":
        return long_side <= p.num("column_max_aspect") * short
    return _end_contact(poly, others, p)


def _end_contact(poly: Polygon, others: Blockers, p: Params) -> bool:
    """Кусок прижат к чужой заливке одной длинной стороной, короткие стороны свободны."""
    rect = poly.minimum_rotated_rectangle
    if others.tree is None or not isinstance(rect, Polygon):
        return False
    c = list(rect.exterior.coords)[:4]
    sides = [LineString([c[i], c[(i + 1) % 4]]) for i in range(4)]
    tol = p.num("stub_contact_tol_mm")
    near = [others.polygons[int(i)] for i in others.tree.query(poly.buffer(tol))]
    # сам кусок (с запасом на шов разбиения) вычитается: остаются соседи по заливке и чужая заливка
    other = shapely.union_all(near).difference(poly.buffer(STUB_SELF_MARGIN_MM)) if near else None
    if other is None or other.is_empty:
        return False
    zone = other.buffer(tol)
    share = [s.intersection(zone).length / s.length if s.length > 0 else 0.0 for s in sides]
    order = sorted(range(4), key=lambda i: -sides[i].length)
    need = p.num("stub_contact_share")
    return max(share[i] for i in order[:2]) >= need and max(share[i] for i in order[2:]) <= 1 - need


def _jagged_side(
    poly: Polygon,
    t: float,
    sides: tuple[float, float],
    fill: float,
    nominals: tuple[float, ...],
    tol: float,
    p: Params,
) -> float:
    """Толщина зубчатого повёрнутого куска: средняя ширина по описанному прямоугольнику.

    Заливка повёрнутой стены, сведённая к ступенькам (подземный этаж, косые оси), заполняет
    описанный прямоугольник на `jagged_fill_min` … `rect_fill_ratio`: периметр завышен зубцами, и
    толщина по площади и периметру занижена (стена 400 — «277»), а короткая сторона завышена на
    высоту зубца. Средняя ширина — площадь / длинная сторона (= заполнение x короткая сторона) —
    берётся, только если ложится на номинал, а `t` номинала не даёт; иначе `t` как есть.
    Зубцы — когда периметр больше периметра описанного прямоугольника хотя бы в
    `jagged_perimeter_ratio` раз: у блока со срезанными углами (950 x 4800, заполнение 0,95)
    периметр меньше, и средняя ширина (905) толщиной не становится.
    """
    short, long_side = sides
    if fill < p.num("jagged_fill_min") or long_side <= 0:
        return t
    if poly.length < p.num("jagged_perimeter_ratio") * 2 * (short + long_side):
        return t
    if match_nominal(t, nominals, tol) is not None:
        return t
    mean = poly.area / long_side
    return mean if match_nominal(mean, nominals, tol) is not None else t


def _section(poly: Polygon, kind: str, p: Params) -> tuple[float, float] | None:
    """Габарит сечения монолита: колонна, пилон или прямоугольный блок не шире предела колонны.

    У таких конструкций площадь в плане точная и объём — площадь на высоту, даже когда сторона
    вне сетки номиналов (колонна 700 x 900, блок 950 мм). Стена — None.
    """
    short, long_side, rect_area = min_rect_sides(poly)
    if short <= 0 or rect_area <= 0:
        return None
    block = poly.area / rect_area >= p.num("rect_fill_ratio") and short <= p.num(
        "column_max_side_mm"
    )
    if kind in ("monolith_column", "monolith_pylon") or block:
        return (short, long_side)
    return None


def _monolith_kind(poly: Polygon, t: float, p: Params) -> str:
    """Вид монолита по длине оси: площадь / t² (для прямоугольника — long / short)."""
    aspect = poly.area / t**2 if t > 0 else math.inf
    if aspect <= p.num("column_max_aspect"):
        return "monolith_column"
    if aspect <= p.num("pylon_max_aspect"):
        return "monolith_pylon"
    return "monolith_wall"


def _column_too_large(poly: Polygon, p: Params) -> bool:
    """Монолит больше предела колонны: сторона описанного прямоугольника или площадь."""
    _, long_side, _ = min_rect_sides(poly)
    return long_side > p.num("column_max_side_mm") or poly.area > p.num("column_max_area_mm2")


def _too_large_issue(c: Construction, p: Params) -> Issue:
    _, long_side, _ = min_rect_sides(c.polygon)
    x0, y0, x1, y1 = c.polygon.bounds
    return Issue(
        "column_too_large",
        f"монолит {c.id}: сторона {long_side:.0f} мм, площадь {c.polygon.area / 1e6:.2f} м², "
        f"bbox [{x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}] — больше предела колонны "
        f"({p.num('column_max_side_mm'):.0f} мм, {p.num('column_max_area_mm2') / 1e6:g} м²): "
        "не колонна, вид monolith_wall, толщина не определена — проверить",
    )


def _small_column_side(poly: Polygon, p: Params) -> float | None:
    """Меньшая сторона описанного прямоугольника у малого не-прямоугольного монолита (Т-колонна).

    Площадь меньше `column_small_max_area_mm2`, обе стороны описанного прямоугольника не больше
    `column_small_max_side_mm`, заполнение прямоугольника ниже `rect_fill_ratio`; иначе — None.
    """
    short, long_side, rect_area = min_rect_sides(poly)
    if short <= 0 or rect_area <= 0:
        return None
    if poly.area / rect_area >= p.num("rect_fill_ratio"):
        return None
    if poly.area >= p.num("column_small_max_area_mm2"):
        return None
    if long_side > p.num("column_small_max_side_mm"):
        return None
    return short


def _stable_id(c: Construction) -> str:
    nominal = "check" if c.thickness_nominal is None else f"{c.thickness_nominal:g}"
    cx, cy = c.polygon.centroid.x, c.polygon.centroid.y
    area = round(c.polygon.area / 1000) * 1000
    key = f"{c.kind}|{nominal}|{round(cx / 10) * 10}|{round(cy / 10) * 10}|{area}"
    return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


KIND_SORT_ORDER = {"masonry": 0, "monolith_wall": 1, "monolith_pylon": 2, "monolith_column": 3}


def construction_sort_key(c: Construction) -> tuple[int, float, float, float]:
    """Порядок конструкций в выходе: вид, затем центр по y, x и площадь."""
    return (
        KIND_SORT_ORDER[c.kind],
        round(c.polygon.centroid.y, 1),
        round(c.polygon.centroid.x, 1),
        round(c.polygon.area, 1),
    )


def assign_ids(cons: list[Construction], taken: frozenset[str] = frozenset()) -> None:
    """Устойчивые id по виду, номиналу, центру и площади; повтор получает суффикс `-N`.

    `taken` — id, которые уже заняты (конструкции, добавленные по подсказкам проверяющего:
    прежние id не перенумеровываются).
    """
    used: dict[str, int] = {}
    for c in cons:
        base = _stable_id(c)
        n = used.get(base, 0)
        cand = base if n == 0 else f"{base}-{n + 1}"
        while cand in taken:
            n += 1
            cand = f"{base}-{n + 1}"
        used[base] = n + 1
        c.id = cand


def _layers_of(poly: Polygon, layers: dict[str, BaseGeometry]) -> list[str]:
    return sorted(name for name, geom in layers.items() if geom.intersection(poly).area > 1.0)


def _off_legend_nominal(raw: RawPiece, t: float, p: Params) -> float | None:
    """Номинал общего списка для стены, толщины которой нет в легенде листа; обрывок — None.

    Легенда листа перечисляет не все стены (наружные стены террас 250 мм при легенде 80/100/200):
    номинал принимается по измерению, когда это стена, а не обрывок, — измеренная толщина ложится
    на номинал общего списка в узком допуске `off_legend_tolerance_mm`, длина по оси не меньше
    `off_legend_min_aspect` толщин и ширины участка устойчивы (не меньше `off_legend_width_share`
    хорд в допуске). Иначе толщина остаётся на проверке: 65 мм при легенде 80 не становится «75»,
    блок 300 x 600 у окна — «кладкой 300».
    """
    tol = p.num("off_legend_tolerance_mm")
    nominal = match_nominal(t, p.nums("nominals_masonry_mm"), tol)
    if nominal is None or raw.polygon.area / t < p.num("off_legend_min_aspect") * t:
        return None
    if raw.widths:
        steady = sum(1 for w in raw.widths if abs(w - nominal) <= tol)
        if steady < p.num("off_legend_width_share") * len(raw.widths):
            return None
    return nominal


def _off_legend_issues(
    cons: list[Construction], legend: tuple[float, ...], p: Params
) -> list[Issue]:
    """Кладка с толщиной вне легенды листа: номинал принят по измерению либо не присвоен.

    Принятый по измерению номинал (`off_legend`) — предупреждение всегда. Кладка без номинала,
    чья толщина совпала бы с номиналом общего списка, — если таких кусков набралось на
    `legend_gap_min_area_mm2`: обрезки у примыканий остаются только со статусом `check`.
    """
    tol = p.num("tolerance_masonry_mm")
    min_area = p.num("legend_gap_min_area_mm2")
    known = ", ".join(f"{t:g}" for t in legend)
    taken: dict[float, list[Construction]] = {}
    groups: dict[float, list[Construction]] = {}
    for c in cons:
        if c.family != "masonry":
            continue
        if c.off_legend and c.thickness_nominal is not None:
            taken.setdefault(c.thickness_nominal, []).append(c)
        elif c.thickness_nominal is None:
            other = match_nominal(c.thickness_measured, p.nums("nominals_masonry_mm"), tol)
            if other is not None:
                groups.setdefault(other, []).append(c)
    out = [
        Issue(
            "thickness_not_in_legend",
            f"кладка {nominal:g} мм: {len(items)} шт., "
            f"{sum(c.polygon.area for c in items) / 1e6:.2f} м² — толщины нет в легенде листа "
            f"({known} мм), номинал принят по измерению — проверить",
        )
        for nominal, items in sorted(taken.items())
    ]
    out += [
        Issue(
            "thickness_not_in_legend",
            f"кладка {nominal:g} мм: {len(items)} шт., "
            f"{sum(c.polygon.area for c in items) / 1e6:.2f} м² — толщины нет в легенде листа "
            f"({known} мм), номинал не присвоен — проверить",
        )
        for nominal, items in sorted(groups.items())
        if sum(c.polygon.area for c in items) >= min_area
    ]
    return out


def _angle_deg(seg: tuple[Pt, Pt]) -> float:
    (x0, y0), (x1, y1) = seg
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0


def _upper_quarter(lengths: list[float]) -> float:
    """Длина, не короче которой штрихи, дающие четверть общей длины; `lengths` по возрастанию."""
    rest = sum(lengths) / 4
    for length in reversed(lengths):
        rest -= length
        if rest <= 0:
            return length
    return lengths[0]


def _parallel_lines(strokes: list[tuple[Pt, Pt]]) -> int:
    """Сколько разных линий среди штрихов одного направления: куски одной линии - одна линия."""
    if not strokes:
        return 0
    angle = math.radians(_angle_deg(max(strokes, key=lambda s: math.dist(*s))))
    nx, ny = -math.sin(angle), math.cos(angle)
    offsets = sorted(nx * (a[0] + b[0]) / 2 + ny * (a[1] + b[1]) / 2 for a, b in strokes)
    return 1 + sum(b - a > SAME_LINE_MM for a, b in pairwise(offsets))


def concrete_by_hatch(
    cons: list[Construction], strokes: list[tuple[Pt, Pt]], p: Params
) -> tuple[list[Construction], int, float]:
    """Кладка со штриховкой железобетона - монолит; конструкции, число переведённых, их площадь.

    Штрих железобетона (объект 346) - диагональ 45/135° через всю толщину стены; газобетон -
    точки, силикатная плита 80 мм - диагональ, но тоньше `concrete_hatch_min_wall_mm`. Переводится
    стена не тоньше этого предела, у которой не меньше `concrete_hatch_min_strokes` штрихов внутри,
    доля штрихов одного диагонального направления не меньше `concrete_hatch_diagonal_share` и
    верхняя четверть длин штриха не короче `concrete_hatch_span_ratio` толщины. Четверть берётся по
    числу штрихов или, если между сплошными линиями идёт штрихпунктир (его кусков больше, чем
    линий), по их общей длине - тогда сквозных линий нужно не меньше `concrete_hatch_min_through`:
    одна длинная черта среди точек - не штриховка. Вид монолита - по обычному правилу
    (`_monolith_kind`).
    Вызывается, только если в легенде листа есть железобетон: смысл штриховки задаёт легенда.
    """
    if not strokes:
        return cons, 0, 0.0
    lines = [LineString(s) for s in strokes]
    tree = shapely.STRtree(lines)
    min_wall = p.num("concrete_hatch_min_wall_mm")
    min_strokes = p.count("concrete_hatch_min_strokes")
    share = p.num("concrete_hatch_diagonal_share")
    span = p.num("concrete_hatch_span_ratio")
    min_through = p.count("concrete_hatch_min_through")
    tol = p.num("concrete_hatch_angle_tol_deg")
    nominals = p.nums("nominals_monolith_mm")
    mono_tol = p.num("tolerance_monolith_mm")
    out: list[Construction] = []
    moved, area = 0, 0.0
    for c in cons:
        if c.family != "masonry" or c.thickness_measured < min_wall:
            out.append(c)
            continue
        zone = c.polygon.buffer(1.0)
        inside = [
            strokes[i]
            for i in tree.query(c.polygon)
            if zone.contains(lines[i].interpolate(0.5, normalized=True))
        ]
        if len(inside) < min_strokes:
            out.append(c)
            continue
        # одно диагональное направление (штриховка железобетона), а не точки газобетона вразброс
        diagonal = max(
            ([s for s in inside if abs(_angle_deg(s) - angle) <= tol] for angle in (45.0, 135.0)),
            key=len,
        )
        lengths = sorted(math.dist(*s) for s in inside)
        through = span * c.thickness_measured
        # верхняя четверть длин: штрих обрезан у торцов и проёмов, но часть идёт через всю стену
        spans = lengths[(3 * len(lengths)) // 4] >= through or (
            _upper_quarter(lengths) >= through
            and _parallel_lines([s for s in diagonal if math.dist(*s) >= through]) >= min_through
        )
        if len(diagonal) < share * len(inside) or not spans:
            out.append(c)
            continue
        kind = _monolith_kind(c.polygon, c.thickness_measured, p)
        out.append(
            replace(
                c,
                kind=kind,
                family="monolith",
                thickness_nominal=match_nominal(c.thickness_measured, nominals, mono_tol),
                section=_section(c.polygon, kind, p),
                off_legend=False,
            )
        )
        moved += 1
        area += c.polygon.area
    return out, moved, area


def build_constructions(
    fill: Fill,
    layers: dict[str, dict[str, BaseGeometry]],
    p: Params,
    issues: list[Issue] | None = None,
    legend_masonry: tuple[float, ...] = (),
    concrete_strokes: list[tuple[Pt, Pt]] | None = None,
) -> list[Construction]:
    """Конструкции по обоим видам; `layers[family]` — геометрия слоёв для source_layers.

    Кусок, который не триангулируется (`MeshError`), пропускается с предупреждением в `issues`:
    лист не падает целиком из-за одной заливки.

    `legend_masonry` — толщины кладки из легенды листа: номинал кладки подбирается только из них;
    пусто (легенды нет или толщин в ней нет) — из общего списка `nominals_masonry_mm`.
    Монолит больше предела колонны остаётся `monolith_wall` без номинала (`column_too_large`).

    `concrete_strokes` - штрихи штриховки кладки, когда в легенде листа есть железобетон: кладка с
    его штриховкой переводится в монолит (`concrete_by_hatch`, объект 346).
    """
    out: list[Construction] = []
    too_large: list[Construction] = []
    min_area = p.num("min_construction_area_mm2")
    # монолит рядом с кладкой: по нему узнаётся остаток стены вдоль колонны (cat._merge_fragments)
    monolith = Blockers.of(fill.polygons["monolith"])
    # вся заливка: по ней узнаётся торец стены у обрубка (`_is_stub`)
    every = Blockers.of([*fill.polygons["masonry"], *fill.polygons["monolith"]])
    for family in ("masonry", "monolith"):
        nominals = p.nums(f"nominals_{family}_mm")
        if family == "masonry" and legend_masonry:
            nominals = tuple(sorted(legend_masonry))
        tol = p.num(f"tolerance_{family}_mm")
        comps = fill.polygons[family]
        if family == "monolith":
            comps = _attach_slivers(comps, p)
        for comp in comps:
            _, _, rect_area = min_rect_sides(comp)
            whole = (
                not comp.interiors
                and rect_area > 0
                and comp.area / rect_area >= p.num("rect_fill_ratio")
            )
            # малый не-прямоугольный монолит (Т-, Г-образная колонна) — одна колонна без разбиения
            if whole or (family == "monolith" and _small_column_side(comp, p) is not None):
                pieces = [_rect_piece(comp)]
            else:
                try:
                    pieces = decompose(
                        comp, nominals, tol, p, monolith if family == "masonry" else None
                    )
                except MeshError as exc:
                    if issues is not None:
                        c = comp.representative_point()
                        issues.append(
                            Issue(
                                "fill_not_triangulated",
                                f"кусок заливки ({family}, {comp.area / 1e6:.2f} м², точка "
                                f"{c.x:.0f}; {c.y:.0f}) не разбит на конструкции: {exc}",
                            )
                        )
                    continue
            for piece in pieces:
                raw = _outline(piece, p)
                t = _measure(raw, p)
                if t <= 0 or raw.polygon.area < min_area:
                    continue  # обрывок штриховки: конструкцией не считается
                t = _rect_side(raw.polygon, t, nominals, tol, p, family, every)
                kind = family if family == "masonry" else _monolith_kind(raw.polygon, t, p)
                if family == "monolith":
                    side = _small_column_side(raw.polygon, p)
                    if side is not None:
                        # Т-образная колонна: толщина — меньшая сторона описанного прямоугольника
                        kind, t = "monolith_column", side
                oversize = kind == "monolith_column" and _column_too_large(raw.polygon, p)
                axis, axis_parts = _axis(raw)
                nominal = None if oversize else match_nominal(t, nominals, tol)
                off_legend = False
                if nominal is None and family == "masonry" and legend_masonry:
                    nominal = _off_legend_nominal(raw, t, p)
                    off_legend = nominal is not None
                con = Construction(
                    id="",
                    # блок больше предела колонны: вид — общий монолит, толщина на проверку
                    kind="monolith_wall" if oversize else kind,
                    family=family,
                    polygon=raw.polygon,
                    axis=axis,
                    thickness_measured=t,
                    thickness_nominal=nominal,
                    length_axis=raw.polygon.area / t,
                    source_layers=_layers_of(raw.polygon, layers[family]),
                    axis_parts=axis_parts,
                    section=(
                        None if family != "monolith" or oversize else _section(raw.polygon, kind, p)
                    ),
                    off_legend=off_legend,
                )
                out.append(con)
                if oversize:
                    too_large.append(con)
    if concrete_strokes:
        out, moved, moved_area = concrete_by_hatch(out, concrete_strokes, p)
        if moved and issues is not None:
            issues.append(
                Issue(
                    "masonry_concrete_hatch",
                    f"кладка со штриховкой железобетона по легенде листа переведена в монолит: "
                    f"{moved} шт., {moved_area / 1e6:.2f} м² — проверить",
                )
            )
    out.sort(key=construction_sort_key)
    assign_ids(out)
    if issues is not None:
        issues.extend(_too_large_issue(c, p) for c in too_large)
        if legend_masonry:
            issues.extend(_off_legend_issues(out, tuple(sorted(legend_masonry)), p))
    return out


AI_REJECT_THIN = "thin"
AI_REJECT_ISOLATED = "isolated"
HINT_REJECT_NOT_IN_LEGEND = "hint_not_in_legend"


@dataclass(frozen=True)
class AiSplit:
    """Кладка по классу ИИ: остаток и отбракованное с причиной."""

    kept: list[Construction]
    rejected: list[tuple[Construction, str]]


def split_ai_rejected(
    cons: list[Construction],
    frames: list[Construction],
    ai_union: BaseGeometry,
    p: Params,
    hint_union: BaseGeometry | None = None,
    legend_nominals: tuple[float, ...] = (),
) -> AiSplit:
    """Отбраковка кладки, принятой только по классу подписи штриховки ИИ (слой движка 2026.11.30).

    Кандидат - конструкция кладки, у которой не меньше `ai_share_min` площади лежит на слое класса
    ИИ. Отбраковывается только кандидат без номинала толщины: тоньше `ai_min_thickness_mm`
    (`thin`) либо толщиной `ai_isolated_thickness_min_mm`..`ai_isolated_thickness_max_mm`,
    у которого зазор до любой другой конструкции (монолит, каркасные перегородки, прочие
    кандидаты, кроме отбракованных как тонкие) больше `ai_contact_mm` (`isolated`). Один проход:
    отбракованные как «изолированные» соседей по контакту не лишают. Кладка с номиналом и
    кладка без номинала вне этих условий остаются; без слоя класса ИИ результат не меняется.

    v1.31: конструкция, у которой не меньше `hint_share_min` площади лежит на слое подсказки
    правщика (`hint_union`), при найденной легенде кладки (`legend_nominals` непусто) и без
    номинала толщины - `hint_not_in_legend` (остекление и парапеты 110 мм из пар линий). Без
    легенды такая кладка остаётся. Слой подсказки на «изолированность» не влияет: отбракованные им
    не считаются соседями.
    """
    hint_empty = hint_union is None or hint_union.is_empty or not legend_nominals
    if ai_union.is_empty and hint_empty:
        return AiSplit(list(cons), [])
    reasons: dict[int, str] = {}
    if hint_union is not None and not hint_empty:
        hint_share = p.num("hint_share_min")
        for c in cons:
            if (
                c.kind == "masonry"
                and c.thickness_nominal is None
                and c.polygon.area > 0
                and hint_union.intersection(c.polygon).area / c.polygon.area >= hint_share
            ):
                reasons[id(c)] = HINT_REJECT_NOT_IN_LEGEND
    candidates: list[Construction] = []
    if not ai_union.is_empty:
        share_min = p.num("ai_share_min")
        candidates = [
            c
            for c in cons
            if c.kind == "masonry"
            and id(c) not in reasons
            and c.polygon.area > 0
            and ai_union.intersection(c.polygon).area / c.polygon.area >= share_min
        ]
    if candidates:
        min_thickness = p.num("ai_min_thickness_mm")
        contact = p.num("ai_contact_mm")
        iso_min = p.num("ai_isolated_thickness_min_mm")
        iso_max = p.num("ai_isolated_thickness_max_mm")
        # ключ - идентичность объекта: id конструкций и каркасных перегородок могут совпасть
        for c in candidates:
            if c.thickness_nominal is None and c.thickness_measured < min_thickness:
                reasons[id(c)] = AI_REJECT_THIN
        others = [c for c in (*cons, *frames) if id(c) not in reasons]
        tree = STRtree([c.polygon for c in others])
        for c in candidates:
            if id(c) in reasons or c.thickness_nominal is not None:
                continue
            if not iso_min <= c.thickness_measured <= iso_max:
                continue
            near = (
                others[int(i)]
                for i in tree.query(c.polygon.buffer(contact))
                if others[int(i)] is not c
            )
            if not any(o.polygon.distance(c.polygon) <= contact for o in near):
                reasons[id(c)] = AI_REJECT_ISOLATED
    kept = [c for c in cons if id(c) not in reasons]
    rejected = [(c, reasons[id(c)]) for c in cons if id(c) in reasons]
    return AiSplit(kept, rejected)
