"""Линейные схемы несущих конструкций с осями «корпус/ось». Только кандидаты."""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from pathlib import Path

import pymupdf
from shapely import union_all
from shapely.errors import ShapelyError
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from cad_monolith import joint_grid, page_cache
from cad_monolith.axes import Axes, DashTracks, Window, Word, snap_axes, words
from cad_monolith.axis_markers import (
    Bubble,
    Evidence,
    Marks,
    _periodic,
    circles,
    crossing_dashes,
    refine,
    region_marks,
)
from cad_monolith.context import Ctx
from cad_monolith.elements import SLAB, SLAB_HOLE, El
from cad_monolith.geom import polygons_of
from cad_monolith.hatch_family import HatchStyle, family_style, leading_style
from cad_monolith.hatch_voids import OPENING
from cad_monolith.labelled_plates import drawn_edge, plates, roof
from cad_monolith.opening_marks import (
    Stroke,
    is_pit,
    label_leads,
    level_labels,
    shaft_marks,
    stair_runs,
)
from cad_monolith.params import Params
from cad_monolith.plan_masks import Fragment, Layers, MaskProfile, separate
from cad_monolith.prefix_grid import (
    _inside,
    closed_ring,
    cyrillic_axis,
    isolate_prefix,
    joined,
    plan_grids,
    polygon_marks,
    prefix_grid,
)
from cad_monolith.scale import load_scale
from cad_monolith.second_grid import PRIMES, nodes, segments
from cad_monolith.stroke_contacts import longest_gap, peel_outline, round_contacts
from cad_monolith.vertical import run_hatch

_SCHEME = re.compile(r"\bсхема\s+расположения\s+несущих\s+конструкций\b", re.I)
_PLAN = re.compile(r"\bплан\s+несущих\s+конструкций\b", re.I)
TITLE = re.compile(f"{_SCHEME.pattern}|{_PLAN.pattern}", re.I)
_DOT = re.compile(r"([0-9]{1,3})\.([А-Я]|[1-9][0-9]?)")


def roof_floor_conflict(text: str) -> bool:
    # В PDF жирный заголовок бывает записан дважды с разрывом после каждого слова.
    normalized = re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", text.casefold())
    return bool(
        re.search(r"\bплан\s+несущих\s+конструкций\s+кровли\b", normalized)
        and re.search(r"\bплан\s+несущих\s+конструкций\s+\d+\s*(?:-го)?\s*этажа\b",
                      normalized)
    )


def _dot_words(ws: list[Word]) -> list[Word]:
    """Временная запись для prefix_grid. Дробные числа без ряда букв не подходят."""
    groups: dict[str, set[str]] = defaultdict(set)
    result: list[Word] = []
    for x0, y0, x1, y1, name in ws:
        if match := _DOT.fullmatch(name):
            groups[match[1]].add(match[2])
            result.append((x0, y0, x1, y1, name.replace(".", "/")))
    # Марка разреза «3.1» — тоже число с точкой, но ряда букв у неё нет. Буквы другого корпуса
    # означают второй план.
    lettered = [name for name, labels in groups.items() if any(s.isalpha() for s in labels)]
    if len(lettered) != 1:
        return []
    labels = groups[lettered[0]]
    if sum(s.isdigit() for s in labels) < 4 or sum(s.isalpha() for s in labels) < 4:
        return []
    return [w for w in result if w[4].startswith(f"{lettered[0]}/")]


def _dot_rings(paths: Sequence[Mapping[str, object]]) -> list[Bubble]:
    rings = circles(paths)
    for path in paths:
        items, rect = path.get("items"), path.get("rect")
        if (path.get("type") != "s" or not isinstance(rect, pymupdf.Rect)
                or not isinstance(items, list) or not 12 <= len(items) <= 128
                or any(item[0] != "l" for item in items)):
            continue
        ring = Bubble((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2, rect.width / 2)
        if closed_ring(ring, (((a.x, a.y), (b.x, b.y)) for _, a, b in items)):
            rings.append(ring)
    return rings


def _second_building(ws: list[Word], own: list[Word], rings: list[Bubble], clip: Window) -> bool:
    """Рядом стоит план другого корпуса, буквы которого не прочитаны.

    Марка разреза «3.1» пишется без кружка; числа чужого корпуса в кружках — его ряд осей.
    """
    names = {w[4].replace("/", ".") for w in own}
    other = [w for w in ws if _DOT.fullmatch(w[4]) and w[4] not in names]
    return len(joint_grid.ringed(other, rings, clip)) >= 2


def _dot_marks(paths: Sequence[Mapping[str, object]], ws: list[Word], clip: Window) -> Marks:
    return region_marks(ws, _dot_rings(paths), clip)


def is_line_plan(page: pymupdf.Page) -> bool:
    # Исключить оглавления со списком названий, но без марок двух направлений.
    if not TITLE.search(page_cache.text(page)):
        return False
    ws = words(page)
    if not _SCHEME.search(page_cache.text(page)):
        return bool(_dot_words(ws) or joint_grid.dotted(ws))
    labels = {w[4] for w in ws}
    return (
        sum(bool(re.fullmatch(r"\d+/[А-ЯA-Z]", s)) for s in labels) >= 3
        and sum(bool(re.fullmatch(r"\d+/\d+", s)) for s in labels) >= 3
    )


@dataclass(frozen=True)
class Plan:
    axes: Axes
    clip: Window
    net: Window
    window: Window
    style: HatchStyle | None = None
    peers: tuple[int, ...] = ()
    tilt: float | None = None


type Snapped = tuple[dict[int, float], dict[str, float]]


def _snap(
    grid: Axes, marks: Marks, clip: Window, paths: list[page_cache.Record], p: Params,
    *, short_axes: bool = True, exact: bool = False,
) -> tuple[Snapped, set[str]]:
    """Положение осей и марки, у которых есть своя линия.

    exact — сверить с центром марки и неокруглённое положение линии.
    """
    matched: set[str] = set()
    tracks: DashTracks = {}
    x, y = snap_axes(grid, paths, p, clip_pt=clip, matched=matched, tracks=tracks)
    refine(grid, Evidence(marks), x, y, p, matched, tracks)
    if not short_axes:
        return (x, y), matched
    # Порог суммы штрихов в snap_axes рассчитан на большой лист: короткую ось подтверждает
    # цепочка через всю сетку точно по центру марки.
    resolution = 1/p.num("axis_snap_round_div")
    axes = [(grid.digit_label(n), v, True) for n, v in x.items()]
    axes += [(grid.letter_label(ch), v, False) for ch, v in y.items()]
    for label, center, digit in axes:
        horizontal = digit == (grid.rotation_deg == 90)
        own = [b.y if horizontal else b.x for b in marks.get(label, [])]
        if label in matched or len(own) != 1 or own[0] != center:
            continue
        cross = list((grid.y_by_let if digit else grid.x_by_num).values())
        extent = min(cross), max(cross)
        chain = any(h == horizontal and abs(pos-center) <= resolution
                    and crossing_dashes(segments, resolution, extent)
                    for (h, pos, _), segments in tracks.items())
        if chain or (exact and _own_line(paths, center, extent, clip, p, resolution,
                                         horizontal=horizontal)):
            matched.add(label)
    return (x, y), matched


def _own_line(
    paths: list[page_cache.Record], center: float, extent: tuple[float, float], clip: Window,
    p: Params, resolution: float, *, horizontal: bool,
) -> bool:
    """Линия оси по неокруглённым концам штрихов; доказательства те же, что у `snap_axes`.

    Координаты чертежа печатаются с шагом до 1/300 дюйма (0,24 pt). Округление линии ещё на
    1/8 pt уводит свою ось за допуск, хотя сама линия стоит от центра марки в его пределах.
    """
    pen, least = p.num("axis_snap_pen_max"), p.num("axis_snap_min_len_pt")
    straight = p.num("axis_snap_straight_tol_pt")
    lo, hi = (clip[0], clip[2]) if horizontal else (clip[1], clip[3])
    dashes: set[tuple[float, float]] = set()
    for path in paths:
        if path["type"] != "s" or path["width"] > pen:
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            (a, u), (b, v) = (
                (q.y, q.x) if horizontal else (q.x, q.y) for q in (item[1], item[2])
            )
            if abs(a-b) >= straight or abs(a-center) > resolution:
                continue
            start, end = max(min(u, v), lo), min(max(u, v), hi)
            if end-start >= least:
                dashes.add((round(start, 2), round(end-start, 2)))
    return (sum(length for _, length in dashes) > p.num("axis_snap_total_min_pt")
            or crossing_dashes(dashes, resolution, extent) or _periodic(dashes, resolution, extent))


def _confirmed(grid: Axes, marks: Marks, matched: set[str]) -> bool:
    labels = set(grid.x_labels.values()) | set(grid.y_labels.values())
    return labels == matched == set(marks) and all(len(rings) == 1 for rings in marks.values())


def _one_plan(
    grids: Sequence[tuple[Axes, Marks, Window]], paths: list[page_cache.Record], p: Params,
    *, exact: bool = False,
) -> tuple[Axes, Window, Snapped] | None:
    """Единственная сетка с линиями у всех марок.

    Отброшенная сетка обязана быть заведомо не планом: в одном из направлений ни у одной её
    марки нет линии. Частично подтверждённый соперник или сетка с посторонней маркой внутри —
    это второй вид, поэтому отказ.
    """
    found: list[tuple[Axes, Window, Snapped]] = []
    for grid, local, clip in grids:
        snapped, matched = _snap(grid, local, clip, paths, p, exact=exact)
        if _confirmed(grid, local, matched):
            found.append((grid, clip, snapped))
        elif (matched.intersection(grid.x_labels.values())
                and matched.intersection(grid.y_labels.values())):
            return None
    return found[0] if len(found) == 1 else None


# Ось, начерченная только от марки до здания: длина цепочки и наибольший разрыв штрихов, pt.
_STUB_PT = 100.0
_STUB_GAP_PT = 20.0
# Начало линии от обода марки, pt.
_STUB_START_PT = 2.0


def _stub(
    ring: Bubble, horizontal: bool, inward: int, tracks: DashTracks, resolution: float,
) -> bool:
    """Своя линия марки: начинается на её ободе, идёт через центр внутрь плана."""
    center, along = (ring.y, ring.x) if horizontal else (ring.x, ring.y)
    for (h, pos, _), dashes in tracks.items():
        if h != horizontal or abs(pos-center) > resolution:
            continue
        steps = sorted(
            (a-along, a+n-along) if inward > 0 else (along-a-n, along-a) for a, n in dashes
        )
        steps = [q for q in steps if q[0] > 0]
        if not steps or abs(steps[0][0]-ring.radius) > _STUB_START_PT:
            continue
        end = steps[0][1]
        for a, b in steps[1:]:
            if a-end > _STUB_GAP_PT:
                break
            end = max(end, b)
        if end-steps[0][0] >= _STUB_PT:
            return True
    return False


def _short_lines_plan(
    marks: Marks, paths: list[page_cache.Record], p: Params,
) -> tuple[Axes, Window, Snapped] | None:
    """Единственная сетка, где у каждой марки есть своя линия, хотя бы короткая.

    Запасной путь: обычные правила листа уже отказали. Линия на ободе марки доказывает ось,
    но не доказывает, что план на листе один, поэтому вторая такая сетка — отказ. Отказ и тогда,
    когда у другой сетки свои линии есть в обоих направлениях: это непрочитанный план.
    """
    resolution = 1/p.num("axis_snap_round_div")
    found: list[tuple[Axes, Window, Snapped]] = []
    rest: list[tuple[Axes, set[str]]] = []
    for grid, local, clip in plan_grids(marks, p, two_sides=True):
        matched: set[str] = set()
        tracks: DashTracks = {}
        x, y = snap_axes(grid, paths, p, clip_pt=clip, matched=matched, tracks=tracks)
        refine(grid, Evidence(local), x, y, p, matched, tracks)
        middle_x = sum(grid.x_by_num.values())/len(grid.x_by_num)
        middle_y = sum(grid.y_by_let.values())/len(grid.y_by_let)
        axes = [(grid.digit_label(n), v, True, middle_y) for n, v in grid.x_by_num.items()]
        axes += [(grid.letter_label(ch), v, False, middle_x) for ch, v in grid.y_by_let.items()]
        for label, center, digit, middle in axes:
            horizontal = digit == (grid.rotation_deg == 90)
            for ring in local.get(label, []):
                place, along = (ring.y, ring.x) if horizontal else (ring.x, ring.y)
                if (label not in matched and place == center
                        and _stub(ring, horizontal, 1 if middle > along else -1, tracks,
                                  resolution)):
                    matched.add(label)
        # Вспомогательная ось «9/1″» своего ряда не образует: второй план она не выдаёт.
        main = {label: rings for label, rings in local.items() if label[-1] not in PRIMES}
        if _confirmed(grid, main, matched):
            found.append((grid, clip, (x, y)))
        elif (matched.intersection(grid.x_labels.values())
                and matched.intersection(grid.y_labels.values())):
            rest.append((grid, matched))
    if len(found) != 1:
        return None
    own = _places(found[0][0], None)
    return None if any(not _places(grid, seen) <= own for grid, seen in rest) else found[0]


def _several(
    marks: Marks, paths: list[page_cache.Record], p: Params, *, unread: list[Axes] | None = None,
) -> list[tuple[Axes, Window, Snapped]]:
    """Сетки нескольких планов листа, у каждой своя линия под каждой маркой.

    Перебор складывает и ряды разных планов. Такая сетка отброшена, только если все её
    подтверждённые марки уже принадлежат принятым планам; иначе на листе есть план, который
    не прочитан, и молча терять его нельзя. С `unread` прочитанные планы возвращаются и тогда,
    а сетки непрочитанных складываются в этот список.
    """
    found: list[tuple[Axes, Window, Snapped]] = []
    rest: list[tuple[Axes, set[str]]] = []
    for grid, local, clip in plan_grids(marks, p):
        snapped, matched = _snap(grid, local, clip, paths, p)
        if _confirmed(grid, local, matched):
            found.append((grid, clip, snapped))
        elif (matched.intersection(grid.x_labels.values())
                and matched.intersection(grid.y_labels.values())):
            rest.append((grid, matched))
    nets = [_net(grid, snapped) for grid, _, snapped in found]
    if any(box(*a).intersects(box(*b)) for a, b in combinations(nets, 2)):
        return []
    own = {place for grid, _, _ in found for place in _places(grid, None)}
    lost = [grid for grid, matched in rest if not _places(grid, matched) <= own]
    if unread is not None:
        unread.extend(lost)
    elif lost:
        return []
    return sorted(found, key=lambda item: item[1])


def _places(grid: Axes, labels: set[str] | None) -> set[tuple[str, float]]:
    """Марки сетки с их местом вдоль ряда."""
    pairs = [(grid.digit_label(n), v) for n, v in grid.x_by_num.items()]
    pairs += [(grid.letter_label(ch), v) for ch, v in grid.y_by_let.items()]
    return {(name, v) for name, v in pairs if labels is None or name in labels}


def _net(grid: Axes, snapped: Snapped) -> Window:
    xs, ys = list(snapped[0].values()), list(snapped[1].values())
    if grid.rotation_deg == 90:
        xs, ys = ys, xs
    return min(xs), min(ys), max(xs), max(ys)


def locate_views(
    page: pymupdf.Page, p: Params, *, unread: list[Axes] | None = None,
) -> list[Plan]:
    """Планы листа, на котором их несколько; у листа с одним планом список пуст.

    Непрочитанный план отменяет все; со списком `unread` он попадает туда, а прочитанные остаются.
    """
    if not _SCHEME.search(page_cache.text(page)):
        return []
    paths = page_cache.drawings(page, extended=True)
    rect = page.rect * page.derotation_matrix
    ws = [(*w[:4], cyrillic_axis(w[4])) for w in joined(words(page))]
    marks = polygon_marks(paths, ws, (rect.x0, rect.y0, rect.x1, rect.y1))
    found = _several(marks, paths, p, unread=unread)
    return [_plan(rect, *item) for item in found] if len(found) > 1 or unread else []


def _plan(
    rect: pymupdf.Rect, grid: Axes, clip: Window, snapped: Snapped,
    second: tuple[list[tuple[float, float]], float] | None = None,
) -> Plan:
    net = _net(grid, snapped)
    if second:
        # Здание продолжается второй сеткой: область осей накрывает и её узлы.
        net = MultiPoint([net[:2], net[2:], *second[0]]).bounds
    # Окно для поиска штриховки. Периметр плиты им не обрезается.
    win = (
        max(rect.x0, net[0] - 28),
        max(rect.y0, net[1] - 28),
        min(rect.x1, net[2] + 28),
        min(rect.y1, net[3] + 28),
    )
    return Plan(replace(grid, x_by_num=snapped[0], y_by_let=snapped[1]), clip, net, win,
                tilt=second[1] if second else None)


# Число размера стоит над своей линией: высота строки с просветом.
_DIMENSION_ROW_PT = 16.0


def _reach(spans: list[tuple[float, float]], lo: float, hi: float) -> tuple[float, float]:
    """Концы штрихпунктира, который без разрыва больше обычного идёт через [lo, hi]."""
    for a, b in sorted(spans):
        if lo - _STUB_GAP_PT <= b and a <= hi + _STUB_GAP_PT:
            hi = max(hi, b)
    for a, b in sorted(spans, key=lambda s: -s[1]):
        if b >= lo - _STUB_GAP_PT and a <= hi:
            lo = min(lo, a)
    return lo, hi


def _axis_field(
    paths: list[page_cache.Record], grid: Axes, snapped: Snapped, clip: Window, sheet: Window,
    p: Params,
) -> Window:
    """Окно плана до концов его осевых линий: на них нанесены размеры между осями.

    Со стороны без марок окно по маркам кончается у крайней оси и теряет цепочку размеров.
    """
    pen, straight = p.num("axis_snap_pen_max"), p.num("axis_snap_straight_tol_pt")
    near = 2/p.num("axis_snap_round_div")
    net = _net(grid, snapped)
    centers = [list(values.values()) for values in snapped]
    if grid.rotation_deg == 90:
        centers.reverse()
    spans: dict[tuple[bool, float], list[tuple[float, float]]] = defaultdict(list)
    for path in paths:
        if path["type"] != "s" or path["width"] > pen:
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1], item[2]
            for upright, across, ends in ((True, (a.x, b.x), (a.y, b.y)),
                                          (False, (a.y, b.y), (a.x, b.x))):
                if abs(across[0]-across[1]) < straight:
                    for center in centers[0 if upright else 1]:
                        if abs(across[0]-center) <= near:
                            spans[upright, center].append((min(ends), max(ends)))
    x0, y0, x1, y1 = clip
    for (upright, _), found in spans.items():
        lo, hi = _reach(found, *((net[1], net[3]) if upright else (net[0], net[2])))
        if upright:
            y0, y1 = min(y0, lo-_DIMENSION_ROW_PT), max(y1, hi+_DIMENSION_ROW_PT)
        else:
            x0, x1 = min(x0, lo-_DIMENSION_ROW_PT), max(x1, hi+_DIMENSION_ROW_PT)
    return max(x0, sheet[0]), max(y0, sheet[1]), min(x1, sheet[2]), min(y1, sheet[3])


def locate(page: pymupdf.Page, p: Params) -> Plan | None:
    paths = page_cache.drawings(page, extended=True)
    rect = page.rect * page.derotation_matrix
    clip = (rect.x0, rect.y0, rect.x1, rect.y1)
    scheme = bool(_SCHEME.search(page_cache.text(page)))
    ws = words(page)
    dotted = [] if scheme else _dot_words(ws)
    if not scheme:
        rings = _dot_rings(paths)
        shared = [] if dotted else joint_grid.dotted(ws)
        if _second_building(ws, dotted or shared, rings, clip):
            return None
    if not dotted and not scheme:
        joint = joint_grid.ringed(shared, rings, clip)
        joined_plan = _one_plan(joint_grid.grids(joint), paths, p, exact=True)
        if not joined_plan:
            return None
        grid, area, snapped = joined_plan
        return _plan(rect, grid, _axis_field(paths, grid, snapped, area, clip, p), snapped)
    if dotted:
        marks = _dot_marks(paths, dotted, clip)
    else:
        plain = [(*w[:4], cyrillic_axis(w[4])) for w in joined(ws)]
        marks = polygon_marks(paths, plain, clip)
    whole = prefix_grid(marks, p)
    single = (whole, marks, clip) if whole else None if dotted else isolate_prefix(marks, p)
    result: tuple[Axes, Window, Snapped] | None = None
    second: tuple[list[tuple[float, float]], float] | None = None
    if single:
        grid, local, area = single
        # На марках вида 7.1 подтверждение коротких осей не измерялось.
        snapped, matched = _snap(grid, local, area, paths, p, short_axes=not dotted)
        if _confirmed(grid, local, matched):
            if dotted:
                # Масштаб, напечатанный у сечения, к плану не относится.
                area = _inside(grid, marks)[1]
            result = grid, area, snapped
    if not result and dotted:
        # Сечение повторяет марки корпуса на том же листе: берётся ряд, стоящий у плана.
        result = _one_plan(plan_grids(marks, p), paths, p, exact=True)
    elif not result:
        result = _one_plan(plan_grids(marks, p), paths, p)
        if not result and not _several(marks, paths, p):
            result = _short_lines_plan(marks, paths, p)
            if result:
                building = next(iter(result[0].x_labels.values())).rpartition("/")[0]
                second = nodes(marks, f"{building}/", segments(paths))
    if not result:
        return None
    grid, clip, (x, y) = result
    if dotted:
        clip = _axis_field(paths, grid, (x, y), clip, tuple(rect), p)
        grid = replace(grid,
                       x_labels={n: s.replace("/", ".") for n, s in grid.x_labels.items()},
                       y_labels={n: s.replace("/", ".") for n, s in grid.y_labels.items()})
    return _plan(rect, grid, clip, (x, y), second)


def prepare(
    doc: pymupdf.Document, pages: Sequence[int], params: Params, scales: Mapping[int, Path]
) -> dict[int, Plan | None]:
    plans: dict[int, Plan | None] = {}
    votes: dict[tuple[int, int, str | None, bool], dict[int, HatchStyle | None]] = defaultdict(dict)
    for n in pages:
        page = doc[n - 1]
        if not is_line_plan(page):
            continue
        plans[n] = None
        try:
            plan = locate(page, params)
            if not plan:
                continue
            plans[n] = plan
            scale = load_scale(scales.get(n), params)
            if scale.confirmed:
                dotted = any("." in name for name in plan.axes.x_labels.values())
                key = (page.rotation, plan.axes.rotation_deg, plan.axes.building_suffix, dotted)
                ctx = Ctx(
                    page, params, page_cache.drawings(page), plan.window, scale.mm_per_pt, None
                )
                votes[key][n] = leading_style(ctx, plan.tilt)
        except (ArithmeticError, LookupError, RuntimeError, ValueError, ShapelyError):
            plans[n] = None
    for family in votes.values():
        for n in family:
            style, refs = family_style(family, n)
            candidate = plans[n]
            if candidate:
                plans[n] = replace(candidate, style=style, peers=tuple(refs))
    return plans


# Соседний корпус подложен светло-серым 0,75. Свои линии — до 0,31, изредка 0,4–0,67.
# Серым бывает и сторона своей шахты, поэтому подложка отделяется только для внешнего контура.
_UNDERLAY_GRAY = 0.7
# Доля контура, которую может замкнуть подложка: на верном контуре 0,02, на захвате соседа 0,7.
_UNDERLAY_SHARE = 0.05
# Самый длинный участок подложки подряд: на верном контуре 5,76 м.
_UNDERLAY_MAX_MM = 6000.0


def strokes_of(ctx: Ctx, *, underlay: bool | None = None) -> list[Stroke]:
    """Сплошные линии листа: все, без подложки (False) или только подложка (True)."""
    result: list[Stroke] = []
    for path in ctx.drawings:
        if path["type"] != "s" or path.get("dashes") != "[] 0":
            continue
        gray = min(path.get("color") or (0.0,)) > _UNDERLAY_GRAY
        if underlay is not None and gray != underlay:
            continue
        for item in path["items"]:
            if item[0] == "l":
                pts = item[1:3]
            elif item[0] == "qu":
                q = item[1]
                pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
            elif item[0] == "re":
                r = item[1]
                pts = [r.tl, r.tr, r.br, r.bl, r.tl]
            else:
                continue
            for a, b in pairwise(pts):
                if a != b:
                    result.append(((a.x, a.y), (b.x, b.y), round(path["width"], 2)))
    return result


# Точность узлов сетки, pt: контур обязан совпасть хотя бы при трёх значениях.
_STEPS = (0.12, 0.24, 0.36, 0.48)
# Плита к окну осей: подземные листы с выпуском за оси до 1,19, остальные до 1,04, рамка от 2,25.
_MAX_WINDOW_SHARE = 1.2
# Просвет толстой линии, закрытый средней: на принятых дугах до 132 мм, у неясных краёв от 2 м.
_MAX_GAP_MM = 150.0


def _slab_shape(cover: BaseGeometry, window: Polygon) -> Polygon | None:
    outer = union_all(
        [
            Polygon(g.exterior)
            for g in polygons_of(cover)
            if g.area >= 0.02 * window.area and g.intersection(window).area >= 0.8 * g.area
        ]
    )
    if (
        isinstance(outer, Polygon)
        and outer.is_valid
        and 0.45 <= outer.area / window.area <= _MAX_WINDOW_SHARE
    ):
        return outer
    return None


def _outline(lines: list[LineString], window: Polygon, step: float) -> Polygon | None:
    return _slab_shape(union_all(list(polygonize(union_all(lines, grid_size=step)))), window)


def _agreed(runs: Sequence[Polygon | None], walls: BaseGeometry) -> Polygon | None:
    """Контур, повторившийся при трёх точностях узлов и накрывший вертикали."""
    found = [g for g in runs if g is not None]

    def support(g: Polygon) -> int:
        return sum(g.symmetric_difference(h).area < 0.005 * g.area for h in found)

    best = max(found, key=support, default=None)
    if best is None or support(best) < 3 or best.intersection(walls).area < 0.95 * walls.area:
        return None
    return best


def stable_outline(
    strokes: list[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
    *,
    round_pens: bool,
    medium: Sequence[tuple[LineString, float]] = (),
    max_gap: float = 0.0,
) -> tuple[Polygon | None, bool]:
    """Замкнутая опора на линиях текущего листа, устойчивая к точности узлов.

    medium — сплошные линии среднего пера. Они лишь закрывают просветы толстой линии до max_gap.
    """
    if not strokes or walls.is_empty:
        return None, False
    lines = [g for g, _ in strokes]
    runs = [g for step in _STEPS if (g := _outline(lines, window, step)) is not None]
    if best := _agreed(runs, walls):
        return best, False
    if not round_pens:
        return None, False
    # Круглые перья соприкасаются, хотя осевые линии не сошлись: округление узлов разводит концы.
    links = round_contacts(strokes, 0.5)
    if best := _agreed([_outline([*lines, *links], window, step) for step in _STEPS], walls):
        return best, True
    if (contact := _contact_outline(lines, links, runs, window, walls)) is not None:
        return contact, True
    if not medium or max_gap <= 0:
        return None, False
    # Дуги толстым пером идут обрывками, под ними сплошная средняя линия.
    mixed = [*strokes, *medium]
    net = [g for g, _ in mixed] + round_contacts(mixed, 0.5)
    ink = union_all(lines).buffer(1)
    peeled = [_slab_shape(peel_outline(net, ink, step), window) for step in _STEPS]
    best = _agreed(peeled, walls)
    return (best, True) if best and longest_gap(best, ink) <= max_gap else (None, False)


def unconfirmed_outline(
    strokes: list[tuple[LineString, float]],
    medium: Sequence[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
) -> Polygon | None:
    """Край плиты, замкнутый лишь средней линией. Только для показа.

    Требования к контуру те же, что у плиты: контур, отрезавший часть вертикалей (граница уровней
    вместо края), не показывается — его просветы на пропущенное крыло не укажут.
    """
    if not strokes or not medium or walls.is_empty:
        return None
    mixed = [*strokes, *medium]
    net = [g for g, _ in mixed] + round_contacts(mixed, 0.5)
    ink = union_all([g for g, _ in strokes]).buffer(1)
    peeled = [_slab_shape(peel_outline(net, ink, step), window) for step in _STEPS]
    return _agreed(peeled, walls)


def closed_by_underlay(
    lines: list[tuple[LineString, float]],
    underlay: list[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
    *,
    round_pens: bool,
    max_run: float,
) -> tuple[Polygon, list[Polygon]] | None:
    """Контур на своих линиях, где подложка замыкает лишь короткий просвет, и сами участки."""
    if not underlay:
        return None
    outer, _ = stable_outline([*lines, *underlay], window, walls, round_pens=round_pens)
    if outer is None:
        return None
    ink = union_all([g for g, _ in lines]).buffer(1)
    foreign = outer.exterior.difference(ink)
    if (
        foreign.length > _UNDERLAY_SHARE * outer.exterior.length
        or longest_gap(outer, ink) > max_run
    ):
        return None
    return outer, polygons_of(foreign.buffer(1))


def _contact_outline(
    lines: list[LineString],
    links: list[LineString],
    runs: list[Polygon],
    window: Polygon,
    walls: BaseGeometry,
) -> Polygon | None:
    """Только физически соприкасающиеся круглые перья, часть вертикалей может стоять снаружи."""
    if not runs:
        return None
    # Сравниваем и площадь, и локальное отклонение границы при разных допусках.
    best = max(
        runs, key=lambda g: sum(g.symmetric_difference(h).area < 0.005 * g.area for h in runs)
    )
    candidate = None
    for gap in (0.12, 0.24, 0.36, 0.5):
        joined = lines + [g for g in links if g.length <= gap]
        outline = _outline(joined, window, 1e-6)
        if (
            outline is None
            or outline.symmetric_difference(best).area >= 0.005 * best.area
            or outline.boundary.hausdorff_distance(best.boundary) >= 2
            or outline.intersection(walls).area < 0.85 * walls.area
        ):
            return None
        if candidate is None:
            candidate = outline
    return candidate


def _sheet(page: pymupdf.Page) -> Window:
    rect = page.rect * page.derotation_matrix
    return rect.x0, rect.y0, rect.x1, rect.y1


# Дальше этого от крайних осей стоят узлы и разрезы, на проверку они не нужны. Замер на восьми
# томах: свои колонны до 3,6 м, самый близкий чужой контур с 3,8 м.
_REVIEW_FIELD_MM = 3700.0


def _settle(layers: Layers, outer: BaseGeometry | None, net: Polygon, k: float) -> int:
    """Контуры, не связанные с сеткой осей: в плите — вертикаль, рядом — на проверку.

    Пересекающий край плиты контур остаётся на проверке при любом удалении от осей.
    Возвращает число контуров, оставшихся за полем плана: это узлы, разрезы и легенда.
    """
    review: list[Fragment] = []
    far = 0
    for item in layers.review:
        inside = outer.intersection(item.shape).area if outer is not None else 0.0
        own = outer is not None and inside >= 0.95 * item.shape.area
        if own and item.reason == "outside_grid":
            layers.vertical.append(item.shape)
        elif inside > 0 or item.shape.distance(net) * k <= _REVIEW_FIELD_MM:
            review.append(item)
        else:
            far += 1
    layers.review = review
    return far


def _openings(
    ctx: Ctx, strokes: list[Stroke], walls: BaseGeometry, outer: Polygon, k: float
) -> tuple[list[Polygon], list[Polygon], list[Polygon]]:
    """Отверстия плиты по знаку, возможные приямки и знаки без подтверждения."""
    unsure: list[Polygon] = []
    marks: list[Polygon] = []
    for m in shaft_marks(strokes, walls, k, unframed=unsure):
        proven = (
            outer.contains_properly(m.shape)
            and (m.framed or m.wall_share >= 0.6)
            and m.overlap < 0.01
        )
        (marks if proven else unsure).append(m.shape)
    leads = label_leads(
        level_labels(words(ctx.page), re.compile(ctx.p.text("label_t_regex"))), strokes
    )
    pits = [shape for shape in marks if is_pit(shape, leads)]
    holes = [shape for shape in marks if shape not in pits]
    ctx.log["pits"] = len(pits)
    # Почти все ячейки листа — приямки: это фундаментная плита, сквозных отверстий в ней не ждём.
    if 2 * len(holes) < len(marks):
        holes, pits = [], marks
    # Знак в плите без выреза и приямка: место показать. Повтор уже показанного не нужен.
    shown = union_all([*holes, *pits])
    left: list[Polygon] = []
    for shape in sorted(unsure, key=lambda g: (-g.area, g.bounds)):
        if (
            outer.intersection(shape).area >= 0.5 * shape.area
            and shown.intersection(shape).area < 0.9 * shape.area
        ):
            left.append(shape)
            shown = shown.union(shape)
    return holes, pits, left


# Заголовок плана покрытия: стен на нём нет, плита ограничена парапетом.
_ROOF = re.compile(r"\bнесущих\s+конструкций\s+покрытия\b", re.I)
# Рамка листа и таблицы чертятся теми же перьями: за этим полем линий плана нет.
_EDGE_FIELD_PT = 80.0


def _thickness_labels(ctx: Ctx) -> list[Point]:
    pattern = re.compile(ctx.p.text("label_t_regex"))
    return [g.centroid for g in level_labels(words(ctx.page), pattern)]


def _near(
    pens: Sequence[tuple[LineString, float]], window: Polygon
) -> list[tuple[LineString, float]]:
    field = box(*window.buffer(_EDGE_FIELD_PT).bounds)
    return [(g, w) for g, w in pens if field.covers(g)]


def _shown_edge(shape: Polygon, ink: BaseGeometry) -> list[El]:
    """Плиты в результате нет: полосы вдоль края видны в спорных и в объём не идут."""
    return [
        El("e0", "review", shape.exterior.buffer(1), {"reason": "slab_unconfirmed"}),
        *(
            El(f"e{i}", "review", g, {"reason": "slab_edge_gap"})
            for i, g in enumerate(drawn_edge(shape, ink), 1)
        ),
    ]


def _pens(ctx: Ctx, pen: float, low: float) -> list[tuple[LineString, float]]:
    own = strokes_of(ctx, underlay=False)
    return [(LineString([a, b]), w) for a, b, w in own if low <= w / pen <= 6]


def _plate(ctx: Ctx, outer: Polygon, walls: BaseGeometry, k: float, n: int) -> list[El]:
    """Плита с отверстиями по знакам; при противоречии вырезов — только сами вырезы."""
    voids = [Polygon(ring) for ring in outer.interiors]
    marked, pits, unsure = _openings(ctx, strokes_of(ctx), walls, Polygon(outer.exterior), k)
    holes = polygons_of(union_all(marked))
    cut = union_all(holes)
    # Замкнутая область без подписи и знака плитой не считается, но её надо показать.
    unsure += [g for g in voids if cut.intersection(g).area < 0.5 * g.area]
    slab = outer.difference(cut)
    result = [
        El(f"p{n}.{i}", "review", g, {"reason": "pit_or_opening"}) for i, g in enumerate(pits, 1)
    ]
    if isinstance(slab, Polygon) and slab.is_valid:
        result.append(El(f"s{n}", SLAB, slab, {"perimeter": "line_candidate"}))
        result += [El(f"h{n}.{i}", SLAB_HOLE, g) for i, g in enumerate(holes, 1)]
    else:
        ctx.log["line_warning"] = "slab_holes_conflict"
        unsure = [*holes, *unsure]
    return result + [
        El(f"u{n}.{i}", "review", g, {"reason": OPENING})
        for i, g in enumerate(unsure, 1)
    ]


def _roof_plate(ctx: Ctx, plan: Plan, k: float) -> list[El]:
    """План покрытия без заштрихованных стен: только плита по краю с подписью толщины."""
    # У вида листа с несколькими планами — свой заголовок: соседний его не описывает.
    if plan.style is None or not _ROOF.search(ctx.title or page_cache.text(ctx.page)):
        return []
    window = box(*plan.window)
    pens = _near(_pens(ctx, plan.style.pen, 1.9), window)
    ink = union_all([g for g, w in pens if w / plan.style.pen >= 3]).buffer(1)
    outer = roof(pens, ink, _thickness_labels(ctx), window, steps=_STEPS, share=_MAX_WINDOW_SHARE)
    if outer is None:
        return []
    if longest_gap(outer, ink) * k > _MAX_GAP_MM:
        ctx.log["line_warning"] = "unstable_perimeter"
        return _shown_edge(outer, ink)
    ctx.log["line_warning"] = "labelled_plates"
    return _plate(ctx, outer, Polygon(), k, 1)


# Вынутая из стены пустота граничит с ней: допуск на округление узлов сетки.
_TOUCH_PT = 0.5
# Место проёма, найденное ещё при разборе штриховки.
_BY_HATCH = frozenset({"opening_mark", OPENING})


def _once(result: list[El], added: list[El]) -> list[El]:
    """Место проёма видно один раз: вырез важнее спорного, место из штриховки — знака на плите."""

    def covered(el: El, by: BaseGeometry) -> bool:
        return bool(by.intersection(el.geom).area >= 0.9 * el.geom.area)

    cut = union_all([el.geom for el in added if el.cls == SLAB_HOLE])
    result = [
        el for el in result if el.details.get("reason") not in _BY_HATCH or not covered(el, cut)
    ]
    seen = union_all([el.geom for el in result if el.details.get("reason") in _BY_HATCH])
    return result + [
        el for el in added if el.details.get("reason") != OPENING or not covered(el, seen)
    ]


def _next_door(shape: Polygon, gray: Sequence[LineString], own: Sequence[LineString]) -> bool:
    """Вся обводка полосы — подложка соседнего корпуса, своих линий на ней нет."""
    rim = shape.boundary
    field = box(*rim.bounds).buffer(2)
    theirs, ours = (
        union_all([g for g in lines if g.intersects(field)]).buffer(1) for lines in (gray, own)
    )
    return (
        rim.intersection(theirs).length >= 0.9 * rim.length
        and rim.intersection(ours).length <= 0.1 * rim.length
    )


def extract(ctx: Ctx, plan: Plan, k: float) -> list[El]:
    style = plan.style
    if not style:
        ctx.log["line_warning"] = "no_hatch_consensus"
        return []
    ctx.p = Params(ctx.p.copy_entries(), ctx.p.sha256, ctx.p.version, style.hints())
    foreign: list[Polygon] = []
    shapes = run_hatch(ctx, _sheet(ctx.page), foreign, style=style.signature)
    profile = MaskProfile()
    ctx.log["style_pages"] = list(plan.peers)
    if (
        not ctx.log.get("hatch_signature_matched_hint")
        or ctx.log.get("hatch_cover_median", 0) < profile.hatch_density
        or ctx.log.get("hatch_selected")
        != {"pen": style.pen, "angle": style.angle, "color": list(style.color)}
    ):
        ctx.log["line_warning"] = "weak_hatch"
        return _roof_plate(ctx, plan, k)
    layers = Layers("hatch")
    window, net, sheet = box(*plan.window), box(*plan.net), box(*_sheet(ctx.page))
    separate(
        layers,
        [],
        [g for c in shapes for g in polygons_of(c.poly)],
        sheet,
        net,
        k,
        profile,
    )
    # Обрезанный краем листа контур неполон.
    cut = [g for g in layers.vertical if g.intersects(sheet.boundary)]
    layers.vertical = [g for g in layers.vertical if not g.intersects(sheet.boundary)]
    layers.review.extend(Fragment("vertical", "edge_cut", g) for g in cut)
    layers.review.extend(
        Fragment("vertical", reason, part)
        for reason, face in ctx.doubtful
        for part in polygons_of(face.intersection(sheet))
    )
    walls = union_all(layers.vertical)
    # Зона плиты той же штриховкой с редким шагом: показать, но вертикалью не считать.
    layers.review.extend(
        Fragment("slab", "sparse_hatch", g)
        for g in polygons_of(union_all(foreign).difference(walls))
        if g.area * k * k >= profile.min_vertical_m2 * 1e6
    )
    strokes = strokes_of(ctx)
    own = strokes_of(ctx, underlay=False)
    lines = [(LineString([a, b]), w) for a, b, w in own if 3 <= w / style.pen <= 6]
    round_pens = all(
        tuple(d.get("lineCap") or ()) == (1, 1, 1)
        for d in ctx.drawings
        if d["type"] == "s" and 3 <= d["width"] / style.pen <= 6
    )
    medium = [(LineString([a, b]), w) for a, b, w in own if 1.9 <= w / style.pen < 3]
    # Полоса без штриховки — не бетон, но начерчена: контур плиты обязан накрыть и её.
    # Полоса, целиком обведённая серой подложкой, — стена соседнего корпуса: её не касается.
    gray = [
        (LineString([a, b]), w)
        for a, b, w in strokes_of(ctx, underlay=True)
        if 3 <= w / style.pen <= 6
    ]
    strips = [g for reason, g in ctx.doubtful if reason == "unhatched_strip"]
    if strips:
        ink = [g for g, _ in gray], [LineString([a, b]) for a, b, _ in own]
        strips = [g for g in strips if not _next_door(g, *ink)]
    edge = union_all([walls, *strips])

    def outlined(support: BaseGeometry) -> tuple[Polygon | None, bool, list[Polygon]]:
        best, contact = stable_outline(
            lines, window, support, round_pens=round_pens, medium=medium, max_gap=_MAX_GAP_MM / k
        )
        if best is None:
            closed = closed_by_underlay(
                lines, gray, window, support, round_pens=round_pens, max_run=_UNDERLAY_MAX_MM / k
            )
            if closed is not None:
                return closed[0], False, closed[1]
        return best, contact, []

    outer, rescued, borrowed = outlined(edge)
    labels = _thickness_labels(ctx) if outer is None and round_pens else []

    def labelled_by(pens: Sequence[tuple[LineString, float]]) -> list[Polygon]:
        return plates(pens, labels, walls, window, k, steps=_STEPS, share=_MAX_WINDOW_SHARE)

    # Контур всего этажа, замкнутый средней линией, важнее отдельной зоны с подписью.
    shown = (
        unconfirmed_outline(lines, _near(medium, window), window, edge)
        if outer is None and round_pens
        else None
    )
    # Шахта и лестница, вынутые из стен плана, — место того же здания. Контур, который накрывает
    # нужную долю только вместе с ними, плиты не доказывает: его место показать.
    voids = [g for g in ctx.voids if window.covers(g) and g.distance(walls) <= _TOUCH_PT]
    if outer is None and shown is None and voids:
        shown = outlined(union_all([edge, *voids]))[0]
    labelled = labelled_by(lines)
    if shown is not None and union_all(labelled).area < 0.9 * shown.area:
        labelled = []
    known = outer if outer is not None else union_all(labelled) if labelled else None
    ctx.log["hatch_far_contours"] = _settle(layers, known, net, k)
    result = [El(f"v{i}", "vertical", shape) for i, shape in enumerate(layers.vertical, 1)]
    result.extend(
        El(f"r{i}", "review", f.shape, {"reason": f.reason}) for i, f in enumerate(layers.review, 1)
    )
    walls = union_all(layers.vertical)
    stairs = [g for g in stair_runs(strokes, k) if window.covers(g)]
    for i, run in enumerate(stairs, 1):
        conflict = walls.intersection(run).area > 0.05 * run.area
        result.append(El(f"t{i}", "stairs", run, {"vertical_overlap": conflict}))
    if ctx.log.get("mixed_hatch_step"):
        ctx.log["line_warning"] = "mixed_hatch_step"
    if outer is None:
        ctx.log["line_warning"] = "labelled_plates" if labelled else "unstable_perimeter"
        if labelled:
            cover = union_all(labelled)
            for el in result:
                if el.cls == "vertical" and el.geom.difference(cover).area > 0.05 * el.geom.area:
                    el.details["outside"] = True
            for i, plate in enumerate(labelled, 1):
                result = _once(result, _plate(ctx, plate, walls, k, i))
            return result
        if shown is None and not round_pens:
            return result
        ink = union_all([g for g, _ in lines]).buffer(1)
        if shown is None:
            # У соседнего здания край начерчен средним пером: область обязана вместить стены.
            drawn = labelled_by(_near([*lines, *medium], window))
            shown = next((g for g in drawn if g.intersection(edge).area >= 0.95 * edge.area), None)
            ink = ink.union(walls.buffer(1))
        return [*result, *_shown_edge(shown, ink)] if shown is not None else result
    if rescued:
        ctx.log["line_warning"] = "contact_perimeter"
    if borrowed:
        ctx.log["line_warning"] = "underlay_perimeter"
        result.extend(
            El(f"e{i}", "review", g, {"reason": "underlay_edge"}) for i, g in enumerate(borrowed, 1)
        )
    for el in result:
        if el.cls == "vertical" and el.geom.difference(outer).area > 0.05 * el.geom.area:
            el.details["outside"] = True
    marked, pits, unsure = _openings(ctx, strokes, walls, outer, k)
    added = [
        El(f"p{i}", "review", shape, {"reason": "pit_or_opening"})
        for i, shape in enumerate(pits, 1)
    ]
    # Два знака на одной шахте дают один вырез, иначе число колец не сойдётся и плита пропадёт.
    holes = polygons_of(union_all(marked))
    slab = outer.difference(union_all(holes))
    if isinstance(slab, Polygon) and slab.is_valid and len(slab.interiors) == len(holes):
        added.append(El("s1", SLAB, slab, {"perimeter": "line_candidate"}))
        added.extend(El(f"h{i}", SLAB_HOLE, h) for i, h in enumerate(holes, 1))
    else:
        # Плиты нет из-за вырезов: это важнее сведений о периметре. Сами вырезы не теряем.
        ctx.log["line_warning"] = "slab_holes_conflict"
        unsure = [*holes, *unsure]
    added.extend(
        El(f"u{i}", "review", shape, {"reason": OPENING}) for i, shape in enumerate(unsure, 1)
    )
    return _once(result, added)
