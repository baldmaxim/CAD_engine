"""Помещения листа (v1.38): замкнутые грани между стенами, их марки и проёмы -> блок `rooms`.

1. Препятствия — конструкции, каркасные перегородки, утеплитель, остекление и потерянная кладка.
   Приборы, дуги дверей, оси и размеры в препятствия не входят.
2. Двери и разрывы закрываются затворами (`room_doors`). Грани наружу и грани с двумя марками
   режутся дальше: остеклением из PDF, сплошной линией между марками (`room_open`), безымянными
   просветами, окнами без остекления. Два последних шага — догадка, только для граней наружу и с
   пометкой `check`.
3. Помещение — часть свободного места вокруг марки. Грань к краю чертежа не замкнута, грань с двумя
   разными марками не делится: такие марки идут в `marks_unplaced`, площадь по ним не выдаётся.
4. Кухонная зона — часть готовой грани вокруг подписи; сама кухня остаётся целой.
5. Кухня-ниша в грани, которая помещением не стала, — часть вокруг её марки, отрезанная таким же
   пунктиром. Остаток грани помещением не становится: его марки остаются в `marks_unplaced`.
6. Экспликация (`room_marks`) даёт название, раздел и площадь для сверки, на контур не влияет.
7. Строки экспликации без марки на плане (`room_rows`) выдаются отдельно: иначе потерянное помещение
   ничем себя не выдаёт.
"""

from __future__ import annotations

import sys
import traceback
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.constructions import Construction
from cad_walls.dxfin import Door, DxfInput
from cad_walls.levels import Frame, _diff, _in_zone, _parts, _union_all
from cad_walls.openings import Opening
from cad_walls.params import Params
from cad_walls.room_contacts import contacts
from cad_walls.room_doors import (
    TOUCH_MM,
    Closer,
    Solid,
    beside,
    closers,
    facade,
    outline,
    unnamed,
    windows,
)
from cad_walls.room_ink import Floats, Ink, lost_masonry, read_ink
from cad_walls.room_items import (
    R_ASSUMED,
    R_GAP,
    R_TWO,
    STATUS_OK,
    lost_item,
    room_item,
    unplaced_item,
    walls_near,
    zone_item,
)
from cad_walls.room_marks import (
    Label,
    RoomText,
    ZoneNote,
    read_rooms,
    view_labels,
)
from cad_walls.room_open import (
    field_box,
    free_faces,
    goes_out,
    healed,
    lies_along,
    sealed,
    split,
)
from cad_walls.room_rows import KITCHEN, lost_rows, name_rooms
from cad_walls.room_work import Work
from cad_walls.room_zone import zone

VERSION = 1
STATUS_PARTIAL = "partial"
STATUS_MISSING = "missing"
STATUS_NOT_FLOOR = "not_floor"
# Слова в названии кухни-ниши.
NICHE = (KITCHEN, "ниш")
NOT_CLOSED = "not_closed"
OUTSIDE = "outside_view"


@dataclass(frozen=True)
class RoomInput:
    """Всё, из чего строится блок: препятствия и проёмы в мм вида, текст — в пт страницы."""

    constructions: Sequence[Construction]
    frames: Sequence[Construction]
    insulation: BaseGeometry
    glazing: Sequence[BaseGeometry]
    openings: Sequence[Opening]
    lintels: dict[str, Polygon]
    doors: Sequence[Door]
    text: RoomText
    frame: Frame
    view_zone: tuple[float, float, float, float] | None
    # обводки PDF в мм вида; читаются, только если на виде есть марки
    ink: Callable[[], Ink]


@dataclass(frozen=True)
class RoomSheet:
    """Лист, с которого читаются марки, экспликация и обводки: PDF, вид и кадр вида."""

    pdf: Path | None
    page: int | None
    view_zone: tuple[float, float, float, float] | None
    frame: tuple[float, float, float] | None


def empty(status: str, message: str) -> dict[str, object]:
    """Блок без помещений: причина в `message`; это «не посчитано», а не ноль."""
    return {
        "version": VERSION,
        "status": status,
        "message": message,
        "marks_total": 0,
        "items": [],
        "marks_unplaced": [],
        "expl_unplaced": [],
        "expl_absent_rows": None,
        "faces_unmarked": None,
        "steps_skipped": None,
    }


def _solid(inp: RoomInput, params: Params) -> BaseGeometry:
    """Препятствия одним телом; швы между соседними стенами закрыты."""
    walls = [c.polygon for c in [*inp.constructions, *inp.frames]]
    return sealed([*walls, *_parts(inp.insulation), *inp.glazing], params)


def _face_at(point: Point, faces: Sequence[Polygon], tree: STRtree, reach: float) -> int | None:
    """Грань под маркой; марка на стене — ближайшая грань не дальше `reach`."""
    hits = [int(i) for i in tree.query(point, predicate="intersects")]
    if hits:
        return min(hits)
    near = [(faces[int(i)].distance(point), int(i)) for i in tree.query(point.buffer(reach))]
    near = [(d, i) for d, i in near if d <= reach]
    return min(near)[1] if near else None


class _Plan:
    """Грани листа и марки в них; каждый шаг режет только те грани, что ещё не помещения."""

    def __init__(
        self, solid: BaseGeometry, shut: list[Closer], labels: list[Label], p: Params, work: Work
    ):
        self.solid, self.shut, self.labels, self.params = solid, shut, labels, p
        self.work = work
        # двери, чей проём в стене не нашёлся
        self.lost: list[Door] = []
        # границы помещений без стены: сплошные линии чертежа
        self.borders: list[LineString] = []
        barrier = _union_all([solid, *(c.shell for c in shut)])
        self.faces = free_faces(_diff(field_box(solid, p), barrier), p)
        self._place()

    def _place(self) -> None:
        tree = STRtree(self.faces)
        reach = self.params.num("room_mark_reach_mm")
        for label in self.labels:
            label.face = _face_at(label.at, self.faces, tree, reach)

    def marks(self) -> dict[int, set[str]]:
        out: dict[int, set[str]] = defaultdict(set)
        for label in self.labels:
            if label.face is not None:
                out[label.face].add(label.mark)
        return out

    def opened(self) -> list[int]:
        """Грани с марками, выходящие наружу."""
        return sorted(i for i in self.marks() if goes_out(self.faces[i], self.solid, self.params))

    def unmarked(self) -> int:
        """Замкнутые грани без марки: помещения без надписи, шахты, короба."""
        marks = self.marks()
        free = (f for i, f in enumerate(self.faces) if i not in marks and not f.is_empty)
        return sum(not goes_out(f, self.solid, self.params) for f in free)

    def stuck(self) -> list[int]:
        """Грани, которые пока не помещения: выходят наружу или держат две разные марки."""
        return sorted({*self.opened(), *(i for i, m in self.marks().items() if len(m) > 1)})

    def split(self, dark: Floats, plain: Floats, ring: BaseGeometry) -> None:
        """Режет такие грани сплошными линиями между разными марками."""
        near = self.params.num("room_facade_pair_max_mm")
        for i in self.stuck():
            marks = [(x.mark, x.at) for x in self.labels if x.face == i]
            face = self.faces[i]
            whole: tuple[list[Polygon], list[LineString]] = ([face], [])
            step = partial(split, face, marks, dark, plain, self.params, self.work)
            parts, lines = self.work.attempt(step, whole)
            if lines:
                # линия у наружного контура здания — остекление, а не открытая сторона
                self.borders += [x for x in lines if not lies_along(x, ring, near)]
                self.faces += [f for p in parts for f in free_faces(p, self.params)]
                self.faces[i] = Polygon()
        self._place()

    def area(self, ids: Sequence[int]) -> BaseGeometry:
        return _union_all([self.faces[i] for i in ids])

    def cut(self, ids: Sequence[int], tool: BaseGeometry) -> None:
        if tool.is_empty:
            return
        for i in ids:
            self.faces += free_faces(_diff(self.faces[i], tool), self.params)
            self.faces[i] = Polygon()
        self._place()

    def close(self, ids: Sequence[int], more: Sequence[Closer]) -> None:
        self.shut += more
        self.cut(ids, _union_all([c.shell for c in more]))


def _plan(inp: RoomInput, labels: list[Label], ink: Ink, params: Params, work: Work) -> _Plan:
    """Двери и разрывы -> остекление из PDF -> линии между марками -> безымянные просветы -> окна
    без остекления."""
    solid = _solid(inp, params)
    masonry = _union_all([c.polygon for c in inp.constructions if c.family == "masonry"])
    unseen: list[Polygon] = []
    step = partial(lost_masonry, ink, masonry, solid, params, work)
    if lost_walls := work.attempt(step, unseen):
        solid = sealed([solid, *lost_walls], params)
    tiles = Solid(solid)
    shut, lost = closers(inp.openings, inp.doors, inp.lintels, tiles, params)
    plan = _Plan(solid, shut, labels, params, work)
    handles = {o.handle for o in lost if o.handle is not None}
    plan.lost = [d for d in inp.doors if d.handle in handles]
    if not plan.stuck():
        return plan
    shortest = params.num("room_facade_min_mm")
    dark = ink.solid(params.num("room_facade_dark"), shortest)
    plain = ink.solid(params.num("room_zone_light"), shortest)
    ring = outline(solid, params)
    if ids := plan.opened():
        plan.cut(ids, work.attempt(partial(facade, dark, ring, params, work), Polygon()))
    plan.split(dark, plain, ring)
    if ids := plan.opened():
        plan.close(ids, unnamed(tiles, plan.shut, plan.area(ids), params))
    if ids := plan.opened():
        plan.close(ids, windows(inp.openings, inp.lintels, plan.area(ids), ring, params))
        plan.split(dark, plain, ring)
    return plan


def _order(item: Mapping[str, Any]) -> tuple[float, float]:
    """Сверху вниз, слева направо по точке марки."""
    return (-item["mark_mm"][1], item["mark_mm"][0])


Part = tuple[Polygon, list[LineString], bool]


def _part(base: Polygon, at: Point, area_m2: float | None, ink: Ink, plan: _Plan) -> Part | None:
    """Замкнутая часть грани вокруг точки, отрезанная серым пунктиром: контур, линии, достройка."""
    step = partial(zone, base, at, area_m2, ink, plan.params, plan.work)
    found = plan.work.attempt(step, None)
    faces = free_faces(found[0], plan.params) if found is not None else []
    face = next((f for f in faces if f.distance(at) <= TOUCH_MM), None)
    if found is None or face is None or goes_out(face, plan.solid, plan.params):
        return None
    return face, found[1], found[2]


def _zone(
    note: ZoneNote, inp: RoomInput, plan: _Plan, ink: Ink
) -> tuple[Label, Polygon, list[LineString]] | None:
    """Кухонная зона вокруг подписи: её марка — марка кухни, в которой она стоит."""
    at = Point(inp.frame.to_mm(note.x_pt, note.y_pt))
    base = next((i for i, f in enumerate(plan.faces) if f.contains(at)), None)
    marks = [x for x in plan.labels if x.face is not None and x.face == base]
    if base is None or not marks:
        return None
    part = _part(plan.faces[base], at, note.area_m2, ink, plan)
    if part is None:
        return None
    face, lines, assumed = part
    kitchens = [x for x in marks if x.row is not None and KITCHEN in x.row.name.lower()]
    owner = min(kitchens or marks, key=lambda x: (x.at.distance(at), x.mark))
    label = Label(owner.mark, at if face.contains(at) else face.representative_point())
    label.row = owner.row
    if len({x.mark for x in marks}) > 1:
        label.reasons.append(R_TWO)
    if assumed:
        label.reasons.append(R_ASSUMED)
    return label, face, [*lines, *plan.borders]


def _niche(label: Label, plan: _Plan, ink: Ink) -> tuple[Polygon, list[LineString]] | None:
    """Кухня-ниша вокруг своей марки. Расходится с экспликацией в разы или держит чужую марку —
    пунктир не её граница."""
    if label.face is None or label.row is None:
        return None
    if not all(word in label.row.name.lower() for word in NICHE):
        return None
    base = plan.faces[label.face]
    if goes_out(base, plan.solid, plan.params) and not plan.work.few(base, ink.lines()):
        return None
    part = _part(base, label.at, label.row.area_m2, ink, plan)
    if part is None:
        return None
    face, lines, assumed = part
    if any(x.mark != label.mark and face.distance(x.at) <= TOUCH_MM for x in plan.labels):
        return None
    if assumed:
        label.reasons.append(R_ASSUMED)
    return face, [*lines, *plan.borders]


def build_rooms(inp: RoomInput, params: Params) -> dict[str, object]:
    """Блок `rooms` листа."""
    inside, outside = view_labels(inp.text, inp.frame, inp.view_zone)
    if not inside and not outside:
        if not inp.text.rows:
            return empty(STATUS_NOT_FLOOR, "на виде нет марок помещений")
        return empty(
            STATUS_MISSING,
            f"на листе есть экспликация (строк {len(inp.text.rows)}), а марок помещений на виде "
            "нет: помещения не построены",
        )
    if not inp.constructions:
        return empty(STATUS_MISSING, "на виде нет стен: помещения не построены")
    ink = inp.ink()
    work = Work(params)
    plan = _plan(inp, inside, ink, params, work)
    marks_in, opened = plan.marks(), set(plan.opened())

    def reason(label: Label) -> str | None:
        if label.face is None or label.face in opened:
            return NOT_CLOSED
        return R_TWO if len(marks_in[label.face]) > 1 else None

    def closed_m2(label: Label) -> float | None:
        if label.face is None or reason(label) is not None:
            return None
        return float(plan.faces[label.face].area) / 1e6

    spare = name_rooms([*inside, *outside], closed_m2, inp.text.rows, params)
    walls = [*inp.constructions, *inp.frames]
    wall_tree = STRtree([w.polygon for w in walls])
    # остекление и утеплитель дверь от помещения не отделяют: она может стоять в них
    bricks = Solid(_union_all([w.polygon for w in walls]))

    def make(label: Label, face: Polygon, borders: Sequence[LineString]) -> dict[str, object]:
        face = healed(face)
        if any(beside(d, face, bricks, plan.shut, params) for d in plan.lost):
            label.reasons.append(R_GAP)
        gates = contacts(face, plan.shut, params)
        near = walls_near(face, walls, wall_tree, params)
        return room_item(label, face, gates, borders, near, params)

    items: list[dict[str, object]] = []
    unplaced: list[dict[str, object]] = []
    used: set[int] = set()
    for label in inside:
        why = reason(label)
        if why is not None or label.face is None:
            niche = _niche(label, plan, ink)
            if niche is not None:
                items.append(make(label, *niche))
                continue
            unplaced.append(unplaced_item(label, why or NOT_CLOSED))
        elif label.face not in used:
            used.add(label.face)
            items.append(make(label, plan.faces[label.face], plan.borders))
    rooms = len(items)
    zones: list[Label] = []
    notes = [z for z in inp.text.zones if _in_zone(z.x_pt, z.y_pt, inp.view_zone)]
    for note in notes:
        found = _zone(note, inp, plan, ink)
        if found is not None:
            label, face, borders = found
            zones.append(label)
            items.append(zone_item(make(label, face, borders), note, params))
    missed = len(notes) - (len(items) - rooms)
    items.sort(key=_order)
    # строка досталась марке на виде — снаружи образец из условных обозначений с тем же номером
    unplaced += [unplaced_item(label, OUTSIDE) for label in outside if label.row is not None]
    for n, item in enumerate(items, start=1):
        item["id"] = f"r{n:03d}"
    checks = sum(1 for item in items if item["status"] != STATUS_OK)
    seen = [m.mark for m in inp.text.hidden if _in_zone(m.x_pt, m.y_pt, inp.view_zone)]
    lost, absent = lost_rows(spare, [*(x.mark for x in inside), *seen], zones)
    out = empty(
        STATUS_PARTIAL if unplaced or checks or missed or lost or work.skipped else STATUS_OK, ""
    )
    out["marks_total"] = rooms + len(unplaced)
    out["items"], out["marks_unplaced"] = items, unplaced
    if out["status"] != STATUS_OK:
        out["message"] = (
            f"помещений {rooms}, проверить {checks}; марок без замкнутого контура: {len(unplaced)}"
        )
    if len(items) > rooms or missed:
        tail = f"; кухонных зон {len(items) - rooms}, подписей зон без контура: {missed}"
        out["message"] = f"{out['message']}{tail}" if out["message"] else ""
    if lost:
        out["message"] = f"{out['message']}; строк экспликации без марки на плане: {len(lost)}"
    if work.skipped:
        out["message"] = (
            f"{out['message']}; линий на чертеже больше, чем блок обрабатывает: пропущено шагов "
            f"{work.skipped}, часть помещений может быть не построена"
        )
    out["expl_unplaced"] = [lost_item(row) for row in lost]
    out["expl_absent_rows"] = absent
    out["faces_unmarked"] = plan.unmarked()
    out["steps_skipped"] = work.skipped
    return out


def sheet_rooms(
    sheet: RoomSheet,
    constructions: Sequence[Construction],
    frames: Sequence[Construction],
    dxf: DxfInput,
    glazing: Sequence[BaseGeometry],
    openings: Sequence[Opening],
    lintels: Mapping[str, Sequence[Sequence[float]]],
    params: Params,
) -> dict[str, object]:
    """Блок `rooms` для walls.json. Любой сбой остаётся внутри блока: лист и прочие ключи от него
    не зависят, предупреждений в `checks` блок не пишет — причина в его `message`, трассировка в
    stderr."""
    if sheet.pdf is None or sheet.page is None:
        return empty(STATUS_MISSING, "PDF плана не передан: марки помещений не прочитаны")
    if sheet.frame is None:
        return empty(STATUS_MISSING, "нет подтверждённого масштаба вида: помещения не построены")
    try:
        opener: Any = pymupdf.open  # у PyMuPDF нет аннотаций
        with opener(str(sheet.pdf)) as doc:
            page, frame, zone = doc[sheet.page], Frame(*sheet.frame), sheet.view_zone
            inp = RoomInput(
                constructions,
                frames,
                dxf.insulation,
                glazing,
                openings,
                {key: Polygon(ring) for key, ring in lintels.items() if len(ring) > 2},
                dxf.doors,
                read_rooms(page, params),
                frame,
                zone,
                lambda: read_ink(page, frame, zone),
            )
            return build_rooms(inp, params)
    except Exception as exc:
        # место сбоя — в журнал процесса; в walls.json пути машины не попадают
        traceback.print_exc(file=sys.stderr)
        return empty(STATUS_MISSING, f"помещения не построены: сбой {type(exc).__name__}")
